"""The queue's order by the tracker's fields (tracker.queue_order): which queued ticket starts first."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from arceus_runner.config import Config
from arceus_runner.db import QUEUE_ORDER, ReviewStore
from arceus_runner.youtrack import YouTrack, field_order, youtrack_client

from .conftest import example_raw
from .fakes import FakeYouTrack
from .harness import World, take
from .test_clients import check_youtrack
from .test_continue import failed

PRIORITY = ["Show-stopper", "Critical", "Major", "Normal", "Minor"]
SEVERITY = ["Critical", "Major", "Moderate", "Minor", "Cosmetic"]
ORDER = {"tracker": {"queue_order": ["Priority", "Severity"]}}


@pytest.fixture
def w(tmp_path, secrets):
    with World(tmp_path, secrets, settings=ORDER) as world:
        world.yt.bundles = {"Priority": PRIORITY, "Severity": SEVERITY}
        yield world


def queue(w: World, n: int, tagged_at: int, priority: str | None = "Normal", severity: str | None = None) -> str:
    """ACME-n queued by j.doe at `tagged_at` (ms), with these values."""
    db_id = w.yt.add_issue(n, (f"q{n}", "j.doe", "+agent"))
    w.yt.activities[db_id][0]["timestamp"] = tagged_at
    w.yt.set_field(db_id, "Priority", *([priority] if priority else []))
    w.yt.set_field(db_id, "Severity", *([severity] if severity else []))
    return db_id


def stops(w: World, task_id: str) -> None:
    """The running task asks a question: the workspace is free from the next tick's reconcile."""
    w.set_engine(lambda s: s["tasks"][task_id].update(
        state="needs_input", attempt_live=False, question={"id": f"q-{task_id}", "text": "?", "options": []}))
    w.tick()


def claimed(w: World) -> list[str]:
    return [e["task_id"] for e in w.events_named("task_claimed")]


# -- the order --------------------------------------------------------------------------------------------------------

def test_tickets_start_by_priority_then_severity_then_tag_and_an_empty_value_goes_last(w):
    take(w)  # ACME-1 holds the workspace while the others are queued
    queue(w, 2, 100)                                   # Normal, no severity: tagged first
    queue(w, 3, 500, "Critical")                       # tagged later, more urgent
    queue(w, 4, 400, "Normal", "Critical")             # a critical bug among the Normal ones
    queue(w, 5, 300, "Normal", "Cosmetic")             # any severity goes before none
    queue(w, 6, 200, None)                             # no priority at all: after every one that has
    queue(w, 7, 150)                                   # Normal, no severity, tagged after ACME-2
    w.tick()
    assert [d.issue_key for d in w.store.accepted_untaken()] == \
        ["ACME-3", "ACME-4", "ACME-5", "ACME-2", "ACME-7", "ACME-6"]

    for running in ("ACME-1", "ACME-3", "ACME-4", "ACME-5", "ACME-2", "ACME-7"):
        stops(w, running)
    assert claimed(w) == ["ACME-1", "ACME-3", "ACME-4", "ACME-5", "ACME-2", "ACME-7", "ACME-6"]
    by_task = {e["task_id"]: e.get("queue_order") for e in w.events_named("task_claimed")}
    assert by_task["ACME-3"] == {"Priority": "Critical", "Severity": ""}
    assert by_task["ACME-4"] == {"Priority": "Normal", "Severity": "Critical"}
    assert by_task["ACME-6"] == {"Priority": "", "Severity": ""}


def test_a_priority_raised_while_the_ticket_waits_counts_from_the_next_read(w):
    take(w)
    queue(w, 2, 100, "Major")
    db_id = queue(w, 3, 200, "Minor")
    w.tick()
    assert [d.issue_key for d in w.store.accepted_untaken()] == ["ACME-2", "ACME-3"]
    w.yt.set_field(db_id, "Priority", "Show-stopper")  # someone raises it in YouTrack
    stops(w, "ACME-1")                                  # the same tick reads the queue again, then starts one
    assert claimed(w) == ["ACME-1", "ACME-3"]


def test_the_first_value_of_a_list_is_not_an_empty_one(w):
    take(w)
    queue(w, 2, 100, None)
    queue(w, 3, 200, "Show-stopper")  # ordinal 0
    w.tick()
    assert [d.issue_key for d in w.store.accepted_untaken()] == ["ACME-3", "ACME-2"]


def test_started_work_still_goes_before_the_most_urgent_new_ticket(w):
    failed(w)
    w.yt.comment("2-1", "j.doe", "/continue")
    queue(w, 2, 100, "Show-stopper", "Critical")
    w.tick()
    assert w.store.task("ACME-1").state == "dispatched" and w.store.task("ACME-2") is None


# -- what is read, and what is kept -----------------------------------------------------------------------------------

def test_without_queue_order_the_fields_are_not_read_and_the_queue_goes_by_tag(tmp_path, secrets):
    with World(tmp_path, secrets) as w:
        w.yt.bundles = {"Priority": PRIORITY}
        take(w)
        queue(w, 2, 100, "Minor")
        queue(w, 3, 200, "Show-stopper")
        w.tick()
        searches = [r for r in w.yt.requests if r.url.path == "/api/issues"]
        assert searches and all("customFields" not in r.url.params["fields"] for r in searches)
        assert w.store.state(QUEUE_ORDER) is None
        assert [d.issue_key for d in w.store.accepted_untaken()] == ["ACME-2", "ACME-3"]
        assert all(d.order == () for d in w.store.accepted_untaken())


def test_a_failed_read_of_the_queue_keeps_the_order_of_the_last_whole_one(w):
    take(w)
    queue(w, 2, 100, "Minor")
    queue(w, 3, 200, "Critical")
    w.tick()
    before = w.store.state(QUEUE_ORDER)[0]
    w.yt.fail_once[("GET", "/api/issues")] = 503
    w.tick()
    assert w.store.state(QUEUE_ORDER)[0] == before
    assert [d.issue_key for d in w.store.accepted_untaken()] == ["ACME-3", "ACME-2"]


def test_the_order_holds_exactly_the_tickets_queued_now(w):
    take(w)
    queue(w, 2, 100, "Critical")
    queue(w, 3, 200, "Minor")
    w.tick()
    w.yt.issue_tags["2-2"].discard("agent")  # someone takes ACME-2 out of the queue
    w.tick()
    assert set(w.store.state(QUEUE_ORDER)[0]["issues"]) == {"ACME-3"}
    stops(w, "ACME-1")
    assert claimed(w) == ["ACME-1", "ACME-3"]  # out of the order, ACME-2 counts as empty and comes last
    stops(w, "ACME-3")                          # its turn: its old decision is looked at again and refused
    assert claimed(w) == ["ACME-1", "ACME-3"]
    [refused] = [e for e in w.events_named("task_not_taken") if e["task_id"] == "ACME-2"]
    assert "no longer queued" in refused["reason"]


def test_a_ticket_that_cannot_be_read_on_its_turn_does_not_hold_up_the_rest(w):
    take(w)
    queue(w, 2, 100, "Critical")
    queue(w, 3, 200, "Minor")
    w.tick()
    w.yt.fail["/api/issues/2-2/activitiesPage"] = 400  # ACME-2's history is refused from now on
    stops(w, "ACME-1")
    assert claimed(w) == ["ACME-1", "ACME-3"]
    assert [e["task_id"] for e in w.events_named("issue_skipped")].count("ACME-2") >= 1
    del w.yt.fail["/api/issues/2-2/activitiesPage"]
    stops(w, "ACME-3")                                  # readable again: tried on the next pass, and taken
    assert claimed(w) == ["ACME-1", "ACME-3", "ACME-2"]


def test_a_restart_under_other_fields_drops_the_order_read_before(w):
    take(w)
    queue(w, 2, 100, "Minor")
    queue(w, 3, 200, "Critical")
    w.tick()
    assert w.store.state(QUEUE_ORDER)[0]["fields"] == ["Priority", "Severity"]
    w.cfg = w.cfg.model_copy(update={"tracker": w.cfg.tracker.model_copy(update={"queue_order": []})})
    w.restart()
    assert w.store.state(QUEUE_ORDER)[0] is None
    assert [e["fields"] for e in w.events_named("queue_order_reset")] == [[]]
    assert [d.issue_key for d in w.store.accepted_untaken()] == ["ACME-2", "ACME-3"]  # by tag until read again
    w.restart()
    assert len(w.events_named("queue_order_reset")) == 1  # nothing left to drop


def test_a_restart_under_the_same_fields_keeps_the_order(w):
    take(w)
    queue(w, 2, 100, "Minor")
    queue(w, 3, 200, "Critical")
    w.tick()
    w.restart()
    assert not w.events_named("queue_order_reset")
    assert [d.issue_key for d in w.store.accepted_untaken()] == ["ACME-3", "ACME-2"]


def test_an_unreadable_order_leaves_the_queue_by_tag(tmp_path):
    store = ReviewStore(tmp_path / "runner.db")
    for n, at in ((1, 100), (2, 200)):
        store.record_trigger(f"ACME-{n}", f"a{n}", "j.doe", True, at)
    for broken in ("[1, 2]", '{"fields": ["Priority"], "issues": {"ACME-2": [["x", 5]]}}', "not json"):
        store.conn.execute("INSERT INTO runner_state (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET "
                           "value = excluded.value", (QUEUE_ORDER, broken))
        assert [d.issue_key for d in store.accepted_untaken()] == ["ACME-1", "ACME-2"]
    store.set_queue_order(["Priority"], {"ACME-2": ((1, "Critical"),), "ACME-1": ((3, "Normal"),)})
    assert [(d.issue_key, d.order) for d in store.accepted_untaken()] == \
        [("ACME-2", (("Priority", "Critical"),)), ("ACME-1", (("Priority", "Normal"),))]
    store.close()


def test_the_order_is_written_only_when_it_changed(tmp_path):
    store = ReviewStore(tmp_path / "runner.db")
    store.set_queue_order(["Priority"], {"ACME-1": ((1, "Critical"),)})
    first = store.state(QUEUE_ORDER)
    store.conn.execute("UPDATE runner_state SET updated_at = '2000-01-01' WHERE key = ?", (QUEUE_ORDER,))
    store.set_queue_order(["Priority"], {"ACME-1": ((1, "Critical"),)})
    assert store.state(QUEUE_ORDER) == (first[0], "2000-01-01")
    store.set_queue_order(["Priority"], {"ACME-1": ((0, "Show-stopper"),)})
    assert store.state(QUEUE_ORDER)[0]["issues"] == {"ACME-1": [[0, "Show-stopper"]]}
    store.close()


# -- YouTrack ---------------------------------------------------------------------------------------------------------

def yt(cfg, secrets, fake) -> YouTrack:
    return YouTrack(youtrack_client(cfg.tracker, secrets.tracker, cfg.http, transport=httpx.MockTransport(fake)))


def test_the_queue_search_brings_each_ticket_s_values_in_the_same_request(cfg, secrets):
    fake = FakeYouTrack()
    fake.bundles = {"Priority": PRIORITY, "Severity": SEVERITY}
    for n, (p, s) in enumerate([("Critical", None), (None, "Moderate"), ("Show-stopper", "Major")], start=1):
        db_id = fake.add_issue(n, ("a", "j.doe", "+agent"))
        fake.set_field(db_id, "Priority", *([p] if p else []))
        fake.set_field(db_id, "Severity", *([s] if s else []))
    issues = yt(cfg, secrets, fake).queued_issues("ACME", "agent", "State", "To Do", ["Priority", "Severity"])
    assert [i.order for i in issues] == [((1, "Critical"), (None, "")),
                                         ((None, ""), (2, "Moderate")),
                                         ((0, "Show-stopper"), (1, "Major"))]
    assert [r.url.path for r in fake.requests] == ["/api/issues"]
    assert "customFields(name,value(name,ordinal))" in fake.requests[0].url.params["fields"]


def test_a_value_counts_by_its_place_in_the_list():
    fields = [
        {"name": "Priority", "value": {"name": "Major", "ordinal": 2}},
        {"name": "Platforms", "value": [{"name": "Web", "ordinal": 3}, {"name": "iOS", "ordinal": 1}]},
        {"name": "Estimate", "value": "3d"},          # a field with no list: kept by name, counts as empty
        {"name": "Team", "value": {"name": "Core"}},  # no place given: counts as empty
        {"name": "Empty", "value": None},
        {"name": "None of them", "value": []},
    ]
    names = ["Priority", "Platforms", "Estimate", "Team", "Empty", "None of them", "Missing"]
    assert field_order(fields, names) == (
        (2, "Major"), (1, "iOS"), (None, "3d"), (None, "Core"), (None, ""), (None, ""), (None, ""))


def with_order(cfg, *names: str):
    return cfg.model_copy(update={"tracker": cfg.tracker.model_copy(update={"queue_order": list(names)})})


def test_the_check_names_the_order_each_field_gives_and_refuses_what_cannot_order(cfg, secrets):
    fake = FakeYouTrack()
    fake.bundles = {"Priority": PRIORITY}
    fake.archived = {"Minor"}
    fake.plain_fields = ["Estimate"]
    results = {c.name: c for c in check_youtrack(with_order(cfg, "Priority", "Estimate", "Severity"), secrets, fake)}
    assert results["youtrack.queue_order.Priority"].status == "ok"
    assert results["youtrack.queue_order.Priority"].detail == \
        "first Show-stopper > Critical > Major > Normal > Minor (archived), then tickets with no Priority"
    assert results["youtrack.queue_order.Estimate"].status == "fail"
    assert "no list of values" in results["youtrack.queue_order.Estimate"].detail
    assert results["youtrack.queue_order.Severity"].status == "fail"
    assert "not in project" in results["youtrack.queue_order.Severity"].detail
    assert not [n for n in check_youtrack(cfg, secrets, fake) if n.name.startswith("youtrack.queue_order")]


def test_queue_order_names_each_field_once_and_by_its_name():
    raw = example_raw()
    assert Config.model_validate(raw).tracker.queue_order == []
    for bad in (["Priority", "Priority"], [" Priority"], [""]):
        raw["tracker"]["queue_order"] = bad
        with pytest.raises(ValidationError, match="queue_order"):
            Config.model_validate(raw)


def test_the_example_config_shows_the_setting():
    from .conftest import EXAMPLE
    assert "queue_order:" in EXAMPLE.read_text()


def test_a_read_only_reader_gets_the_runner_s_order(tmp_path):
    """The console and `arceus-runner` commands that only look open runner.db read-only: the same order."""
    store = ReviewStore(tmp_path / "runner.db")
    store.record_trigger("ACME-1", "a1", "j.doe", True, 100)
    store.record_trigger("ACME-2", "a2", "j.doe", True, 200)
    store.set_queue_order(["Priority"], {"ACME-1": ((None, ""),), "ACME-2": ((3, "Normal"),)})
    reader = ReviewStore.read_only(tmp_path / "runner.db")
    assert [d.issue_key for d in reader.accepted_untaken()] == ["ACME-2", "ACME-1"]
    store.set_queue_order(["Priority"], {"ACME-1": ((0, "Show-stopper"),), "ACME-2": ((3, "Normal"),)})
    assert [d.issue_key for d in reader.accepted_untaken()] == ["ACME-1", "ACME-2"]  # sees the runner's next write
    reader.close()
    store.close()
