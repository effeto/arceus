"""The queue's order by the tracker's fields (tracker.queue_order): which queued ticket starts first."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from arceus_runner.config import Config
from arceus_runner.db import QUEUE_ORDER, ReviewStore
from arceus_runner.metrics import Metrics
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


def skips(w: World, key: str) -> list[dict]:
    return [e for e in w.events_named("issue_skipped") if e["task_id"] == key]


def reads_of(w: World, path: str) -> int:
    return sum(1 for r in w.yt.requests if r.url.path == path)


class Cleanup:
    """Stands in for the cleanup: keeps the Situation each pass was told of."""

    def __init__(self):
        self.told: list = []

    def maybe_run(self, situation) -> None:
        self.told.append(situation)

    def note_holder(self, *args, **kwargs) -> None:
        pass

    def now(self):
        return None


def waits(w: World) -> bool:
    """What the cleanup's last pass was told: whether work waits for the workspace."""
    return w.runner.cleanup.told[-1].work_waiting


def journal(w: World) -> list[tuple[str, str]]:
    """Every security screen and every dispatch to the engine, in the order they happened."""
    seen: list[tuple[str, str]] = []
    gate, engine = w.runner.delivery.gate, w.runner.delivery.engine
    classify, dispatch = gate.classify, engine.dispatch

    def screened(message):
        seen.append(("screen", message["payload"].split(":", 1)[0]))
        return classify(message)

    def dispatched(**kw):
        seen.append(("dispatch", kw["task_id"]))
        return dispatch(**kw)

    gate.classify, engine.dispatch = screened, dispatched
    return seen


def done(w: World, task_id: str) -> None:
    """The task's ticket asked a question, and a person closed it: nothing of it waits any more."""
    stops(w, task_id)
    w.store.update_task(task_id, state="cancelled")


def test_a_deleted_ticket_on_its_turn_lets_the_next_start_in_the_same_pass_and_is_not_asked_for_again(w):
    take(w)
    queue(w, 2, 100, "Critical")
    queue(w, 3, 200, "Minor")
    w.tick()
    w.yt.fail["/api/issues/ACME-2"] = 404               # deleted while ACME-1 works; the search still lists it
    stops(w, "ACME-1")                                  # one pass: ACME-2 first by priority, refused, ACME-3 taken
    assert claimed(w) == ["ACME-1", "ACME-3"]
    [gone] = [e for e in w.events_named("task_not_taken") if e["task_id"] == "ACME-2"]
    assert "gone" in gone["reason"]
    done(w, "ACME-3")
    w.store.update_task("ACME-1", state="cancelled")
    w.runner.cleanup = Cleanup()
    asked = reads_of(w, "/api/issues/ACME-2")
    for _ in range(4):
        w.tick()
    assert reads_of(w, "/api/issues/ACME-2") == asked   # not asked for again
    assert len([e for e in w.events_named("task_not_taken") if e["task_id"] == "ACME-2"]) == 1
    assert skips(w, "ACME-2") == []
    assert not waits(w) and w.runner.situation() == "idle"


def test_a_ticket_alone_in_the_queue_whose_history_is_refused_is_read_once_a_poll_said_once_and_idle(w):
    queue(w, 2, 100, "Critical")
    w.tick()                                            # taken: the workspace is ACME-2's
    queue(w, 3, 200)
    w.tick()
    w.yt.fail["/api/issues/2-3/activitiesPage"] = 400  # ACME-3's history is refused from now on
    done(w, "ACME-2")
    w.runner.cleanup = Cleanup()
    polls = sum(1 for r in w.yt.requests if r.url.path == "/api/issues")
    asked = reads_of(w, "/api/issues/2-3/activitiesPage")
    for _ in range(4):
        w.tick()
    polls = sum(1 for r in w.yt.requests if r.url.path == "/api/issues") - polls
    assert polls >= 4
    assert reads_of(w, "/api/issues/2-3/activitiesPage") - asked == polls   # once a poll, not again on its turn
    assert claimed(w) == ["ACME-2"]
    assert len(skips(w, "ACME-3")) == 1                 # the same reason is said once
    assert not waits(w) and w.runner.situation() == "idle"
    del w.yt.fail["/api/issues/2-3/activitiesPage"]
    w.tick()                                            # the next poll reads it: taken
    assert claimed(w) == ["ACME-2", "ACME-3"]


def test_a_refusal_met_on_its_turn_and_then_by_the_poll_is_said_once(w):
    take(w)
    queue(w, 2, 100, "Critical")
    w.tick()
    w.yt.fail["/api/issues/2-2/activitiesPage"] = 400
    w.runner.next_due["tracker"] = w.clock() + 10 ** 6  # no poll in this pass: its turn meets the refusal first
    stops(w, "ACME-1")
    assert len(skips(w, "ACME-2")) == 1
    w.runner.next_due["tracker"] = 0.0
    w.tick()                                            # the poll meets the same refusal
    w.tick()
    assert len(skips(w, "ACME-2")) == 1
    assert claimed(w) == ["ACME-1"]


def test_two_refusals_with_a_read_between_are_said_twice_and_one_that_lasts_once(w):
    take(w)                                             # ACME-1 holds the workspace: only the polls read ACME-2
    queue(w, 2, 100, "Critical")
    history = "/api/issues/2-2/activitiesPage"
    w.yt.fail[history] = 400
    w.tick()
    w.tick()                                            # the same refusal, lasting
    assert len(skips(w, "ACME-2")) == 1
    del w.yt.fail[history]
    w.tick()                                            # read: that refusal is over
    w.yt.fail[history] = 400
    w.tick()                                            # refused again: news
    assert len(skips(w, "ACME-2")) == 2
    assert claimed(w) == ["ACME-1"]


def test_a_deleted_ticket_a_stale_search_still_lists_is_not_read_again(w):
    take(w)
    queue(w, 2, 100, "Critical")
    w.tick()
    w.yt.fail["/api/issues/ACME-2"] = 404               # deleted; the search still lists it
    stops(w, "ACME-1")
    assert len([e for e in w.events_named("task_not_taken") if e["task_id"] == "ACME-2"]) == 1
    asked = reads_of(w, "/api/issues/ACME-2"), reads_of(w, "/api/issues/2-2/activitiesPage")
    for _ in range(3):
        w.tick()
    assert (reads_of(w, "/api/issues/ACME-2"), reads_of(w, "/api/issues/2-2/activitiesPage")) == asked
    assert skips(w, "ACME-2") == []


def test_a_refusal_met_by_a_poll_that_then_fails_waits_for_a_whole_poll(w):
    take(w)
    queue(w, 2, 100, "Critical")
    queue(w, 3, 200, "Minor")
    w.tick()
    w.yt.fail["/api/issues/2-2/activitiesPage"] = 400  # ACME-2 refused, then the poll stops at ACME-3
    w.yt.fail["/api/issues/2-3/activitiesPage"] = 503
    stops(w, "ACME-1")
    del w.yt.fail["/api/issues/2-3/activitiesPage"]
    del w.yt.fail["/api/issues/2-2/activitiesPage"]
    asked = reads_of(w, "/api/issues/2-2/activitiesPage")
    for _ in range(3):                                  # the pause ends, no poll yet
        w.runner.next_due["tracker"] = w.clock() + 10 ** 6
        w.tick()
    assert reads_of(w, "/api/issues/2-2/activitiesPage") == asked
    assert "ACME-2" not in claimed(w)
    assert len(skips(w, "ACME-2")) == 1


def test_a_ticket_whose_tags_are_refused_on_its_turn_is_taken_once_the_tracker_answers_again(w):
    take(w)
    queue(w, 2, 100, "Critical")
    queue(w, 3, 200, "Minor")
    w.tick()
    w.yt.fail["/api/issues/2-2/tags"] = 400
    stops(w, "ACME-1")
    assert claimed(w) == ["ACME-1", "ACME-3"]
    del w.yt.fail["/api/issues/2-2/tags"]
    w.yt.fail["/api/issues"] = 500                      # the queue's search fails: nothing is tried again yet
    stops(w, "ACME-3")
    assert claimed(w) == ["ACME-1", "ACME-3"]
    del w.yt.fail["/api/issues"]
    w.tick()
    assert claimed(w) == ["ACME-1", "ACME-3", "ACME-2"]
    assert len(skips(w, "ACME-2")) == 1


def with_materials(w: World, db_id: str) -> None:
    w.yt.comment(db_id, "a.smith", "Also support dark mode.")
    w.yt.attach(db_id, "j.doe", "spec.txt", b"the spec of the dark mode")


def screened_whole(w: World, key: str) -> bool:
    """The screen read the ticket's comment and file before it was started."""
    for message in w.screen.calls:
        if message["payload"].startswith(f"{key}:"):
            return "Also support dark mode." in message["payload"] and \
                [f.data for f in message.get("files", [])] == [b"the spec of the dark mode"]
    return False


@pytest.mark.parametrize("refused", ["comments", "attachments"])
def test_a_ticket_whose_comments_or_files_are_refused_does_not_hold_the_workspace(w, refused):
    take(w)
    with_materials(w, queue(w, 2, 100, "Critical"))
    queue(w, 3, 200, "Minor")
    w.tick()
    w.yt.fail[f"/api/issues/2-2/{refused}"] = 404       # the top ticket's comments, or its files, cannot be read
    stops(w, "ACME-1")
    assert claimed(w) == ["ACME-1", "ACME-3"]           # the next one has the workspace, in the same pass
    assert w.store.task("ACME-2") is None               # not claimed: nothing of it is held
    [said] = skips(w, "ACME-2")
    assert "comments or files" in said["reason"]
    assert not screened_whole(w, "ACME-2")
    del w.yt.fail[f"/api/issues/2-2/{refused}"]
    seen = journal(w)
    stops(w, "ACME-3")                                  # readable again: read whole, screened, taken
    assert claimed(w) == ["ACME-1", "ACME-3", "ACME-2"]
    assert w.store.task("ACME-2").state == "dispatched"
    assert screened_whole(w, "ACME-2")
    assert [x for x in seen if x[1] == "ACME-2"] == [("screen", "ACME-2"), ("dispatch", "ACME-2")]


@pytest.mark.parametrize("refused", ["comments", "attachments"])
def test_a_claimed_task_whose_ticket_cannot_be_read_whole_lets_the_next_ticket_have_the_workspace(w, refused):
    with_materials(w, w.yt.add_issue(2, ("q2", "j.doe", "+agent")))
    w.yt.fail[f"/api/issues/2-2/{refused}"] = 404
    # Claimed before a restart (or released by a security reviewer), with no session in the engine.
    w.store.create_task(task_id="ACME-2", issue_db_id="2-2", summary="Issue 2", tag_author="j.doe",
                        base_branch="main", question_id=None, question_at_ms=None, reason=None, mr_urls="[]",
                        attempt_started=None, kind="code", state="claimed", repo="",
                        repo_path=str(w.cfg.paths.workspace), branch="agent/ACME-2-issue-2", extra_repos="[]")
    queue(w, 3, 200, "Minor")
    w.tick()
    assert claimed(w) == ["ACME-3"]                     # the next ticket has the workspace
    assert w.store.task("ACME-2").state == "claimed"    # kept as it was
    assert len(skips(w, "ACME-2")) == 1
    w.tick()
    assert len(skips(w, "ACME-2")) == 1                 # said once while the reason stays
    del w.yt.fail[f"/api/issues/2-2/{refused}"]
    seen = journal(w)
    stops(w, "ACME-3")                                  # the workspace is free and the ticket readable again
    w.tick()                                            # the next poll: read whole, screened, started
    assert w.store.task("ACME-2").state == "dispatched"
    assert screened_whole(w, "ACME-2")
    assert [x for x in seen if x[1] == "ACME-2"] == [("screen", "ACME-2"), ("dispatch", "ACME-2")]


def test_the_ticket_working_meanwhile_keeps_the_workspace_after_the_next_poll(w):
    with_materials(w, w.yt.add_issue(2, ("q2", "j.doe", "+agent")))
    w.yt.fail["/api/issues/2-2/comments"] = 404
    w.store.create_task(task_id="ACME-2", issue_db_id="2-2", summary="Issue 2", tag_author="j.doe",
                        base_branch="main", question_id=None, question_at_ms=None, reason=None, mr_urls="[]",
                        attempt_started=None, kind="code", state="claimed", repo="",
                        repo_path=str(w.cfg.paths.workspace), branch="agent/ACME-2-issue-2", extra_repos="[]")
    queue(w, 3, 200, "Minor")
    w.tick()
    assert claimed(w) == ["ACME-3"]
    w.runner.cleanup = Cleanup()
    del w.yt.fail["/api/issues/2-2/comments"]           # readable again while ACME-3 works
    for _ in range(3):
        w.tick()                                        # whole polls: ACME-2 is due, but waits
    assert w.store.task("ACME-2").state == "claimed"
    assert w.runner.cleanup.told[-1].holder.task_id == "ACME-3"
    acme3 = w.store.task("ACME-3")
    assert w.runner.delivery.workspace.taken(acme3) is None   # its own resume does not wait for ACME-2
    stops(w, "ACME-3")
    w.tick()
    assert w.store.task("ACME-2").state == "dispatched"
    assert screened_whole(w, "ACME-2")


def test_a_reviewed_ticket_whose_comments_are_refused_keeps_its_review_records(w):
    with_materials(w, w.yt.add_issue(2, ("q2", "j.doe", "+agent")))
    w.store.create_task(task_id="ACME-2", issue_db_id="2-2", summary="Issue 2", tag_author="", base_branch="main",
                        question_id=None, question_at_ms=None, reason=None, mr_urls="[]", attempt_started=None,
                        kind="review", state="published", repo="", repo_path="", branch="", extra_repos="[]")
    w.store.upsert_mr("ACME-2", "app", 7, 3, "https://gitlab.example.com/acme/app/-/merge_requests/3", "abc")
    w.yt.fail["/api/issues/2-2/comments"] = 404
    w.tick()
    assert w.store.task("ACME-2").kind == "review"      # nothing of it was taken over
    assert w.store.task_mrs("ACME-2")
    assert w.events_named("review_ticket_taken_over") == []
    del w.yt.fail["/api/issues/2-2/comments"]
    w.tick()
    assert w.store.task("ACME-2").kind == "code" and w.store.task("ACME-2").state == "dispatched"
    assert len(w.events_named("review_ticket_taken_over")) == 1


def test_a_poll_that_fails_after_the_search_keeps_the_order_of_the_last_whole_one(w):
    take(w)
    queue(w, 2, 100, "Minor")
    queue(w, 3, 200, "Major")
    w.tick()
    before = w.store.state(QUEUE_ORDER)[0]
    w.yt.set_field("2-2", "Priority", "Show-stopper")   # raised, but the poll that reads it fails part way
    w.yt.fail["/api/issues/2-3/activitiesPage"] = 503
    w.tick()
    assert w.store.state(QUEUE_ORDER)[0] == before
    assert [d.issue_key for d in w.store.accepted_untaken()] == ["ACME-3", "ACME-2"]
    del w.yt.fail["/api/issues/2-3/activitiesPage"]
    w.runner.next_due["tracker"] = 0.0
    w.tick()
    assert [d.issue_key for d in w.store.accepted_untaken()] == ["ACME-2", "ACME-3"]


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


def test_the_saved_order_is_read_once_however_long_the_queue_and_with_tags_of_the_same_time(tmp_path):
    store = ReviewStore(tmp_path / "runner.db")
    for n in range(1, 41):
        store.record_trigger(f"ACME-{n}", f"a{n}", "j.doe", True, 100)    # all tagged at once
    store.set_queue_order(["Priority"], {"ACME-40": ((0, "Show-stopper"),)})
    sql = []
    store.conn.set_trace_callback(sql.append)
    queue = store.accepted_untaken()
    store.conn.set_trace_callback(None)
    assert queue[0].issue_key == "ACME-40" and len(queue) == 40
    assert len(sql) == 1                                                   # one statement: no order written between
    rows = store.conn.execute(sql[0]).fetchall()                           # as run, with its values bound
    assert sum(r["queue_order"] is not None for r in rows) == 1           # the JSON comes with one row only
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


# -- a ticket its turn lets go ----------------------------------------------------------------------------------------

def queued(w: World) -> list[str]:
    return [d.issue_key for d in w.store.accepted_untaken()]


def not_taken(w: World, key: str) -> list[dict]:
    return [e for e in w.events_named("task_not_taken") if e["task_id"] == key]


def queue_length(w: World) -> float | None:
    """The queue as Grafana reads it (runner_queue_length)."""
    m = Metrics()
    m.update(w.runner)
    return m.registry.get_sample_value("runner_queue_length")


# How people take ACME-2 out of the queue before its turn.
def untag(w: World) -> None:
    w.yt.issue_tags["2-2"].discard("agent")


def move_on(w: World) -> None:
    w.yt.issue_fields["2-2"]["State"] = {"name": "In Progress"}


def delete(w: World) -> None:
    w.yt.fail["/api/issues/ACME-2"] = 404               # the search may still list it


@pytest.mark.parametrize("let_go,why", [(untag, "no longer queued"), (move_on, "no longer queued"),
                                        (delete, "the ticket is gone")])
def test_a_ticket_its_turn_lets_go_leaves_the_queue_once_and_a_restart_does_not_bring_it_back(w, let_go, why):
    """ACME-2 is queued while ACME-1 works; before its turn people take the tag off, move it on or delete it. Its turn
    lets it go once: out of the queue the console, the channel and Grafana read, and no work to take. A restart
    neither queues it again nor says it again."""
    take(w)
    queue(w, 2, 100)
    w.tick()
    assert queued(w) == ["ACME-2"] and queue_length(w) == 1
    let_go(w)
    stops(w, "ACME-1")                                  # the workspace is free: ACME-2's turn
    [event] = not_taken(w, "ACME-2")
    assert why in event["reason"]
    assert queued(w) == [] and queue_length(w) == 0 and not w.runner.delivery.has_work_to_take()
    w.restart()
    for _ in range(3):
        w.tick()
    assert queued(w) == [] and queue_length(w) == 0 and not w.runner.delivery.has_work_to_take()
    assert len(not_taken(w, "ACME-2")) == 1 and claimed(w) == ["ACME-1"] and w.store.task("ACME-2") is None


def test_a_ticket_whose_tag_author_left_the_list_is_let_go_once_across_restarts(w):
    """allowed_users is config: a restart reads it. ACME-2, queued by a.smith before, is let go on its turn once she
    is off the list, and stays out of the queue through the next restart."""
    take(w)
    w.yt.add_issue(2, ("q2", "a.smith", "+agent"))
    w.tick()
    assert queued(w) == ["ACME-2"]
    w.cfg = w.cfg.model_copy(update={"tracker": w.cfg.tracker.model_copy(update={"allowed_users": ["j.doe"]})})
    w.restart()
    stops(w, "ACME-1")
    [event] = not_taken(w, "ACME-2")
    assert "a.smith is no longer in allowed_users" in event["reason"]
    assert queued(w) == [] and not w.runner.delivery.has_work_to_take()
    w.restart()
    for _ in range(3):
        w.tick()
    assert queued(w) == [] and len(not_taken(w, "ACME-2")) == 1 and claimed(w) == ["ACME-1"]


def test_a_ticket_let_go_comes_back_only_with_a_new_tag_and_is_then_taken(w):
    """Moved back to To Do with its old tag still on, ACME-2 stays out of the queue, also after a restart: nothing
    brings it back by itself. Tagged again by someone on the list, it is a new decision: queued and taken."""
    take(w)
    db_id = queue(w, 2, 100)
    w.tick()
    move_on(w)
    stops(w, "ACME-1")
    assert len(not_taken(w, "ACME-2")) == 1
    w.yt.issue_fields[db_id]["State"] = {"name": "To Do"}  # back in the queue's state, the tag of before still on
    w.tick()
    w.restart()
    w.tick()
    assert queued(w) == [] and claimed(w) == ["ACME-1"] and len(not_taken(w, "ACME-2")) == 1
    a_smith = {"login": "a.smith"}                    # takes the tag off and sets it again
    w.yt.activities[db_id] += [
        {"id": "q2-off", "timestamp": 1000, "author": a_smith, "added": [], "removed": [{"name": "agent"}]},
        {"id": "q2-on", "timestamp": 1001, "author": a_smith, "added": [{"name": "agent"}], "removed": []}]
    w.tick()
    assert claimed(w) == ["ACME-1", "ACME-2"] and len(not_taken(w, "ACME-2")) == 1
    assert [e["tag_activity_id"] for e in w.events_named("task_queued") if e["task_id"] == "ACME-2"] == ["q2", "q2-on"]


def test_a_decision_let_go_does_not_bring_back_an_older_one_and_marking_it_again_keeps_the_first_time(tmp_path):
    store = ReviewStore(tmp_path / "runner.db")
    store.record_trigger("ACME-1", "a1", "j.doe", True, 100)
    store.record_trigger("ACME-1", "a1-again", "j.doe", True, 200)   # tagged again before its turn
    store.record_trigger("ACME-2", "a2", "j.doe", True, 300)
    store.mark_let_go("ACME-1", "a1-again", "2026-10-20T09:00:00+00:00")
    store.mark_let_go("ACME-1", "a1-again", "2026-10-20T10:00:00+00:00")
    assert [(d.issue_key, d.tag_activity_id) for d in store.accepted_untaken()] == [("ACME-2", "a2")]
    assert store.conn.execute("SELECT let_go_at FROM trigger_decisions WHERE tag_activity_id = 'a1-again'"
                              ).fetchone()[0] == "2026-10-20T09:00:00+00:00"
    store.record_trigger("ACME-1", "a1-third", "a.smith", True, 400)  # queued anew
    assert [d.tag_activity_id for d in store.accepted_untaken()] == ["a2", "a1-third"]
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
