"""Tickets that depend on others: what the tracker says a ticket depends on and which subtasks it has, and a queued
ticket that waits for them before the agent takes it (dependencies.py)."""

from __future__ import annotations

from datetime import timedelta

import httpx
import pytest

from arceus_runner.db import TaskStore
from arceus_runner.dependencies import DEPTH, NOT_THE_AGENTS, QUEUED
from arceus_runner.http import TransientError
from arceus_runner.integrations import Dependency, IssueTracker, Waiting, build_tracker
from arceus_runner.youtrack import YouTrackWriter, youtrack_client

from .conftest import json_response
from .fakes import FakeYouTrack
from .harness import World
from .test_delivery import EMPTY_DIFF_WHY
from .test_loop import World as Observer
from .test_queue_order import ORDER, PRIORITY, SEVERITY, Cleanup, reads_of, skips, stops
from .test_queue_order import queue as by_priority
from .test_review import close


def tracker(cfg, secrets, fake: FakeYouTrack) -> IssueTracker:
    return build_tracker(cfg, secrets, transport=httpx.MockTransport(fake))


def issues(fake: FakeYouTrack, *numbers: int) -> None:
    for n in numbers:
        fake.add_issue(n)


def test_a_ticket_reads_what_it_depends_on_and_whether_each_is_resolved_now(cfg, secrets):
    fake = FakeYouTrack()
    issues(fake, 1, 2, 3)
    fake.depend(3, 1)
    fake.depend(3, 2)
    fake.issue_fields["2-2"] = {"State": {"name": "Done"}}
    yt = tracker(cfg, secrets, fake)
    assert yt.issue("ACME-3").depends_on == (Dependency("ACME-1", False), Dependency("ACME-2", True))
    asked = [r for r in fake.requests if r.url.path == "/api/issues/ACME-3"][-1].url.params["fields"]
    assert "links(direction,linkType(name),issues(idReadable,resolved))" in asked
    assert "parent(issues(idReadable))" in asked  # the parent is still read as before

    fake.issue_fields["2-1"] = {"State": {"name": "Done"}}  # people close the first one
    assert yt.issue("ACME-3").depends_on == (Dependency("ACME-1", True), Dependency("ACME-2", True))


def test_what_depends_on_a_ticket_and_its_other_links_are_not_its_dependencies(cfg, secrets):
    fake = FakeYouTrack()
    issues(fake, 1, 2, 3, 4, 5)
    fake.depend(2, 1)                              # on ACME-1: Depend OUTWARD
    fake.links.append(("Relates", "ACME-1", "ACME-3"))
    fake.links.append(("Duplicate", "ACME-4", "ACME-1"))
    fake.subtask(1, 5)                             # on ACME-1: Subtask INWARD
    details = tracker(cfg, secrets, fake).issue("ACME-1")
    assert (details.depends_on, details.subtasks) == ((), ())
    assert details.parent == "ACME-5"


def test_a_ticket_reads_its_subtasks_in_youtracks_order_and_whether_each_is_resolved_now(cfg, secrets):
    fake = FakeYouTrack()
    issues(fake, 1, 2, 3, 4)
    fake.subtask(3, 1)
    fake.subtask(2, 1)
    fake.depend(4, 1)
    fake.issue_fields["2-2"] = {"State": {"name": "Done"}}
    yt = tracker(cfg, secrets, fake)
    feature = yt.issue("ACME-1")
    assert (feature.subtasks, feature.depends_on, feature.parent) == (
        (Dependency("ACME-3", False), Dependency("ACME-2", True)), (), "")
    child = yt.issue("ACME-3")
    assert (child.parent, child.subtasks, child.depends_on) == ("ACME-1", (), ())


def test_a_ticket_without_links_depends_on_nothing_and_has_no_subtasks(cfg, secrets):
    fake = FakeYouTrack()
    issues(fake, 1, 2)
    details = tracker(cfg, secrets, fake).issue("ACME-1")
    assert (details.depends_on, details.subtasks, details.parent) == ((), (), "")


def test_a_ticket_the_bot_cannot_see_is_no_dependency(cfg, secrets):
    """YouTrack lists no linked issue the bot may not see: such a link is no dependency of the ticket."""
    fake = FakeYouTrack()
    issues(fake, 1, 2)
    fake.depend(2, 1)
    fake.depend(2, 9)  # ACME-9 is not there for the bot
    assert tracker(cfg, secrets, fake).issue("ACME-2").depends_on == (Dependency("ACME-1", False),)


def test_links_youtrack_gives_in_another_shape_are_left_out(cfg, secrets):
    """Read from the answer as YouTrack gives it: an entry for each type and direction, `$type`s, a link type it does
    not name, an issue without a key, the same issue twice; only Depend INWARD and Subtask OUTWARD count, each once."""
    answer = {
        "$type": "Issue", "id": "2-1", "idReadable": "ACME-1", "summary": "Issue 1", "description": "",
        "resolved": None, "customFields": [], "parent": {"issues": [], "$type": "IssueParents"},
        "links": [
            {"$type": "IssueLink", "direction": "BOTH", "linkType": {"$type": "IssueLinkType", "name": "Relates"},
             "issues": [{"$type": "Issue", "idReadable": "ACME-7", "resolved": None}]},
            {"$type": "IssueLink", "direction": "OUTWARD", "linkType": {"$type": "IssueLinkType", "name": "Depend"},
             "issues": [{"$type": "Issue", "idReadable": "ACME-8", "resolved": None}]},
            {"$type": "IssueLink", "direction": "INWARD", "linkType": {"$type": "IssueLinkType", "name": "Depend"},
             "issues": [{"$type": "Issue", "idReadable": "ACME-2", "resolved": 1792479600000},
                        {"$type": "Issue", "resolved": None},
                        {"$type": "Issue", "idReadable": "ACME-3", "resolved": None},
                        {"$type": "Issue", "idReadable": "ACME-2", "resolved": 1792479600000}]},
            {"$type": "IssueLink", "direction": "BOTH", "linkType": {"$type": "IssueLinkType", "name": "Depend"},
             "issues": [{"$type": "Issue", "idReadable": "ACME-9", "resolved": None}]},
            {"$type": "IssueLink", "direction": "INWARD", "linkType": None,
             "issues": [{"$type": "Issue", "idReadable": "ACME-10", "resolved": None}]},
            {"$type": "IssueLink", "direction": "OUTWARD", "linkType": {"$type": "IssueLinkType", "name": "Duplicate"},
             "issues": [{"$type": "Issue", "idReadable": "ACME-11", "resolved": None}]},
            {"$type": "IssueLink", "direction": "INWARD", "linkType": {"$type": "IssueLinkType", "name": "Cloners"},
             "issues": [{"$type": "Issue", "idReadable": "ACME-12", "resolved": None}]},
            {"$type": "IssueLink", "direction": "OUTWARD", "linkType": {"$type": "IssueLinkType", "name": "Subtask"},
             "issues": [{"$type": "Issue", "idReadable": "ACME-4", "resolved": None},
                        {"$type": "Issue", "idReadable": "ACME-4", "resolved": None}]},
            {"$type": "IssueLink", "direction": "INWARD", "linkType": {"$type": "IssueLinkType", "name": "Subtask"},
             "issues": []},
            {"$type": "IssueLink", "direction": "INWARD", "linkType": {"$type": "IssueLinkType", "name": "Depend"},
             "issues": None},
        ],
    }
    client = youtrack_client(cfg.tracker, secrets.tracker, cfg.http,
                             transport=httpx.MockTransport(lambda request: json_response(answer)))
    issue = YouTrackWriter(client).issue("ACME-1")
    assert issue.depends_on == (Dependency("ACME-2", True), Dependency("ACME-3", False))
    assert issue.subtasks == (Dependency("ACME-4", False),)

    del answer["links"]  # a YouTrack that does not give them
    issue = YouTrackWriter(client).issue("ACME-1")
    assert (issue.depends_on, issue.subtasks) == ((), ())


def test_whether_a_ticket_was_ever_in_a_state_is_read_from_its_state_changes(cfg, secrets):
    """As YouTrack lists them: each change of a custom field with the field's presentation and the values added."""
    def change(field: str, *added: str) -> dict:
        return {"$type": "CustomFieldActivityItem", "field": {"$type": "CustomFilterField", "presentation": field},
                "added": [{"$type": "StateBundleElement", "name": a} for a in added], "removed": []}
    asked: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        if request.url.params.get("cursor"):
            return json_response({"activities": [change("State", "Testing")], "hasAfter": False})
        return json_response({"activities": [change("State", "In Progress"), change("Assignee"),
                                             change("Stage", "Code Review"), change("State", "Code Review")],
                              "hasAfter": True, "afterCursor": "next"})
    yt = build_tracker(cfg, secrets, transport=httpx.MockTransport(answer))
    assert yt.was_in_state("2-1", "Code Review") and yt.was_in_state("2-1", "Testing")
    assert not yt.was_in_state("2-1", "Done")
    assert asked[0].url.path == "/api/issues/2-1/activitiesPage"
    assert asked[0].url.params["categories"] == "CustomFieldCategory"
    assert "field(presentation),added(name),removed(name)" in asked[0].url.params["fields"]

    created_in_review = {"activities": [{**change("State", "Testing"), "removed": [{"name": "Code Review"}]}],
                         "hasAfter": False}   # created in Code Review: only the move out of it is a change
    assert build_tracker(cfg, secrets, transport=httpx.MockTransport(lambda r: json_response(created_in_review))) \
        .was_in_state("2-1", "Code Review")

    answer_other = httpx.MockTransport(lambda r: json_response(
        {"activities": [change("Stage", "Code Review")], "hasAfter": False}))
    assert not build_tracker(cfg, secrets, transport=answer_other).was_in_state("2-1", "Code Review")


# -- a queued ticket waits for them -----------------------------------------------------------------------------------

def queue(w: World, n: int) -> str:
    """ACME-n queued for the agent by j.doe, tagged at n × 100 ms: the queue goes by tag, so by n."""
    db_id = w.yt.add_issue(n, (f"a{n}", "j.doe", "+agent"))
    w.yt.activities[db_id][0]["timestamp"] = n * 100
    return db_id


def people(w: World, n: int) -> str:
    """ACME-n, a ticket people work on: never tagged for the agent."""
    db_id = w.yt.add_issue(n)
    w.yt.issue_tags[db_id] = set()
    return db_id


def resolve(w: World, n: int) -> None:
    """People close ACME-n: the tracker counts it as resolved from now on."""
    w.yt.issue_fields.setdefault(f"2-{n}", {})["State"] = {"name": "Done"}


def claimed(w: World) -> list[str]:
    return [e["task_id"] for e in w.events_named("task_claimed")]


def said(w: World, key: str) -> list[list[str]]:
    """What each task_waiting of the ticket said it waits for."""
    return [e["waiting_for"] for e in w.events_named("task_waiting") if e["task_id"] == key]


def told(w: World, n: int) -> list[str]:
    """The runner's comments on ACME-n that say whom it waits for."""
    return [t for t in w.bot_comments(f"2-{n}") if "[arceus:waiting:" in t]


def waits(w: World) -> dict[str, tuple[Waiting, ...]]:
    """What each ticket waits for as its turn last found it, without the tag event it was queued by."""
    return {key: waiting for key, (_, waiting) in w.runner.delivery.waiting.items()}


def in_review(w: World, key: str) -> None:
    """The agent's work on `key` passed review and is published: an open MR, the task in Code Review, the workspace
    free for the next ticket in the same tick."""
    w.agent_commits(f"{key}.txt")
    w.settle(key, "waiting_review")
    w.tick()
    assert w.store.task(key).state == "code_review"


def merged(w: World, key: str) -> None:
    """People merge every MR of `key`; the next tick reads it, and the task is done."""
    for mr in w.gl.mrs:
        if mr["source_branch"].startswith(f"agent/{key}-"):
            mr["state"] = "merged"
    w.now += timedelta(minutes=6)
    w.tick()
    assert w.store.task(key).state == "done"


def test_a_ticket_waits_for_the_one_it_depends_on_while_the_next_independent_one_goes(w):
    """ACME-3 depends on ACME-2, ACME-5 on ACME-3. A ticket in code review is not ready: the next one that waits
    for nothing goes instead. Merged, it is: the waiting one is taken on the next poll, though the merged ticket is
    only in Testing, not resolved."""
    w.yt.states.append("Testing")
    for n in range(1, 6):
        queue(w, n)
    w.yt.depend(3, 2)
    w.yt.depend(5, 3)
    w.tick()
    assert claimed(w) == ["ACME-1"]
    in_review(w, "ACME-1")
    assert claimed(w) == ["ACME-1", "ACME-2"]
    in_review(w, "ACME-2")
    assert claimed(w) == ["ACME-1", "ACME-2", "ACME-4"]
    assert said(w, "ACME-3") == [["ACME-2"]]
    [event] = w.events_named("task_waiting")
    assert event["reason"] == "ACME-2: in code review, not merged yet"
    # Nothing is recorded for a ticket that waits but the comment that says so: no task, nothing to the engine.
    assert w.store.task("ACME-3") is None and w.store.count_actions("ACME-3:") == 1 and len(told(w, 3)) == 1

    stops(w, "ACME-4")                                  # the workspace is free: ACME-3 still waits, ACME-5 for it
    assert claimed(w) == ["ACME-1", "ACME-2", "ACME-4"]
    assert said(w, "ACME-3") == [["ACME-2"]]            # nothing changed: not said again
    assert waits(w)["ACME-5"] == (Waiting("ACME-3", QUEUED),)

    merged(w, "ACME-2")
    assert w.yt.issue_fields["2-2"]["State"] == {"name": "Testing"}
    assert claimed(w) == ["ACME-1", "ACME-2", "ACME-4", "ACME-3"]
    assert "ACME-3" not in waits(w)

    in_review(w, "ACME-3")
    assert claimed(w) == ["ACME-1", "ACME-2", "ACME-4", "ACME-3"]
    assert waits(w)["ACME-5"] == (Waiting("ACME-3", "in code review, not merged yet"),)
    merged(w, "ACME-3")
    assert claimed(w) == ["ACME-1", "ACME-2", "ACME-4", "ACME-3", "ACME-5"]
    assert said(w, "ACME-5") == [["ACME-3"]]
    assert [c["argv"][1] for c in w.calls("dispatch")] == claimed(w)


def test_a_ticket_the_agent_finished_without_a_change_lets_the_one_waiting_for_it_go(w):
    """Done with nothing to change, the review passed: ready, while its ticket is still open."""
    queue(w, 1)
    queue(w, 2)
    w.yt.depend(2, 1)
    w.tick()
    w.settle("ACME-1", "done", outcome={"summary": "It already works"})
    w.tick()
    assert w.store.task("ACME-1").state == "done"
    assert w.yt.issue_fields["2-1"]["State"]["name"] not in w.yt.resolved_states
    assert claimed(w) == ["ACME-1", "ACME-2"] and said(w, "ACME-2") == []


def test_a_ticket_closed_on_the_agent_s_no_change_conclusion_lets_the_one_waiting_for_it_go(w):
    queue(w, 1)
    queue(w, 2)
    w.yt.depend(2, 1)
    w.tick()
    w.settle("ACME-1", "failed", review="debt", state_reason="debt",
             outcome={"result": "succeeded_no_change", "summary": "The endpoint already exists."})
    w.set_engine(lambda s: s["tasks"]["ACME-1"]["receipt"].update(review_why=EMPTY_DIFF_WHY,
                                                                   codex={"status": "unreviewed"}))
    w.tick()
    assert w.store.task("ACME-1").no_change_asked
    assert claimed(w) == ["ACME-1"]
    assert waits(w)["ACME-2"] == (Waiting("ACME-1", "the agent is waiting for an answer"),)
    resolve(w, 1)                                       # a person accepts the conclusion
    w.tick()
    assert w.store.task("ACME-1").state == "done"
    assert claimed(w) == ["ACME-1", "ACME-2"]


def test_a_ticket_people_resolve_in_the_tracker_lets_the_one_waiting_for_it_go(w):
    queue(w, 1)
    people(w, 20)
    w.yt.depend(1, 20)
    w.tick()
    assert claimed(w) == [] and waits(w)["ACME-1"] == (Waiting("ACME-20", NOT_THE_AGENTS),)
    asked = reads_of(w, "/api/issues/ACME-20")
    assert asked == 1                                   # read once, for subtasks the agent might have built it by
    resolve(w, 20)
    w.tick()
    assert claimed(w) == ["ACME-1"]
    assert reads_of(w, "/api/issues/ACME-20") == asked  # resolved, as the link says: not read again


def test_a_ticket_waits_for_one_the_agent_failed_or_stopped(w):
    for n in range(1, 6):
        queue(w, n)
    w.yt.depend(3, 1)
    w.yt.depend(4, 2)
    w.tick()
    w.now += timedelta(minutes=30)
    w.settle("ACME-1", "failed", review="needs-user", state_reason="needs-user")
    w.tick()
    assert w.store.task("ACME-1").state == "failed" and claimed(w) == ["ACME-1", "ACME-2"]
    in_review(w, "ACME-2")
    assert claimed(w) == ["ACME-1", "ACME-2", "ACME-5"]
    close(w, 0)                                         # people close ACME-2's only MR: its task stops
    stops(w, "ACME-5")
    assert w.store.task("ACME-2").state == "stopped"
    assert claimed(w) == ["ACME-1", "ACME-2", "ACME-5"]
    assert waits(w) == {"ACME-3": (Waiting("ACME-1", "the agent failed it"),),
                        "ACME-4": (Waiting("ACME-2", "the agent's task was stopped"),)}
    assert w.store.task("ACME-3") is None and w.store.task("ACME-4") is None


def history_reads(w: World, n: int) -> int:
    """How often the State history of ACME-n was read."""
    return sum(1 for r in w.yt.requests if r.url.path == f"/api/issues/2-{n}/activitiesPage"
               and r.url.params.get("categories") == "CustomFieldCategory")


def test_a_ticket_people_moved_on_from_code_review_before_the_merge_lets_the_one_waiting_for_it_go(w):
    """People move ACME-1 to Testing while its MR is still open: the runner stops following it (stopped), and the
    ticket waiting for it is taken all the same, without waiting for ACME-1 to be resolved."""
    w.yt.states.append("Testing")
    queue(w, 1)
    queue(w, 2)
    w.yt.depend(2, 1)
    w.tick()
    in_review(w, "ACME-1")
    assert claimed(w) == ["ACME-1"]
    assert waits(w)["ACME-2"] == (Waiting("ACME-1", "in code review, not merged yet"),)
    assert history_reads(w, 1) == 0                     # in code review: its history is not read
    w.yt.move("2-1", "Testing")
    w.now += timedelta(minutes=6)
    w.tick()
    assert w.store.task("ACME-1").state == "stopped"
    assert w.yt.issue_fields["2-1"]["State"]["name"] not in w.yt.resolved_states
    assert claimed(w) == ["ACME-1", "ACME-2"]
    assert "ACME-2" not in waits(w)


def test_a_ticket_sent_back_from_code_review_to_work_still_holds_the_one_waiting_for_it(w):
    queue(w, 1)
    queue(w, 2)
    w.yt.depend(2, 1)
    w.tick()
    in_review(w, "ACME-1")
    w.yt.move("2-1", "In Progress")                     # people want more done before the merge
    w.now += timedelta(minutes=6)
    w.tick()
    assert claimed(w) == ["ACME-1"]
    assert waits(w)["ACME-2"] == (Waiting("ACME-1", "in code review, not merged yet"),)
    assert history_reads(w, 1) == 0


def test_a_people_s_ticket_is_ready_once_moved_on_from_code_review_and_not_when_it_skipped_it(w):
    """People's ticket ACME-20: one that went to Testing from In Progress has not passed code review, and holds the
    ticket waiting for it as one the agent never had; through Code Review to Testing, it is ready."""
    w.yt.states.append("Testing")
    queue(w, 1)
    people(w, 20)
    w.yt.depend(1, 20)
    w.tick()
    assert history_reads(w, 20) == 1                    # To Do: read, and it was never in code review
    assert claimed(w) == [] and waits(w)["ACME-1"] == (Waiting("ACME-20", NOT_THE_AGENTS),)
    w.yt.move("2-20", "In Progress")
    w.yt.move("2-20", "Testing")
    w.now += timedelta(minutes=6)
    w.tick()
    assert claimed(w) == [] and waits(w)["ACME-1"] == (Waiting("ACME-20", NOT_THE_AGENTS),)
    assert history_reads(w, 20) == 2
    w.yt.move("2-20", "Code Review")
    w.now += timedelta(minutes=6)
    w.tick()
    assert claimed(w) == [] and waits(w)["ACME-1"] == (Waiting("ACME-20", NOT_THE_AGENTS),)
    w.yt.move("2-20", "Testing")
    w.now += timedelta(minutes=6)
    w.tick()
    assert claimed(w) == ["ACME-1"]


def test_a_feature_is_ready_once_people_moved_its_subtask_on_from_code_review(w):
    """The agent's "Development [ACME-10]" (ACME-1) is in code review; people move it to Testing before the merge.
    The feature counts as built, and the ticket that depends on it is taken."""
    w.yt.states.append("Testing")
    queue(w, 1)
    queue(w, 2)
    people(w, 10)
    w.yt.subtask(1, 10)
    w.yt.depend(2, 10)
    w.tick()
    in_review(w, "ACME-1")
    assert waits(w)["ACME-2"] == (Waiting("ACME-10", "its subtask ACME-1: in code review, not merged yet"),)
    w.yt.move("2-1", "Testing")
    w.now += timedelta(minutes=6)
    w.tick()
    assert claimed(w) == ["ACME-1", "ACME-2"]


def test_a_ticket_put_back_to_to_do_from_code_review_lets_the_one_waiting_for_it_go(w):
    """In To Do either way: never in code review it holds the ticket waiting for it, after code review it does not
    (only In Progress and Code Review hold one that has been in code review)."""
    queue(w, 1)
    people(w, 20)
    w.yt.depend(1, 20)
    w.yt.move("2-20", "In Progress")
    w.yt.move("2-20", "To Do")
    w.tick()
    assert claimed(w) == [] and waits(w)["ACME-1"] == (Waiting("ACME-20", NOT_THE_AGENTS),)
    w.yt.move("2-20", "Code Review")
    w.yt.move("2-20", "To Do")
    w.now += timedelta(minutes=6)
    w.tick()
    assert claimed(w) == ["ACME-1"]


def test_a_ticket_created_in_code_review_and_moved_on_lets_the_one_waiting_for_it_go(w):
    """Its history has no move into Code Review, only the one out of it: that is enough."""
    w.yt.states.append("Testing")
    queue(w, 1)
    people(w, 20)
    w.yt.depend(1, 20)
    w.yt.issue_fields["2-20"] = {"State": {"name": "Testing"}}
    w.yt.field_history["2-20"] = [{"id": "f-1", "field": {"presentation": "State"},
                                   "added": [{"name": "Testing"}], "removed": [{"name": "Code Review"}]}]
    w.tick()
    assert claimed(w) == ["ACME-1"]


def test_a_blocker_whose_history_is_not_found_is_not_taken_as_past_code_review(w):
    """The tracker gives the ticket but answers 404 for its history: not known, so the waiting ticket is passed over
    until the next poll, for a ticket it depends on and for the agent's subtask of a feature alike."""
    w.yt.states.append("Testing")
    queue(w, 1)
    queue(w, 2)
    queue(w, 3)
    people(w, 10)
    people(w, 20)
    w.yt.subtask(1, 10)
    w.yt.depend(2, 10)
    w.yt.depend(3, 20)
    w.yt.move("2-20", "Code Review")
    w.yt.move("2-20", "Testing")
    w.yt.fail["/api/issues/2-20/activitiesPage"] = 404
    w.tick()
    in_review(w, "ACME-1")                              # the workspace is free: ACME-2 and ACME-3 have their turns
    assert claimed(w) == ["ACME-1"] and skips(w, "ACME-3")
    w.yt.move("2-1", "Testing")
    w.yt.fail["/api/issues/2-1/activitiesPage"] = 404
    w.now += timedelta(minutes=6)
    w.tick()
    assert claimed(w) == ["ACME-1"] and skips(w, "ACME-2")
    del w.yt.fail["/api/issues/2-1/activitiesPage"]
    del w.yt.fail["/api/issues/2-20/activitiesPage"]
    w.now += timedelta(minutes=6)
    w.tick()
    assert claimed(w)[:2] == ["ACME-1", "ACME-2"] and "ACME-3" not in waits(w)


def test_a_refused_read_of_a_blocker_s_history_passes_the_ticket_over_until_the_next_poll(w):
    w.yt.states.append("Testing")
    queue(w, 1)
    people(w, 20)
    w.yt.depend(1, 20)
    w.yt.move("2-20", "Code Review")
    w.yt.move("2-20", "Testing")
    w.yt.fail["/api/issues/2-20/activitiesPage"] = 400
    w.tick()
    assert claimed(w) == [] and skips(w, "ACME-1")
    del w.yt.fail["/api/issues/2-20/activitiesPage"]
    w.now += timedelta(minutes=6)
    w.tick()
    assert claimed(w) == ["ACME-1"]


def test_a_subtask_waits_for_what_its_parent_and_the_parent_s_parent_depend_on(w):
    """The agent is given "Development [ACME-11]"; people linked the dependencies on the feature ACME-11 and on its
    epic ACME-10."""
    queue(w, 1)
    queue(w, 2)
    for n in (10, 11, 20, 21):
        people(w, n)
    w.yt.subtask(11, 10)
    w.yt.subtask(1, 11)
    w.yt.depend(11, 20)
    w.yt.depend(10, 21)
    w.tick()
    assert claimed(w) == ["ACME-2"]
    assert said(w, "ACME-1") == [["ACME-20", "ACME-21"]]
    assert waits(w)["ACME-1"] == (Waiting("ACME-20", NOT_THE_AGENTS, "ACME-11"),
                                  Waiting("ACME-21", NOT_THE_AGENTS, "ACME-10"))
    resolve(w, 20)
    stops(w, "ACME-2")
    assert claimed(w) == ["ACME-2"]
    assert said(w, "ACME-1") == [["ACME-20", "ACME-21"], ["ACME-21"]]
    resolve(w, 21)
    w.tick()
    assert claimed(w) == ["ACME-2", "ACME-1"]


def test_a_feature_the_agent_built_through_its_subtask_is_ready_once_that_is_merged(w):
    """ACME-2 depends on the feature ACME-10, which the agent built through its subtask "Development [ACME-10]"
    (ACME-1). Merged, the feature is ready, while it and its QA subtask (people's) are still open."""
    w.yt.states.append("Testing")
    queue(w, 1)
    queue(w, 2)
    queue(w, 3)
    people(w, 10)
    people(w, 12)
    w.yt.subtask(1, 10)
    w.yt.subtask(12, 10)
    w.yt.depend(2, 10)
    w.tick()
    assert claimed(w) == ["ACME-1"]
    in_review(w, "ACME-1")
    assert claimed(w) == ["ACME-1", "ACME-3"]
    assert waits(w)["ACME-2"] == (Waiting("ACME-10", "its subtask ACME-1: in code review, not merged yet"),)
    stops(w, "ACME-3")
    merged(w, "ACME-1")
    assert claimed(w) == ["ACME-1", "ACME-3", "ACME-2"]
    assert w.store.task("ACME-10") is None and w.store.task("ACME-12") is None
    assert w.yt.issue_fields["2-10"]["State"] == {"name": "To Do"}


def test_a_feature_is_not_ready_while_one_of_its_subtasks_waits_in_the_agent_s_queue(w):
    queue(w, 1)                                         # "Development [ACME-10]"
    queue(w, 2)                                         # depends on the feature ACME-10
    queue(w, 3)                                         # another subtask of it, waiting for ACME-20 (people's)
    people(w, 10)
    people(w, 20)
    w.yt.subtask(1, 10)
    w.yt.subtask(3, 10)
    w.yt.depend(2, 10)
    w.yt.depend(3, 20)
    w.tick()
    w.settle("ACME-1", "done", outcome={"summary": "Built it"})
    w.tick()
    assert w.store.task("ACME-1").state == "done" and claimed(w) == ["ACME-1"]
    assert waits(w) == {"ACME-2": (Waiting("ACME-10", f"its subtask ACME-3: {QUEUED}"),),
                        "ACME-3": (Waiting("ACME-20", NOT_THE_AGENTS),)}
    resolve(w, 20)
    w.tick()
    assert claimed(w) == ["ACME-1", "ACME-3"]          # ACME-2 is first in the queue, and still waits for ACME-3
    w.settle("ACME-3", "done", outcome={"summary": "Built the rest"})
    w.tick()
    assert claimed(w) == ["ACME-1", "ACME-3", "ACME-2"]


def test_a_feature_whose_subtask_people_resolved_after_the_agent_failed_it_is_ready(w):
    """The agent's task on "Development [ACME-10]" (ACME-1) failed; people finished that subtask and resolved it. The
    feature counts as built, though it is still open and the agent's task stays failed: ACME-2, which depends on the
    feature, is taken."""
    queue(w, 1)
    queue(w, 2)
    people(w, 10)
    w.yt.subtask(1, 10)
    w.yt.depend(2, 10)
    w.tick()
    w.now += timedelta(minutes=30)
    w.settle("ACME-1", "failed", review="needs-user", state_reason="needs-user")
    w.tick()
    assert w.store.task("ACME-1").state == "failed" and claimed(w) == ["ACME-1"]
    assert waits(w) == {"ACME-2": (Waiting("ACME-10", "its subtask ACME-1: the agent failed it"),)}
    resolve(w, 1)
    w.tick()
    assert claimed(w) == ["ACME-1", "ACME-2"]
    assert w.store.task("ACME-1").state == "failed" and w.yt.issue_fields["2-10"]["State"] == {"name": "To Do"}


def test_a_ticket_does_not_wait_for_itself_or_its_own_parent(w):
    """A feature that "depends on" its own Development subtask does not hold that subtask, nor does a subtask linked
    as depending on its own feature."""
    queue(w, 1)
    queue(w, 2)
    people(w, 10)
    people(w, 11)
    w.yt.subtask(1, 10)
    w.yt.depend(10, 1)
    w.yt.subtask(2, 11)
    w.yt.depend(2, 11)
    w.tick()
    stops(w, "ACME-1")
    assert claimed(w) == ["ACME-1", "ACME-2"] and w.events_named("task_waiting") == []


def test_a_cycle_of_parents_is_read_once_and_the_ticket_still_waits_for_what_the_parent_depends_on(w):
    """ACME-1 is a subtask of ACME-10 and, by a mistake in the tracker, ACME-10 one of ACME-1: the chain stops when it
    comes back to the ticket, and what ACME-10 depends on still holds ACME-1."""
    queue(w, 1)
    for n in (10, 20):
        people(w, n)
    w.yt.subtask(1, 10)
    w.yt.subtask(10, 1)
    w.yt.depend(10, 20)
    w.tick()
    assert claimed(w) == [] and waits(w) == {"ACME-1": (Waiting("ACME-20", NOT_THE_AGENTS, "ACME-10"),)}
    assert reads_of(w, "/api/issues/ACME-10") == 1 and reads_of(w, "/api/issues/ACME-1") == 1  # its own turn's read


def test_exactly_depth_parents_are_read_and_a_dependency_above_them_is_not_waited_for(w):
    """ACME-1 is a subtask DEPTH + 1 levels deep: what the last parent read depends on holds it, what the one above
    that depends on does not, and that one is never read."""
    queue(w, 1)
    parents = list(range(11, 11 + DEPTH + 1))           # ACME-11 is its parent, ACME-12 that one's, and so on
    for n in (*parents, 20, 21):
        people(w, n)
    for child, parent in zip([1, *parents], parents):
        w.yt.subtask(child, parent)
    w.yt.depend(parents[DEPTH - 1], 20)
    w.yt.depend(parents[DEPTH], 21)
    w.tick()
    assert waits(w) == {"ACME-1": (Waiting("ACME-20", NOT_THE_AGENTS, f"ACME-{parents[DEPTH - 1]}"),)}
    assert [reads_of(w, f"/api/issues/ACME-{n}") for n in parents] == [1] * DEPTH + [0]
    assert reads_of(w, "/api/issues/ACME-21") == 0


def test_two_tickets_that_depend_on_each_other_both_wait_and_the_next_one_goes(w):
    for n in (1, 2, 3):
        queue(w, n)
    w.yt.depend(1, 2)
    w.yt.depend(2, 1)
    w.tick()
    assert claimed(w) == ["ACME-3"]
    stops(w, "ACME-3")
    w.tick()
    assert claimed(w) == ["ACME-3"]
    assert waits(w) == {"ACME-1": (Waiting("ACME-2", QUEUED),),
                        "ACME-2": (Waiting("ACME-1", QUEUED),)}
    assert (said(w, "ACME-1"), said(w, "ACME-2")) == ([["ACME-2"]], [["ACME-1"]])
    assert w.store.task("ACME-1") is None and w.store.task("ACME-2") is None


def test_a_ticket_the_runner_let_go_is_not_waited_for_as_queued_for_the_agent(w):
    """ACME-3 depends on ACME-2. People move ACME-2 out of To Do while ACME-1 works: its turn lets it go for good
    (task_not_taken), and its decision, kept on record, leaves the queue. ACME-3 then waits for it as a ticket the
    agent did not take, in its comment and for the console, not as one queued for the agent; queued again by someone
    on the list, it is."""
    for n in (1, 2, 3):
        queue(w, n)
    w.yt.depend(3, 2)
    w.tick()
    assert claimed(w) == ["ACME-1"]
    w.yt.issue_fields.setdefault("2-2", {})["State"] = {"name": "In Progress"}  # people take it on themselves
    stops(w, "ACME-1")
    [let_go] = [e for e in w.events_named("task_not_taken") if e["task_id"] == "ACME-2"]
    assert "no longer queued" in let_go["reason"]
    assert "ACME-2" not in {d.issue_key for d in w.store.accepted_untaken()}
    assert waits(w) == {"ACME-3": (Waiting("ACME-2", NOT_THE_AGENTS),)}
    assert w.store.dependency_waits() == {"ACME-3": [Waiting("ACME-2", NOT_THE_AGENTS)]}
    [text] = told(w, 3)
    assert "- ACME-2: not taken by the agent" in text and QUEUED not in text
    assert said(w, "ACME-3") == [["ACME-2"]] and claimed(w) == ["ACME-1"]

    w.yt.issue_fields["2-2"]["State"] = {"name": "To Do"}
    w.yt.activities["2-2"].append({"id": "b2", "timestamp": 10 ** 6, "author": {"login": "a.smith"},
                                   "added": [{"name": "agent"}], "removed": []})
    w.tick()                                            # ACME-3's turn comes first, then ACME-2 is taken
    assert waits(w) == {"ACME-3": (Waiting("ACME-2", QUEUED),)}
    assert claimed(w) == ["ACME-1", "ACME-2"]


def test_after_a_restart_a_ticket_the_runner_let_go_is_still_not_waited_for_as_queued_for_the_agent(w):
    """ACME-3 is let go on its turn (moved out of To Do) while ACME-1 waits for an answer. ACME-2, queued later but
    tagged before it, depends on it: its turn says at once that the agent did not take ACME-3, and goes on saying so
    after a restart, though its turn now comes ahead of ACME-3's. ACME-3 is not let go a second time."""
    queue(w, 1)
    queue(w, 3)
    w.tick()
    assert claimed(w) == ["ACME-1"]
    w.yt.issue_fields.setdefault("2-3", {})["State"] = {"name": "In Progress"}  # people take it on themselves
    stops(w, "ACME-1")
    assert len([e for e in w.events_named("task_not_taken") if e["task_id"] == "ACME-3"]) == 1
    queue(w, 2)                                         # tagged at 200 ms: ahead of ACME-3 in the queue
    w.yt.depend(2, 3)
    w.tick()
    on_3 = Waiting("ACME-3", NOT_THE_AGENTS)
    assert waits(w) == {"ACME-2": (on_3,)} and said(w, "ACME-2") == [["ACME-3"]]

    w.restart()
    w.tick()
    assert waits(w) == {"ACME-2": (on_3,)} and w.store.dependency_waits() == {"ACME-2": [on_3]}
    assert [e["reason"] for e in w.events_named("task_waiting")] == [f"ACME-3: {NOT_THE_AGENTS}"] * 2
    assert len([e for e in w.events_named("task_not_taken") if e["task_id"] == "ACME-3"]) == 1
    [text] = told(w, 2)
    assert "- ACME-3: not taken by the agent" in text and QUEUED not in text
    assert claimed(w) == ["ACME-1"]


@pytest.mark.parametrize("gone", ["ACME-20", "ACME-10"])
def test_a_ticket_or_a_parent_the_tracker_says_is_gone_is_not_waited_for(w, gone):
    """The feature ACME-10 of ACME-1 depends on ACME-20: a 404 on that ticket, or on the feature, ends the wait."""
    queue(w, 1)
    people(w, 10)
    people(w, 20)
    w.yt.subtask(1, 10)
    w.yt.depend(10, 20)
    w.yt.fail[f"/api/issues/{gone}"] = 404
    w.tick()
    assert claimed(w) == ["ACME-1"] and w.events_named("task_waiting") == []


def test_a_ticket_whose_dependency_the_tracker_refuses_is_passed_over_until_the_next_poll(w):
    """Not sure, not taken: a refused read of a ticket it depends on leaves it for the next successful poll, the next
    ticket goes meanwhile, and the refusal is said once while it lasts."""
    for n in (1, 2, 3):
        queue(w, n)
    people(w, 20)
    w.yt.depend(1, 20)
    w.yt.fail["/api/issues/ACME-20"] = 400
    w.tick()
    assert claimed(w) == ["ACME-2"] and w.store.task("ACME-1") is None
    [skip] = skips(w, "ACME-1")
    assert "its dependencies cannot be read" in skip["reason"]
    stops(w, "ACME-2")                                  # a poll, then its turn: refused again, not said again
    assert claimed(w) == ["ACME-2", "ACME-3"] and len(skips(w, "ACME-1")) == 1
    stops(w, "ACME-3")
    asked = reads_of(w, "/api/issues/ACME-20")
    w.runner.next_due["tracker"] = w.clock() + 10 ** 6  # no poll: its turn does not ask again
    w.tick()
    w.tick()
    assert reads_of(w, "/api/issues/ACME-20") == asked
    w.runner.next_due["tracker"] = 0.0
    del w.yt.fail["/api/issues/ACME-20"]
    w.tick()                                            # the next poll: read, and it waits for a people's ticket
    assert said(w, "ACME-1") == [["ACME-20"]] and len(skips(w, "ACME-1")) == 1
    resolve(w, 20)
    w.tick()
    assert claimed(w) == ["ACME-2", "ACME-3", "ACME-1"]


def test_a_tracker_outage_while_its_dependencies_are_read_takes_nothing_and_they_are_read_again(w):
    """As for every other read on a ticket's turn: the error ends the pass (loop.run goes on with the next) and the
    tracker is paused; nothing is recorded, and the ticket is checked again once the tracker answers."""
    queue(w, 1)
    queue(w, 2)
    people(w, 20)
    w.yt.depend(1, 20)
    w.yt.fail_once[("GET", "/api/issues/ACME-20")] = 503
    with pytest.raises(TransientError):
        w.runner.tick()
    assert claimed(w) == [] and w.store.task("ACME-1") is None and w.store.task("ACME-2") is None
    w.clock.advance(3600)                               # the pause is over
    w.tick()
    assert claimed(w) == ["ACME-2"] and said(w, "ACME-1") == [["ACME-20"]]


def test_task_waiting_is_said_once_while_nothing_changes_and_again_for_a_new_blocker(w):
    queue(w, 1)
    queue(w, 2)
    people(w, 20)
    people(w, 21)
    w.yt.depend(1, 20)
    w.tick()
    stops(w, "ACME-2")
    w.tick()
    w.tick()
    assert said(w, "ACME-1") == [["ACME-20"]]
    w.yt.depend(1, 21)                                  # someone links another one
    w.tick()
    assert said(w, "ACME-1") == [["ACME-20"], ["ACME-20", "ACME-21"]]
    again = w.events_named("task_waiting")[-1]
    assert again["reason"] == f"ACME-20: {NOT_THE_AGENTS}; ACME-21: {NOT_THE_AGENTS}"
    w.restart()                                         # what was said is kept in memory: a restart says it once more
    w.tick()
    w.tick()
    assert said(w, "ACME-1")[2:] == [["ACME-20", "ACME-21"]]
    assert claimed(w) == ["ACME-2"] and w.store.task("ACME-1") is None


def test_once_free_tickets_go_by_the_queue_s_order_among_themselves(tmp_path, secrets):
    with World(tmp_path, secrets, settings=ORDER) as w:
        w.yt.bundles = {"Priority": PRIORITY, "Severity": SEVERITY}
        by_priority(w, 1, 100, "Normal")
        by_priority(w, 2, 200, "Minor")
        by_priority(w, 3, 300, "Critical")
        by_priority(w, 4, 400, "Normal")
        people(w, 20)
        for n in (1, 3, 4):
            w.yt.depend(n, 20)
        w.tick()
        assert claimed(w) == ["ACME-2"]
        resolve(w, 20)
        for running in ("ACME-2", "ACME-3", "ACME-1"):
            stops(w, running)
        assert claimed(w) == ["ACME-2", "ACME-3", "ACME-1", "ACME-4"]


def test_a_ticket_that_waits_is_no_work_to_take_for_the_cleanup_or_the_channel(w):
    """Also right after a poll made it due to be checked again: the cleanup is asked before its turn comes."""
    queue(w, 1)
    people(w, 20)
    w.yt.depend(1, 20)
    w.tick()
    w.runner.cleanup = Cleanup()
    for _ in range(3):
        w.tick()
    assert w.runner.cleanup.told and not any(s.work_waiting for s in w.runner.cleanup.told)
    assert w.runner.situation() == "idle"
    resolve(w, 20)
    w.tick()
    assert claimed(w) == ["ACME-1"]


def test_a_ticket_without_links_is_taken_as_before_and_nothing_else_is_read(w):
    queue(w, 1)
    w.tick()
    assert claimed(w) == ["ACME-1"]
    assert w.events_named("task_waiting") == [] and waits(w) == {}
    assert {r.url.path for r in w.yt.requests if r.url.path.startswith("/api/issues/ACME-")} == {"/api/issues/ACME-1"}


# -- the waiting ticket says so --------------------------------------------------------------------------------------

def refusals(w: World, key: str) -> list[dict]:
    return [e for e in w.events_named("task_waiting_comment_refused") if e["task_id"] == key]


def test_a_waiting_ticket_is_told_once_while_nothing_changes_and_not_again_after_a_restart(w):
    queue(w, 1)
    people(w, 20)
    w.yt.depend(1, 20)
    for _ in range(3):
        w.tick()
    assert len(told(w, 1)) == 1 and len(said(w, "ACME-1")) == 1
    assert w.store.action("ACME-1:waiting:a1:ACME-20")[0] == "done"
    w.restart()                                         # task_waiting is said once more (memory), the comment is not
    w.tick()
    w.tick()
    assert len(said(w, "ACME-1")) == 2 and len(told(w, 1)) == 1
    assert claimed(w) == [] and w.store.task("ACME-1") is None


def test_a_new_ticket_to_wait_for_gets_a_second_comment_that_names_all_it_waits_for(w):
    queue(w, 1)
    people(w, 20)
    people(w, 21)
    w.yt.depend(1, 20)
    w.tick()
    w.yt.depend(1, 21)                                  # someone links another one
    w.tick()
    w.tick()
    first, second = told(w, 1)
    assert "- ACME-20: not taken by the agent" in first and "ACME-21" not in first
    assert first.endswith("[arceus:waiting:a1:ACME-20]")
    assert "- ACME-20: not taken by the agent\n- ACME-21: not taken by the agent\n" in second
    assert second.endswith("[arceus:waiting:a1:ACME-21]")  # its marker: only the one no earlier comment named
    w.restart()
    w.tick()
    assert len(told(w, 1)) == 2


def requeue(w: World, n: int, tag_event: str, who: str) -> None:
    """ACME-n is untagged and tagged again by `who` before its next turn: a new queueing, by tag event `tag_event`."""
    last = w.yt.activities[f"2-{n}"][-1]["timestamp"]
    w.yt.activities[f"2-{n}"] += [
        {"id": f"{tag_event}-off", "timestamp": last + 1, "author": {"login": "j.doe"}, "added": [],
         "removed": [{"name": "agent"}]},
        {"id": tag_event, "timestamp": last + 2, "author": {"login": who}, "added": [{"name": "agent"}],
         "removed": []}]


def test_a_ticket_queued_again_is_told_again_once_and_a_restart_posts_nothing_more(w):
    """One comment per queueing, as for a rejected tag. ACME-1 waits for ACME-20 and is told; it is untagged and
    queued again by someone else on the list. Until its turn that is work to take; the turn says task_waiting again
    and tells the ticket once more, addressed to whoever queued it now. A restart before or after posts nothing."""
    queue(w, 1)
    people(w, 20)
    w.yt.depend(1, 20)
    w.tick()
    w.restart()
    w.tick()
    [first] = told(w, 1)
    assert first.startswith("@j.doe, ") and first.endswith("[arceus:waiting:a1:ACME-20]")
    before = len(said(w, "ACME-1"))
    w.tick()
    assert len(said(w, "ACME-1")) == before and not w.runner.delivery.has_work_to_take()

    requeue(w, 1, "a2", "a.smith")
    w.runner.next_due["local"] = w.clock() + 10 ** 6    # the poll alone: its turn has not come yet
    w.tick()
    assert w.runner.delivery.has_work_to_take()
    w.runner.next_due["local"] = 0.0
    w.tick()
    assert said(w, "ACME-1")[before:] == [["ACME-20"]] and not w.runner.delivery.has_work_to_take()
    again, second = told(w, 1)
    assert again == first
    assert second.startswith("@a.smith, ") and second.endswith("[arceus:waiting:a2:ACME-20]")
    assert "- ACME-20: not taken by the agent" in second
    assert w.store.action("ACME-1:waiting:a2:ACME-20")[0] == "done"
    w.restart()
    w.tick()
    w.tick()
    assert len(told(w, 1)) == 2 and claimed(w) == [] and w.store.task("ACME-1") is None


def test_after_a_crash_a_new_queueing_s_comment_is_posted_though_an_earlier_one_named_the_same_ticket(w, monkeypatch):
    """After the crash its turn looks for the comment among the bot's: the earlier queueing's, with the same ticket in
    its marker, is not it."""
    queue(w, 1)
    people(w, 20)
    w.yt.depend(1, 20)
    w.tick()
    requeue(w, 1, "a2", "a.smith")

    def crash(*a, **kw):
        raise KeyboardInterrupt("crashed")
    monkeypatch.setattr(w.runner.delivery.dependencies.tracker, "add_comment", crash)  # this runner's tracker only
    with pytest.raises(KeyboardInterrupt):
        w.runner.tick()
    assert w.store.action("ACME-1:waiting:a2:ACME-20")[0] == "intent" and len(told(w, 1)) == 1
    w.clock.advance(600)
    w.restart()
    w.tick()
    first, second = told(w, 1)
    assert first.endswith("[arceus:waiting:a1:ACME-20]") and second.endswith("[arceus:waiting:a2:ACME-20]")
    assert w.store.action("ACME-1:waiting:a2:ACME-20")[0] == "done"
    w.tick()
    assert len(told(w, 1)) == 2


def test_a_ticket_that_becomes_ready_or_a_link_removed_adds_no_comment(w):
    """Nor one named before that comes back: only a ticket no comment named yet is news."""
    queue(w, 1)
    for n in (20, 21):
        people(w, n)
        w.yt.depend(1, n)
    w.tick()
    assert len(told(w, 1)) == 1
    resolve(w, 20)
    w.tick()
    assert said(w, "ACME-1")[-1] == ["ACME-21"] and len(told(w, 1)) == 1
    w.yt.issue_fields["2-20"]["State"] = {"name": "To Do"}  # people reopen it
    w.tick()
    assert said(w, "ACME-1")[-1] == ["ACME-20", "ACME-21"] and len(told(w, 1)) == 1
    w.yt.links.remove(("Depend", "ACME-21", "ACME-1"))     # and remove the other link
    w.tick()
    assert said(w, "ACME-1")[-1] == ["ACME-20"] and len(told(w, 1)) == 1
    resolve(w, 20)
    w.tick()
    assert claimed(w) == ["ACME-1"] and len(told(w, 1)) == 1


def test_the_comment_names_where_each_link_is_and_nothing_the_tickets_say(w):
    """ACME-1, "Development [ACME-11]", depends on ACME-20 itself and, through its parent's link, on ACME-2. The comment
    asks whoever queued it, names the parent the link is on, and carries only keys and the runner's own words."""
    queue(w, 1)
    queue(w, 2)
    for n in (11, 20):
        people(w, n)
    w.yt.subtask(1, 11)
    w.yt.depend(1, 20)
    w.yt.depend(11, 2)
    for i in w.yt.issues:
        if i["idReadable"] in ("ACME-2", "ACME-11", "ACME-20"):
            i.update(summary=f"Secret title of {i['idReadable']}", description=f"Private details of {i['idReadable']}")
    w.tick()
    assert claimed(w) == ["ACME-2"]
    assert waits(w)["ACME-1"] == (Waiting("ACME-20", NOT_THE_AGENTS),
                                  Waiting("ACME-2", QUEUED, "ACME-11"))
    [event] = w.events_named("task_waiting")
    assert event["reason"] == f"ACME-20: {NOT_THE_AGENTS}; ACME-2 (linked on the parent ACME-11): {QUEUED}"
    [text] = told(w, 1)
    assert text == "\n".join([
        "@j.doe, the agent cannot start on this ticket yet: it depends on tickets that are not ready.",
        "",
        "- ACME-20: not taken by the agent",
        "- ACME-2 (linked on the parent ACME-11): queued for the agent",
        "",
        "The agent takes this ticket by itself once each of them is merged by the agent's task, moved on from code "
        "review, or resolved. To start it without them, remove the link.",
        "",
        "[arceus:waiting:a1:ACME-20:ACME-2]"])
    assert "Secret" not in text and "Private" not in text


def test_a_comment_posted_just_before_a_crash_is_found_by_its_marker_and_not_posted_again(w, monkeypatch):
    queue(w, 1)
    people(w, 20)
    w.yt.depend(1, 20)
    store = w.store
    real = store.action_done

    def crash_after_posting(key, *a, **kw):
        if ":waiting:" in key:
            raise KeyboardInterrupt("crashed")
        return real(key, *a, **kw)
    monkeypatch.setattr(store, "action_done", crash_after_posting)
    with pytest.raises(KeyboardInterrupt):
        w.runner.tick()
    assert len(told(w, 1)) == 1 and store.action("ACME-1:waiting:a1:ACME-20")[0] == "intent"
    monkeypatch.setattr(store, "action_done", real)  # only this one: undo() would also drop conftest's machine stubs
    w.clock.advance(600)
    w.restart()
    w.tick()                                            # its turn finds the comment: recorded, not posted again
    assert len(told(w, 1)) == 1 and w.store.action("ACME-1:waiting:a1:ACME-20")[0] == "done"
    asked = reads_of(w, "/api/issues/2-1/comments")
    w.tick()                                            # done: the comments are not read for it again
    assert len(told(w, 1)) == 1 and reads_of(w, "/api/issues/2-1/comments") == asked


def test_a_comment_the_tracker_refuses_holds_up_nothing_and_is_posted_on_a_later_turn(w):
    """The ticket waits either way; the next one is taken in the same pass, and the refusal is said once while it
    lasts."""
    queue(w, 1)
    queue(w, 2)
    people(w, 20)
    w.yt.depend(1, 20)
    refuse = ("POST", "/api/issues/2-1/comments")
    w.yt.fail_once[refuse] = 400
    w.tick()
    assert claimed(w) == ["ACME-2"] and told(w, 1) == []
    assert len(refusals(w, "ACME-1")) == 1
    w.yt.fail_once[refuse] = 400
    stops(w, "ACME-2")                                  # a poll, then its turn: refused again, not said again
    assert told(w, 1) == [] and len(refusals(w, "ACME-1")) == 1
    assert w.store.action("ACME-1:waiting:a1:ACME-20")[0] == "intent"
    w.tick()
    assert len(told(w, 1)) == 1 and w.store.action("ACME-1:waiting:a1:ACME-20")[0] == "done"
    w.tick()
    assert len(told(w, 1)) == 1 and claimed(w) == ["ACME-2"] and w.store.task("ACME-1") is None


def test_in_observe_mode_a_ticket_that_waits_is_neither_checked_nor_told(cfg, secrets):
    """mode: observe has no delivery: no ticket's turn comes, so nothing reads what it depends on or writes to it."""
    o = Observer(cfg, secrets)
    try:
        queue(o, 1)
        people(o, 20)
        o.yt.depend(1, 20)
        for _ in range(2):
            o.runner.tick()
            o.clock.advance(600)
        assert {r.method for r in o.yt.requests} == {"GET"} and o.yt.comments == {}
        assert o.events_named("task_queued") and o.events_named("task_waiting") == []
        assert o.store.count_actions("ACME-1:") == 0
    finally:
        o.close()


# -- what the console and the channel read ----------------------------------------------------------------------------

def stored(w: World) -> dict:
    """Whom tickets wait for, as the runner last wrote it for the console and the channel."""
    return w.store.state("waiting")[0]


def test_the_runner_writes_whom_queued_tickets_wait_for_when_that_changes_and_only_then(w, monkeypatch):
    """runner_state `waiting`: written when a ticket's turn finds it waiting, when a ticket it waits for is linked or
    becomes ready, and when it is taken; a pass that finds the same writes nothing, a ticket that left the queue is
    not shown, and a restart starts from nothing known rather than from what the last process found."""
    writes: list[dict] = []
    real = TaskStore.set_state

    def counted(self, key, value):
        if key == "waiting":
            writes.append(value)
        return real(self, key, value)
    monkeypatch.setattr(TaskStore, "set_state", counted)
    for n in (1, 2, 3):
        queue(w, n)
    people(w, 20)
    people(w, 21)
    w.yt.depend(1, 20)
    w.yt.depend(3, 20)
    on_20 = Waiting("ACME-20", NOT_THE_AGENTS)
    on_21 = Waiting("ACME-21", NOT_THE_AGENTS)
    w.tick()                                            # ACME-1 waits, ACME-2 is taken; ACME-3's turn has not come
    assert claimed(w) == ["ACME-2"] and w.store.dependency_waits() == {"ACME-1": [on_20]}
    assert stored(w) == {"ACME-1": [{"key": "ACME-20", "why": NOT_THE_AGENTS, "via": ""}]}
    stops(w, "ACME-2")
    assert w.store.dependency_waits() == {"ACME-1": [on_20], "ACME-3": [on_20]}
    before = len(writes)
    w.tick()                                            # polls, and turns that find the same: nothing written
    w.tick()
    assert len(writes) == before and w.store.dependency_waits() == {"ACME-1": [on_20], "ACME-3": [on_20]}

    w.yt.depend(1, 21)                                  # someone links another one
    w.tick()
    assert w.store.dependency_waits() == {"ACME-1": [on_20, on_21], "ACME-3": [on_20]} and len(writes) == before + 1

    # Someone not on the list tags ACME-3 again: it leaves the queue without its turn coming again. What the runner
    # wrote may still hold it; what the console and the channel read does not.
    w.yt.activities["2-3"].append({"id": "x3", "timestamp": 10 ** 6, "author": {"login": "mallory"},
                                   "added": [{"name": "agent"}], "removed": []})
    w.tick()
    assert "ACME-3" not in {d.issue_key for d in w.store.accepted_untaken()}
    assert w.store.dependency_waits() == {"ACME-1": [on_20, on_21]}

    resolve(w, 20)                                      # one of them is ready now
    w.tick()
    assert w.store.dependency_waits() == {"ACME-1": [on_21]}

    w.restart()                                         # nothing is known until its turn comes again
    assert stored(w) == {} and w.store.dependency_waits() == {}
    w.tick()
    assert stored(w) == {"ACME-1": [{"key": "ACME-21", "why": NOT_THE_AGENTS, "via": ""}]}
    assert claimed(w) == ["ACME-2"]

    resolve(w, 21)
    w.tick()                                            # taken: no longer queued, nothing to wait for
    assert claimed(w) == ["ACME-2", "ACME-1"] and stored(w) == {}
    before = len(writes)
    w.tick()
    assert len(writes) == before
