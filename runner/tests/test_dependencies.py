"""Tickets that depend on others: what the tracker says a ticket depends on and which subtasks it has."""

from __future__ import annotations

import httpx

from arceus_runner.integrations import Dependency, IssueTracker, build_tracker
from arceus_runner.youtrack import YouTrackWriter, youtrack_client

from .conftest import json_response
from .fakes import FakeYouTrack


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


def test_a_ticket_reads_the_keys_of_its_subtasks_in_youtracks_order(cfg, secrets):
    fake = FakeYouTrack()
    issues(fake, 1, 2, 3, 4)
    fake.subtask(3, 1)
    fake.subtask(2, 1)
    fake.depend(4, 1)
    yt = tracker(cfg, secrets, fake)
    feature = yt.issue("ACME-1")
    assert (feature.subtasks, feature.depends_on, feature.parent) == (("ACME-3", "ACME-2"), (), "")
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
    assert issue.subtasks == ("ACME-4",)

    del answer["links"]  # a YouTrack that does not give them
    issue = YouTrackWriter(client).issue("ACME-1")
    assert (issue.depends_on, issue.subtasks) == ((), ())
