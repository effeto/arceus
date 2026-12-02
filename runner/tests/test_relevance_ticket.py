"""Comments on a ticket in Code Review, read by the relevance classifier: a sure "not for the agent" is recorded once
and wakes nothing, anything else starts a round as before and gets the bot's 👀, a comment that mentions the bot or has
only files goes without asking, and a classifier that gives no answer leaves the comment as with it off."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from arceus_runner.config import Config
from arceus_runner.db import Signal
from arceus_runner.integrations import build_tracker
from arceus_runner.relevance import HEALTH, SINCE, UNADDRESSED, Message, Relevance, RelevanceUnavailable
from arceus_runner.review import NOTE_CHARS, UNADDRESSED_CHARS, UNADDRESSED_TITLE, unaddressed_section
from arceus_runner.youtrack import YouTrackTracker

from .fakes import FakeRelevance
from .harness import World, take
from .test_integrations import memory_sections
from .test_review import fix_and_settle, later, published, sends
from .test_security import BLOCK, EVIL, hold_code

BOT = "@agent-runner"
SURE_FOR, UNSURE, SURE_NOT = 0.95, 0.5, 0.05
ISSUE_URL = "https://youtrack.example.com/issue/ACME-1"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 40


@pytest.fixture
def fake() -> FakeRelevance:
    return FakeRelevance(SURE_FOR)


@pytest.fixture
def w(tmp_path, secrets, fake):
    with World(tmp_path, secrets, relevance=fake) as world:
        yield world


def say(w: World, text: str, author: str = "j.doe") -> str:
    """A comment on the ticket written now (the tracker's clock caught up with the runner's): its id."""
    w.yt.clock = max(w.yt.clock, int(w.now.timestamp() * 1000))
    w.yt.comment("2-1", author, text)
    return w.yt.comments["2-1"][-1]["id"]


def edit(w: World, cid: str, text: str) -> None:
    next(c for c in w.yt.comments["2-1"] if c["id"] == cid)["text"] = text


def eyes(w: World, cid: str) -> list[str]:
    """Who put 👀 on this ticket comment."""
    return [r["author"]["login"] for r in w.yt.reactions.get(cid, []) if r["reaction"] == "eyes"]


def reaction_posts(w: World) -> list:
    return [r for r in w.yt.requests if r.method == "POST" and r.url.path.endswith("/reactions")]


def decisions(w: World) -> list[str]:
    return [e["decision"] for e in w.events_named("review_relevance")]


def ticket_signals(w: World) -> list:
    return w.store.signals_of_kind("ACME-1", "ticket")


def switch(w: World, fake: FakeRelevance | None) -> None:
    """The runner restarted with the classifier on (`fake`) or off (None)."""
    w.relevance = Relevance(w.cfg.relevance, fake) if fake is not None else None
    w.restart()


def section(text: str, title: str) -> str:
    """The section `title` of a follow-up's text, up to the next one; empty when it has none."""
    head = f"\n## {title}\n"
    return text.split(head, 1)[1].split("\n## ", 1)[0] if head in text else ""


# -- off --------------------------------------------------------------------------------------------------------------

def test_with_the_classifier_off_every_comment_starts_a_round_as_before_and_gets_no_reaction(w, fake):
    published(w)
    switch(w, None)
    say(w, "Ann, it is done, have a look")
    say(w, f"{BOT} also handle the empty password")
    w.tick()
    later(w)
    [send] = sends(w)
    assert "Ann, it is done" in send["argv"][-1] and "empty password" in send["argv"][-1]
    assert fake.calls == [] and w.yt.reactions == {} and reaction_posts(w) == []
    assert not w.events_named("review_relevance") and HEALTH not in w.runner.health
    assert [e["kind"] for e in w.events_named("review_signal")] == ["ticket", "ticket"]
    assert UNADDRESSED_TITLE not in send["argv"][-1]                    # every comment is a request: none comes along


# -- switched on without its key --------------------------------------------------------------------------------------

def keyless(w: World) -> str:
    return (f"TYPESAFE_API_KEY is not set in {w.cfg.paths.secrets}: comments are read as with the classifier off; "
            "put the key there and restart the runner")


def test_switched_on_without_its_key_comments_go_as_with_it_off_and_health_warns_without_keeping_new_tasks_out(
        tmp_path, secrets, fake):
    """loop.run makes no classifier without the key: the runner works as with it off and warns from its first poll,
    naming the variable, in health as the console shows it too. The key put in and the runner restarted, the
    classifier reads only what is written from then on."""
    with World(tmp_path, secrets, settings={"relevance": {"provider": "jev"}}) as w:
        published(w)
        assert w.runner.health_detail[HEALTH] == ("warn", keyless(w))
        assert w.store.state("health")[0][HEALTH]["status"] == "warn" and w.runner.can_take()
        cid = say(w, "Ann, it is done, have a look")
        w.tick()
        later(w)
        later(w)
        [send] = sends(w)
        assert "Ann, it is done" in send["argv"][-1] and eyes(w, cid) == [] and reaction_posts(w) == []
        assert fake.calls == [] and not w.events_named("review_relevance") and w.store.state(SINCE) is None
        assert [e["status_to"] for e in w.events_named("health_changed") if e["check"] == HEALTH] == ["warn"]
        assert w.runner.can_take()
        fix_and_settle(w)
        say(w, "Written while the key was missing")
        w.now += timedelta(minutes=1)
        switch(w, fake)                                                   # the key put in, the runner restarted
        assert w.store.state(SINCE)[0] == w.now.isoformat()
        later(w)
        later(w)
        assert fake.calls == [] and HEALTH not in w.runner.health        # never asked yet: nothing to say
        assert "Written while the key was missing" in sends(w)[1]["argv"][-1]
        fix_and_settle(w, "second.txt")
        cid = say(w, "Written with the key")
        later(w)
        assert fake.texts() == ["Written with the key"] and eyes(w, cid) == [w.yt.login]
        later(w)
        assert w.runner.health[HEALTH] == "ok" and "Written with the key" in sends(w)[2]["argv"][-1]


# -- what the classifier says -----------------------------------------------------------------------------------------

def test_a_comment_the_classifier_takes_for_the_agents_starts_a_round_once_with_the_bots_eyes(w, fake):
    published(w)
    cid = say(w, "Also handle the empty password")
    w.tick()
    assert sends(w) == [] and eyes(w, cid) == [w.yt.login]                # seen at once, sent after quiet
    later(w)
    [send] = sends(w)
    assert "j.doe on the ticket: Also handle the empty password" in send["argv"][-1]
    assert w.runner.health[HEALTH] == "ok"
    later(w)
    w.restart()
    later(w)
    assert len(sends(w)) == 1 and len(reaction_posts(w)) == 1 and len(fake.calls) == 1
    assert not [a for a in w.store.pending_actions() if a[2] == "react"]
    [e] = w.events_named("review_relevance")
    assert e == {**e, "task_id": "ACME-1", "surface": "ticket_comment", "url": ISSUE_URL, "comment": cid,
                 "decision": "for", "probability": SURE_FOR, "model": "jev-1.14.0"}
    assert "error" not in e and [s["kind"] for s in w.events_named("review_signal")] == ["ticket"]


def test_a_comment_the_classifier_is_not_sure_about_starts_a_round_with_the_eyes_too(w, fake):
    fake.probability = UNSURE
    published(w)
    cid = say(w, "Hmm, and the timeouts here?")
    w.tick()
    later(w)
    assert len(sends(w)) == 1 and eyes(w, cid) == [w.yt.login]
    [e] = w.events_named("review_relevance")
    assert e["decision"] == "unsure" and e["probability"] == UNSURE


def test_a_comment_the_classifier_is_sure_is_not_for_the_agent_is_recorded_once_and_wakes_nothing(w, fake):
    fake.probability = SURE_NOT
    published(w)
    cid = say(w, "Ann, it is done, have a look")
    w.tick()
    later(w)
    later(w)
    w.restart()
    later(w)
    assert sends(w) == [] and eyes(w, cid) == [] and reaction_posts(w) == []
    assert len(fake.calls) == 1                         # recorded: never asked about again, after a restart either
    [sig] = ticket_signals(w)
    assert sig.id == f"yt-{cid}" and sig.batch_id == UNADDRESSED and sig.author == "j.doe"
    assert not w.store.has_pending_review() and w.store.task("ACME-1").state == "code_review"
    assert decisions(w) == ["not"] and not w.events_named("review_signal")


def test_a_classifier_that_does_not_answer_lets_the_comment_go_as_with_it_off(w, fake):
    published(w)
    fake.rules.append(("", RelevanceUnavailable("timed out after 10s")))
    first = say(w, "Also handle the empty password")
    second = say(w, "And the long one")
    w.tick()
    assert len(fake.calls) == 1                                           # not asked again in that tick
    assert len(ticket_signals(w)) == 2 and eyes(w, first) == eyes(w, second) == []
    fake.rules.clear()                                                    # it answers again
    later(w)
    assert HEALTH not in w.runner.health                                  # one call without an answer is no news
    [send] = sends(w)
    assert "empty password" in send["argv"][-1] and "the long one" in send["argv"][-1]
    later(w)
    assert len(fake.calls) == 1 and w.yt.reactions == {}                  # both went: never asked about again
    [e] = w.events_named("review_relevance")
    assert e["decision"] == "unavailable" and e["error"] == "timed out after 10s" and "probability" not in e


# -- what goes without asking -----------------------------------------------------------------------------------------

def test_a_comment_that_mentions_the_bot_starts_a_round_without_asking_the_classifier(w, fake):
    fake.probability = SURE_NOT
    published(w)
    cid = say(w, "@Agent-Runner, please also handle the empty password")   # YouTrack logins are case-insensitive
    w.tick()
    assert eyes(w, cid) == [w.yt.login]
    later(w)
    [send] = sends(w)
    assert "empty password" in send["argv"][-1]
    assert fake.calls == [] and not w.events_named("review_relevance")


def test_a_comment_left_out_and_edited_since_to_mention_the_bot_starts_a_round_once(w, fake):
    fake.probability = SURE_NOT
    published(w)
    cid = say(w, "The name could be better")
    w.tick()
    assert eyes(w, cid) == [] and decisions(w) == ["not"]
    edit(w, cid, f"{BOT} The name could be better: rename it to `load_user`")
    w.tick()
    assert eyes(w, cid) == [w.yt.login]                                   # seen at once, sent after quiet
    later(w)
    later(w)
    w.restart()
    later(w)
    [send] = sends(w)
    assert "rename it to `load_user`" in send["argv"][-1]
    assert len(reaction_posts(w)) == 1 and len(fake.calls) == 1
    [sig] = ticket_signals(w)
    assert sig.batch_id.startswith("review-") and "rename it to `load_user`" in sig.body


def test_a_comment_with_only_files_starts_a_round_without_asking_the_classifier(w, fake):
    fake.probability = SURE_NOT
    published(w)
    cid = say(w, "")
    w.yt.attach("2-1", "j.doe", "bug.png", PNG, cid, mime="image/png")
    w.tick()
    assert eyes(w, cid) == [w.yt.login]
    later(w)
    [send] = sends(w)
    assert "j.doe on the ticket: (no text, only the files listed below)" in send["argv"][-1]
    assert "bug.png" in send["argv"][-1] and fake.calls == []


def test_a_tracker_that_cannot_tell_a_mention_leaves_the_comment_to_the_classifier(w, fake, monkeypatch):
    monkeypatch.delattr(YouTrackTracker, "mentions_bot")
    fake.probability = SURE_NOT
    published(w)
    cid = say(w, f"{BOT} please also handle the empty password")
    w.tick()
    later(w)
    assert fake.texts() == [f"{BOT} please also handle the empty password"]
    assert sends(w) == [] and eyes(w, cid) == []


# -- what is never asked about ----------------------------------------------------------------------------------------

def test_a_comment_written_before_the_mr_was_published_is_not_asked_about(w, fake):
    take(w)
    say(w, "Written while the agent worked")
    w.agent_commits()
    w.settle("ACME-1", "waiting_review", outcome={"summary": "Added the login fix and a test"})
    w.tick()
    assert w.store.task("ACME-1").state == "code_review"
    later(w)
    say(w, "Written after")
    later(w)
    assert fake.texts() == ["Written after"]


def test_comments_written_while_the_classifier_was_off_are_never_asked_about(tmp_path, secrets):
    fake = FakeRelevance(SURE_NOT)
    with World(tmp_path, secrets) as w:
        published(w)
        before = say(w, "Written before it was switched on")             # the runner did not read it yet
        w.now += timedelta(minutes=1)
        switch(w, fake)
        assert w.store.state(SINCE)[0] == w.now.isoformat()
        later(w)
        later(w)
        assert fake.calls == [] and eyes(w, before) == []               # goes as with it off: a round, no 👀
        assert "Written before it was switched on" in sends(w)[0]["argv"][-1]
        fix_and_settle(w)
        say(w, "Written after it was switched on")
        later(w)
        switch(w, None)                                                  # off: when it was switched on is forgotten
        assert w.store.state(SINCE)[0] is None
        say(w, "Written while it was off again")
        w.now += timedelta(minutes=1)
        switch(w, fake)
        later(w)
        later(w)
        assert fake.texts() == ["Written after it was switched on"] and len(sends(w)) == 2
        assert "Written while it was off again" in sends(w)[1]["argv"][-1] and w.yt.reactions == {}


def test_the_runners_own_comments_the_ones_of_people_off_the_list_and_security_decisions_are_not_asked_about(w, fake):
    published(w)
    say(w, "I could take a look as well", author="mallory")
    say(w, "Noted.\n\n[arceus:note]", author=w.yt.login)
    say(w, "/security-allow 0123456789ab")
    w.tick()
    later(w)
    assert fake.calls == [] and sends(w) == [] and w.yt.reactions == {}


# -- what the classifier reads ----------------------------------------------------------------------------------------

def test_the_classifier_reads_the_comment_with_the_tickets_comments_before_it(w, fake):
    fake.probability = SURE_NOT
    published(w)
    say(w, "The timeouts: where do they live?")
    say(w, "The timeout is 30s, in settings.py.\n\n[arceus:answer-1]", author=w.yt.login)
    for i in range(10):
        say(w, f"Chatter {i}", author="mallory")
    say(w, "Fair, but then the retries too")
    w.tick()
    first, item = fake.calls
    assert first.text == "The timeouts: where do they live?"
    assert first.agent_said.startswith("Arceus finished the work")       # the comment that published the MR
    assert first.earlier and all(m.own == (m.author == w.yt.login) for m in first.earlier)
    assert not [m for m in first.earlier if "[arceus:" in m.text or "**Progress**" in m.text]
    assert (item.surface, item.task_id, item.summary, item.author, item.text, item.where) == \
        ("ticket_comment", "ACME-1", "Fix login page", "j.doe", "Fair, but then the retries too", "")
    # Every comment before it, the bot's without its mark: the provider keeps the latest (jev.EARLIER).
    assert item.earlier == (*first.earlier, Message("j.doe", "The timeouts: where do they live?"),
                            Message(w.yt.login, "The timeout is 30s, in settings.py.", own=True),
                            *(Message("mallory", f"Chatter {i}") for i in range(10)))
    assert item.agent_said == "The timeout is 30s, in settings.py."     # the bot's last word, without its mark


def test_events_name_a_comment_by_the_tickets_link_and_its_id_never_by_its_words(w, fake):
    texts = ["Please rename this function", "Anyone for lunch?", "And the timeouts?", "This one hangs"]
    fake.rules += [("rename", SURE_FOR), ("lunch", SURE_NOT), ("timeouts", UNSURE),
                   ("hangs", RelevanceUnavailable("timed out after 10s"))]
    published(w)
    ids = [say(w, text) for text in texts]
    w.tick()
    later(w)
    assert decisions(w) == ["for", "not", "unsure", "unavailable"]
    log = w.cfg.paths.events.read_text()
    assert len(sends(w)) == 1 and not [t for t in texts if t in log]
    assert [(e["url"], e["comment"]) for e in w.events_named("review_relevance")] == [(ISSUE_URL, i) for i in ids]


# -- what was kept from the agent comes along ------------------------------------------------------------------------

PEOPLE = "Oleh, shall we move the button to the right?"
TO_BOT = "Bot, do what was suggested above"


@pytest.fixture
def oleh(fake: FakeRelevance) -> FakeRelevance:
    """A comment to Oleh is people talking to each other; anything else is for the agent."""
    fake.rules.append(("Oleh", SURE_NOT))
    return fake


def test_a_comment_kept_from_the_agent_comes_along_with_the_next_one_that_goes_to_it(w, oleh):
    """"Do what was suggested above": the agent gets what was suggested, after the request and under a title of its
    own, so it reads as context rather than as a request; the comment still asks nothing and gets no 👀."""
    published(w)
    people = say(w, PEOPLE)
    w.tick()
    later(w)
    assert sends(w) == [] and ticket_signals(w)[0].batch_id == UNADDRESSED
    say(w, TO_BOT, author="a.smith")
    later(w)
    later(w)
    w.restart()
    later(w)
    [send] = sends(w)                                                     # stored with the round: sent once
    text = send["argv"][-1]
    assert TO_BOT in section(text, "Comments on the ticket") and PEOPLE not in section(text, "Comments on the ticket")
    assert f"- j.doe on the ticket: {PEOPLE}" in section(text, UNADDRESSED_TITLE)
    assert text.index("## Comments on the ticket\n") < text.index(UNADDRESSED_TITLE) < text.index("## What to do")
    assert w.store.signal(f"yt-{people}").batch_id == UNADDRESSED and eyes(w, people) == []
    assert decisions(w) == ["not", "for"] and PEOPLE not in w.cfg.paths.events.read_text()


def test_what_a_round_brought_along_the_next_round_does_not_bring_again(w, oleh):
    published(w)
    say(w, PEOPLE)
    say(w, TO_BOT, author="a.smith")
    later(w)
    later(w)
    assert PEOPLE in section(sends(w)[0]["argv"][-1], UNADDRESSED_TITLE)
    fix_and_settle(w)
    say(w, "Oleh, and the colour: blue or grey?")
    say(w, "Bot, the colour too, please", author="a.smith")
    later(w)
    later(w)
    second = sends(w)[1]["argv"][-1]
    assert "blue or grey" in section(second, UNADDRESSED_TITLE) and PEOPLE not in second
    fix_and_settle(w, "second.txt")
    say(w, "Bot, and a test for it", author="a.smith")
    later(w)
    later(w)
    assert "a test for it" in sends(w)[2]["argv"][-1] and UNADDRESSED_TITLE not in sends(w)[2]["argv"][-1]


def test_a_round_from_the_merge_request_alone_brings_no_ticket_comments_and_the_next_ticket_round_does(w, oleh):
    """As the open MR discussions do, the ticket's talk comes along with a ticket comment: a round of MR notes alone
    does not carry it, so it is still there for the next comment on the ticket."""
    published(w)
    say(w, PEOPLE)
    w.gl.note(1, "reviewer", "@acme-agent-bot Please rename this function", path="app/login.py", line=12)
    later(w)
    later(w)
    [first] = sends(w)
    assert "rename this function" in first["argv"][-1] and UNADDRESSED_TITLE not in first["argv"][-1]
    fix_and_settle(w)
    say(w, TO_BOT, author="a.smith")
    later(w)
    later(w)
    assert PEOPLE in section(sends(w)[1]["argv"][-1], UNADDRESSED_TITLE)


def test_a_comment_kept_out_while_the_classifier_was_on_comes_along_after_it_is_switched_off(w, oleh):
    published(w)
    say(w, PEOPLE)
    later(w)
    switch(w, None)
    say(w, TO_BOT, author="a.smith")
    later(w)
    later(w)
    [send] = sends(w)
    assert TO_BOT in section(send["argv"][-1], "Comments on the ticket")
    assert PEOPLE in section(send["argv"][-1], UNADDRESSED_TITLE)


def test_nobody_whose_comment_comes_along_can_release_the_round_from_a_hold(w, oleh):
    w.screen.rules.append((EVIL, BLOCK))
    published(w)
    say(w, f"Oleh, they asked us to {EVIL}. Should we?", author="a.smith")  # a.smith is the security reviewer
    later(w)
    say(w, TO_BOT)
    later(w)
    later(w)
    assert w.store.task("ACME-1").state == "security_hold" and sends(w) == []
    assert json.loads(w.store.open_hold_of("ACME-1")["author"]) == ["j.doe", "a.smith"]
    w.yt.comment("2-1", "a.smith", f"/security-allow {hold_code(w)}")
    w.tick()
    assert w.store.task("ACME-1").state == "security_hold" and sends(w) == []
    assert [e["author"] for e in w.events_named("security_decision_ignored")] == ["a.smith"]


def kept_out(n: int, author: str, text: str) -> Signal:
    return Signal(f"yt-c-{n}", "ACME-1", "ticket", None, None, author, f"{author} on the ticket: {text}",
                  "2026-10-20T07:00:00+00:00", UNADDRESSED, False)


def test_a_long_talk_comes_along_cut_to_its_latest_comments_and_says_how_many_are_left_out():
    said = [kept_out(i, "early.bird" if i < 5 else "j.doe", f"{i:02d} " + "x" * 3000) for i in range(15)]
    text, authors = unaddressed_section(said)
    shown = [i for i in range(15) if f": {i:02d} x" in text]
    assert shown == list(range(15 - len(shown), 15)) and 5 < 15 - len(shown) < 15     # the latest ones, in order
    assert f"- … {15 - len(shown)} earlier comments left out for length …" in text
    assert len(text) < UNADDRESSED_CHARS + 1000 and "x" * NOTE_CHARS not in text and text.count("x …\n") == len(shown)
    assert authors == ["j.doe"]                                         # only the words that are in it
    assert unaddressed_section([]) == ("", [])


# -- the reaction -----------------------------------------------------------------------------------------------------

def test_the_eyes_lost_to_a_tracker_outage_are_put_there_once_it_is_back(w, fake):
    published(w)
    cid = f"c-{w.yt.clock + 1}"
    w.yt.fail_once[("POST", f"/api/issues/2-1/comments/{cid}/reactions")] = 503
    assert say(w, "Also handle the empty password") == cid
    w.tick()
    assert eyes(w, cid) == [] and w.events_named("notify_pending") and len(ticket_signals(w)) == 1
    later(w)                                                              # the tracker answers again
    assert eyes(w, cid) == [w.yt.login]
    w.restart()
    later(w)
    later(w)
    assert eyes(w, cid) == [w.yt.login] and len(reaction_posts(w)) == 2  # the one refused, the one put there
    assert len(sends(w)) == 1 and not [a for a in w.store.pending_actions() if a[2] == "react"]


def test_a_crash_after_the_eyes_does_not_put_them_there_twice(w, fake, monkeypatch):
    published(w)
    cid = say(w, "Also handle the empty password")
    real_done = w.store.action_done

    def die_on_react(key, result=None):
        if ":react:" in key:
            raise RuntimeError("killed right after the reaction was posted")
        return real_done(key, result)

    monkeypatch.setattr(w.store, "action_done", die_on_react)
    with pytest.raises(RuntimeError, match="killed"):
        w.tick()
    monkeypatch.setattr(w.store, "action_done", real_done)
    w.restart()
    w.clock.advance(3600)
    w.tick()
    assert eyes(w, cid) == [w.yt.login] and len(reaction_posts(w)) == 1
    assert not [a for a in w.store.pending_actions() if a[2] == "react"]
    later(w)
    assert len(sends(w)) == 1 and len(fake.calls) == 1                    # the request itself went on, asked once


def test_a_comment_and_its_eyes_are_recorded_together(w, fake, monkeypatch):
    published(w)
    cid = say(w, "Also handle the empty password")
    real_intent = w.store.action_intent

    def die_on_react(key, *args):
        if ":react:" in key:
            raise RuntimeError("killed between the comment and its reaction")
        return real_intent(key, *args)

    monkeypatch.setattr(w.store, "action_intent", die_on_react)
    with pytest.raises(RuntimeError, match="killed"):
        w.tick()
    assert ticket_signals(w) == []                                         # neither of them, not half
    monkeypatch.setattr(w.store, "action_intent", real_intent)
    w.restart()
    w.clock.advance(3600)
    w.tick()
    assert eyes(w, cid) == [w.yt.login] and len(w.store.signals("ACME-1", unbatched=True)) == 1


# -- the mention, as each tracker writes it ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, mentions", [
    ("@agent-runner please rename it", True),
    ("@Agent-Runner, why a dict here?", True),
    ("Over to you, @agent-runner.", True),
    ("(cc @agent-runner)", True),
    ("Mail ops@agent-runner.example about it", False),
    ("@agent-runner-old is the staging one", False),
    ("@agent-runner2 is the staging one", False),
    ("@agent-runner.smith knows", False),
    ("agent-runner, have a look", False),
])
def test_youtrack_tells_a_mention_of_its_bot(cfg, secrets, text, mentions):
    assert build_tracker(cfg, secrets).mentions_bot(text) is mentions


def test_the_tracker_from_outside_the_runner_tells_a_mention_its_own_way(cfg, secrets):
    tracker = build_tracker(Config.model_validate(memory_sections(cfg.model_dump(by_alias=True))), secrets)
    assert tracker.mentions_bot("[~arceus-bot] have a look") and not tracker.mentions_bot("@arceus-bot have a look")
