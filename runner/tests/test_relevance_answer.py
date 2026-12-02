"""The answer to the agent's question, read by the relevance classifier: a reply it is sure is not the answer is
recorded once and passed over, the first one it does not rule out is the answer and gets the bot's 👀, a reply that
mentions the bot or has only files is the answer without asking, and a classifier that gives no answer leaves the
first reply the answer, as with it off."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from arceus_runner.relevance import HEALTH, UNADDRESSED, RelevanceUnavailable
from arceus_runner.review import UNADDRESSED_TITLE
from arceus_runner.screening import Verdict

from .fakes import FakeRelevance
from .harness import NOW, World, take
from .test_delivery import EMPTY_DIFF_WHY, occupy, release
from .test_relevance_ticket import (
    ISSUE_URL,
    PNG,
    SURE_FOR,
    SURE_NOT,
    UNSURE,
    decisions,
    edit,
    eyes,
    reaction_posts,
    say,
    section,
    switch,
)
from .test_review import asked_a_question, fix_and_settle, later, sends
from .test_security import BLOCK, EVIL, hold_code

QUESTION = "Postgres or SQLite?"
CHATTER = "Vlad, have a look at the agent's question"
REPLY = "Postgres, please"
MAYBE = "Hmm, Postgres I guess?"


@pytest.fixture
def fake() -> FakeRelevance:
    f = FakeRelevance(SURE_FOR)
    f.rules.append(("have a look", SURE_NOT))
    return f


@pytest.fixture
def w(tmp_path, secrets, fake):
    with World(tmp_path, secrets, relevance=fake) as world:
        yield world


def asked(w: World, n: int = 1) -> None:
    """ACME-n taken, and the agent asks QUESTION on its ticket: the task waits for the answer."""
    take(w, n)
    w.set_engine(lambda s: s["tasks"][f"ACME-{n}"].update(
        state="needs_input", attempt_live=False, question={"id": f"q-{n}", "text": QUESTION, "options": []}))
    w.tick()
    assert w.store.task(f"ACME-{n}").state == "needs_input"


def no_change(w: World) -> None:
    """The agent's first attempt changed nothing and said so: its conclusion waits for a person's decision."""
    take(w)
    w.settle("ACME-1", "failed", review="debt", state_reason="debt",
             outcome={"result": "succeeded_no_change", "summary": "The endpoint already exists."})
    w.set_engine(lambda s: s["tasks"]["ACME-1"]["receipt"].update(review_why=EMPTY_DIFF_WHY,
                                                                   codex={"status": "unreviewed"}))
    w.tick()
    assert w.store.task("ACME-1").no_change_asked


def answered(w: World) -> str:
    """What the agent was sent as the answer: the last follow-up's text."""
    return sends(w)[-1]["argv"][-1]


def the_answer(text: str) -> str:
    """The answer as its author wrote it: the text before the sections that came along with it."""
    return text.split("\n\n## ", 1)[0]


def came_along(text: str) -> str:
    """The replies the classifier ruled out that went with the answer, as the agent got them."""
    return section(text, UNADDRESSED_TITLE)


def signal_batch(w: World, cid: str) -> str | None:
    return w.store.signal(f"yt-{cid}").batch_id


def pending_reactions(w: World) -> list:
    return [a for a in w.store.pending_actions() if a[2] == "react"]


def kept_answers(w: World, task_id: str = "ACME-1") -> int:
    """How many answers to the task's questions the runner kept (Questions._answer)."""
    return w.store.count_actions(f"{task_id}:answer-of:")


# -- off --------------------------------------------------------------------------------------------------------------

def test_with_the_classifier_off_the_first_reply_is_the_answer_as_before_and_gets_no_reaction(w, fake):
    asked(w)
    switch(w, None)
    chatter = say(w, CHATTER)
    say(w, REPLY)
    w.tick()
    [send] = sends(w)
    assert send["argv"][-1] == CHATTER and send["argv"][send["argv"].index("--answers") + 1] == "q-1"
    assert w.store.task("ACME-1").state == "dispatched" and signal_batch(w, chatter) == "answer"
    assert fake.calls == [] and w.yt.reactions == {} and reaction_posts(w) == []
    assert not w.events_named("review_relevance") and HEALTH not in w.runner.health
    assert kept_answers(w) == 0                                         # nothing of it is kept, as before


# -- what the classifier says -----------------------------------------------------------------------------------------

def test_people_talking_to_each_other_are_passed_over_and_the_real_answer_goes_with_the_bots_eyes(w, fake):
    asked(w)
    chatter = say(w, CHATTER)
    w.tick()
    w.tick()
    w.restart()
    w.tick()
    assert sends(w) == [] and w.store.task("ACME-1").state == "needs_input"
    assert len(fake.calls) == 1 and signal_batch(w, chatter) == UNADDRESSED          # recorded: never asked again
    reply = say(w, REPLY)
    w.tick()
    [send] = sends(w)
    assert the_answer(send["argv"][-1]) == REPLY and send["argv"][send["argv"].index("--answers") + 1] == "q-1"
    assert CHATTER in came_along(send["argv"][-1])                    # passed over, it comes along as context
    assert w.store.task("ACME-1").state == "dispatched" and "agent-needs-input" not in w.yt.issue_tags["2-1"]
    assert eyes(w, reply) == [w.yt.login] and eyes(w, chatter) == [] and not pending_reactions(w)
    assert fake.texts() == [CHATTER, REPLY] and decisions(w) == ["not", "for"]
    assert signal_batch(w, reply) == "answer" and signal_batch(w, chatter) == UNADDRESSED
    w.tick()
    assert w.runner.health[HEALTH] == "ok"


def test_with_only_people_talking_the_question_keeps_its_reminder_and_its_deadline(w, fake):
    asked(w)
    say(w, CHATTER)
    w.tick()
    assert w.store.task("ACME-1").state == "needs_input" and sends(w) == []
    w.now = NOW + timedelta(hours=25)
    w.tick()
    w.tick()
    [reminder] = [t for t in w.bot_comments() if "[arceus:reminder:q-1]" in t]
    assert "still waiting for an answer" in reminder and w.store.task("ACME-1").state == "needs_input"
    w.now = NOW + timedelta(days=6)
    w.tick()
    task = w.store.task("ACME-1")
    assert task.state == "failed" and task.reason.startswith("no answer to the agent's question")
    assert sends(w) == [] and len(fake.calls) == 1


def test_a_reply_the_classifier_is_not_sure_about_is_the_answer_with_the_eyes(w, fake):
    fake.probability = UNSURE
    asked(w)
    reply = say(w, "Hmm, Postgres I guess?")
    w.tick()
    assert answered(w) == "Hmm, Postgres I guess?" and eyes(w, reply) == [w.yt.login]
    [e] = w.events_named("review_relevance")
    assert e["decision"] == "unsure" and e["probability"] == UNSURE


def test_a_classifier_that_does_not_answer_leaves_the_first_reply_the_answer_without_the_eyes(w, fake):
    asked(w)
    fake.rules.insert(0, ("", RelevanceUnavailable("timed out after 10s")))
    chatter = say(w, CHATTER)
    say(w, REPLY)
    w.tick()
    assert answered(w) == CHATTER and len(fake.calls) == 1
    assert w.store.task("ACME-1").state == "dispatched" and w.yt.reactions == {} and not pending_reactions(w)
    assert signal_batch(w, chatter) == "answer"
    w.tick()
    assert HEALTH not in w.runner.health                              # one call without an answer is no news
    [e] = w.events_named("review_relevance")
    assert e["decision"] == "unavailable" and e["error"] == "timed out after 10s" and "probability" not in e


def test_after_a_classifier_that_did_not_answer_no_other_reply_is_asked_about_in_that_tick(w, fake):
    asked(w, 1)
    asked(w, 2)
    fake.rules.insert(0, ("", RelevanceUnavailable("timed out after 10s")))
    say(w, REPLY)
    w.yt.comment("2-2", "j.doe", "SQLite")
    w.set_engine(lambda s: s["next_rc"].update({"worker-send": 6}))   # ACME-1's answer finds the engine busy
    w.tick()
    assert len(fake.calls) == 1 and fake.calls[0].task_id == "ACME-1"
    assert w.store.task("ACME-1").state == "needs_input" and w.events_named("send_busy")
    assert w.store.task("ACME-2").state == "dispatched" and answered(w) == "SQLite"
    w.tick()                                                          # ACME-2 works: ACME-1's answer waits for it
    assert len(fake.calls) == 1 and w.store.task("ACME-1").state == "needs_input"


# -- what is the answer without asking --------------------------------------------------------------------------------

def test_a_reply_that_mentions_the_bot_is_the_answer_without_asking_the_classifier(w, fake):
    fake.probability = SURE_NOT
    asked(w)
    reply = say(w, "@Agent-Runner Postgres, please")
    w.tick()
    assert answered(w) == "@Agent-Runner Postgres, please" and eyes(w, reply) == [w.yt.login]
    assert fake.calls == [] and not w.events_named("review_relevance")


def test_a_reply_with_only_files_is_the_answer_without_asking_the_classifier(w, fake):
    fake.probability = SURE_NOT
    asked(w)
    reply = say(w, "")
    w.yt.attach("2-1", "j.doe", "schema.png", PNG, reply, mime="image/png")
    w.tick()
    assert "j.doe answered with files only." in answered(w) and "schema.png" in answered(w)
    assert eyes(w, reply) == [w.yt.login] and fake.calls == []


def test_a_reply_written_before_the_classifier_was_switched_on_is_the_answer_as_before(tmp_path, secrets):
    fake = FakeRelevance(SURE_NOT)
    with World(tmp_path, secrets) as w:
        asked(w)
        say(w, CHATTER)                                                  # the runner did not read it yet
        w.now += timedelta(minutes=1)
        switch(w, fake)
        w.tick()
        assert answered(w) == CHATTER and fake.calls == [] and w.yt.reactions == {}


def test_a_reply_passed_over_stays_passed_over_after_the_classifier_is_switched_off_and_on_again(w, fake):
    asked(w)
    chatter = say(w, CHATTER)
    w.tick()
    assert signal_batch(w, chatter) == UNADDRESSED and sends(w) == []
    switch(w, None)
    w.now += timedelta(minutes=1)
    switch(w, fake)                                                      # switched on again: a later cutoff
    reply = say(w, REPLY)
    w.tick()
    later(w)
    [send] = sends(w)
    assert the_answer(send["argv"][-1]) == REPLY and CHATTER in came_along(send["argv"][-1])
    assert fake.texts() == [CHATTER, REPLY] and eyes(w, reply) == [w.yt.login] and eyes(w, chatter) == []
    assert signal_batch(w, chatter) == UNADDRESSED and signal_batch(w, reply) == "answer"


def test_the_runners_own_comments_the_ones_of_people_off_the_list_and_security_decisions_are_not_asked_about(w, fake):
    asked(w)
    say(w, "Postgres is better", author="mallory")
    say(w, "Noted.\n\n[arceus:note]", author=w.yt.login)
    say(w, "/security-allow 0123456789ab")
    w.tick()
    w.tick()
    assert fake.calls == [] and sends(w) == [] and w.store.task("ACME-1").state == "needs_input"


# -- asked about once -------------------------------------------------------------------------------------------------

def test_the_classifier_is_not_asked_while_another_task_holds_the_workspace(w, fake):
    asked(w)
    occupy(w)
    say(w, CHATTER)
    reply = say(w, REPLY)
    for _ in range(3):
        w.tick()
    assert fake.calls == [] and sends(w) == [] and w.store.task("ACME-1").state == "needs_input"
    assert not w.events_named("review_relevance") and w.yt.reactions == {}
    release(w)
    w.tick()
    w.tick()
    [send] = sends(w)
    assert the_answer(send["argv"][-1]) == REPLY and fake.texts() == [CHATTER, REPLY] and eyes(w, reply) == [w.yt.login]
    assert CHATTER in came_along(send["argv"][-1])


def test_the_classifier_is_not_asked_again_while_the_engine_is_busy_and_the_answer_goes_once_it_can(w, fake):
    asked(w)
    chatter = say(w, CHATTER)
    reply = say(w, REPLY)
    w.set_engine(lambda s: s["next_rc"].update({"worker-send": 6}))
    w.tick()
    assert len(sends(w)) == 1 and w.events_named("send_busy") and w.store.task("ACME-1").state == "needs_input"
    assert eyes(w, reply) == [] and not pending_reactions(w)          # the 👀 comes with the answer taken
    w.tick()
    assert len(sends(w)) == 2 and the_answer(answered(w)) == REPLY and w.store.task("ACME-1").state == "dispatched"
    assert CHATTER in came_along(answered(w)) and sends(w)[0]["argv"][-1] == answered(w)  # the same text again
    assert fake.texts() == [CHATTER, REPLY] and eyes(w, reply) == [w.yt.login] and eyes(w, chatter) == []


# -- the answer taken is kept until the engine has it -----------------------------------------------------------------

def message_ids(w: World) -> list[str]:
    return [s["argv"][s["argv"].index("--message-id") + 1] for s in sends(w)]


def die(*args, **kwargs):
    raise RuntimeError("killed after the engine took the answer, before the runner recorded it")


@pytest.mark.parametrize("on", [True, False])
def test_an_answer_the_engine_took_before_a_crash_is_still_the_answer_after_the_restart(tmp_path, secrets,
                                                                                        monkeypatch, on):
    """Sent again under the same message id, which the engine takes as the one it has, whatever the classifier would
    say of the reply now: the same reply does not always get the same number. With the classifier off, as before."""
    fake = FakeRelevance(UNSURE)
    with World(tmp_path, secrets, relevance=fake if on else None) as w:
        asked(w)
        reply = say(w, MAYBE)
        monkeypatch.setattr(w.runner.delivery, "_after_send", die)
        with pytest.raises(RuntimeError, match="killed"):
            w.tick()
        assert len(sends(w)) == 1 and w.store.task("ACME-1").state == "needs_input"
        fake.probability = SURE_NOT                                     # the same reply, a lower number this time
        w.restart()
        w.tick()
        w.tick()
        assert w.store.task("ACME-1").state == "dispatched" and signal_batch(w, reply) == "answer"
        assert len(message_ids(w)) == 2 and len(set(message_ids(w))) == 1 and answered(w) == MAYBE
        assert len(fake.calls) == (1 if on else 0) and decisions(w) == (["unsure"] if on else [])
        assert eyes(w, reply) == ([w.yt.login] if on else []) and not pending_reactions(w)
        assert kept_answers(w) == (1 if on else 0)


def test_an_answer_taken_as_with_the_classifier_off_and_held_by_the_screen_goes_once_released(w, fake):
    """The classifier gave no answer, so the reply went as with it off; the security screen held it. Released, it
    goes as it is, whatever the classifier says of it by then, and without the 👀, as with the classifier off."""
    asked(w)
    fake.rules.insert(0, (MAYBE, RelevanceUnavailable("HTTP 529: overloaded")))
    w.screen.rules.append((MAYBE, Verdict("review", ("personal_data",), "Names a person.", "fake-model")))
    reply = say(w, MAYBE)
    w.tick()
    assert w.store.task("ACME-1").state == "security_hold" and sends(w) == [] and decisions(w) == ["unavailable"]
    fake.rules[0] = (MAYBE, SURE_NOT)                                   # it answers again: "not the answer"
    w.yt.comment("2-1", "a.smith", f"/security-allow {hold_code(w)}")
    w.tick()
    w.tick()
    w.restart()
    w.tick()
    assert answered(w) == MAYBE and len(sends(w)) == 1 and w.store.task("ACME-1").state == "dispatched"
    assert decisions(w) == ["unavailable"] and signal_batch(w, reply) == "answer" and eyes(w, reply) == []


def test_an_answer_taken_as_with_the_classifier_off_stays_the_answer_while_the_engine_is_busy(w, fake):
    asked(w)
    fake.rules.insert(0, ("", RelevanceUnavailable("HTTP 529: overloaded")))
    chatter = say(w, CHATTER)
    say(w, REPLY)
    w.set_engine(lambda s: s["next_rc"].update({"worker-send": 6}))
    w.tick()
    assert w.store.task("ACME-1").state == "needs_input" and w.events_named("send_busy")
    fake.rules.pop(0)                                                   # it answers again: CHATTER is "not"
    w.tick()
    assert answered(w) == CHATTER and w.store.task("ACME-1").state == "dispatched"
    assert decisions(w) == ["unavailable"] and len(fake.calls) == 1 and eyes(w, chatter) == []


def test_a_kept_answer_deleted_before_the_engine_took_it_leaves_the_answer_to_be_chosen_again(w, fake):
    asked(w)
    first = say(w, REPLY)
    w.set_engine(lambda s: s["next_rc"].update({"worker-send": 6}))
    w.tick()
    assert kept_answers(w) == 1 and w.store.task("ACME-1").state == "needs_input"
    next(c for c in w.yt.comments["2-1"] if c["id"] == first)["deleted"] = True
    w.tick()
    assert len(sends(w)) == 1                                           # nothing is the answer now
    second = say(w, "SQLite after all")
    w.tick()
    assert answered(w) == "SQLite after all" and w.store.task("ACME-1").state == "dispatched"
    assert fake.texts() == [REPLY, "SQLite after all"] and eyes(w, second) == [w.yt.login] and eyes(w, first) == []


# -- the reaction -----------------------------------------------------------------------------------------------------

def test_the_eyes_lost_to_a_tracker_outage_are_put_there_once_it_is_back(w, fake):
    asked(w)
    cid = f"c-{w.yt.clock + 1}"
    w.yt.fail_once[("POST", f"/api/issues/2-1/comments/{cid}/reactions")] = 503
    assert say(w, REPLY) == cid
    w.tick()
    assert answered(w) == REPLY and w.store.task("ACME-1").state == "dispatched"
    assert eyes(w, cid) == [] and w.events_named("notify_pending") and pending_reactions(w)
    w.tick()                                                              # the tracker answers again
    assert eyes(w, cid) == [w.yt.login]
    w.restart()
    w.tick()
    w.tick()
    assert eyes(w, cid) == [w.yt.login] and len(reaction_posts(w)) == 2  # the one refused, the one put there
    assert len(sends(w)) == 1 and len(fake.calls) == 1 and not pending_reactions(w)


def test_a_crash_after_the_eyes_does_not_put_them_there_twice(w, fake, monkeypatch):
    asked(w)
    cid = say(w, REPLY)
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
    w.tick()
    w.tick()
    assert eyes(w, cid) == [w.yt.login] and len(reaction_posts(w)) == 1 and not pending_reactions(w)
    assert len(sends(w)) == 1 and len(fake.calls) == 1 and signal_batch(w, cid) == "answer"


def test_the_answer_used_and_its_eyes_are_recorded_together(w, fake, monkeypatch):
    asked(w)
    cid = say(w, REPLY)
    real_intent = w.store.action_intent

    def die_on_react(key, *args):
        if ":react:" in key:
            raise RuntimeError("killed between the answer used and its reaction")
        return real_intent(key, *args)

    monkeypatch.setattr(w.store, "action_intent", die_on_react)
    with pytest.raises(RuntimeError, match="killed"):
        w.tick()
    assert w.store.signal(f"yt-{cid}") is None and not pending_reactions(w)   # neither of them, not half
    assert len(sends(w)) == 1


# -- what was passed over goes with the answer ------------------------------------------------------------------------

def test_the_replies_people_worked_the_answer_out_in_go_with_it_as_context(w, fake):
    """"Go with what we agreed above": the agent gets what was agreed, after the answer and under a title of its own;
    the reply stays passed over and gets no 👀."""
    fake.rules.append(("Oleh", SURE_NOT))
    asked(w)
    talk = say(w, "Oleh, what limit did the client agree on? I think it was 2048")
    w.tick()
    assert sends(w) == [] and signal_batch(w, talk) == UNADDRESSED
    reply = say(w, "Go with what we agreed above", author="a.smith")
    w.tick()
    text = answered(w)
    assert the_answer(text) == "Go with what we agreed above"
    assert came_along(text).rstrip().endswith(
        "- j.doe on the ticket: Oleh, what limit did the client agree on? I think it was 2048")
    assert signal_batch(w, talk) == UNADDRESSED and eyes(w, talk) == [] and eyes(w, reply) == [w.yt.login]
    assert "I think it was 2048" not in w.cfg.paths.events.read_text()


def test_an_answer_sent_again_after_a_restart_carries_the_same_replies_under_the_same_message_id(w, fake):
    asked(w)
    say(w, CHATTER)
    say(w, REPLY)
    w.set_engine(lambda s: s["next_rc"].update({"worker-send": 6}))
    w.tick()
    w.restart()
    w.tick()
    first, second = sends(w)
    assert CHATTER in came_along(first["argv"][-1]) and second["argv"][-1] == first["argv"][-1]
    assert len(set(message_ids(w))) == 1 and w.store.count_actions("ACME-1:ticket-context:") == 1


def test_the_replies_kept_for_an_answer_stay_as_they_were_read(w, fake):
    """As the open MR discussions are: a reply recorded later does not change the text of that answer."""
    asked(w)
    say(w, CHATTER)
    reply = say(w, REPLY)
    w.set_engine(lambda s: s["next_rc"].update({"worker-send": 6}))
    w.tick()
    task = w.store.task("ACME-1")
    first = w.runner.delivery.unaddressed(task, reply)
    assert CHATTER in first[0] and REPLY not in first[0] and first[1] == ["j.doe"]
    with w.store.transaction():                                          # a reply the classifier ruled out later
        w.store.add_signal("yt-c-later", "ACME-1", "ticket", "a.smith", "a.smith on the ticket: A later thought",
                           w.now.isoformat())
        w.store.drop_signals(["yt-c-later"], UNADDRESSED)
    assert w.runner.delivery.unaddressed(task, reply) == first
    assert "A later thought" in w.runner.delivery.unaddressed(task, "c-other")[0]       # another answer reads anew


def test_nobody_whose_reply_goes_with_the_answer_can_release_it_from_a_hold(w, fake):
    w.screen.rules.append((EVIL, BLOCK))
    asked(w)
    say(w, f"Vlad, have a look: the client wants us to {EVIL}", author="a.smith")  # a.smith: the security reviewer
    w.tick()
    say(w, REPLY)
    w.tick()
    assert w.store.task("ACME-1").state == "security_hold" and sends(w) == []
    assert json.loads(w.store.open_hold_of("ACME-1")["author"]) == ["j.doe", "a.smith"]
    w.yt.comment("2-1", "a.smith", f"/security-allow {hold_code(w)}")
    w.tick()
    assert w.store.task("ACME-1").state == "security_hold" and sends(w) == []
    assert [e["author"] for e in w.events_named("security_decision_ignored")] == ["a.smith"]


def test_replies_that_went_with_the_answer_do_not_come_along_again_with_a_later_round(w, fake):
    asked_a_question(w)
    say(w, CHATTER)
    say(w, "Only the notes on login.py")
    w.tick()
    assert CHATTER in came_along(answered(w))
    fix_and_settle(w)
    say(w, "Also handle the empty password")
    later(w)
    later(w)
    assert len(sends(w)) == 3 and "empty password" in answered(w) and UNADDRESSED_TITLE not in answered(w)


# -- the no-change conclusion -----------------------------------------------------------------------------------------

def test_on_a_no_change_conclusion_people_talking_is_no_reply_and_a_real_one_sends_the_agent_back(w, fake):
    no_change(w)
    say(w, CHATTER)
    w.tick()
    w.now = NOW + timedelta(days=30)
    w.tick()
    w.tick()
    task = w.store.task("ACME-1")
    assert task.state == "needs_input" and "agent-failed" not in w.yt.issue_tags["2-1"] and sends(w) == []
    [reminder] = [t for t in w.bot_comments() if "[arceus:reminder:" in t]
    assert "close the ticket if you agree" in reminder
    reply = say(w, "It exists, but it must also report the DB status.")
    w.tick()
    assert the_answer(answered(w)).endswith("must also report the DB status.")
    assert CHATTER in came_along(answered(w)) and w.store.task("ACME-1").state == "dispatched"
    assert fake.texts() == [CHATTER, "It exists, but it must also report the DB status."]
    assert eyes(w, reply) == [w.yt.login]


# -- what the classifier reads ----------------------------------------------------------------------------------------

def test_the_classifier_reads_a_reply_with_the_question_as_what_the_agent_last_said(w, fake):
    asked(w)
    say(w, CHATTER, author="a.smith")
    say(w, REPLY)
    w.tick()
    first, item = fake.calls
    assert (item.surface, item.task_id, item.summary, item.author, item.text, item.where) == \
        ("answer", "ACME-1", "Fix login page", "j.doe", REPLY, "")
    assert QUESTION in item.agent_said and "[arceus:" not in item.agent_said
    assert first.agent_said == item.agent_said and first.earlier[-1].own and first.earlier[-1].text == item.agent_said
    assert item.earlier[-1].author == "a.smith" and item.earlier[-1].text == CHATTER and not item.earlier[-1].own
    assert not [m for m in item.earlier if "[arceus:" in m.text or "**Progress**" in m.text]


def test_a_reply_after_a_reminder_is_read_against_the_question_not_the_reminder(w, fake):
    asked(w)
    w.now = NOW + timedelta(hours=25)
    w.tick()
    assert any("[arceus:reminder:q-1]" in t for t in w.bot_comments())
    say(w, REPLY)
    w.tick()
    [item] = fake.calls
    assert QUESTION in item.agent_said and "still waiting" not in item.agent_said and "[arceus:" not in item.agent_said
    assert item.earlier[-1].own and "still waiting for an answer" in item.earlier[-1].text


def test_a_reply_to_a_question_posted_in_parts_is_read_against_every_part(w, fake):
    long = "\n".join(["Which store should keep the sessions?",
                      *(f"Option detail {i}: " + "x" * 100 for i in range(150)),
                      "So: Postgres or SQLite?"])
    take(w)
    w.set_engine(lambda s: s["tasks"]["ACME-1"].update(
        state="needs_input", attempt_live=False, question={"id": "q-1", "text": long, "options": []}))
    w.tick()
    assert sum("**Part " in t for t in w.bot_comments()) == 2
    say(w, REPLY)
    w.tick()
    [item] = fake.calls
    said = item.agent_said
    assert said.index("**Part 1 of 2**") < said.index("Which store should keep") < said.index("**Part 2 of 2**") \
        < said.index("So: Postgres or SQLite?")
    assert "Reply with a comment on this ticket." in said and "[arceus:" not in said
    assert answered(w) == REPLY


def test_events_name_a_reply_by_the_tickets_link_and_its_id_never_by_its_words(w, fake):
    texts = ["Anyone for lunch? have a look at the menu", "Hmm, Postgres I guess?"]
    fake.rules.append(("Postgres", UNSURE))
    asked(w)
    ids = [say(w, text) for text in texts]
    w.tick()
    assert decisions(w) == ["not", "unsure"] and the_answer(answered(w)) == texts[1]
    assert texts[0] in came_along(answered(w))                         # in the answer, never in the log
    events = w.events_named("review_relevance")
    assert [(e["surface"], e["url"], e["comment"]) for e in events] == [("answer", ISSUE_URL, i) for i in ids]
    log = w.cfg.paths.events.read_text()
    assert not [t for t in texts if t in log]


# -- a question in a review round: what was passed over never becomes a round later -----------------------------------

def test_people_talking_while_the_agent_waited_never_become_a_review_round_later(w, fake):
    asked_a_question(w)
    assert w.store.task("ACME-1").state == "needs_input" and len(sends(w)) == 1
    chatter = say(w, CHATTER)
    reply = say(w, "Only the notes on login.py")
    w.tick()
    assert len(sends(w)) == 2 and the_answer(answered(w)) == "Only the notes on login.py"
    assert CHATTER in came_along(answered(w))
    fix_and_settle(w)
    assert w.store.task("ACME-1").state == "code_review"
    later(w)
    later(w)
    assert len(sends(w)) == 2 and fake.texts() == [CHATTER, "Only the notes on login.py"]
    assert signal_batch(w, chatter) == UNADDRESSED and signal_batch(w, reply) == "answer"
    assert not w.store.has_pending_review() and eyes(w, chatter) == []


def test_a_reply_passed_over_and_edited_since_to_mention_the_bot_is_the_answer_and_never_a_round_later(w, fake):
    asked_a_question(w)
    cid = say(w, CHATTER)
    w.tick()
    assert signal_batch(w, cid) == UNADDRESSED and len(sends(w)) == 1
    edit(w, cid, "@agent-runner only the notes on login.py")
    w.tick()
    assert len(sends(w)) == 2 and answered(w) == "@agent-runner only the notes on login.py"
    assert eyes(w, cid) == [w.yt.login] and signal_batch(w, cid) == "answer"
    fix_and_settle(w)
    later(w)
    later(w)
    assert len(sends(w)) == 2 and len(fake.calls) == 1 and len(reaction_posts(w)) == 1
