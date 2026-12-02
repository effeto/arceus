"""TypeSafe's Jev as the relevance classifier: one noul question about a structured state, the probability and the
model that gave it, every failure "no answer" in the runner's own words, its key from secrets.env, and `check`."""

from __future__ import annotations

import dataclasses
import json
from datetime import timedelta
from pathlib import Path

import httpx
import pytest

from arceus_runner import checks, cli
from arceus_runner.checks import Check, run_online_checks
from arceus_runner.cli import EXIT_CHECK_FAILED, EXIT_OK, main
from arceus_runner.config import ConfigError, RelevanceConfig, load_config, load_secrets
from arceus_runner.events import EventLog
from arceus_runner.jev import (COMMENT_CHARS, EARLIER, EARLIER_CHARS, QUESTIONS, SAID_CHARS, SUMMARY_CHARS, Jev,
                               build_jev, check_jev, jev_client)
from arceus_runner.relevance import UNADDRESSED, Answer, Decision, Item, Message, Relevance, RelevanceUnavailable

from .conftest import FakeClock, example_raw
from .fakes import FakeGitLab, FakeJev, FakeYouTrack
from .harness import World, iso
from .test_config import write, write_secrets
from .test_review import published, later, sends

KEY = "ts-test-key-0001"
HOOK = "SLACK_WEBHOOK_URL=https://hooks.slack.com/services/T0ACME/B0ACME/XXXXsecretXXXX\n"
SYSTEMONE = "/v1/systemone"
WORDS = "Ann, the PRIVATE-PHRASE-7741 change is done, have a look"  # what a person wrote: never in a log

NOTE = Item("mr_note", "ACME-1", "Fix login page", "j.doe", "поправь, пожалуйста, обработку пустого списка",
            earlier=(Message("a.smith", "why is this here?"),
                     Message("acme-agent-bot", "It keeps the view thin.", own=True)),
            agent_said="It keeps the view thin.", where="acme-platform src/views.py:42")


@pytest.fixture
def keyed(secrets):
    return dataclasses.replace(secrets, relevance=KEY)


@pytest.fixture
def api() -> FakeJev:
    return FakeJev(key=KEY)


def jev_for(cfg, secrets, api, **relevance) -> Jev:
    if relevance:
        cfg = cfg.model_copy(update={"relevance": cfg.relevance.model_copy(update=relevance)})
    jev = build_jev(cfg, secrets, transport=httpx.MockTransport(api))
    jev.client.clock = FakeClock()
    jev.client.rng = lambda: 0.5  # no jitter: a pause is the backoff's start
    return jev


# -- what is asked ----------------------------------------------------------------------------------------------------

def test_a_comment_is_one_noul_question_about_a_structured_state(cfg, keyed, api):
    jev_for(cfg, keyed, api)(NOTE)
    [r] = api.requests
    assert (r.method, str(r.url), r.headers["authorization"]) == (
        "POST", "https://api.typesafe.ai/v1/systemone", f"Bearer {KEY}")
    [body] = api.asked()
    assert body["model"] == "jev-1.14.0"
    [question] = body["questions"].values()
    assert question == {"type": "noul", **QUESTIONS["mr_note"]} and set(question["criteria"]) == {"true", "false"}
    assert body["state"] == {
        "task": "Fix login page",
        "agent_accounts": ["agent-runner", "acme-agent-bot"],   # the tracker's bot and the code host's
        "where": "acme-platform src/views.py:42",
        "earlier": [{"from": "a.smith", "text": "why is this here?", "agent": False},
                    {"from": "acme-agent-bot", "text": "It keeps the view thin.", "agent": True}],
        "agent_said": "It keeps the view thin.",
        "comment": {"from": "j.doe", "text": "поправь, пожалуйста, обработку пустого списка"},
    }


def test_each_place_a_comment_is_read_gets_its_own_question(cfg, keyed, api):
    jev = jev_for(cfg, keyed, api)
    for surface in ("mr_note", "ticket_comment", "answer"):
        jev(Item(surface, "ACME-1", "Fix login page", "j.doe", "use PostgreSQL", agent_said="Which database?"))
    asked = [next(iter(b["questions"].values()))["instructions"] for b in api.asked()]
    assert len(set(asked)) == 3
    assert "merge request the agent opened" in asked[0]
    assert "wait in review" in asked[1]
    assert "answer to the agent's question" in asked[2] and "`agent_said`" in asked[2]
    assert all("Russian or Ukrainian" in a and "`agent_accounts`" in a for a in asked)


def test_whom_a_comment_is_addressed_to_is_worded_alike_in_every_place():
    """A comment to another person is not for the agent even when it is a question or asks to look, and one that
    also asks the agent is for it, in the same words wherever it is read; the MR and ticket instructions do not ask
    whether a comment is a question, which a question to anyone would answer yes."""
    to_someone_else = "Addressed to another person, by name or @mention, even if it is a question or asks to look; "
    also_the_agent = "if it also asks the agent (the bot, the agent, бот, агент), it is for the agent."
    for surface, question in QUESTIONS.items():
        assert question["criteria"]["false"].startswith(to_someone_else), surface
        assert question["criteria"]["true"].endswith(also_the_agent), surface
    assert not any("answer a question" in QUESTIONS[s]["instructions"] for s in ("mr_note", "ticket_comment"))


def test_what_a_comment_does_not_have_is_left_out_and_one_account_is_named_once(cfg, keyed, api):
    same = cfg.model_copy(update={"tracker": cfg.tracker.model_copy(update={"bot_user": "acme-agent-bot"})})
    jev_for(same, keyed, api)(Item("ticket_comment", "ACME-1", "Fix login page", "j.doe", "looks good"))
    assert api.asked()[0]["state"] == {"task": "Fix login page", "agent_accounts": ["acme-agent-bot"],
                                       "comment": {"from": "j.doe", "text": "looks good"}}


def test_long_texts_keep_their_start_and_end_and_only_the_latest_messages_go(cfg, keyed, api):
    earlier = tuple(Message(f"p{i}", f"m{i} " + "y" * 5000 + f" e{i}") for i in range(EARLIER + 5))
    item = Item("answer", "ACME-1", "S" * 1000, "j.doe", "START " + "x" * 50_000 + " END", earlier=earlier,
                agent_said="Q " + "z" * 9000 + " ?")
    jev_for(cfg, keyed, api)(item)
    [body] = api.asked()
    s = body["state"]
    text = s["comment"]["text"]
    assert text.startswith("START ") and text.endswith(" END") and "\n[…]\n" in text
    assert len(text) <= COMMENT_CHARS + 5
    assert [m["from"] for m in s["earlier"]] == [f"p{i}" for i in range(5, EARLIER + 5)]  # the latest ten
    assert all(m["text"].startswith(f"m{i} ") and m["text"].endswith(f" e{i}") and len(m["text"]) <= EARLIER_CHARS + 5
               for i, m in enumerate(s["earlier"], start=5))
    said = s["agent_said"]
    assert said.startswith("Q ") and said.endswith(" ?") and len(said) <= SAID_CHARS + 5
    assert len(s["task"]) <= SUMMARY_CHARS + 5
    assert len(json.dumps(body, ensure_ascii=False)) < 25_000  # far below one question's 32k tokens


# -- what comes back --------------------------------------------------------------------------------------------------

def test_the_answer_is_the_probability_and_the_version_that_gave_it(cfg, keyed, api):
    api.probability = 0.05
    jev = jev_for(cfg, keyed, api, model="jev-latest")
    assert jev(NOTE) == Answer(0.05, "jev-1.14.0")
    assert api.asked()[0]["model"] == "jev-latest"   # asked by the alias, answered by a version
    assert Relevance(jev.settings, jev).decide(NOTE) == Decision(False, 0.05, "jev-1.14.0")
    api.probability = 1
    assert jev(NOTE) == Answer(1.0, "jev-1.14.0")


@pytest.mark.parametrize("model", [None, 7, "jev 1.14", "x" * 101, "<script>"])
def test_a_model_name_that_is_not_one_stands_for_none(cfg, keyed, api, model):
    api.model = model
    jev = jev_for(cfg, keyed, api, model="jev-latest")
    assert jev(NOTE) == Answer(0.5, "")
    assert Relevance(jev.settings, jev).decide(NOTE).model == "jev-latest"


def test_a_number_outside_0_to_1_is_no_answer_with_the_model_that_gave_it(cfg, keyed, api):
    api.probability = 1.5
    jev = jev_for(cfg, keyed, api, model="jev-latest")
    assert Relevance(jev.settings, jev).decide(NOTE) == Decision(None, None, "jev-1.14.0", unavailable=True,
                                                                 error="not a probability: 1.5")


@pytest.mark.parametrize("failure, why", [
    (401, "HTTP 401: the API key was refused"),
    (403, "HTTP 403: the API key was refused"),
    (400, "HTTP 400: the request was refused"),
    (413, "HTTP 413: the request was refused"),
    (422, "HTTP 422: the request was refused"),
    (404, "HTTP 404: not found"),
    (429, "HTTP 429: too many requests"),
    (500, "HTTP 500: the service failed"),
    (529, "HTTP 529: overloaded"),
    (httpx.ReadTimeout("slow"), "no answer in 10s"),
    (httpx.ConnectTimeout("slow"), "no answer in 10s"),
    (httpx.ConnectError("[Errno 61] Connection refused"), "the connection failed"),
    (httpx.DecodingError("broken gzip"), "the answer could not be read"),
    (b"<html>Bad gateway</html>", "the answer is not JSON"),
    (b"[]", "the answer has no probability"),
    (b'{"model": "jev-1.14.0", "answers": {}}', "the answer has no probability"),
    (b'{"model": "jev-1.14.0", "answers": {"for_agent": {"noul": null}}}', "the answer has no probability"),
    (b'{"model": "jev-1.14.0", "answers": {"for_agent": {"noul": "0.9"}}}', "the probability is not a number"),
    (b'{"model": "jev-1.14.0", "answers": {"for_agent": {"noul": true}}}', "the probability is not a number"),
])
def test_every_failure_is_no_answer_in_the_runners_own_words(cfg, keyed, api, failure, why):
    if isinstance(failure, bytes):
        api.raw = failure
    else:
        api.fail[SYSTEMONE] = failure
    jev = jev_for(cfg, keyed, api)
    with pytest.raises(RelevanceUnavailable) as e:
        jev(NOTE)
    assert str(e.value) == why
    # Nothing of the service's error rides along, not even as the context of a traceback.
    assert e.value.__cause__ is None and (e.value.__context__ is None or e.value.__suppress_context__)
    d = Relevance(jev.settings, jev).decide(NOTE)
    assert (d.addressed, d.probability, d.unavailable) == (None, None, True)
    assert d.error in (why, f"paused for 60s more after {why}", f"paused for 600s more after {why}")


@pytest.mark.parametrize("failure, outage", [
    (529, True), (503, True), (500, True), (429, True), (401, True), (403, True),
    (httpx.ReadTimeout("slow"), True), (httpx.ConnectError("[Errno 61] Connection refused"), True),
    (400, False), (404, False), (413, False), (422, False), (httpx.DecodingError("broken gzip"), False),
    (b"<html>Bad gateway</html>", False), (b"[]", False),
    (b'{"model": "jev-1.14.0", "answers": {"for_agent": {"noul": "0.9"}}}', False),
])
def test_only_a_failure_of_the_whole_service_is_an_outage(cfg, keyed, api, failure, outage):
    """An outage leaves the rest of the tick unasked; a refusal or an unusable answer is that one comment's."""
    if isinstance(failure, bytes):
        api.raw = failure
    else:
        api.fail[SYSTEMONE] = failure
    jev = jev_for(cfg, keyed, api)
    with pytest.raises(RelevanceUnavailable) as e:
        jev(NOTE)
    assert e.value.outage is outage
    if outage:                                                          # and so is the pause after it
        with pytest.raises(RelevanceUnavailable, match="^paused for ") as e:
            jev(NOTE)
        assert e.value.outage is True


def test_a_comment_with_half_an_emoji_is_sent_with_it_replaced(cfg, keyed, api):
    """A tracker's JSON may escape half of an emoji on its own (`\\ud83d`), which Python keeps as it is and UTF-8
    cannot carry: left in, it would keep the request from being encoded at all, on every poll."""
    item = dataclasses.replace(NOTE, text="поправь \ud83d тут", author="j.doe\ud83d",
                               earlier=(Message("a.smith", "why \ude00?"),), agent_said="It \ud83d keeps",
                               where="acme-platform src/\ud83d.py:1")
    assert jev_for(cfg, keyed, api)(item) == Answer(0.5, "jev-1.14.0")
    [body] = api.asked()
    assert body["state"]["comment"] == {"from": "j.doe\ufffd", "text": "поправь \ufffd тут"}
    assert body["state"]["earlier"][0]["text"] == "why \ufffd?" and body["state"]["agent_said"] == "It \ufffd keeps"
    assert body["state"]["where"] == "acme-platform src/\ufffd.py:1"


def test_after_too_many_requests_nothing_is_sent_until_the_pause_ends(cfg, keyed, api):
    jev = jev_for(cfg, keyed, api)
    api.fail[SYSTEMONE] = 429
    with pytest.raises(RelevanceUnavailable, match="^HTTP 429: too many requests$"):
        jev(NOTE)
    del api.fail[SYSTEMONE]
    with pytest.raises(RelevanceUnavailable) as e:
        jev(NOTE)
    assert str(e.value) == "paused for 60s more after HTTP 429: too many requests"
    jev.client.clock.advance(30)
    with pytest.raises(RelevanceUnavailable) as e:
        jev(NOTE)
    assert str(e.value) == "paused for 30s more after HTTP 429: too many requests"  # still the cause, not the pause
    assert len(api.requests) == 1                     # the pause sends nothing
    jev.client.clock.advance(30)
    assert jev(NOTE) == Answer(0.5, "jev-1.14.0") and len(api.requests) == 2


def test_a_refused_key_pauses_the_classifier_for_ten_minutes(cfg, keyed, api):
    api.key = "another-key-0002"
    jev = jev_for(cfg, keyed, api)
    with pytest.raises(RelevanceUnavailable, match="^HTTP 401: the API key was refused$"):
        jev(NOTE)
    with pytest.raises(RelevanceUnavailable) as e:
        jev(NOTE)
    assert str(e.value) == "paused for 600s more after HTTP 401: the API key was refused"
    assert len(api.requests) == 1


def test_the_client_waits_no_longer_than_the_classifiers_timeout(cfg):
    quick = cfg.http.model_copy(update={"connect_timeout": timedelta(seconds=3)})
    t = jev_client(RelevanceConfig(timeout=timedelta(seconds=20)), KEY, quick)._client.timeout
    assert (t.read, t.connect) == (20, 3)
    c = jev_client(RelevanceConfig(timeout=timedelta(seconds=5)), KEY, cfg.http)
    assert (c._client.timeout.read, c._client.timeout.connect) == (5, 5)
    assert c.http.backoff == cfg.http.backoff and c.name == "jev"


def test_a_refusal_that_echoes_the_comment_puts_none_of_it_in_the_error(cfg, keyed, api):
    api.fail[SYSTEMONE] = 422
    jev = jev_for(cfg, keyed, api)
    item = dataclasses.replace(NOTE, text=WORDS)
    d = Relevance(jev.settings, jev).decide(item)
    assert d.error == "HTTP 422: the request was refused"
    assert "PRIVATE-PHRASE-7741" in json.dumps(api.asked())  # it was sent, and a 422 sends it back


# -- in the runner ----------------------------------------------------------------------------------------------------

@pytest.fixture
def w(tmp_path, keyed, api):
    """The runner in live mode with Jev, asked by the alias, over the fake API."""
    with World(tmp_path, keyed, settings={"relevance": {"provider": "jev", "model": "jev-latest"}}) as world:
        jev = build_jev(world.cfg, keyed, transport=httpx.MockTransport(api))
        jev.client.clock = world.clock
        world.relevance = Relevance(world.cfg.relevance, jev)
        world.restart()
        yield world
        jev.close()


def say(w: World, body: str) -> int:
    w.gl.note(1, "reviewer", body, created_at=iso(w.now + timedelta(seconds=1)))
    return w.gl._note


def test_a_note_jev_is_sure_is_not_for_the_agent_is_left_out_and_the_event_names_the_version(w, api):
    api.probability = 0.05
    published(w)
    say(w, "Ann, it is done, have a look")
    w.tick()
    later(w)
    assert w.runner.health["relevance.classifier"] == "ok"
    assert "jev-1.14.0 answers" in w.runner.health_detail["relevance.classifier"][1]
    w.restart()
    later(w)
    assert sends(w) == [] and len(api.asked()) == 1   # recorded: not asked again, after a restart either
    [sig] = w.store.signals_of_kind("ACME-1", "review")
    assert sig.batch_id == UNADDRESSED
    [e] = w.events_named("review_relevance")
    assert (e["decision"], e["probability"], e["model"]) == ("not", 0.05, "jev-1.14.0")
    assert KEY not in w.cfg.paths.events.read_text()


def test_a_refusal_that_echoes_the_comment_leaves_no_word_of_it_in_events_or_health(w, api):
    api.fail[SYSTEMONE] = 422
    published(w)
    say(w, WORDS)
    w.tick()
    for _ in range(3):                                      # refused on every poll: longer than service_down_after
        later(w)
    assert "PRIVATE-PHRASE-7741" in json.dumps(api.asked())  # sent, and echoed back by the 422
    [e, *_] = w.events_named("review_relevance")
    assert (e["decision"], e["error"]) == ("unavailable", "HTTP 422: the request was refused")
    assert w.runner.health["relevance.classifier"] == "warn"
    kept = [w.cfg.paths.events.read_text(), json.dumps(w.runner.health_detail), json.dumps(w.store.state("health"))]
    assert not any("PRIVATE-PHRASE-7741" in k for k in kept)
    assert "HTTP 422: the request was refused" in kept[1]


def test_a_note_with_half_an_emoji_is_classified_and_kept_with_it_replaced(w, api):
    """GitLab's JSON escapes it as `\\ud83d`, as YouTrack's does: the note reaches TypeSafe, and the runner records
    what TypeSafe said of it."""
    api.probability = 0.05
    published(w)
    say(w, "Ann, it is done \ud83d have a look")
    w.tick()
    later(w)
    [body] = api.asked()
    assert body["state"]["comment"]["text"] == "Ann, it is done \ufffd have a look"
    [sig] = w.store.signals_of_kind("ACME-1", "review")
    assert sig.batch_id == UNADDRESSED and "it is done \ufffd have" in sig.body
    assert [e["decision"] for e in w.events_named("review_relevance")] == ["not"]


# -- its key ----------------------------------------------------------------------------------------------------------

def with_secrets(tmp_path: Path, text: str, mode: str = "live", **relevance) -> Path:
    raw = example_raw()
    raw["mode"] = mode
    if relevance:
        raw["relevance"] = relevance
    raw["paths"] = {"secrets": str(write_secrets(tmp_path, text))}
    return write(tmp_path, raw)


def test_with_jev_and_no_key_the_secrets_load_without_one(tmp_path):
    """A missing key keeps the runner from nothing: it reads comments as with the classifier off (loop.run), while
    every other secret it needs is still required."""
    s = load_secrets(load_config(with_secrets(tmp_path, "YOUTRACK_TOKEN=a1\nGITLAB_TOKEN=g1\n" + HOOK,
                                              provider="jev")), environ={})
    assert (s.tracker, s.code_host, s.relevance) == ("a1", "g1", None)
    s = load_secrets(load_config(with_secrets(tmp_path, f"YOUTRACK_TOKEN=a1\nGITLAB_TOKEN=g1\nTYPESAFE_API_KEY={KEY}\n"
                                                        + HOOK, provider="jev", token_env="JEV_KEY")), environ={})
    assert s.relevance is None and KEY not in s.values()   # the variable relevance.token_env names, no other
    with pytest.raises(ConfigError) as e:
        load_secrets(load_config(with_secrets(tmp_path, "YOUTRACK_TOKEN=a1\n" + HOOK, provider="jev")), environ={})
    assert e.value.problems == [
        f"code_host.token_env: GITLAB_TOKEN is not set in {tmp_path / 'secrets.env'} or the environment"]


def test_the_key_is_read_from_secrets_env_and_never_reaches_the_event_log(tmp_path):
    cfg = load_config(with_secrets(tmp_path, f"YOUTRACK_TOKEN=a1\nGITLAB_TOKEN=g1\nTYPESAFE_API_KEY={KEY}\n" + HOOK,
                                   provider="jev"))
    s = load_secrets(cfg, environ={})
    assert s.relevance == KEY and KEY in s.values() and KEY not in repr(s)
    events = EventLog(tmp_path / "events.jsonl", "acme", redact=s.values())
    events.emit("service_paused", service="jev", reason=f"Authorization: Bearer {KEY}")
    events.close()
    assert KEY not in (tmp_path / "events.jsonl").read_text()


def test_in_observe_mode_jev_needs_no_key_and_none_is_read(tmp_path):
    """Only live work reads comments for the agent (loop.run builds the classifier only then)."""
    cfg = load_config(with_secrets(tmp_path, "YOUTRACK_TOKEN=a1\nGITLAB_TOKEN=g1\n" + HOOK, mode="observe",
                                   provider="jev"))
    assert (cfg.mode, cfg.relevance.provider) == ("observe", "jev")
    assert load_secrets(cfg, environ={}).relevance is None
    cfg = load_config(with_secrets(tmp_path, f"YOUTRACK_TOKEN=a1\nGITLAB_TOKEN=g1\nTYPESAFE_API_KEY={KEY}\n" + HOOK,
                                   mode="observe", provider="jev"))
    s = load_secrets(cfg, environ={})
    assert s.relevance is None and KEY not in s.values()


def test_with_the_classifier_off_no_key_is_asked_for_nor_read(tmp_path):
    assert load_secrets(load_config(with_secrets(tmp_path, "YOUTRACK_TOKEN=a1\nGITLAB_TOKEN=g1\n" + HOOK)),
                        environ={}).relevance is None
    s = load_secrets(load_config(with_secrets(tmp_path, f"YOUTRACK_TOKEN=a1\nGITLAB_TOKEN=g1\nTYPESAFE_API_KEY={KEY}\n"
                                                        + HOOK)), environ={})
    assert s.relevance is None and KEY not in s.values()


# -- arceus-runner check ----------------------------------------------------------------------------------------------

def check(cfg, secrets, api, **relevance) -> list[Check]:
    if relevance:
        cfg = cfg.model_copy(update={"relevance": cfg.relevance.model_copy(update=relevance)})
    jev = build_jev(cfg, secrets, transport=httpx.MockTransport(api))
    try:
        return check_jev(cfg, jev)
    finally:
        jev.close()


def unusable(why: str) -> list[Check]:
    return [Check("relevance.request", "fail", f"TypeSafe's answer cannot be used ({why}): no comment can be "
                                               "classified")]


def test_check_asks_one_question_about_an_invented_comment_with_the_configured_model(cfg, keyed, api):
    """TypeSafe's list of models names its aliases alone: only a question tells whether it takes a version. It is
    asked as the runner asks about a comment, about one nobody wrote."""
    assert check(cfg, keyed, api) == [Check("relevance.auth", "ok", "TYPESAFE_API_KEY accepted"),
                                      Check("relevance.model", "ok", "jev-1.14.0 answers")]
    [r] = api.requests
    assert (r.method, str(r.url), r.headers["authorization"]) == (
        "POST", "https://api.typesafe.ai/v1/systemone", f"Bearer {KEY}")
    [body] = api.asked()
    assert body["model"] == "jev-1.14.0"
    assert body["state"] == {"task": "Add a health check endpoint",
                             "agent_accounts": ["agent-runner", "acme-agent-bot"],
                             "comment": {"from": "a.person", "text": "LGTM"}}
    assert body["questions"] == {"for_agent": {"type": "noul", **QUESTIONS["ticket_comment"]}}


def test_check_names_the_version_an_alias_answers_as(cfg, keyed, api):
    assert check(cfg, keyed, api, model="jev-latest")[1] == Check("relevance.model", "ok",
                                                                  "jev-latest answers as jev-1.14.0")
    assert api.asked()[0]["model"] == "jev-latest"
    api.model = None  # an answer that names no model: the configured one answered
    assert check(cfg, keyed, api, model="jev-latest")[1] == Check("relevance.model", "ok", "jev-latest answers")


@pytest.mark.parametrize("model", ["jev-1.14.9", "jev-9.0.0", "jev-banana", "jev-lates"])
def test_check_fails_a_model_typesafe_does_not_know(cfg, keyed, api, model):
    """TypeSafe refuses a question with a model it does not know (HTTP 400, "Unknown model"), a version included."""
    assert check(cfg, keyed, api, model=model) == [
        Check("relevance.model", "fail", f"TypeSafe refused a question with model {model} (HTTP 400): no comment can "
                                         "be classified; check relevance.model, a version such as jev-1.14.0")]
    assert [b["model"] for b in api.asked()] == [model]


@pytest.mark.parametrize("status", [422, 404, 413])
def test_check_shows_a_refused_question_by_its_status_alone(cfg, keyed, api, status):
    """A 422 repeats the request: what TypeSafe says of a refusal is never shown, nor anything of what was asked."""
    api.fail[SYSTEMONE] = status
    [found] = check(cfg, keyed, api)
    assert found == Check("relevance.model", "fail", f"TypeSafe refused a question with model jev-1.14.0 (HTTP "
                                                     f"{status}): no comment can be classified; check relevance.model, "
                                                     "a version such as jev-1.14.0")
    assert not any(word in found.detail for word in ("LGTM", "health check", "Input should be valid", "error"))


@pytest.mark.parametrize("refused", ["key", 403])
def test_check_fails_a_refused_key_without_showing_it(cfg, keyed, api, refused):
    if refused == "key":
        api.key = "another-key-0002"
    else:
        api.fail[SYSTEMONE] = refused
    status = 401 if refused == "key" else refused
    assert check(cfg, keyed, api) == [Check("relevance.auth", "fail", f"TypeSafe refused the key in TYPESAFE_API_KEY "
                                                                      f"(HTTP {status}): no comment can be classified")]
    assert [r.url.path for r in api.requests] == [SYSTEMONE]


@pytest.mark.parametrize("failure, why", [
    (httpx.ConnectError("[Errno 8] nodename nor servname provided"),
     "jev: POST /v1/systemone: ConnectError: [Errno 8] nodename nor servname provided"),
    (httpx.ReadTimeout("slow"), "jev: POST /v1/systemone: timeout"),
    (429, "jev: POST /v1/systemone: HTTP 429"),
    (529, "jev: POST /v1/systemone: HTTP 529"),
    (503, "jev: POST /v1/systemone: HTTP 503"),
])
def test_check_fails_when_typesafe_cannot_be_reached(cfg, keyed, api, failure, why):
    api.fail[SYSTEMONE] = failure
    assert check(cfg, keyed, api) == [
        Check("relevance.reachable", "fail", f"{why}; the runner does not wait for it: until it answers, comments are "
                                             "read as with the classifier off")]


def test_check_on_a_paused_classifier_says_it_cannot_be_reached_and_sends_nothing(cfg, keyed, api):
    jev = jev_for(cfg, keyed, api)
    api.fail[SYSTEMONE] = 529
    with pytest.raises(RelevanceUnavailable):
        jev(NOTE)
    del api.fail[SYSTEMONE]
    [found] = check_jev(cfg, jev)
    assert found.name == "relevance.reachable" and found.status == "fail"
    assert found.detail.startswith("jev: paused for 60s more: POST /v1/systemone: HTTP 529;")
    assert len(api.requests) == 1


@pytest.mark.parametrize("answer, why", [
    (b"<html>Bad gateway</html>", "the answer is not JSON"),
    (b'{"model": "jev-1.14.0", "answers": {}}', "the answer has no probability"),
    (b'{"model": "jev-1.14.0", "answers": {"for_agent": {"noul": "0.9"}}}', "the probability is not a number"),
    (b'{"model": "jev-1.14.0", "answers": {"for_agent": {"noul": 1.5}}}', "not a probability: 1.5"),
    (b'{"model": "jev-1.14.0", "answers": {"for_agent": {"noul": NaN}}}', "not a probability: nan"),
    (httpx.DecodingError("broken gzip"), "the answer could not be read"),
])
def test_check_fails_an_answer_the_runner_cannot_use(cfg, keyed, api, answer, why):
    """What would leave every comment without an answer is a failure, not a key and a model taken."""
    if isinstance(answer, bytes):
        api.raw = answer
    else:
        api.fail[SYSTEMONE] = answer
    assert check(cfg, keyed, api) == unusable(why)


def online(monkeypatch, api: FakeJev) -> None:
    """The online checks talk to the fake tracker, code host and TypeSafe."""
    from arceus_runner import jev as jev_mod
    real_yt, real_gl, real_jev = checks.build_tracker, checks.build_code_host, jev_mod.build_jev
    monkeypatch.setattr(checks, "build_tracker", lambda c, s: real_yt(c, s, transport=httpx.MockTransport(
        FakeYouTrack(login="agent-runner"))))
    monkeypatch.setattr(checks, "build_code_host", lambda c, s: real_gl(c, s, transport=httpx.MockTransport(
        FakeGitLab())))
    monkeypatch.setattr(jev_mod, "build_jev", lambda c, s: real_jev(c, s, transport=httpx.MockTransport(api)))


def test_only_check_asks_typesafe_and_run_never_does(cfg, secrets, keyed, api, monkeypatch):
    online(monkeypatch, api)
    jev_on = {"relevance": cfg.relevance.model_copy(update={"provider": "jev"})}
    on, observing = cfg.model_copy(update={**jev_on, "mode": "live"}), cfg.model_copy(update=jev_on)

    def named(found: list[Check]) -> list[str]:
        return [c.name for c in found if c.name.startswith("relevance.")]

    assert named(run_online_checks(on, keyed)) == [] and api.requests == []  # what `run` checks before it starts
    assert named(run_online_checks(on, keyed, optional=True)) == ["relevance.auth", "relevance.model"]
    assert named(run_online_checks(cfg, keyed, optional=True)) == []  # off: nothing to ask
    # observe: nothing asks it, and no key was read for it (secrets without one)
    assert observing.mode == "observe" and secrets.relevance is None
    assert named(run_online_checks(observing, secrets, optional=True)) == []
    assert len(api.requests) == 1


def run_check(tmp_path: Path, capsys, secrets_text: str, *args: str) -> tuple[int, dict[str, dict]]:
    """`arceus-runner check` in live mode with `relevance.provider: jev`: its exit code and its checks by name."""
    rc = main(["--config", str(with_secrets(tmp_path, secrets_text, provider="jev")), "check", "--json", *args])
    return rc, {c["name"]: c for c in json.loads(capsys.readouterr().out)["checks"]}


@pytest.mark.parametrize("offline", [True, False])
def test_check_without_the_key_fails_on_it_and_shows_every_other_check(tmp_path, capsys, monkeypatch, api, offline):
    """The runner starts without it and only warns (Addressing.health); `check`, which an operator runs and which
    keeps nothing from starting, fails on it, offline too, goes on with the rest and asks TypeSafe nothing."""
    online(monkeypatch, api)
    monkeypatch.setattr(cli, "require_mode_ready", lambda c, p: None)  # the engine is not what this is about
    rc, found = run_check(tmp_path, capsys, "YOUTRACK_TOKEN=a1\nGITLAB_TOKEN=g1\n" + HOOK,
                          *(["--offline"] if offline else []))
    assert found["relevance.token_env"] == Check(
        "relevance.token_env", "fail", f"TYPESAFE_API_KEY is not set in {tmp_path / 'secrets.env'}: comments are "
                                       "read as with the classifier off; put the key there and restart the "
                                       "runner").as_dict()
    assert rc == EXIT_CHECK_FAILED and [n for n, c in found.items() if c["status"] == "fail"] == ["relevance.token_env"]
    assert {"config", "config.mode", "config.models", "config.secops"} <= found.keys()
    assert ("youtrack.project" in found) is (not offline) and ("slack.webhook" in found) is (not offline)
    assert [n for n in found if n.startswith("relevance.")] == ["relevance.token_env"] and api.requests == []


def test_check_in_observe_mode_looks_for_no_key(tmp_path, capsys):
    path = with_secrets(tmp_path, "YOUTRACK_TOKEN=a1\nGITLAB_TOKEN=g1\n" + HOOK, mode="observe", provider="jev")
    assert main(["--config", str(path), "check", "--offline"]) == EXIT_OK
    assert "relevance." not in capsys.readouterr().out


@pytest.mark.parametrize("offline", [True, False])
def test_check_with_the_key_asks_typesafe_online_only(tmp_path, capsys, monkeypatch, api, offline):
    online(monkeypatch, api)
    monkeypatch.setattr(cli, "require_mode_ready", lambda c, p: None)
    rc, found = run_check(tmp_path, capsys, f"YOUTRACK_TOKEN=a1\nGITLAB_TOKEN=g1\nTYPESAFE_API_KEY={KEY}\n" + HOOK,
                          *(["--offline"] if offline else []))
    assert rc == EXIT_OK
    assert [(n, c["status"]) for n, c in found.items() if n.startswith("relevance.")] == (
        [] if offline else [("relevance.auth", "ok"), ("relevance.model", "ok")])
    assert len(api.requests) == (0 if offline else 1)
