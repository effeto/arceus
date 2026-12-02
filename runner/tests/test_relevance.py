"""Whether a comment is meant for the agent: the classifier gives a probability, the runner decides by two thresholds,
and a classifier that gives no usable answer is "not sure", never an error for the caller."""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path

import pytest

from arceus_runner.config import ConfigError, RelevanceConfig, load_config
from arceus_runner.relevance import Decision, Item, Message, Relevance, RelevanceUnavailable

from .conftest import EXAMPLE, example_raw
from .fakes import FakeRelevance
from .test_config import write

NOTE = Item("mr_note", "ACME-1", "Issue 1", "j.doe", "this check should be in the service, not the view",
            earlier=(Message("a.smith", "why is this here?"),
                     Message("acme-agent-bot", "It keeps the view thin.", own=True)),
            agent_said="It keeps the view thin.", where="acme-platform src/views.py:42")


def relevance(probability: float = 0.5, **settings) -> tuple[Relevance, FakeRelevance]:
    fake = FakeRelevance(probability)
    return Relevance(RelevanceConfig(**settings), fake), fake


def with_relevance(tmp_path: Path, **section) -> Path:
    raw = example_raw()
    raw["relevance"] = section
    return write(tmp_path, raw)


# -- the decision ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("p, addressed", [
    (1.0, True), (0.8, True),                     # at the upper threshold and above: for the agent
    (0.79, None), (0.5, None), (0.21, None),      # in between: not sure
    (0.2, False), (0.0, False), (0, False),       # at the lower threshold and below: not for it
])
def test_the_probability_becomes_a_decision_by_the_two_thresholds(p, addressed):
    r, _ = relevance(p)
    assert r.decide(NOTE) == Decision(addressed, float(p), "jev-1.14.0")


def test_the_thresholds_are_the_ones_in_the_config():
    r, fake = relevance(0.85, addressed_at=0.9, not_addressed_at=0.1, model="jev-1.13.0")
    assert r.decide(NOTE) == Decision(None, 0.85, "jev-1.13.0")
    fake.probability = 0.1
    assert r.decide(NOTE).addressed is False
    fake.probability = 0.9
    assert r.decide(NOTE).addressed is True


def test_a_classifier_that_does_not_answer_is_not_sure_and_raises_nothing():
    r, fake = relevance(0.95)
    fake.rules.append(("service, not the view", RelevanceUnavailable("no answer in 10s")))
    d = r.decide(NOTE)
    assert d == Decision(None, None, "jev-1.14.0", unavailable=True, error="no answer in 10s", outage=True)
    other = Item("ticket_comment", "ACME-1", "Issue 1", "j.doe", "please also cover the empty cart")
    assert r.decide(other) == Decision(True, 0.95, "jev-1.14.0")  # the next item is asked again, as usual


def test_a_comment_the_classifier_refuses_or_answers_with_nonsense_is_no_outage():
    """The service answered about this comment alone: what it says of the next one is still worth asking."""
    r, fake = relevance()
    fake.rules.append(("service, not the view", RelevanceUnavailable("HTTP 422: the request was refused",
                                                                     outage=False)))
    assert r.decide(NOTE) == Decision(None, None, "jev-1.14.0", unavailable=True,
                                      error="HTTP 422: the request was refused", outage=False)
    fake.rules[-1] = ("service, not the view", 1.5)
    d = r.decide(NOTE)
    assert (d.unavailable, d.outage) == (True, False)


def test_the_decision_names_the_model_that_answered_and_the_configured_one_when_none_did():
    """An alias moves to new releases: the probability is read against the version that gave it."""
    r, fake = relevance(0.05, model="jev-latest")
    fake.model = "jev-1.14.0"
    assert r.decide(NOTE) == Decision(False, 0.05, "jev-1.14.0")
    fake.rules.append(("service, not the view", "0.9"))
    assert r.decide(NOTE).model == "jev-1.14.0"  # a malformed answer from a named model: that model
    fake.rules[-1] = ("service, not the view", RelevanceUnavailable("HTTP 529: overloaded"))
    assert r.decide(NOTE).model == "jev-latest"  # no answer, no model: the one asked for
    fake.rules.clear()
    fake.model = ""
    assert r.decide(NOTE) == Decision(False, 0.05, "jev-latest")  # a provider that names none


@pytest.mark.parametrize("answer", ["0.9", None, True, False, 1.5, -0.1, math.nan, math.inf, {"p": 0.9}])
def test_an_answer_that_is_not_a_probability_is_not_sure_and_says_so(answer):
    r, fake = relevance()
    fake.rules.append(("service, not the view", answer))
    d = r.decide(NOTE)
    assert (d.addressed, d.probability, d.unavailable) == (None, None, True)
    assert d.error.startswith("not a probability: ")


def test_an_error_is_kept_short():
    r, fake = relevance()
    fake.rules.append(("service, not the view", RelevanceUnavailable("x" * 1000)))
    assert len(r.decide(NOTE).error) == 300


def test_the_classifier_gets_the_item_with_its_context():
    r, fake = relevance()
    r.decide(NOTE)
    assert fake.calls == [NOTE]
    assert [m.own for m in fake.calls[0].earlier] == [False, True]  # the runner's own message is told apart
    assert fake.texts() == ["this check should be in the service, not the view"]


def test_the_fake_matches_its_rules_on_the_items_own_text_only():
    """A rule is about the comment being classified: the same words earlier in the thread do not match it."""
    r, fake = relevance()
    fake.rules += [("ready", 0.05), ("ready, have a look", 0.99)]
    quoted = Item("mr_note", "ACME-1", "Issue 1", "a.smith", "thanks", earlier=(Message("j.doe", "Ann, it is ready"),))
    assert r.decide(quoted).addressed is None
    assert r.decide(Item("ticket_comment", "ACME-1", "Issue 1", "j.doe", "Ann, it is ready, have a look")) \
        == Decision(False, 0.05, "jev-1.14.0")  # the first rule that matches answers
    assert len(fake.calls) == 2


# -- relevance: in config.yaml ----------------------------------------------------------------------------------------

def test_a_config_without_the_section_loads_with_the_classifier_off(tmp_path):
    raw = example_raw()
    del raw["relevance"]
    r = load_config(write(tmp_path, raw)).relevance
    assert r == RelevanceConfig()
    assert (r.provider, r.model, r.token_env, r.timeout, r.addressed_at, r.not_addressed_at) == (
        "off", "jev-1.14.0", "TYPESAFE_API_KEY", timedelta(seconds=10), 0.8, 0.2)


def test_the_example_has_the_section_with_the_classifier_off():
    """`provider: off` as YAML writes it, which PyYAML reads as false."""
    assert example_raw()["relevance"]["provider"] is False
    r = load_config(EXAMPLE).relevance
    assert r.provider == "off" and (r.addressed_at, r.not_addressed_at) == (0.8, 0.2)
    assert r.model == RelevanceConfig().model == "jev-1.14.0"  # a version: an alias moves under tuned thresholds


def test_jev_and_its_settings_are_taken(tmp_path):
    r = load_config(with_relevance(tmp_path, provider="jev", model="jev-1.13.0", token_env="JEV_KEY", timeout="5s",
                                   addressed_at=0.9, not_addressed_at=0.1)).relevance
    assert (r.provider, r.model, r.token_env, r.timeout, r.addressed_at, r.not_addressed_at) == (
        "jev", "jev-1.13.0", "JEV_KEY", timedelta(seconds=5), 0.9, 0.1)


@pytest.mark.parametrize("addressed_at, not_addressed_at", [(0.5, 0.5), (0.3, 0.7)])
def test_thresholds_that_leave_no_room_for_not_sure_are_refused(tmp_path, addressed_at, not_addressed_at):
    with pytest.raises(ConfigError) as e:
        load_config(with_relevance(tmp_path, addressed_at=addressed_at, not_addressed_at=not_addressed_at))
    assert e.value.problems == ["relevance: not_addressed_at must be lower than addressed_at: in between, the runner "
                                "is not sure"]


@pytest.mark.parametrize("key, value", [("addressed_at", 1.2), ("not_addressed_at", -0.1)])
def test_a_threshold_outside_0_to_1_is_refused(tmp_path, key, value):
    with pytest.raises(ConfigError) as e:
        load_config(with_relevance(tmp_path, **{key: value}))
    assert [p.split(":")[0] for p in e.value.problems] == [f"relevance.{key}"]


@pytest.mark.parametrize("key, value", [
    ("model", "jev latest"), ("model", "--help"), ("model", ""), ("provider", "claude"), ("token_env", "typesafe-key"),
    ("timeout", "0s"), ("timeout", "5m"), ("timeout", "10"),
])
def test_a_setting_the_runner_could_not_use_is_refused(tmp_path, key, value):
    with pytest.raises(ConfigError) as e:
        load_config(with_relevance(tmp_path, **{key: value}))
    assert [p.split(":")[0] for p in e.value.problems] == [f"relevance.{key}"]


def test_an_unknown_key_in_the_section_is_an_error(tmp_path):
    with pytest.raises(ConfigError) as e:
        load_config(with_relevance(tmp_path, provider="jev", threshold=0.8))
    assert e.value.problems == ["relevance.threshold: unknown key (typo?)"]
