"""Whether a person's comment is meant for the agent, or for the people around it.

People write to each other on a ticket and in a merge request as much as they write to the agent. Without a
classifier the runner goes by where a comment is: on a ticket in Code Review every comment from someone allowed
wakes the agent, the first one after its question is its answer, and in a merge request only a note that mentions
the bot is read. So "Ann, it is done, have a look" starts a round nobody asked for, and a note that forgot the
mention is never read. A classifier reads the comment with what it answers and says how likely it is meant for the
agent.

- The model advises, the runner decides. The classifier gives a probability; `Relevance` turns it into an answer
  by two thresholds: at or above `relevance.addressed_at` the comment is for the agent, at or below
  `relevance.not_addressed_at` it is not, in between the runner is not sure. Only a sure "not for it" keeps a
  comment from the agent; a sure "for it" and a "not sure" both go to the agent, wherever the comment is written:
  a round too many costs less than a request never read. Not sure is kept apart in the log, to be looked into.
- A classifier that cannot be reached, or answers with anything but a number from 0 to 1, is not an answer: the
  decision says the classifier was unavailable, and nothing is raised to the caller, which then does what it does
  with the classifier off, not what it does when not sure: a classifier that is down must not send every note in a
  merge request to the agent. This is no barrier, unlike the security screen: nothing waits for the classifier to
  come back. An outage is of the service as a whole (down, overloaded, its key refused, the pause after one:
  `RelevanceUnavailable.outage`); a request it refuses, or an answer that cannot be used, is that one comment's
  failure and says nothing of the next.
- What is classified is an `Item`: where the comment was written, the task, who wrote it and what, and what it
  follows (the messages before it with the runner's own marked, what the agent last said there, the line of code a
  note is on). A provider puts that into its model's terms; nothing here knows a provider's API (`jev`, TypeSafe's
  hosted classifier: jev.py).
- With `relevance.provider: off` (the default) nothing is asked, and where a comment is written alone decides. The
  same holds while the classifier is switched on without its key (`relevance.token_env` not in secrets.env): the
  runner starts all the same, as a classifier it cannot ask is one that does not answer, and a runner that does not
  start follows no task at all. Its health check warns while that lasts, and `arceus-runner check` fails.
- The runner asks through `Addressing`, only about comments written since the classifier was switched on, so
  switching it on never wakes the agent on old discussion. What it decided is kept with the comment, so it is not
  asked again: a sure "not for it" is recorded, marked `unaddressed`; a note or a ticket comment it let through is a
  signal like any other; the reply taken for the answer to the agent's question is kept with the question, however
  it was taken, so a retry, a crash or a text held by the security screen never makes another reply the answer
  (Questions._answer). A comment kept from the agent asks nothing of it, but is not lost to it: a note shows in its
  thread and among the open discussions, and a ticket comment comes along, as context, with the next comment on the
  ticket that goes to the agent, in a round or as the answer (ReviewLoop.unaddressed), for "do what was suggested
  above". A comment it gave no answer on is read as with it off: a ticket comment or a reply goes then, a note waits
  and is asked about again on a later poll. Not in the same tick after an outage, though, so a
  classifier that hangs costs one timeout a tick; and a note it refused MAX_REFUSALS times is not asked about again
  while the runner runs. Its health check warns once its calls have gone without an answer for longer than
  `slack.notify.service_down_after` (how long the tracker may be unreachable before it is news), and never fails:
  new tasks do not wait for it.
- A decision carries the probability, the model that answered (its exact version, when the provider names it) and
  why there was none, never the comment: what goes to events.jsonl from it holds no one's words.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from arceus_runner.checks import Check
from arceus_runner.config import Config, RelevanceConfig, SlackNotify
from arceus_runner.db import Task
from arceus_runner.integrations import Comment
from arceus_runner.review_text import _TRACKER_MARK
from arceus_runner.ticket_progress import SEPARATOR as PROGRESS_SEPARATOR
from arceus_runner.times import parse_time, utc_text
from arceus_runner.workspace_run import encodable

# How a comment the classifier is sure is not for the agent is marked among the signals (db.drop_signals): recorded,
# so it is never asked about again, and never a request in a round. A ticket comment's record is its text as a round
# shows it: it comes along, as context, with the next comment that goes to the agent (ReviewLoop.unaddressed).
UNADDRESSED = "unaddressed"
SINCE = "relevance_since"  # runner_state: since when the classifier reads comments
HEALTH = "relevance.classifier"
MAX_REFUSALS = 3  # the classifier refused one comment this often: read as with it off from then on, without asking

# The mark of the agent's question on the ticket (Questions.ask: `question:<id>`), and of each further part a long one
# was posted in (texts.piece_kind: `part<i>:question:<id>`).
_QUESTION_MARK = re.compile(r"\[arceus:(?:part(\d+):)?(question:[^\]]*)\]\s*$")

# What Addressing.read makes of a comment, for its caller to do with it what its place does.
FOR = "for"        # the classifier does not rule it out: it is for the agent, or the classifier is not sure
NOT = "not"        # the classifier is sure it is not for the agent: recorded, marked UNADDRESSED
AS_OFF = "as off"  # the classifier gave no answer: the comment is read as with the classifier off

# mr_note: a note on one of the task's merge requests that does not mention the bot.
# ticket_comment: a comment on the ticket while its merge requests wait in Code Review.
# answer: a comment on the ticket while the agent waits for the answer to its question.
Surface = Literal["mr_note", "ticket_comment", "answer"]


@dataclass(frozen=True)
class Message:
    """A message the item follows: who wrote it and what. `own`: the runner's (the agent's words as its bot posted
    them, the code review's note), so the classifier tells them from people's."""
    author: str
    text: str
    own: bool = False


@dataclass(frozen=True)
class Item:
    """One comment to classify, with what the classifier needs to tell who it is for."""
    surface: Surface
    task_id: str
    summary: str                         # the ticket's summary: what the agent works on
    author: str
    text: str
    earlier: tuple[Message, ...] = ()    # the thread before it, or the ticket's comments before it, oldest first
    agent_said: str = ""                 # what the agent last said there: its question whole, its note in the thread
    where: str = ""                      # the code a note is on: `services/api src/app.py:42`


def ticket_item(surface: Surface, task: Task, x: Comment, comments: list[Comment], bot: str) -> Item:
    """Ticket comment `x` for the classifier, with every one of the ticket's `comments` before it (a provider keeps
    the latest), the runner's own (by `bot`, the tracker's bot) marked and as the code review shows them: without
    their progress section and their mark. What the agent last said there is the runner's last comment before it;
    on an answer it is the question, every part of it, whatever the runner wrote since (a reminder)."""
    before = comments[:next(i for i, y in enumerate(comments) if y.id == x.id)]
    said = [m for m in (Message(y.author, _ticket_said(y, bot), own=y.author == bot) for y in before) if m.text]
    question = _question(before, comments, bot) if surface == "answer" else ""
    return Item(surface, task.task_id, task.summary, x.author, x.text.strip(), earlier=tuple(said),
                agent_said=question or next((m.text for m in reversed(said) if m.own), ""))


def _ticket_said(x: Comment, bot: str) -> str:
    if x.author != bot:
        return x.text.strip()
    return _TRACKER_MARK.sub("", x.text.split(PROGRESS_SEPARATOR, 1)[0]).strip()


def _question(before: list[Comment], comments: list[Comment], bot: str) -> str:
    """The agent's question a reply follows, as the ticket has it: the last of the runner's comments `before` the
    reply that asked one, with the parts a long one was posted in, in order (Delivery.post_whole). Empty when there
    is none."""
    def mark(y: Comment) -> re.Match | None:
        return _QUESTION_MARK.search(y.text.split(PROGRESS_SEPARATOR, 1)[0]) if y.author == bot else None

    asked = [m.group(2) for y in before if (m := mark(y)) and not m.group(1)]
    if not asked:
        return ""
    parts = {int(m.group(1) or 1): y for y in comments if (m := mark(y)) and m.group(2) == asked[-1]}
    return "\n\n".join(_ticket_said(parts[i], bot) for i in sorted(parts))


class RelevanceUnavailable(Exception):
    """The classifier gave no answer: not a "no", and the caller keeps today's behaviour. `outage`: the service as a
    whole gave none (down, overloaded, its key refused, paused after one of these), so nothing more is asked in this
    tick; otherwise it refused this one comment, or answered about it with nothing usable."""

    def __init__(self, why: str, outage: bool = True):
        super().__init__(why)
        self.outage = outage


@dataclass(frozen=True)
class Answer:
    """What the classifier said: how likely, from 0 to 1, the item is meant for the agent, and the model that said it
    when the provider names one. That is the exact version, which an alias in `relevance.model` may not be: a
    provider moves its aliases to new releases, and a probability is read against the model that gave it."""
    probability: float
    model: str = ""              # empty: the provider does not say, `relevance.model` stands for it


# The provider. Raises RelevanceUnavailable when it has no answer (its service down, refused, too slow).
Classify = Callable[[Item], Answer]


@dataclass(frozen=True)
class Decision:
    """What the runner makes of the classifier's answer."""
    addressed: bool | None       # True: for the agent; False: not for it; None: not sure, or no answer
    probability: float | None    # what the classifier said; None when it gave no number to go by
    model: str                   # the model that answered; `relevance.model` when none did
    unavailable: bool = False    # the classifier gave no usable answer
    error: str = ""              # why, for the event log and health: the provider's words, never the comment's
    outage: bool = False         # unavailable because the service as a whole was (RelevanceUnavailable.outage)


def _probability(value: object) -> float | None:
    """The classifier's answer as a probability, or None when it is not one: a bool, text, NaN, outside 0..1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    p = float(value)
    return p if math.isfinite(p) and 0 <= p <= 1 else None


class Relevance:
    """The classifier behind `relevance.provider`, and the two thresholds that make its probability a decision."""

    def __init__(self, settings: RelevanceConfig, classify: Classify):
        self.settings = settings
        self.classify = classify

    def decide(self, item: Item) -> Decision:
        """For the agent, not for it, or not sure. Never raises for a classifier that failed or answered nonsense."""
        try:
            answer = self.classify(item)
        except RelevanceUnavailable as e:
            return Decision(None, None, self.settings.model, unavailable=True, error=str(e)[:300], outage=e.outage)
        model = answer.model or self.settings.model
        p = _probability(answer.probability)
        if p is None:
            return Decision(None, None, model, unavailable=True,
                            error=f"not a probability: {answer.probability!r}"[:300])
        if p >= self.settings.addressed_at:
            return Decision(True, p, model)
        if p <= self.settings.not_addressed_at:
            return Decision(False, p, model)
        return Decision(None, p, model)


def missing_key(cfg: Config) -> str:
    """What health and `arceus-runner check` say while the classifier is switched on without its key: the variable's
    name and where it is looked for, never a value."""
    return (f"{cfg.relevance.token_env} is not set in {cfg.paths.secrets}: comments are read as with the classifier "
            "off; put the key there and restart the runner")


def said(d: Decision) -> str:
    """The decision in one word, as events.jsonl has it: for, not, unsure or unavailable."""
    if d.unavailable:
        return "unavailable"
    return {True: "for", False: "not", None: "unsure"}[d.addressed]


class Addressing:
    """The classifier as the runner asks it about the comments it reads (Delivery's, like its Gate).

    `relevance` None: the classifier is off, or switched on without its key (loop.run makes none then), and nothing
    is asked. `since`: when it was switched on; comments written before then are not asked about. It is the moment
    the runner first started with it on, kept in runner_state across restarts; a start with it off or without its key
    forgets it, so switching it on again later never reads what was written while it was off.
    """

    def __init__(self, delivery, relevance: Relevance | None):
        self.relevance = relevance
        self.store = delivery.store
        self.tracker = delivery.tracker
        self.events = delivery.events
        self.now = delivery.now
        # Calls without an answer for this long are news, as a tracker or code host unreachable this long is.
        self.silent_after = (delivery.cfg.slack.notify if delivery.cfg.slack else SlackNotify()).service_down_after
        self._quiet = False         # the service was out in this tick: nothing more is asked until the next one
        # Signal id → how often the classifier refused that comment. Kept while the runner runs, as the security
        # screen keeps its failures: a restart asks about it MAX_REFUSALS times more at most.
        self._refused: dict[str, int] = {}
        self._ok: Check | None = None  # its last answer
        # Since its last answer: when a call first got none and why, and when the latest call got none.
        self._silent: tuple[datetime, str, datetime] | None = None
        # Why it is off though switched on, for health: its key is not there.
        self.keyless = missing_key(delivery.cfg) if relevance is None and delivery.cfg.relevance.provider == "jev" \
            else ""
        self.since = self._since(delivery.store, delivery.now)

    def _since(self, store, now: Callable[[], datetime]) -> datetime | None:
        found = store.state(SINCE)
        kept = found[0] if found else None
        if self.relevance is None:
            if kept:
                store.set_state(SINCE, None)
            return None
        if kept:
            return parse_time(kept)
        at = now()
        store.set_state(SINCE, at.isoformat())
        return at

    def new_tick(self) -> None:
        self._quiet = False

    def on(self) -> bool:
        """The classifier is switched on, whether or not it answers in this tick."""
        return self.relevance is not None

    def asks(self) -> bool:
        """The classifier is on, and its service has not been out in this tick."""
        return self.on() and not self._quiet

    @property
    def since_ms(self) -> int:
        """`since` in the tracker's milliseconds: a ticket comment `created` at or before it is not asked about."""
        return int(self.since.timestamp() * 1000)

    def mentions_tracker_bot(self, text: str) -> bool:
        """The comment mentions the tracker's bot, as the tracker writes a mention: with the classifier on, it goes
        to the agent without asking the classifier. A tracker that cannot tell (no mentions_bot) has no comment that
        does."""
        mentions = getattr(self.tracker, "mentions_bot", None)
        return bool(mentions and mentions(text))

    def read(self, item: Item, where: dict[str, object], sig_id: str, kind: str, body: str, seen_at: str,
             **keys: str) -> str:
        """What the classifier makes of `item`, asked only when asks(): FOR when it does not rule the comment out,
        NOT when it is sure the comment is not for the agent, AS_OFF when it gave no answer. `where` goes to
        events.jsonl with the decision (decide). A sure "not for it" is recorded as signal `sig_id` of `kind`, with
        `body` as a round shows it and `keys` (a note's repository and thread, which a note reopened later by a
        mention of the bot needs), marked UNADDRESSED, so it is never asked about again and never goes in a round as
        a request; `body` is kept encodable, as a person may have written half an emoji. A comment the classifier
        refused MAX_REFUSALS times is AS_OFF without asking it, and without an event."""
        if self._refused.get(sig_id, 0) >= MAX_REFUSALS:
            return AS_OFF
        d = self.decide(item, **where)
        if d.unavailable:
            if not d.outage:
                self._refused[sig_id] = self._refused.get(sig_id, 0) + 1
            return AS_OFF
        self._refused.pop(sig_id, None)
        if d.addressed is False:
            with self.store.transaction():
                self.store.add_signal(sig_id, item.task_id, kind, item.author, encodable(body), seen_at, **keys)
                self.store.drop_signals([sig_id], UNADDRESSED)
            return NOT
        return FOR

    def decide(self, item: Item, **where: object) -> Decision:
        """The classifier's decision on `item`, asked only when asks(), written to events.jsonl with `where` (where
        the comment is: its repository and link, or the ticket's link and the comment's id, for a person to judge
        the classifier by)."""
        d = self.relevance.decide(item)
        error = self.events.redact(d.error)[:300]
        if d.unavailable:
            self._quiet = self._quiet or d.outage
            now = self.now()
            self._silent = (self._silent[0], self._silent[1], now) if self._silent else (now, error[:200], now)
        else:
            self._ok, self._silent = Check(HEALTH, "ok", f"{d.model} answers"), None
        self.events.emit("review_relevance", task_id=item.task_id, surface=item.surface, **where, decision=said(d),
                         probability=d.probability, model=d.model, error=error or None)
        return d

    def health(self) -> Check | None:
        """warn once its calls have gone without an answer for longer than `silent_after`, from the first of them to
        the latest, and until it answers again: one call without an answer is no news, nor is a quiet spell with
        nothing to ask it. The words stay the same while it lasts (when it began and why), so the check is not
        written anew on every tick. ok while it answers; nothing before it first answered or warned. Switched on
        without its key, warn from the first poll on, naming the variable. Never fail: without it the runner reads
        comments as with it off, and new tasks do not wait for it."""
        if self.keyless:
            return Check(HEALTH, "warn", self.keyless)
        if self._silent:
            began, why, latest = self._silent
            if latest - began > self.silent_after:
                return Check(HEALTH, "warn", f"no answer since {utc_text(int(began.timestamp() * 1000))} ({why}); "
                                             "comments are read as with the classifier off")
        return self._ok
