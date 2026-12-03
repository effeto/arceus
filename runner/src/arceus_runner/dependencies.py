"""Tickets that wait for the tickets they depend on.

People link tickets in the tracker: one depends on another ("depends on"). When a queued ticket's turn comes, the
runner takes it only once every ticket it depends on is ready; until then it is passed over and the next ticket in the
queue goes (Delivery.start asks here, after it has checked who queued the ticket and before anything is recorded for
it). What is read and decided:

- **Whom it waits for.** What the ticket itself depends on, then what its parent, the parent's parent and so on up to
  DEPTH levels depend on: the agent is given a "Development [X]" subtask, and people link the dependencies on the
  feature X. Never the ticket itself or one of its own parents: a feature that depends on its own subtask does not
  hold that subtask. Each once, its own first, in the tracker's order.
- **When one is ready.** The tracker counts it as resolved; or the agent's task for it is done (its merge requests
  merged, it ended with nothing to change, a research answered); or, for a ticket the agent had no task of its own
  for, a feature it built through subtasks: at least one of its subtasks has an agent task, every such task is done,
  and none of its subtasks still waits in the agent's queue. A feature in testing after its Development subtask was
  merged is ready: its code is in. A task of people's merge requests the runner only reviewed is no agent's work.
- **Otherwise it waits**, with a reason in the runner's own words (Waiting): the agent works on it, it is in code
  review, waits for an answer, failed, stopped, is queued, or is not the agent's at all. Only the runner's records and
  what the tracker says decide it; nothing is asked of a model.
- **What cannot be read.** A parent or a ticket the tracker answers 404 for is gone: the chain stops at that parent,
  and that ticket is not waited for. Any other refusal (BadRequest) goes up: the caller does not take the ticket now
  ("not sure, not taken"). Errors of the service itself go up as for every other read.
- **What the ticket is told** (Dependencies.tell, on the turn that found it waiting): one comment when it first
  waits, whom it waits for, where the link is when it is a parent's, and what a person can do; another only for a
  ticket no earlier comment named. Journaled per ticket named, with a marker in the comment that first names it, so
  neither a restart nor a crash between posting and recording says it twice. A comment the tracker refuses does not
  hold the queue: the ticket waits either way and is told on its next turn.

Only the IssueTracker protocol and the store: a tracker that does not read links gives no dependencies, and nothing
waits. That comment is the only write here; it carries the tickets' keys and the runner's own words, nothing of what
the tickets say, and nothing of the tickets read reaches the agent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from arceus_runner.db import Task, TaskStore
from arceus_runner.events import EventLog
from arceus_runner.http import BadRequest, NotFound
from arceus_runner.integrations import Dependency, IssueDetails, IssueTracker, key_part
from arceus_runner.texts import waiting_comment

DEPTH = 5  # parents read up the chain at most (a subtask of a feature of an epic has two)
QUEUED = "queued for the agent"
NOT_THE_AGENTS = "not taken by the agent"
# Why a ticket is not ready yet, by the state of the agent's task for it (db.py). `done` is ready.
TASK_WHY = {
    "claimed": "the agent is working on it",
    "dispatched": "the agent is working on it",
    "publishing": "the agent is working on it",
    "code_review": "in code review, not merged yet",
    "needs_input": "the agent is waiting for an answer",
    "security_hold": "held for a security reviewer",
    "failed": "the agent failed it",
    "stopped": "stopped before it was merged",
}
# The marker of the runner's comment on a waiting ticket: the keys (key_part) of the tickets it named first.
MARK = re.compile(r"\[arceus:waiting:([^\]\s]+)\]")


@dataclass(frozen=True)
class Waiting:
    """A ticket another one waits for, why it is not ready yet in words a person understands, and the ticket whose
    link it is: the key of one of its parents, empty when the link is on the ticket itself."""
    key: str
    why: str
    via: str = ""


def _why(task: Task) -> str:
    return TASK_WHY.get(task.state, "not done by the agent yet")


def _agents(task: Task | None) -> bool:
    """The agent's own work: not a ticket people wrote the merge requests of (code_review.py)."""
    return task is not None and not task.people_work


def _part(key: str) -> str:
    """A ticket's key as one part of a journal key or a marker, both separated by `:`."""
    return key_part(key, keep_dash=True)


class Dependencies:
    """Whom a queued ticket waits for, from what the tracker says and the runner's own tasks, and the comment that
    tells the ticket so."""

    def __init__(self, tracker: IssueTracker, store: TaskStore, events: EventLog, bot: str):
        self.tracker = tracker
        self.store = store
        self.events = events
        self.bot = bot  # the tracker login the runner writes as: its own comments are found by it
        # Issue key → the tracker's refusal of its comment last said (waiting_comment_refused): said once while the
        # same refusal lasts.
        self._refused: dict[str, str] = {}

    def waiting(self, details: IssueDetails) -> tuple[Waiting, ...]:
        """What the ticket waits for: each ticket it or one of its parents depends on that is not ready, its own
        first. Empty: nothing holds it. Raises BadRequest when the tracker refuses a parent or a ticket it needs."""
        blockers = self.blockers(details)
        if not blockers:
            return ()
        queued = {d.issue_key for d in self.store.accepted_untaken()}
        return tuple(w for d, via in blockers if (w := self._waits(d, via, queued)) is not None)

    def blockers(self, details: IssueDetails) -> list[tuple[Dependency, str]]:
        """Every ticket it waits for until it is ready, with the ticket whose link it is (a parent's key, empty for
        its own): what it depends on, then what each parent up the chain depends on, each once; never the ticket
        itself or one of its parents."""
        chain, mine = [details], {details.key}
        parent = details.parent
        while parent and parent not in mine and len(chain) <= DEPTH:
            mine.add(parent)
            try:
                found = self.tracker.issue(parent)
            except NotFound:
                break  # gone: nothing above it is known
            chain.append(found)
            parent = found.parent
        out: dict[str, tuple[Dependency, str]] = {}
        for issue in chain:
            for d in issue.depends_on:
                if d.key not in mine:
                    out.setdefault(d.key, (d, "" if issue.key == details.key else issue.key))
        return list(out.values())

    def _waits(self, d: Dependency, via: str, queued: set[str]) -> Waiting | None:
        """Why `d` is not ready, or None when it is. The tracker is read only for a ticket the agent had no task of
        its own for and that is not in its queue: whether the agent built it through its subtasks."""
        if d.closed:
            return None
        task = self.store.task(d.key)
        if _agents(task):
            return None if task.state == "done" else Waiting(d.key, _why(task), via)
        if d.key in queued:
            return Waiting(d.key, QUEUED, via)
        try:
            issue = self.tracker.issue(d.key)
        except NotFound:
            return None  # gone: nothing to wait for
        why = self._subtasks(issue, queued)
        return None if why is None else Waiting(d.key, why, via)

    def _subtasks(self, issue: IssueDetails, queued: set[str]) -> str | None:
        """None when the agent built the ticket through its subtasks: one of them at least has an agent task, every
        such task is done, and none of them waits in the agent's queue. Else why not, by the first that is not."""
        built = False
        for key in issue.subtasks:
            if key in queued:
                return f"its subtask {key}: {QUEUED}"
            task = self.store.task(key)
            if _agents(task):
                if task.state != "done":
                    return f"its subtask {key}: {_why(task)}"
                built = True
        return None if built else NOT_THE_AGENTS

    def tell(self, details: IssueDetails, author: str, waiting: tuple[Waiting, ...]) -> None:
        """Say on the ticket whom it waits for (texts.waiting_comment), addressed to `author`, who queued it: once
        when its turn first finds it waiting, and again only when it waits for a ticket no earlier comment named,
        then with all it waits for; a ticket that becomes ready or a link removed says nothing. One journal entry
        per ticket named, `<ticket>:waiting:<named>`, recorded before the comment and done after it; the comment
        that first names a ticket carries its key in its marker, so the turn after a crash in between finds it
        among the bot's comments instead of posting again (retry_pending redoes no entry of a ticket with no task).
        A refusal of the tracker (BadRequest, or a 404 for the ticket) is said once while it lasts and tried again
        on the ticket's next turn, which waits either way; an unwell tracker raises, as every read on the turn."""
        entries = {w.key: f"{details.key}:waiting:{_part(w.key)}" for w in waiting}
        acts = {key: self.store.action(entry) for key, entry in entries.items()}
        new = [key for key, act in acts.items() if not act or act[0] != "done"]
        if not new:
            return
        try:
            if any(acts[key] for key in new):  # recorded, not done: the comment may be there from before a crash
                new = self._unposted(details, entries, new)
            if new:
                self._post(details, author, waiting, entries, new)
        except (NotFound, BadRequest) as e:
            if self._refused.get(details.key) != str(e):
                self._refused[details.key] = str(e)
                self.events.emit("waiting_comment_refused", task_id=details.key, reason=str(e)[:300])
            return
        self._refused.pop(details.key, None)

    def _unposted(self, details: IssueDetails, entries: dict[str, str], new: list[str]) -> list[str]:
        """Of `new`, the tickets no comment of the bot's names in its marker; those it names are recorded done."""
        named = {part for c in self.tracker.comments(details.db_id) if c.author == self.bot
                 for m in MARK.finditer(c.text) for part in m.group(1).split(":")}
        posted = [key for key in new if _part(key) in named]
        with self.store.transaction():
            for key in posted:
                self.store.action_done(entries[key])
        return [key for key in new if key not in posted]

    def _post(self, details: IssueDetails, author: str, waiting: tuple[Waiting, ...], entries: dict[str, str],
              new: list[str]) -> None:
        """The comment with every ticket it waits for, its marker naming those no earlier comment did (`new`)."""
        with self.store.transaction():
            for key in new:
                self.store.action_intent(entries[key], details.key, "waiting")
        marker = f"[arceus:waiting:{':'.join(_part(key) for key in new)}]"
        self.tracker.add_comment(details.db_id,
                                 f"{waiting_comment(self.tracker.mention(author), waiting)}\n\n{marker}")
        with self.store.transaction():
            for key in new:
                self.store.action_done(entries[key])
