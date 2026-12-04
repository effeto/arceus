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
  merged, it ended with nothing to change, a research answered); or it has passed code review: its history shows it
  in the code review state, and it is now in a state other than in progress or code review (people move a ticket on
  once its merge requests are merged: to testing, to a stage, whatever the board calls it; a ticket sent back to work
  has not passed); or, for a ticket the agent had no task of its own for, a feature it built through
  subtasks: at least one of its subtasks has an agent task, every such task is done, its subtask resolved or past
  code review, and no open subtask still waits in the agent's queue. A feature in testing after its Development
  subtask was merged is ready: its code is in. A task of people's merge requests the runner only reviewed is no
  agent's work, but its ticket passes code review like any other. A ticket people moved past code review counts as
  merged whatever the runner's task for it says: the task is stopped when people move the ticket on before the merge
  (review.py), and the runner does not follow its merge requests after that.
- **The agent's queue** is the tickets queued for it (accepted_untaken) but those the runner let go for good on their
  turn (Delivery.let_go: no longer queued, the tag's author no longer allowed, the ticket gone): such a one is not
  "queued for the agent" any more, though its decision stays on record, and is judged like any other ticket.
- **Otherwise it waits**, with a reason in the runner's own words (Waiting): the agent works on it, it is in code
  review, waits for an answer, failed, stopped, is queued, or is not the agent's at all. Only the runner's records and
  what the tracker says decide it; nothing is asked of a model.
- **What cannot be read.** A parent or a ticket the tracker answers 404 for is gone: the chain stops at that parent,
  and that ticket is not waited for. Any other refusal (BadRequest) goes up: the caller does not take the ticket now
  ("not sure, not taken"). Errors of the service itself go up as for every other read.
- **What the ticket is told** (Dependencies.tell, on the turn that found it waiting): one comment when it first
  waits, whom it waits for, where the link is when it is a parent's, and what a person can do; another only for a
  ticket no earlier comment of the same queueing named. Each queueing (tag event) is told anew, like a rejected tag
  (Questions.notice_rejected): a ticket untagged and queued again is told again, addressed to whoever queued it now.
  Journaled per queueing and ticket named, with a marker in the comment that first names it, so neither a restart
  nor a crash between posting and recording says it twice. A comment the tracker refuses does not hold the queue:
  the ticket waits either way and is told on its next turn.

Only the IssueTracker protocol and the store: a tracker that does not read links gives no dependencies, and nothing
waits. That comment is the only write here; it carries the tickets' keys and the runner's own words, nothing of what
the tickets say, and nothing of the tickets read reaches the agent.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from arceus_runner.config import TrackerStates
from arceus_runner.db import ACTIVE_STATES, Task, TaskStore, TriggerDecision
from arceus_runner.events import EventLog
from arceus_runner.http import BadRequest, NotFound
from arceus_runner.integrations import Dependency, IssueDetails, IssueTracker, Waiting, key_part
from arceus_runner.texts import waiting_comment

DEPTH = 5  # parents read up the chain at most (a subtask of a feature of an epic has two)
QUEUED = "queued for the agent"
NOT_THE_AGENTS = "not taken by the agent"
# Why a ticket is not ready yet, by the state of the agent's task for it (db.py): WORKING in any of ACTIVE_STATES,
# TASK_WHY in the others. `done` is ready.
WORKING = "the agent is working on it"
TASK_WHY = {
    "code_review": "in code review, not merged yet",
    "needs_input": "the agent is waiting for an answer",
    "security_hold": "held for a security reviewer",
    "failed": "the agent failed it",
    "stopped": "the agent's task was stopped",
}
# The marker of the runner's comment on a waiting ticket: the queueing's tag event, then the keys of the tickets it
# named first (each key_part, `:` between them).
MARK = re.compile(r"\[arceus:waiting:([^\]\s]+)\]")


def _why(task: Task) -> str:
    return WORKING if task.state in ACTIVE_STATES else TASK_WHY.get(task.state, "not done by the agent yet")


def _agents(task: Task | None) -> bool:
    """The agent's own work: not a ticket people wrote the merge requests of (code_review.py)."""
    return task is not None and not task.people_work


def _part(key: str) -> str:
    """A ticket's key or a tag event as one part of a journal key or a marker, both separated by `:`."""
    return key_part(key, keep_dash=True)


class Dependencies:
    """Whom a queued ticket waits for, from what the tracker says and the runner's own tasks, and the comment that
    tells the ticket so."""

    def __init__(self, tracker: IssueTracker, store: TaskStore, events: EventLog, bot: str, states: TrackerStates):
        self.tracker = tracker
        self.store = store
        self.events = events
        self.bot = bot  # the tracker login the runner writes as: its own comments are found by it
        self.states = states  # the tracker's names of the states a task moves through: code review and before it
        # Issue key → the tracker's refusal of its comment last said (task_waiting_comment_refused): said once while
        # the same refusal lasts.
        self._refused: dict[str, str] = {}

    def waiting(self, details: IssueDetails, let_go: Callable[[TriggerDecision], bool]) -> tuple[Waiting, ...]:
        """What the ticket waits for: each ticket it or one of its parents depends on that is not ready, its own
        first. Empty: nothing holds it. `let_go`: whether the runner let a queued decision go for good (Delivery), so
        that ticket is not in the agent's queue. Raises BadRequest when the tracker refuses a parent or a ticket it
        needs."""
        blockers = self._blockers(details)
        if not blockers:
            return ()
        queued = {d.issue_key for d in self.store.accepted_untaken() if not let_go(d)}
        return tuple(w for d, via in blockers if (w := self._not_ready(d, via, queued)) is not None)

    def _blockers(self, details: IssueDetails) -> list[tuple[Dependency, str]]:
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

    def _not_ready(self, d: Dependency, via: str, queued: set[str]) -> Waiting | None:
        """Why `d` is not ready, or None when it is. The tracker is not read for a ticket the agent is working on or
        that waits in its queue: neither can have passed code review."""
        if d.closed:
            return None
        task = self.store.task(d.key)
        if _agents(task) and task.state == "done":
            return None
        if _agents(task) and task.state in ACTIVE_STATES:
            return Waiting(d.key, WORKING, via)
        if not _agents(task) and d.key in queued:
            return Waiting(d.key, QUEUED, via)
        try:
            issue = self.tracker.issue(d.key)
        except NotFound:
            return None  # gone: nothing to wait for
        if self._past_review(issue):
            return None
        if _agents(task):
            return Waiting(d.key, _why(task), via)
        why = self._subtasks(issue, queued)
        return None if why is None else Waiting(d.key, why, via)

    def _past_review(self, issue: IssueDetails) -> bool:
        """Whether people moved the ticket on from code review: it is in a state other than in progress and code
        review now, and its history shows it in code review. The history is read only for a ticket in such a state. A
        tracker that does not read the history (was_in_state) says no: the ticket is ready once resolved. A history
        the tracker answers 404 for, of a ticket it has just given, is not known: a refusal (BadRequest), so the
        ticket is not taken now rather than taken on a guess."""
        s = self.states
        was_in_state = getattr(self.tracker, "was_in_state", None)
        if not issue.state or issue.state in (s.in_progress, s.code_review) or not callable(was_in_state):
            return False
        try:
            return was_in_state(issue.db_id, s.code_review)
        except NotFound as e:
            raise BadRequest(e.service, f"the history of {issue.key} is not found", e.status) from e

    def _subtasks(self, issue: IssueDetails, queued: set[str]) -> str | None:
        """None when the agent built the ticket through its subtasks: one of them at least has an agent task, every
        such task is done, its subtask resolved or past code review, and no open subtask waits in the agent's queue.
        Else why not, by the first that is not. A resolved subtask, or one people moved on from code review, is done
        whatever became of the agent's task on it: people finished it or merged it. A subtask that is gone is left
        out."""
        built = False
        for sub in issue.subtasks:
            if not sub.closed and sub.key in queued:
                return f"its subtask {sub.key}: {QUEUED}"
            task = self.store.task(sub.key)
            if not _agents(task):
                continue
            if task.state != "done" and not sub.closed:
                if task.state in ACTIVE_STATES:
                    return f"its subtask {sub.key}: {WORKING}"
                try:
                    found = self.tracker.issue(sub.key)
                except NotFound:
                    continue
                if not self._past_review(found):
                    return f"its subtask {sub.key}: {_why(task)}"
            built = True
        return None if built else NOT_THE_AGENTS

    def tell(self, details: IssueDetails, author: str, tag_event: str, waiting: tuple[Waiting, ...]) -> None:
        """Say on the ticket whom it waits for (texts.waiting_comment), addressed to `author`, who queued it with
        `tag_event`: once when a turn of that queueing first finds it waiting, and again only when it waits for a
        ticket no earlier comment of that queueing named, then with all it waits for; a ticket that becomes ready or
        a link removed says nothing. A ticket queued again (another tag event) is told anew. One journal entry per
        queueing and ticket named, `<ticket>:waiting:<tag event>:<named>`, recorded before the comment and done after
        it; the comment that first names a ticket carries the tag event and its key in its marker, so the turn after a
        crash in between finds it among the bot's comments instead of posting again, and never takes an earlier
        queueing's comment for it (retry_pending redoes no entry of a ticket with no task). A refusal of the tracker
        (BadRequest, or a 404 for the ticket) is said once while it lasts and tried again on the ticket's next turn,
        which waits either way; an unwell tracker raises, as every read on the turn."""
        tag = _part(tag_event)
        entries = {w.key: f"{details.key}:waiting:{tag}:{_part(w.key)}" for w in waiting}
        acts = {key: self.store.action(entry) for key, entry in entries.items()}
        new = [key for key, act in acts.items() if not act or act[0] != "done"]
        if not new:
            return
        try:
            if any(acts[key] for key in new):  # recorded, not done: the comment may be there from before a crash
                new = self._unposted(details, tag, entries, new)
            if new:
                self._post(details, author, tag, waiting, entries, new)
        except (NotFound, BadRequest) as e:
            if self._refused.get(details.key) != str(e):
                self._refused[details.key] = str(e)
                self.events.emit("task_waiting_comment_refused", task_id=details.key, reason=str(e)[:300])
            return
        self._refused.pop(details.key, None)

    def _unposted(self, details: IssueDetails, tag: str, entries: dict[str, str], new: list[str]) -> list[str]:
        """Of `new`, the tickets no comment of the bot's for this queueing (`tag`, its marker's first part) names in
        its marker; those it names are recorded done."""
        marks = [m.group(1).split(":") for c in self.tracker.comments(details.db_id) if c.author == self.bot
                 for m in MARK.finditer(c.text)]
        named = {part for parts in marks if parts[0] == tag for part in parts[1:]}
        posted = [key for key in new if _part(key) in named]
        with self.store.transaction():
            for key in posted:
                self.store.action_done(entries[key])
        return [key for key in new if key not in posted]

    def _post(self, details: IssueDetails, author: str, tag: str, waiting: tuple[Waiting, ...],
              entries: dict[str, str], new: list[str]) -> None:
        """The comment with every ticket it waits for, its marker naming the queueing (`tag`) and the tickets no
        earlier comment of it did (`new`)."""
        with self.store.transaction():
            for key in new:
                self.store.action_intent(entries[key], details.key, "waiting")
        marker = f"[arceus:waiting:{tag}:{':'.join(_part(key) for key in new)}]"
        self.tracker.add_comment(details.db_id,
                                 f"{waiting_comment(self.tracker.mention(author), waiting)}\n\n{marker}")
        with self.store.transaction():
            for key in new:
                self.store.action_done(entries[key])
