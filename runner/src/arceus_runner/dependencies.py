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

Only the IssueTracker protocol and the store: a tracker that does not read links gives no dependencies, and nothing
waits. Nothing here writes, and nothing of the tickets read reaches the agent.
"""

from __future__ import annotations

from dataclasses import dataclass

from arceus_runner.db import Task, TaskStore
from arceus_runner.http import NotFound
from arceus_runner.integrations import Dependency, IssueDetails, IssueTracker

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


@dataclass(frozen=True)
class Waiting:
    """A ticket another one waits for, and why it is not ready yet, in words a person understands."""
    key: str
    why: str


def _why(task: Task) -> str:
    return TASK_WHY.get(task.state, "not done by the agent yet")


def _agents(task: Task | None) -> bool:
    """The agent's own work: not a ticket people wrote the merge requests of (code_review.py)."""
    return task is not None and not task.people_work


class Dependencies:
    """Whom a queued ticket waits for, from what the tracker says and the runner's own tasks; reads only."""

    def __init__(self, tracker: IssueTracker, store: TaskStore):
        self.tracker = tracker
        self.store = store

    def waiting(self, details: IssueDetails) -> tuple[Waiting, ...]:
        """What the ticket waits for: each ticket it or one of its parents depends on that is not ready, its own
        first. Empty: nothing holds it. Raises BadRequest when the tracker refuses a parent or a ticket it needs."""
        blockers = self.blockers(details)
        if not blockers:
            return ()
        queued = {d.issue_key for d in self.store.accepted_untaken()}
        return tuple(w for d in blockers if (w := self._waits(d, queued)) is not None)

    def blockers(self, details: IssueDetails) -> list[Dependency]:
        """Every ticket it waits for until it is ready: what it depends on, then what each parent up the chain
        depends on, each once; never the ticket itself or one of its parents."""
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
        out: dict[str, Dependency] = {}
        for issue in chain:
            for d in issue.depends_on:
                if d.key not in mine:
                    out.setdefault(d.key, d)
        return list(out.values())

    def _waits(self, d: Dependency, queued: set[str]) -> Waiting | None:
        """Why `d` is not ready, or None when it is. The tracker is read only for a ticket the agent had no task of
        its own for and that is not in its queue: whether the agent built it through its subtasks."""
        if d.closed:
            return None
        task = self.store.task(d.key)
        if _agents(task):
            return None if task.state == "done" else Waiting(d.key, _why(task))
        if d.key in queued:
            return Waiting(d.key, QUEUED)
        try:
            issue = self.tracker.issue(d.key)
        except NotFound:
            return None  # gone: nothing to wait for
        why = self._subtasks(issue, queued)
        return None if why is None else Waiting(d.key, why)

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
