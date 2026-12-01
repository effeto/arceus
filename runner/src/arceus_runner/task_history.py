"""What the current attempt of a task did: the agent's latest actions and the attempt's steps, kept by the runner
whatever the tracker allows.

People follow a long task either on the ticket (the Progress section of the comment that started the attempt,
ticket_progress.py) or on its page in the web console. Both tell the same story in the same words and times, so the
story is kept here once, in runner.db, and each of them only shows it. A tracker that cannot edit comments, or
`tracker.progress_comment: false`, changes nothing here.

    what is kept                                   where it comes from
    the steps, each with its time                  the engine's steps (progress.py on_step) and the task's states
    the agent's latest actions, each with its time the agent's transcript (progress.py on_activity), redacted
    how many tools the agent called this attempt   the same transcript, counted from the engine attempt's start
    where the transcript was read up to            so a restarted runner goes on without missing or counting twice

An attempt is what the ticket calls one: it starts when the runner takes the ticket and again at every `/continue`
the runner accepts (the transaction in delivery._resumed that journals its "picking this up again" comment). A retry
the engine makes inside one attempt is a step, "attempt N started". Each task has one runner_state value,
`task_progress:<task id>`, written only when it changed and kept as long as the task is.

Recording must never stop the work: a failure here is an event, and the next look goes on.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from arceus_runner.db import ACTIVE_STATES, Task
from arceus_runner.times import parse_time

KEY_PREFIX = "task_progress:"
WAITING = ("needs_input", "code_review", "security_hold")
ENDED = ("failed", "done", "stopped")
STEPS_KEPT = 14
RECENT = 6
TARGET_LIMIT = 110

STEP_WORDS = {
    ("deliver", "delivered"): "the brief reached the agent",
    ("gate", "running"): "the agent finished a pass; checks started",
    ("gate.verify", "done"): "build and checks passed",
    ("gate.verify", "failed"): "build or checks failed; the agent fixes them",
    ("gate.check", "done"): "independent code and security checks: nothing to send back",
    ("gate.check", "findings"): "independent checks found problems; sent back to the agent",
    ("gate.check", "skipped"): "independent checks skipped: the build is red",
    ("gate.review", "retrying"): "Codex review: sent back for rework",
    ("gate.review", "verified"): "Codex review: accepted",
    ("run", "needs-user"): "the agent asked a question",
    ("run", "passed"): "the attempt finished",
}
STATE_WORDS = {
    "claimed": "taken",
    "dispatched": "the agent started",
    "publishing": "opening merge requests",
    "needs_input": "waiting for an answer on this ticket",
    "code_review": "merge requests opened for review",
    "security_hold": "waiting for a security review",
    "failed": "failed",
    "done": "done",
    "stopped": "stopped",
}
PICKED_UP = "picked up again"
BACK = "back at work"


def key(task_id: str) -> str:
    return KEY_PREFIX + task_id


def epoch(iso: str | None) -> float:
    """A stored ISO time as epoch seconds; 0 when unknown."""
    try:
        at = parse_time(iso) if iso else None
    except ValueError:
        return 0.0
    if at is None:
        return 0.0
    return (at if at.tzinfo else at.replace(tzinfo=UTC)).timestamp()


def action_text(text: str) -> str:
    """An action as both places show it: one line, at most TARGET_LIMIT characters, no backtick (the ticket shows it
    as inline code, so nothing in it can mention anyone or render as markup)."""
    text = " ".join(str(text).replace("`", "'").split())
    return text[:TARGET_LIMIT] + "…" if len(text) > TARGET_LIMIT else text


def clock(at: float, now: float, tz: ZoneInfo) -> str:
    """A moment as both places show it, in schedule.timezone: the time, and the date too when it is not today."""
    when = datetime.fromtimestamp(at, UTC).astimezone(tz)
    today = datetime.fromtimestamp(now, UTC).astimezone(tz).date()
    return when.strftime("%H:%M") if when.date() == today else when.strftime("%b %d %H:%M")


ACTIONS_TITLE = "Latest agent actions"
# The agent called tools, and none of the calls says what it was about (a description, a workspace path).
UNDESCRIBED = "None of them has a description to show."


def calls_words(calls: int) -> str:
    """What follows the heading of the agent's latest actions: how many tools it called in this attempt."""
    return f" ({calls} tool call{'s' if calls != 1 else ''} in this attempt)" if calls else ""


@dataclass
class Line:
    at: float
    clock: str
    words: str

    @property
    def iso(self) -> str:
        return datetime.fromtimestamp(self.at, UTC).isoformat(timespec="seconds")


@dataclass
class View:
    """What the ticket's Progress section and the console's Progress card both say, line for line."""
    started: str               # when the attempt started, as clock() gives it
    attempt: int               # the engine's attempt number; above 1 the heading names it
    calls: int
    actions: list[Line] = field(default_factory=list)  # oldest first; empty once the task is over
    show_actions: bool = False  # the block of latest actions is shown: the task is not over and the agent acted
    steps: list[Line] = field(default_factory=list)    # oldest first
    working: bool = False      # the agent has used tools in this attempt

    @property
    def started_words(self) -> str:
        return f"Attempt {self.attempt} started {self.started}." if self.attempt > 1 else f"Started {self.started}."

    @property
    def calls_words(self) -> str:
        return calls_words(self.calls)


def view(task: Task, h: dict, tz: ZoneInfo, now: float) -> View:
    recent = h.get("recent") or []
    attempt = int(h.get("attempt") or 0)
    began = float(h.get("attempt_at") or 0) if attempt > 1 else 0.0
    v = View(started=clock(began or float(h.get("since") or now), now, tz), attempt=attempt,
             calls=int(h.get("calls") or 0),
             working=int(h.get("calls") or 0) > 0 or any(float(r[0]) >= epoch(task.attempt_started) for r in recent))
    if task.active or task.state in WAITING:
        # In time order, like the steps; calls at the same moment keep the order the agent made them in.
        v.actions = [Line(float(t), clock(float(t), now, tz), words)
                     for t, _tool, words in sorted(recent, key=lambda x: float(x[0])) if words]
        v.show_actions = bool(v.actions or v.calls)
    # In time order: the engine may write a new attempt's first step before the runner records the `/continue`.
    v.steps = [Line(float(t), clock(float(t), now, tz), words)
               for t, words in sorted(h.get("steps") or [], key=lambda x: float(x[0]))]
    return v


def read(store, task_id: str) -> dict | None:
    """A task's kept history, for anyone who only reads (the console)."""
    found = store.state(key(task_id))
    return found[0] if found and isinstance(found[0], dict) else None


def story(store, task: Task, now: float) -> dict | None:
    """The story of the task's attempt now, for anyone who only reads (the console): the one kept, or a new one from
    the moment the runner accepted a `/continue` (delivery._resumed journals its comment in the same transaction),
    before the runner's next look has kept it. None when nothing was kept for the task."""
    h = read(store, task.task_id)
    continues = store.count_actions(f"{task.task_id}:comment:continue:")
    if h is not None and int(h.get("continues") or 0) != continues:
        h = begin(store, task, h, continues, now)
    return h


def begin(store, task: Task, old: dict | None, continues: int, now: float) -> dict:
    """A new story: the task taken (`continues` 0), or picked up again by its latest `/continue`."""
    if continues:
        since = epoch(task.attempt_started) or now
        words = PICKED_UP
    else:
        row = store.conn.execute("SELECT created_at FROM tasks WHERE task_id = ?", (task.task_id,)).fetchone()
        # The runner takes a ticket and looks here in the same pass; a runner that starts on a task it took earlier
        # still dates "taken" from the record.
        since = min((epoch(row["created_at"]) if row else 0.0) or now, now)
        words = STATE_WORDS["claimed"]
    h: dict = {"since": since, "continues": continues, "steps": []}
    add_step(h, since, words)
    if old:
        # The engine attempts of the story before are over for this one: a line of theirs read from now on stays out.
        # Steps the engine told between the runner accepting the request and this look are the new attempt's.
        for t, w in old.get("steps") or []:
            if float(t) >= since and w not in (BACK, PICKED_UP, STATE_WORDS["claimed"]):
                add_step(h, float(t), w)
        if old.get("step") and any(float(t) >= since for t, _ in old.get("steps") or []):
            h["step"] = old["step"]
        ended = set(old.get("ended") or [])
        for d in (old.get("dispatch"), (old.get("cursor") or {}).get("dispatch")):
            if d:
                ended.add(d)
        h["ended"] = sorted(ended)
    return h


def _attempt(h: dict, attempt: int, at: float) -> None:
    """The engine's attempt `attempt`, started at `at`: the one record the heading and the "attempt N started" step
    both take their number and time from."""
    if attempt == h.get("attempt"):
        return
    if h.get("attempt"):
        h.setdefault("steps", []).append([at, f"attempt {attempt} started"])
    h["attempt"] = attempt
    h["attempt_at"] = at


def _took(ms) -> str:
    s = int(ms) // 1000
    return f"{s} s" if s < 60 else f"{(s + 30) // 60} min"


def verify_timing(t: dict) -> str:
    """How long a round's checks took, from the engine's gate.verify step: " (31 min; 2 reused; longest check 14 min)".
    No check's name: those stay on the server. Empty when the step says nothing usable (an engine before 1.20.11)."""
    try:
        parts = [_took(t["duration_ms"])] if t.get("duration_ms") else []
        if int(t.get("reused") or 0):
            parts.append(f"{int(t['reused'])} reused")
        if t.get("longest_ms"):
            parts.append(f"longest check {_took(t['longest_ms'])}")
    except (TypeError, ValueError):
        return ""
    return f" ({'; '.join(parts)})" if parts else ""


def add_step(h: dict, when: float, words: str, attempt: int = 0, started: float = 0.0) -> None:
    """A step of the story, in the engine's attempt `attempt` (started at `started`) when it names one."""
    steps = h.setdefault("steps", [])
    if attempt:
        _attempt(h, attempt, started or when)
    if steps and steps[-1][1] == words:
        return
    steps.append([when, words])
    if len(steps) > STEPS_KEPT:
        del steps[1:len(steps) - STEPS_KEPT + 1]


class TaskHistory:
    def __init__(self, store, events, watcher, now: Callable[[], datetime] = lambda: datetime.now(UTC)):
        self.store = store
        self.events = events
        self.now = now
        self.watcher = watcher
        self.kept: dict[str, dict] = {}      # task id -> its history, as last written
        self.written: dict[str, str] = {}    # task id -> the JSON last written, so an unchanged one is never again
        # Tasks whose record changed since this moment are looked at even with no story kept yet (a task the runner
        # settled in its first pass after a restart, before anything of it was recorded). SQLite's clock, as the
        # records' own updated_at.
        self.changed_since = self._db_now()
        if watcher is not None:
            watcher.on_step = self.step
            watcher.on_activity = self.activity
            watcher.resume_activity = self.resume

    # -- reading and writing ------------------------------------------------------------------------

    def get(self, task_id: str) -> dict | None:
        if task_id not in self.kept:
            found = read(self.store, task_id)
            if found is None:
                return None
            self.kept[task_id] = found
        return self.kept[task_id]

    def _save(self, task_id: str) -> None:
        h = self.kept[task_id]
        text = json.dumps(h, ensure_ascii=False, sort_keys=True, default=str)
        if self.written.get(task_id) == text:
            return
        self.store.set_state(key(task_id), h)
        self.written[task_id] = text

    def _task(self, task_id: str) -> Task | None:
        task = self.store.task(task_id)
        return None if task is None or task.people_work else task

    def current(self, task: Task) -> dict:
        """The history of the task's attempt now: a new one once the runner accepted a `/continue` (the journaled
        "picking this up again" comment is counted, never read from the tracker)."""
        continues = self.store.count_actions(f"{task.task_id}:comment:continue:")
        h = self.get(task.task_id)
        if h is None or int(h.get("continues") or 0) != continues:
            h = self._begin(task, h, continues)
        return h

    def _begin(self, task: Task, old: dict | None, continues: int) -> dict:
        h = begin(self.store, task, old, continues, self.now().timestamp())
        self.kept[task.task_id] = h
        return h

    def _ours(self, h: dict, dispatch_id: str, when: float, attempt: int = 0, started: float = 0.0) -> bool:
        """Whether a line of the engine belongs to this story: by its dispatch when it has one, by its time if not.
        A dispatch not seen before is the engine's next attempt: its number, its start, its tool calls and the agent's
        latest actions all switch to it together, and the attempt before is over for this story (a late line of it
        stays out). Its lines count however early the engine wrote them, also before the runner recorded the
        `/continue` that started it."""
        if not dispatch_id:
            return when >= float(h.get("since") or 0)
        if dispatch_id in (h.get("ended") or []):
            return False
        if dispatch_id != h.get("dispatch"):
            if h.get("dispatch"):
                h.setdefault("ended", []).append(h["dispatch"])
            h["dispatch"] = dispatch_id
            h.update(calls=0, recent=[])
            h.pop("cursor", None)
            if attempt:
                _attempt(h, attempt, started or when)
        return True

    # -- what the progress watcher tells ------------------------------------------------------------

    def step(self, task_id: str, attempt: int, stage: str, state: str, ms: int, note: str, dispatch_id: str = "",
             started: float = 0.0, timing: dict | None = None) -> None:
        """A new engine step (progress.ProgressWatcher.on_step). Never raises: it is called inside the watcher's look."""
        try:
            task = self._task(task_id)
            if task is None:  # a code review's or a background run's own engine task: no ticket story of its own
                return
            h = self.current(task)
            when = (ms / 1000) if ms else self.now().timestamp()
            if not self._ours(h, dispatch_id, when, attempt, started):
                self._save(task_id)
                return  # an attempt this story has left behind, read late
            h["step"] = [stage, state]
            words = STEP_WORDS.get((stage, state))
            if state in ("waiting", "parked"):
                words = "paused for the usage limit"
            if words and stage == "gate.review" and state == "retrying":
                n = note.rsplit(" ", 1)[-1] if note else ""
                words += f" ({n} remarks)" if n.isdigit() else ""
            if words and stage == "gate.verify" and timing:
                words += verify_timing(timing)
            if words:
                add_step(h, when, words, attempt, started)
            self._save(task_id)
        except Exception as e:
            self.events.emit("task_progress_failed", task_id=task_id, error=f"{type(e).__name__}: {e}")

    def activity(self, p) -> None:
        """The agent's transcript was read further (progress.ProgressWatcher.on_activity): its calls, its latest
        actions and where the reading stands. Never raises."""
        try:
            task = self._task(p.task_id)
            if task is None:
                return
            h = self.current(task)
            if not self._ours(h, p.dispatch_id, self.now().timestamp(), p.attempt, p.started):
                return  # an attempt this story has left behind
            h["calls"] = p.calls
            h["cursor"] = {"dispatch": p.dispatch_id, "transcript": str(p.transcript) if p.transcript else "",
                           "offset": p.transcript_offset, "calls": p.calls}
            new = [[t, tool, action_text(self.events.redact(str(target)))] for t, tool, target in p.recent]
            new = [r for r in new if r[2]]
            if new:
                kept = [r for r in h.get("recent") or [] if r not in new and float(r[0]) <= float(new[0][0])]
                h["recent"] = (kept + new)[-RECENT:]
            self._save(p.task_id)
        except Exception as e:
            self.events.emit("task_progress_failed", task_id=p.task_id, error=f"{type(e).__name__}: {e}")

    def resume(self, task_id: str, dispatch_id: str) -> dict | None:
        """Where the transcript of this engine attempt was read up to, for a watcher that starts on it again (a
        restart): {transcript, offset, calls, recent}. None when nothing of it was kept."""
        try:
            h = self.get(task_id)
        except Exception:
            return None
        cursor = (h or {}).get("cursor") or {}
        if not dispatch_id or cursor.get("dispatch") != dispatch_id or not cursor.get("transcript"):
            return None
        return {**cursor, "recent": [tuple(r) for r in (h or {}).get("recent") or []]}

    # -- every look -----------------------------------------------------------------------------------

    def _db_now(self) -> str:
        return self.store.conn.execute("SELECT strftime('%Y-%m-%dT%H:%M:%fZ', 'now')").fetchone()[0]

    def tick(self) -> None:
        """Follow every task taken and not over, each one that ended since the last look until its end is kept, and
        each one whose record changed since the last look."""
        mark = self._db_now()
        running = {t.task_id: t for t in self.store.tasks(*ACTIVE_STATES) if not t.people_work}
        open_ = {k[len(KEY_PREFIX):] for k in self._open_keys()}
        changed = {r["task_id"] for r in self.store.conn.execute(
            "SELECT task_id FROM tasks WHERE updated_at >= ?", (self.changed_since,)).fetchall()}
        self.changed_since = mark
        for task_id in sorted(set(running) | open_ | changed):
            try:
                task = running.get(task_id) or self.store.task(task_id)
                if task is None or task.people_work:
                    self.store.conn.execute("DELETE FROM runner_state WHERE key = ?", (key(task_id),))
                    self.kept.pop(task_id, None)
                    self.written.pop(task_id, None)
                    continue
                self._look(task)
            except Exception as e:
                self.events.emit("task_progress_failed", task_id=task_id, error=f"{type(e).__name__}: {e}")

    def _open_keys(self) -> list[str]:
        rows = self.store.conn.execute(
            "SELECT key FROM runner_state WHERE substr(key, 1, ?) = ? AND json_extract(value, '$.closed') IS NOT 1",
            (len(KEY_PREFIX), KEY_PREFIX)).fetchall()
        return [r["key"] for r in rows]

    def _look(self, task: Task) -> None:
        h = self.current(task)
        if task.state != h.get("state") and task.state not in ("claimed", "dispatched") and self.watcher is not None:
            # The attempt stopped (over, or waiting on a person) maybe between two looks, maybe before any look read
            # it: its last steps and actions come before the words for where it is now.
            self.watcher.finish(task.task_id)
            h = self.current(task)
        if task.state != h.get("state"):
            back = task.state in ACTIVE_STATES and h.get("state") in (*WAITING, *ENDED)
            add_step(h, self.now().timestamp(), BACK if back else STATE_WORDS.get(task.state, task.state))
            h["state"] = task.state
        h["closed"] = task.state in ENDED
        self._save(task.task_id)
