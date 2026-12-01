"""What a running task is doing between `task_dispatched` and its verdict.

The engine's durable task stream (tasks/<key>/events.jsonl) says only when an attempt starts and
ends. The steps in between (preparation, the brief reaching the session, the gate, the verifier,
Codex's review, a pause for a usage limit) are written to the run's own journal,
<instance>/run-events.jsonl, which goes away with the instance and is shared by every run in that
folder. This module reads that journal for the current attempt, only the lines of its dispatch, and
writes each new step into the runner's events.jsonl as `engine_step`, so it reaches Loki with the
same schema and the same secret redaction as everything else.

The agent's own activity comes from its Claude Code transcript: when it last wrote anything, and
which tools it used since the last look (tool names and the agent's one-line descriptions, never
commands or their output) and how many of them came back as an error. An `agent_activity` line at
most every `activity_every`, and one `agent_quiet` when the agent has written nothing for
`quiet_after` while the step is its own. The attempt's tool calls are counted from its start, and
where the transcript was read up to is handed to `on_activity` (task_history.py keeps it), so a
restarted runner goes on from there through `resume_activity` instead of missing or recounting calls.

Everything here only reads files. A missing or unreadable file is "unknown", never an error: the
task itself is followed by delivery.py through `task show`, whatever happens here.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from arceus_runner.db import ReviewStore
from arceus_runner.events import EventLog
from arceus_runner.times import parse_time

NOTE_LIMIT = 300
RECENT = 6
READ_LIMIT = 16 * 1024 * 1024  # of a transcript per look: a first read of a long session goes on at the next look
# Steps where the agent is expected to be silent: the gate, the verifier and Codex are working, or the
# engine waits for a usage window. A quiet transcript then is not a stuck agent.
NOT_AGENT_STAGES = ("gate", "run", "outcome")
WAITING_STATES = ("waiting", "parked")


def task_key(task_id: str) -> str:
    """The engine's folder name for a task (engine/bin/lib/tasks.sh: task_key)."""
    return "t-" + hashlib.sha256(task_id.encode()).hexdigest()[:20]


def _clip(text: str, limit: int = NOTE_LIMIT) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + "…"


def _when(stamp: object) -> float | None:
    """A transcript entry's ISO time as epoch seconds, None when it has none."""
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        return parse_time(stamp).timestamp()
    except ValueError:
        return None


def jsonl_lines(data: bytes) -> list[dict]:
    """Whole lines only: the last one may still be being written."""
    out = []
    for raw in data.split(b"\n")[:-1]:
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


@dataclass
class Step:
    stage: str
    state: str
    since: float  # epoch seconds
    note: str = ""


@dataclass(frozen=True)
class Liveness:
    """The newest sign of life of one attempt, for its timeout (delivery._check_timeout)."""
    at: float    # epoch seconds: the newest engine line of the attempt or the agent writing its transcript; 0: unknown
    step: str    # where the attempt is, "gate.review (retrying)"; empty when no step was read
    round: int | None = None  # the review round the engine last named for it
    paused: bool = False      # the engine's own record that this attempt waits for a usage window
    pause_cleared_at: float | None = None  # when the engine last cleared a pause in its folder (pause-last.json)
    pause_recorded_at: float | None = None  # when the engine recorded the pause now running (its marker's recorded_at)


@dataclass
class TaskProgress:
    """The picture of one task, kept between looks; the metrics read it."""
    task_id: str
    dispatch_id: str = ""
    attempt: int = 0
    step: Step | None = None
    last_ms: int = 0          # the newest engine line already written out …
    at_last_ms: int = 0       # … and how many of the lines with exactly that time
    observed_at: float = 0.0  # when the engine's files were last read successfully
    transcript: Path | None = None
    transcript_offset: int = 0
    agent_active_at: float | None = None
    tools: Counter = field(default_factory=Counter)
    tool_errors: int = 0      # tool calls whose result came back as an error: a call is not a success
    last_tool: str = ""
    review_round: int | None = None  # the round the engine's last review line named (gate.review … round)
    instance: Path | None = None     # the attempt's folder in the engine, as its record names it
    last_target: str = ""
    activity_emitted_at: float = 0.0
    quiet_reported: bool = False
    journal_sig: tuple = ()   # size and mtime of the journal files at the last read
    problem: str = ""         # the last read error, said once
    calls: int = 0            # tool calls of this attempt, counted from its start
    recent: deque = field(default_factory=lambda: deque(maxlen=RECENT))
    started: float = 0.0      # when the engine started this attempt: earlier transcript lines are another's
    history_until: int = 0    # the transcript's size when first seen: lines up to it are counted, never activity


def tool_target(name: str, args: dict, workspace: Path | tuple[Path, ...]) -> str:
    """A short, safe word on what a tool call was about: the agent's own description of a command,
    a file path below the workspace (or below any of several folders work goes on in), a search pattern. Never the
    command itself."""
    if not isinstance(args, dict):
        return ""
    if name == "Bash":
        return _clip(args.get("description") or "", 120)
    for key in ("file_path", "notebook_path", "path"):
        value = args.get(key)
        if isinstance(value, str) and value:
            p = Path(value)
            for root in (workspace,) if isinstance(workspace, Path) else workspace:
                try:
                    return str(p.resolve().relative_to(root))
                except (ValueError, OSError):
                    continue
            return p.name
    for key in ("description", "skill", "pattern", "query", "url"):
        value = args.get(key)
        if isinstance(value, str) and value:
            return _clip(value, 120)
    return ""


class ProgressWatcher:
    def __init__(self, state_dir: Path, workspace: Path, store: ReviewStore, events: EventLog,
                 now: Callable[[], datetime] = lambda: datetime.now(UTC), *,
                 activity_every: timedelta = timedelta(minutes=1), quiet_after: timedelta = timedelta(minutes=20),
                 projects_dir: Path | None = None, others: tuple[Path, ...] = ()):
        self.state_dir = state_dir
        self.workspace = workspace.resolve()
        # Folders of a run's own beside the workspace (config qa.workspace): paths there are shown below them too.
        self.roots = (self.workspace, *(o.resolve() for o in others))
        self.store = store
        self.events = events
        self.now = now
        self.activity_every = activity_every.total_seconds()
        self.quiet_after = quiet_after.total_seconds()
        self.projects_dir = projects_dir or Path.home() / ".claude" / "projects"
        self.tasks: dict[str, TaskProgress] = {}
        # (task id, attempt, stage, state, ms, note, dispatch id, the attempt's start in epoch seconds)
        self.on_step: Callable[..., None] | None = None
        # Told after every read that moved through the transcript; asked where an attempt's reading stood.
        self.on_activity: Callable[[TaskProgress], None] | None = None
        self.resume_activity: Callable[[str, str], dict | None] | None = None

    # -- one look ---------------------------------------------------------------------------------

    def poll(self) -> None:
        # A code review runs as an engine task of its own (<ticket key>.review-<n>) while its ticket waits in
        # code_review: it is followed by that id, like any dispatched task. Only while the engine has it: before
        # the dispatch there are no steps yet, and once it is restoring the workspace the run's steps are over.
        # A background agent's run (qa-<n>, arch-<n>) the same way.
        active = {t.task_id for t in self.store.tasks("dispatched")} | {r.id for r in self.store.reviews("running")} \
            | {r.id for r in self.store.runs(None, "running")}
        for gone in set(self.tasks) - active:
            # Over, or waiting on a person: nothing runs, nothing more to show. The steps the engine wrote
            # since the last look (the gate's verdict that ended the attempt) are read once more first.
            try:
                self._last_steps(self.tasks[gone])
            except OSError as e:
                self.events.emit("progress_unreadable", task_id=gone, reason=str(e))
            del self.tasks[gone]
        for task_id in sorted(active):
            try:
                self._look(self.tasks.setdefault(task_id, TaskProgress(task_id)))
                why = ""
            except OSError as e:  # a file vanished between two reads: the next look sees the new picture
                why = str(e)
                if why != self.tasks[task_id].problem:
                    self.events.emit("progress_unreadable", task_id=task_id, reason=why)
            self.tasks[task_id].problem = why

    def _look(self, p: TaskProgress) -> None:
        record = self._task_record(p.task_id)
        attempts = (record or {}).get("attempts") or []
        if not attempts:
            return
        last = attempts[-1]
        did = last.get("dispatch_id") or ""
        if did != p.dispatch_id:
            # A new attempt: a fresh cursor and transcript. A restarted runner starts here too, and goes
            # on from the cursor it saved, so the attempt's earlier steps are not written twice.
            fresh = TaskProgress(p.task_id, dispatch_id=did, attempt=last.get("n") or len(attempts),
                                 started=_when(last.get("started_at")) or 0.0)
            self._restore(fresh)
            self.tasks[p.task_id] = p = fresh
            if self.on_activity:  # the attempt is known before it wrote anything: its number, start and no calls yet
                self.on_activity(p)
        instance = Path(last.get("instance") or "")
        if last.get("instance") and instance.is_dir():
            p.instance = instance
            self._read_steps(p, instance)
            self._read_transcript(p, instance)
            p.observed_at = self.now().timestamp()
        self._maybe_report_activity(p)

    def _last_steps(self, p: TaskProgress) -> None:
        """The steps of the attempt being watched that came after the last look; no activity, no new attempt."""
        attempts = (self._task_record(p.task_id) or {}).get("attempts") or []
        last = attempts[-1] if attempts else {}
        instance = Path(last.get("instance") or "")
        if p.dispatch_id and last.get("dispatch_id") == p.dispatch_id and last.get("instance") and instance.is_dir():
            self._read_steps(p, instance)
            self._read_transcript(p, instance)  # what the agent did last: the question it asked, its final edits

    def finish(self, task_id: str) -> None:
        """Read the task's last attempt to its end once more: its steps and the agent's transcript. For an attempt that
        ended between two looks, or before any look read it (the engine finished it and the runner settled it in the
        same pass). What was read before is not told again: the step cursor and the transcript's kept reading say
        where to go on from. Nothing is reported as activity."""
        try:
            attempts = (self._task_record(task_id) or {}).get("attempts") or []
            if not attempts:
                return
            last = attempts[-1]
            did = last.get("dispatch_id") or ""
            p = self.tasks.get(task_id)
            if p is None or p.dispatch_id != did:
                p = TaskProgress(task_id, dispatch_id=did, attempt=last.get("n") or len(attempts),
                                 started=_when(last.get("started_at")) or 0.0)
                self._restore(p)
            instance = Path(last.get("instance") or "")
            if did and last.get("instance") and instance.is_dir():
                self._read_steps(p, instance)
                while True:  # to the transcript's end, a long one read by READ_LIMIT at a time
                    before = (p.transcript, p.transcript_offset)
                    self._read_transcript(p, instance)
                    if (p.transcript, p.transcript_offset) == before or p.transcript is None:
                        break
        except OSError as e:
            self.events.emit("progress_unreadable", task_id=task_id, reason=str(e))

    def _restore(self, p: TaskProgress) -> None:
        """After a restart: go on from the last step written, never write the attempt's steps again."""
        saved = self.store.progress_cursor(p.task_id)
        if saved and saved[0] == p.dispatch_id:
            p.last_ms, p.at_last_ms = saved[1], saved[2]
        read = self.resume_activity(p.task_id, p.dispatch_id) if self.resume_activity else None
        if read:
            p.transcript = Path(read["transcript"])
            p.transcript_offset = int(read.get("offset") or 0)
            p.calls = int(read.get("calls") or 0)
            p.recent.extend(tuple(r) for r in read.get("recent") or [])
            try:
                p.history_until = p.transcript.stat().st_size
            except OSError:
                p.history_until = p.transcript_offset

    def _task_record(self, task_id: str) -> dict | None:
        f = self.state_dir / "tasks" / task_key(task_id) / "task.json"
        try:
            data = json.loads(f.read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("task_id") == task_id else None

    # -- the engine's steps -----------------------------------------------------------------------

    def _read_steps(self, p: TaskProgress, instance: Path) -> None:
        files = [f for f in (instance / "run-events.jsonl.1", instance / "run-events.jsonl") if f.exists()]
        sig = tuple((f.name, st.st_size, st.st_mtime_ns) for f in files for st in [f.stat()])
        if sig == p.journal_sig:
            return
        lines: list[dict] = []
        for f in files:  # the rotated half first: its lines are older
            lines += [x for x in jsonl_lines(f.read_bytes()) if x.get("dispatch_id") == p.dispatch_id]
        lines.sort(key=lambda x: x.get("ms") or 0)  # stable: lines of one millisecond keep their order
        written = 0
        seen_at_ms = 0
        for x in lines:
            if isinstance(x.get("round"), int) and x["round"] > 0:
                p.review_round = x["round"]  # also from lines written before a restart: the round goes on
            ms = x.get("ms") or 0
            if ms == p.last_ms:
                seen_at_ms += 1
            if ms < p.last_ms or (ms == p.last_ms and seen_at_ms <= p.at_last_ms):
                self._set_step(p, x)  # written before (a restart): it still says where the attempt is
                continue
            if ms != p.last_ms:
                p.last_ms, p.at_last_ms = ms, 0
            p.at_last_ms += 1
            seen_at_ms = p.at_last_ms
            self._step(p, x)
            written += 1
        if written:
            self.store.save_progress_cursor(p.task_id, p.dispatch_id, p.last_ms, p.at_last_ms)
        p.journal_sig = sig

    def _step(self, p: TaskProgress, x: dict) -> None:
        stage, state, note = str(x.get("stage") or "?"), str(x.get("state") or "?"), _clip(str(x.get("note") or ""))
        if p.step and (p.step.stage, p.step.state) == (stage, state) and (x.get("heartbeat") is True or p.step.note == note):
            # The engine repeats a step while a long check runs (`heartbeat: true`, every minute, its note counting the
            # minutes): it moves the attempt's newest line (last_ms, its sign of life) and says nothing new, so it is
            # not written out again.
            return
        extra = {k: x.get(k) for k in ("node", "reason", "ms_taken", "resume_at", "result", "disposition", "exit",
                                       "duration_ms", "reused")
                 if x.get(k) not in (None, "")}
        # The longest check's time only: a check's name stays on the server (not in the stream to Loki, not on the ticket).
        longest = x.get("longest") if isinstance(x.get("longest"), dict) else {}
        if longest.get("duration_ms"):
            extra["longest_ms"] = longest["duration_ms"]
        self.events.emit("engine_step", task_id=p.task_id, attempt=p.attempt, stage=str(x.get("stage") or "?"),
                         state=str(x.get("state") or "?"), note=_clip(str(x.get("note") or "")) or None,
                         at=x.get("at"), **extra)
        self._set_step(p, x)
        if self.on_step:
            # How long a round's checks took (gate.verify: duration_ms, reused, longest), for the story's step line.
            timing = {k: extra[k] for k in ("duration_ms", "reused", "longest_ms") if k in extra}
            self.on_step(p.task_id, p.attempt, str(x.get("stage") or "?"), str(x.get("state") or "?"),
                         int(x.get("ms") or 0), _clip(str(x.get("note") or "")), p.dispatch_id, p.started,
                         timing=timing or None)

    def _set_step(self, p: TaskProgress, x: dict) -> None:
        stage, state = str(x.get("stage") or "?"), str(x.get("state") or "?")
        if p.step and (p.step.stage, p.step.state) == (stage, state):
            return
        since = (x.get("ms") or 0) / 1000 or self.now().timestamp()
        p.step = Step(stage, state, since, _clip(str(x.get("note") or "")))
        p.quiet_reported = False

    # -- the agent's transcript -------------------------------------------------------------------

    def _find_transcript(self, instance: Path) -> Path | None:
        try:
            sid = (instance / "claude-session-id").read_text().strip()
        except OSError:
            return None
        if not sid or "/" in sid:
            return None
        try:  # the engine remembers where it found it: "<session id>\t<path>"
            csid, cpath = (instance / ".transcript-path").read_text().strip().split("\t", 1)
            if csid == sid and Path(cpath).is_file():
                return Path(cpath)
        except (OSError, ValueError):
            pass
        return next(iter(self.projects_dir.glob(f"*/{sid}.jsonl")), None)

    def _read_transcript(self, p: TaskProgress, instance: Path) -> None:
        path = self._find_transcript(instance)
        if path is None:
            return
        if path != p.transcript:
            # First sight (a new session, or a runner with no record of how far it read): from the start, counting
            # only this attempt's calls. What was written before now is history, not activity: it is counted and
            # kept as the latest actions, never reported as the last minute's work.
            p.transcript = path
            p.transcript_offset = 0
            p.history_until = path.stat().st_size
        st = path.stat()
        p.agent_active_at = st.st_mtime
        if st.st_size < p.transcript_offset:
            p.transcript_offset = 0
        if st.st_size == p.transcript_offset:
            return
        with path.open("rb") as f:
            f.seek(p.transcript_offset)
            data = f.read(READ_LIMIT)
        cut = data.rfind(b"\n") + 1
        # One line longer than a whole read (a huge tool result): skipped, its rest is no whole line either.
        whole = data[:cut] if cut or len(data) < READ_LIMIT else data
        pos = p.transcript_offset
        p.transcript_offset += len(whole)
        for raw in whole.split(b"\n")[:-1] if cut else []:
            pos += len(raw) + 1
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            at = _when(entry.get("timestamp"))
            if p.started and at is not None and at < p.started:
                continue  # an earlier attempt in the same session
            live = pos > p.history_until
            if entry.get("type") == "user" and not live:
                continue
            if entry.get("type") == "user":
                content = (entry.get("message") or {}).get("content")
                p.tool_errors += sum(1 for part in content if isinstance(part, dict)
                                     and part.get("type") == "tool_result" and part.get("is_error") is True) \
                    if isinstance(content, list) else 0
                continue
            if entry.get("type") != "assistant":
                continue
            for part in (entry.get("message") or {}).get("content") or []:
                if isinstance(part, dict) and part.get("type") == "tool_use":
                    name = str(part.get("name") or "?")
                    if live:
                        p.tools[name] += 1
                    p.calls += 1
                    p.last_tool, p.last_target = name, tool_target(name, part.get("input") or {}, self.roots)
                    if p.last_target and not (p.recent and p.recent[-1][2] == p.last_target):
                        p.recent.append((at or self.now().timestamp(), name, p.last_target))
        if self.on_activity:
            self.on_activity(p)

    def _agent_turn(self, p: TaskProgress) -> bool:
        """Whether the agent should be the one producing output now."""
        if not p.step:
            return True
        if p.step.state in WAITING_STATES:
            return False
        return not p.step.stage.startswith(NOT_AGENT_STAGES)

    def _maybe_report_activity(self, p: TaskProgress) -> None:
        now = self.now().timestamp()
        if (p.tools or p.tool_errors) and now - p.activity_emitted_at >= self.activity_every:
            self.events.emit("agent_activity", task_id=p.task_id, attempt=p.attempt, tools=sum(p.tools.values()),
                             by_tool=dict(p.tools.most_common(6)), errors=p.tool_errors or None,
                             last_tool=p.last_tool, last_target=p.last_target or None,
                             step=p.step.stage if p.step else None)
            p.tools.clear()
            p.tool_errors = 0
            p.activity_emitted_at = now
            p.quiet_reported = False
        quiet = self.quiet_seconds(p)
        if quiet is None:
            return
        if quiet >= self.quiet_after and not p.quiet_reported:
            self.events.emit("agent_quiet", task_id=p.task_id, attempt=p.attempt, minutes=round(quiet / 60),
                             step=p.step.stage if p.step else None)
            p.quiet_reported = True
        elif quiet < self.quiet_after:
            p.quiet_reported = False

    def quiet_seconds(self, p: TaskProgress) -> float | None:
        """How long the agent has written nothing while the step is its own; None when it is not its turn
        or its transcript is unknown. Counted from the step's start at most: a new step is a new chance."""
        if p.agent_active_at is None or not self._agent_turn(p):
            return None
        return max(0.0, self.now().timestamp() - max(p.agent_active_at, p.step.since if p.step else 0))

    def liveness(self, task_id: str, dispatch_id: str) -> Liveness:
        """The newest sign of life of the attempt `dispatch_id`: a line the engine wrote for it (a step, or the
        heartbeat it repeats while a long check runs) or the agent writing its transcript. The attempt's files are
        read now, so a decision about it never rests on an older look (a runner that has just started has none).
        `at` is 0 when nothing of this attempt could be read (its record or folder unreadable, another attempt's
        dispatch): then the attempt counts from its start, and what an earlier attempt did never counts for it."""
        try:
            self._look(self.tasks.setdefault(task_id, TaskProgress(task_id)))
        except OSError as e:
            self.events.emit("progress_unreadable", task_id=task_id, reason=str(e))
        p = self.tasks[task_id]
        if not dispatch_id or p.dispatch_id != dispatch_id or not p.observed_at:
            return Liveness(0.0, "")
        at = max(p.last_ms / 1000 if p.last_ms else 0.0, p.agent_active_at or 0.0)
        marker = self._limit_pause(p)
        recorded = marker.get("recorded_at") if marker else None
        return Liveness(at, f"{p.step.stage} ({p.step.state})" if p.step else "", p.review_round,
                        marker is not None, self._pause_cleared_at(p),
                        float(recorded) if isinstance(recorded, (int, float)) and recorded > 0 else None)

    @staticmethod
    def _pause_cleared_at(p: TaskProgress) -> float | None:
        """When Bulava last took a pause off the attempt's folder (supervisor-lib.sh _pause_drop: pause-last.json)."""
        if not p.instance:
            return None
        try:
            at = json.loads((p.instance / "pause-last.json").read_text()).get("cleared_at")
        except (OSError, ValueError, AttributeError):
            return None
        return float(at) if isinstance(at, (int, float)) and at > 0 else None

    def _limit_pause(self, p: TaskProgress) -> dict | None:
        """The record of this attempt standing paused for a usage window, or None: `paused-for-limit.json` in its
        folder, which Bulava's watchdog and review gate write (pause_record) stamped with the dispatch it belongs to
        and when (recorded_at). A marker left by another attempt, or none, is no pause of this one."""
        if not p.instance or not p.dispatch_id:
            return None
        try:
            rec = json.loads((p.instance / "paused-for-limit.json").read_text())
        except (OSError, ValueError):
            return None
        # The same marker parks a run whose reviewer cannot be reached ("reviewer unreachable"): that is no wait for a
        # usage window. Bulava's own reasons for one: "usage limit seen in the worker pane", "usage guard",
        # "codex usage guard".
        ok = isinstance(rec, dict) and rec.get("dispatch_id") == p.dispatch_id and "usage" in str(rec.get("reason") or "")
        return rec if ok else None

    # -- for the metrics --------------------------------------------------------------------------

    def snapshot(self) -> list[TaskProgress]:
        return list(self.tasks.values())
