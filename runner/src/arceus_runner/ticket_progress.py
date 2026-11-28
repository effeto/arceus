"""The ticket says what the agent is doing, in the comment that started the attempt now running.

People follow a ticket in the tracker, not in Slack or Grafana: once the runner takes a ticket, people can wait for hours
without a sign of what the agent was doing. So the comment that started the attempt grows a Progress section that
the runner edits in place while the task runs: what happens now, when the attempt started, the agent's latest
actions, the steps so far (the brief delivered, the build, Codex's review and its verdict, a question asked), and the
merge requests once they are open. One comment per attempt, never a new one per step.

The story itself is the runner's (task_history.py): the console's Progress card shows the same lines with the same
times, and it is kept whether or not this section is written. Here only the comment is chosen and edited.

The first attempt writes in the `claim` comment (delivery.claim_on_ticket). A `/continue` writes in the runner's own
"picking this up again" comment, which is the newest on the ticket: left in the claim comment, a third attempt's progress would go on
a whole discussion above where people are reading, where nobody looks for it. When
the section moves on, the comment it leaves is put back as the runner first posted it.

    what changes                                   when the comment is edited
    the state, the engine's step or attempt        at the next look
    only the agent's latest actions                at most every schedule.progress_comment_every
    nothing                                        never: an edit is not a heartbeat

The bot's edits are not silent (the tracker may tell the ticket's watchers), so routine activity is held to the
interval and an unchanged text is never written again.

What it reads: runner.db (the task, its merge requests, its history), and the comment that started the attempt. The
agent's actions are the watcher's safe words (its own one-line descriptions of commands, paths in the workspace),
redacted when they were kept and shown as code, so nothing in them can mention anyone or render as markup. What it
keeps: one runner_state value, `ticket_progress`, per task followed: the comment, the text it took over, what was last
written.

A task is followed from the moment it runs (claimed, dispatched, publishing) until the comment has said how it ended;
a `/continue` later follows it again, in that attempt's own comment. A tracker without edit_comment, or `tracker.progress_comment: false`, leaves the
claim comment as it was posted. Telling must never stop the work: every failure here is an event, and the next look
tries again.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime

from arceus_runner import task_history
from arceus_runner.db import ACTIVE_STATES, Task
from arceus_runner.http import NotFound, ServiceError
from arceus_runner.task_history import ENDED

STATE_KEY = "ticket_progress"
MARKER = "[arceus:claim]"
STARTS = ("[arceus:claim]", "[arceus:continue:")
HEAD = "**Progress**"
SEPARATOR = "\n\n---\n" + HEAD
FORGET_AFTER = 30 * 86400
# What an older runner kept in a followed entry: the history, now task_history's.
HISTORY_FIELDS = ("since", "continues", "steps", "attempt", "step", "state", "recent", "calls")


def _now_words(task: Task, step: tuple[str, str] | None, working: bool = False) -> str:
    """What is happening, in one line. `working`: the agent has used tools in this attempt, so a step that still
    reads as preparation (the engine says `pipeline done` once the brief is out, and nothing more until the gate)
    is not what happens now."""
    if task.state == "claimed":
        return "Preparing the workspace."
    if task.state == "dispatched":
        if not step and not working:
            return "Preparing the brief for the agent."
        if not step:
            return "The agent is reading the code to answer." if task.research else "The agent is working on the change."
        stage, state = step
        if state in ("waiting", "parked"):
            return "Paused: the agent waits for its usage limit to reset; it goes on by itself."
        if stage == "gate.verify" and state == "running":
            return "Building and running the project's checks."
        if stage == "gate.check" and state == "running":
            return "Independent checks of the code and its security."
        if stage == "gate.review" and state == "running":
            return "Codex is reviewing the change."
        if stage == "gate" and state == "running":
            return "The agent finished a pass; checks are starting."
        if stage == "gate.review" and state == "retrying":
            return "The agent is reworking the change after Codex's review."
        if stage in ("outcome", "run"):
            return "The attempt is over; the runner takes its result."
        if not working and (stage in ("pipeline", "compose", "context", "align", "peer-claude", "peer-codex") or
                            (stage == "deliver" and state == "running")):
            return "Preparing the brief for the agent."
        return "The agent is reading the code to answer." if task.research else "The agent is working on the change."
    return {
        "publishing": "Opening merge requests.",
        "needs_input": "Waiting for an answer: the agent's question is in the comments below.",
        "code_review": "The merge requests are open and wait for review.",
        "security_hold": "Paused: a message for the agent waits for a security review.",
        "failed": "Stopped with an error: the reason is in the runner's comment below.",
        "done": "Done.",
        "stopped": "Stopped.",
    }.get(task.state, f"{task.state}.")


def _start_marker(text: str) -> str | None:
    """The marker of a runner comment that starts an attempt, or None."""
    m = re.search(r"\[arceus:(?:claim|continue:[^\]\s]+)\]", text or "")
    return m.group(0) if m else None


def _code(text: str) -> str:
    """An action, kept as task_history.action_text gives it, as inline code."""
    return f"`{text}`" if text else ""


class TicketProgress:
    def __init__(self, delivery, history: task_history.TaskHistory,
                 now: Callable[[], datetime] = lambda: datetime.now(UTC)):
        self.d = delivery
        self.cfg = delivery.cfg
        self.store = delivery.store
        self.events = delivery.events
        self.tracker = delivery.tracker
        self.history = history
        self.now = now
        self.every = self.cfg.schedule.progress_comment_every.total_seconds()
        self.followed: dict[str, dict] = {}
        saved = self.store.state(STATE_KEY)
        if saved and isinstance(saved[0], dict):
            self.followed = saved[0]
        self._take_over_histories()

    def _take_over_histories(self) -> None:
        """An older runner kept each attempt's story inside the comment's entry: it moves to task_history once."""
        moved = False
        for task_id, entry in self.followed.items():
            if not isinstance(entry, dict) or not any(k in entry for k in ("steps", "recent")):
                continue
            if self.history.get(task_id) is None and not entry.get("gone"):
                h = {k: entry[k] for k in HISTORY_FIELDS if k in entry}
                h["continues"] = int(h.get("continues") or self.store.count_actions(f"{task_id}:comment:continue:"))
                h["recent"] = [[t, tool, task_history.action_text(self.events.redact(str(target)))]
                               for t, tool, target in h.get("recent") or []]
                h["closed"] = bool(entry.get("closed"))
                self.history.put(task_id, h)
            entry["written_state"] = entry.get("state")
            for k in (*HISTORY_FIELDS, "calls_seen", "calls_attempt"):
                if k not in ("continues", "since"):
                    entry.pop(k, None)
            moved = True
        if moved:
            self._save()

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.tracker.progress_comment) and callable(getattr(self.tracker, "edit_comment", None))

    def _save(self) -> None:
        self.store.set_state(STATE_KEY, self.followed)

    def tick(self) -> None:
        if not self.enabled:
            return
        now = self.now().timestamp()
        stale = [k for k, e in self.followed.items()
                 if (e.get("closed") or e.get("gone")) and now - float(e.get("edited") or e.get("since") or 0) > FORGET_AFTER]
        if stale:
            for k in stale:
                del self.followed[k]
            self._save()
        running = {t.task_id: t for t in self.store.tasks(*ACTIVE_STATES) if not t.people_work}
        for task_id in sorted(set(running) | {k for k, e in self.followed.items() if not e.get("closed")}):
            task = running.get(task_id) or self.store.task(task_id)
            if task is None or task.people_work:
                self.followed.pop(task_id, None)
                self._save()
                continue
            try:
                self._look(task)
            except ServiceError as e:
                self._problem(task, str(e))
            except Exception as e:
                self._problem(task, f"{type(e).__name__}: {e}")

    def _problem(self, task: Task, reason: str) -> None:
        entry = self.followed.get(task.task_id)
        if entry is not None and entry.get("problem") != reason:
            entry["problem"] = reason
            self._save()
            self.events.emit("progress_comment_failed", task_id=task.task_id, reason=reason)

    def _look(self, task: Task) -> None:
        h = self.history.current(task)
        entry = self.followed.get(task.task_id)
        continues = int(h.get("continues") or 0)
        if entry is None or (entry.get("closed") and task.active) or entry.get("continues") != continues:
            entry = self._follow(task, entry, continues)
            if entry is None:
                return
        if entry.get("leftover") and not self._restore(task, entry["leftover"]):
            pass
        elif entry.get("leftover"):
            del entry["leftover"]
            self._save()
        if entry.get("gone"):
            return
        now = self.now().timestamp()
        body = self.render(task, h)
        digest = hashlib.sha256(body.encode()).hexdigest()[:16]
        if digest == entry.get("digest"):
            if entry.get("written_state") != task.state:
                entry["written_state"] = task.state
                self._save()
            return
        moved = (task.state != entry.get("written_state") or h.get("step") != entry.get("written_step")
                 or h.get("attempt") != entry.get("written_attempt"))
        if not moved and now - float(entry.get("edited") or 0) < self.every:
            return
        text = self.compose(entry, body, now)
        try:
            self.tracker.edit_comment(task.issue_db_id, entry["comment"], text)
        except NotFound:
            entry["gone"] = True
            self._save()
            self.events.emit("progress_comment_gone", task_id=task.task_id, comment=entry["comment"])
            return
        entry.update(digest=digest, edited=now, written_state=task.state, written_step=h.get("step"),
                     written_attempt=h.get("attempt"), problem=None)
        if task.state in ENDED:
            entry["closed"] = True
        self._save()
        self.events.emit("progress_comment_updated", task_id=task.task_id, state=task.state,
                         step="/".join(h.get("step") or []) or None)

    def _follow(self, task: Task, entry: dict | None, continues: int) -> dict | None:
        """Follow a task in the newest comment that started one of its attempts: the claim, or the runner's comment
        for a `/continue` (`continues` of them were journaled). The comment the section leaves is put back."""
        act = self.store.action(f"{task.task_id}:comment:claim")
        if not act or act[0] != "done" or not act[1]:
            return None
        if any(k.startswith(f"{task.task_id}:comment:continue:") for k, *_ in self.store.pending_actions()):
            return None
        bot = self.cfg.tracker.bot_user
        comments = self.tracker.comments(task.issue_db_id)
        starts = [c for c in comments if c.author == bot and _start_marker(c.text)]
        if sum(1 for c in starts if c.text and "[arceus:continue:" in c.text) < continues:
            return None
        if not starts:
            cid = (entry or {}).get("comment") or json.loads(act[1])[0]
            self.followed[task.task_id] = {"comment": cid, "gone": True, "since": self.now().timestamp(),
                                           "continues": continues}
            self._save()
            self.events.emit("progress_comment_gone", task_id=task.task_id, comment=cid)
            return None
        c = max(starts, key=lambda x: x.created or 0)
        marker = _start_marker(c.text)
        base = c.text.split(SEPARATOR, 1)[0].replace(marker, "").rstrip()
        if entry and not entry.get("gone") and entry.get("comment") == c.id:
            entry.update(base=base, marker=marker, closed=False, continues=continues)
        else:
            new = {"comment": c.id, "marker": marker, "base": base, "since": self.now().timestamp(),
                   "continues": continues}
            if entry and not entry.get("gone") and entry.get("comment"):
                old = next((x for x in comments if x.id == entry["comment"]), None)
                if old is not None and SEPARATOR in (old.text or ""):
                    leftover = {"comment": old.id, "text": old.text.split(SEPARATOR, 1)[0].rstrip() + "\n\n" +
                                (_start_marker(old.text) or entry.get("marker") or MARKER)}
                    if not self._restore(task, leftover):
                        new["leftover"] = leftover
            entry = new
        self.followed[task.task_id] = entry
        self._save()
        return entry

    def _restore(self, task: Task, leftover: dict) -> bool:
        """Put the comment the section left back as it reads without the section: one Progress on the ticket at a
        time. What a person changed above the section stays. False: try again at the next look."""
        try:
            self.tracker.edit_comment(task.issue_db_id, leftover["comment"], leftover["text"])
        except NotFound:
            return True
        except ServiceError as e:
            self.events.emit("progress_comment_failed", task_id=task.task_id, reason=f"restoring the old one: {e}")
            return False
        return True

    def _clock(self, epoch: float) -> str:
        return datetime.fromtimestamp(epoch, UTC).astimezone(self.cfg.schedule.tz).strftime("%H:%M")

    def render(self, task: Task, h: dict) -> str:
        """Everything the section says except the time it was written: what decides whether to edit. The lines are
        task_history.view's, the console's Progress card's too."""
        v = task_history.view(task, h, self.cfg.schedule.tz, self.now().timestamp())
        step = tuple(h["step"]) if h.get("step") else None
        lines = [f"**Now:** {_now_words(task, step, v.working)}", "", v.started_words]
        if v.show_actions:
            lines += ["", f"**{task_history.ACTIONS_TITLE}**{v.calls_words}:"]
            lines += [f"- {a.clock} {_code(a.words)}" for a in v.actions] or [task_history.UNDESCRIBED]
        if v.steps:
            lines += ["", "**Steps:**"] + [f"- {s.clock} {s.words}" for s in v.steps]
        mrs = sorted(m.url for m in self.store.task_mrs(task.task_id))
        if mrs:
            lines += ["", "**MRs:**"] + [f"- {u}" for u in mrs]
        return "\n".join(lines)

    def compose(self, entry: dict, body: str, now: float) -> str:
        tz = self.cfg.schedule.tz
        return (f"{entry['base']}{SEPARATOR} · updated {self._clock(now)} ({tz.key}), "
                f"kept up to date while the agent works\n\n{body}\n\n{entry.get('marker') or MARKER}")
