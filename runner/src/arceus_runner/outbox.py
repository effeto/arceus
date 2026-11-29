"""The Slack outbox: notifications wait in SQLite and one thread sends them, a second apart, through the project's
webhook; an answer Slack refuses stops the sending until the webhook is fixed, and nothing is lost to a restart."""

from __future__ import annotations

import contextlib
import json
import random
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from arceus_runner.checks import Check
from arceus_runner.config import Backoff, Schedule
from arceus_runner.db import TaskStore
from arceus_runner.events import EventLog
from arceus_runner.slack import Webhook

MIN_GAP = 1.1          # seconds between two posts: Slack takes about one a second per channel
BROKEN_RETRY = 3600    # a webhook Slack refused is tried again this often, in case a person fixed it
DRAIN_SECONDS = 5      # on stop: what is left (the stop itself) gets this long to go out
KEEP_DONE = 30 * 86400  # sent and dropped rows are kept this long, for `doctor` and a look back
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def esc(text: object) -> str:
    """Slack reads &, < and > as markup (<!channel>, <@U…>, links): in someone else's text they are text."""
    return str(text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def working_at(ts: float, schedule: Schedule) -> bool:
    local = datetime.fromtimestamp(ts, UTC).astimezone(schedule.tz)
    wh = schedule.working_hours
    return DAYS[local.weekday()] in wh.days and wh.start <= local.time() < wh.end


class Outbox:
    """slack_outbox and its bookkeeping, over one SQLite connection (the loop's, or the sender thread's own)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def put(self, key: str, kind: str, priority: int, text: str, at: float, expires: float,
            task_id: str | None = None, live_while: dict | None = None) -> bool:
        """False when a message with this key is already there: the same news is told once."""
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO slack_outbox (key, kind, priority, text, task_id, live_while, created_at,"
            " expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (key, kind, priority, text, task_id, json.dumps(live_while) if live_while else None, at, expires))
        return cur.rowcount == 1

    def next_pending(self) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM slack_outbox WHERE status = 'pending' ORDER BY priority, id"
                                 " LIMIT 1").fetchone()

    def pending(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM slack_outbox WHERE status = 'pending'").fetchone()[0]

    def finish(self, row_id: int, status: str, at: float, error: str | None = None) -> None:
        self.conn.execute("UPDATE slack_outbox SET status = ?, done_at = ?, last_error = COALESCE(?, last_error)"
                          " WHERE id = ?", (status, at, error, row_id))

    def attempt_failed(self, row_id: int, error: str, uncertain: bool) -> None:
        self.conn.execute("UPDATE slack_outbox SET attempts = attempts + 1, last_error = ?,"
                          " uncertain = MAX(uncertain, ?) WHERE id = ?", (error, int(uncertain), row_id))

    def status_of(self, key: str) -> str | None:
        row = self.conn.execute("SELECT status FROM slack_outbox WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def prune(self, before: float) -> None:
        self.conn.execute("DELETE FROM slack_outbox WHERE status != 'pending' AND done_at < ?", (before,))

    def meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM slack_meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT INTO slack_meta (key, value) VALUES (?, ?)"
                          " ON CONFLICT (key) DO UPDATE SET value = excluded.value", (key, value))

    def drop_meta(self, key: str) -> None:
        self.conn.execute("DELETE FROM slack_meta WHERE key = ?", (key,))

    def told_states(self) -> dict[str, str]:
        return dict(self.conn.execute("SELECT task_id, sig FROM slack_task_state").fetchall())

    def set_told_state(self, task_id: str, sig: str) -> None:
        self.conn.execute("INSERT INTO slack_task_state (task_id, sig) VALUES (?, ?)"
                          " ON CONFLICT (task_id) DO UPDATE SET sig = excluded.sig", (task_id, sig))

    def still(self, task_id: str | None, live_while: dict) -> bool:
        """Whether what the message assumes still holds: its task in that state (and question), or a runner state
        in slack_meta (an idle spell) still the one it was written in."""
        if "meta" in live_while and self.meta(live_while["meta"]) != live_while.get("value"):
            return False
        if "state" not in live_while:
            return True
        row = self.conn.execute("SELECT state, question_id FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if not row or row[0] != live_while["state"]:
            return False
        return "question_id" not in live_while or row[1] == live_while["question_id"]

    def drop_pending(self, kind: str, at: float, why: str) -> int:
        cur = self.conn.execute("UPDATE slack_outbox SET status = 'dropped', done_at = ?, last_error = ?"
                                " WHERE status = 'pending' AND kind = ?", (at, why, kind))
        return cur.rowcount

    def drop_pending_but(self, kind: str, keep: str, at: float, why: str) -> int:
        """Like drop_pending, sparing the messages whose key matches the GLOB `keep`."""
        cur = self.conn.execute("UPDATE slack_outbox SET status = 'dropped', done_at = ?, last_error = ?"
                                " WHERE status = 'pending' AND kind = ? AND key NOT GLOB ?", (at, why, kind, keep))
        return cur.rowcount


# -- the sender thread ----------------------------------------------------------------------------------------------


class Sender:
    """Posts the outbox, highest priority first, at most one message per MIN_GAP, in a thread of its own. It writes
    to events.jsonl (never through the notifier: a failing Slack does not report itself to Slack) and keeps its
    state in slack_meta for `doctor`."""

    def __init__(self, db_path: Path, webhook: Webhook, project: str, events: EventLog, backoff: Backoff,
                 clock: Callable[[], float] = time.time, rng: Callable[[], float] = random.random,
                 schedule: Schedule | None = None):
        self.db_path = db_path
        self.schedule = schedule  # for messages meant for working hours only
        self.webhook = webhook
        self.project = project
        self.events = events
        self.backoff = backoff
        self.clock = clock
        self.rng = rng
        self.paused_until = 0.0
        self.last_post = 0.0
        self.failures = 0
        self.broken: str | None = None
        self.last_error: str | None = None
        self._ob: Outbox | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def outbox(self) -> Outbox:
        """The thread's own connection: an SQLite connection stays on the thread that opened it."""
        if self._ob is None:
            conn = sqlite3.connect(self.db_path, isolation_level=None, timeout=30)
            conn.row_factory = sqlite3.Row
            self._ob = Outbox(conn)
            # A restart keeps Slack's Retry-After, the backoff and a refused webhook: no post before they allow.
            saved = json.loads(self._ob.meta("webhook") or "{}")
            self.paused_until = max(self.paused_until, float(saved.get("paused_until") or 0))
            self.failures = int(saved.get("failures") or 0)
            self.broken = saved.get("broken") or None
            self.last_error = saved.get("last_error") or None
        return self._ob

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="slack-sender", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop the thread after giving what is left DRAIN_SECONDS to go out (the runner's stop among it)."""
        self._stop.set()
        if self._thread:
            self._thread.join(DRAIN_SECONDS + 15)
        self.webhook.close()

    def _run(self) -> None:
        try:
            with contextlib.suppress(sqlite3.Error):  # a busy database now: pruned at the next start
                self.outbox().prune(self.clock() - KEEP_DONE)
            while not self._stop.is_set():
                self._step()
                self._stop.wait(MIN_GAP)
            deadline = self.clock() + DRAIN_SECONDS
            while self.clock() < deadline and self.outbox().pending() and self.clock() >= self.paused_until:
                self._step()
                time.sleep(MIN_GAP)
        finally:
            if self._ob:
                self._ob.conn.close()

    def _step(self) -> None:
        try:
            self.send_one()
        except Exception as e:  # a bug here must not end the thread: the outbox keeps the messages
            self.events.emit("slack_sender_failed", error=f"{type(e).__name__}: {e}")
            self._stop.wait(30)

    def send_one(self) -> bool:
        """Post the next message that is due. True when a post was made."""
        ob = self.outbox()  # first: it brings back a pause saved by the runner before this one
        now = self.clock()
        if now < self.paused_until or now - self.last_post < MIN_GAP:
            return False
        while True:
            row = ob.next_pending()
            if row is None:
                return False
            if row["expires_at"] <= now:
                ob.finish(row["id"], "dropped", now, "expired")
                self.events.emit("slack_dropped", id=row["id"], kind=row["kind"], reason="expired",
                                 attempts=row["attempts"])
                continue
            live = json.loads(row["live_while"]) if row["live_while"] else {}
            moved = "the task moved on" if "state" in live else "the idle spell ended"
            why = (f"{moved} before it went out" if not ob.still(row["task_id"], live) else
                   "the working day ended before it went out"
                   if live.get("hours") and self.schedule and not working_at(now, self.schedule) else None)
            if why:
                ob.finish(row["id"], "dropped", now, "stale")
                self.events.emit("slack_dropped", id=row["id"], kind=row["kind"], task_id=row["task_id"], reason=why)
                continue
            break
        self.last_post = now
        posted = self.webhook.post(f"{row['text']}\n_{esc(self.project)} · #{row['id']}_")
        if posted.verdict == "sent":
            ob.finish(row["id"], "sent", self.clock())
            self.events.emit("slack_sent", id=row["id"], kind=row["kind"], task_id=row["task_id"],
                             attempts=row["attempts"] + 1, maybe_twice=bool(row["uncertain"]) or None)
            if self.broken or self.failures:
                self.events.emit("slack_restored", after=self.broken or self.last_error)
            self.failures, self.broken, self.last_error = 0, None, None
            self._save_state()
            return True
        if posted.verdict == "rejected":
            ob.finish(row["id"], "rejected", self.clock(), posted.detail)
            self.events.emit("slack_rejected", id=row["id"], kind=row["kind"], reason=posted.detail)
            return True
        ob.attempt_failed(row["id"], posted.detail, posted.uncertain)
        if posted.verdict == "broken":
            if self.broken != posted.detail:
                self.events.emit("slack_webhook_broken", reason=posted.detail, waiting=ob.pending())
            self.broken = posted.detail
            self.paused_until = self.clock() + BROKEN_RETRY
        else:
            self.failures += 1
            self.last_error = posted.detail
            delay = self._backoff()
            if posted.retry_after is not None:
                delay = max(posted.retry_after, MIN_GAP)  # Slack said when: sooner is refused, later is a waste
            self.paused_until = self.clock() + delay
            self.events.emit("slack_retry", id=row["id"], reason=posted.detail, retry_in_s=round(delay),
                             maybe_posted=posted.uncertain or None)
        self._save_state()
        return True

    def _backoff(self) -> float:
        b = self.backoff
        base = min(b.start.total_seconds() * (2 ** (self.failures - 1)), b.max.total_seconds())
        return base * (1 + b.jitter * (2 * self.rng() - 1))

    def _save_state(self) -> None:
        check = self.check()
        self.outbox().set_meta("webhook", json.dumps({
            "status": check.status, "detail": check.detail, "at": self.clock(), "paused_until": self.paused_until,
            "failures": self.failures, "broken": self.broken, "last_error": self.last_error}))

    def check(self) -> Check:
        """Never `fail`: a fail stops new tasks, and Slack being down must not stop the work it reports on."""
        if self.broken:
            return Check("slack.webhook", "warn", f"Slack refuses the webhook ({self.broken}); messages wait in "
                                                  "runner.db. Replace the URL in secrets.env and restart")
        if self.failures >= 3:
            return Check("slack.webhook", "warn", f"Slack unreachable, {self.failures} tries ({self.last_error}); "
                                                  "messages wait in runner.db")
        return Check("slack.webhook", "ok", "posting")


def webhook_state(store: TaskStore) -> Check | None:
    """What the running runner last knew of the webhook, and how many messages wait: for `doctor`."""
    ob = Outbox(store.conn)
    raw = ob.meta("webhook")
    waiting = ob.pending()
    if raw is None:
        return Check("slack.webhook", "ok", f"nothing posted yet; {waiting} waiting") if waiting else None
    data = json.loads(raw)
    return Check("slack.webhook", data["status"], f"{data['detail']}; {waiting} waiting")
