"""What the assistant does with tickets besides talking: the engine checks her drafts and runs her investigations
(EngineDesk, one engine task at a time, followed on every step of the loop), and a draft becomes a YouTrack ticket
when a person presses the button (Tickets)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

from assistant.factory import FactoryPolicy
from assistant.store import Draft, Store
from assistant.ticket_engine import SETTLED, EngineError, EngineUnreachable, Said, TicketEngine, task_text
from assistant.youtrack import Client, YouTrackError, marks, strip_footer

log = logging.getLogger("assistant.server")


CLAIM_MARK = "[arceus:claim]"
REJECT_MARK = "[arceus:rejected:"


def draft_mark(d: Draft) -> str:
    """A word that is in this draft's ticket and nowhere else: how a retry finds the ticket it already made. It is
    also the draft's engine task id, so a dispatch after a restart is a duplicate, never a second task."""
    return f"fa-{d.conversation_id[:12]}-{d.id}"


class EngineDesk:
    def __init__(self, settings, store: Store, engine: TicketEngine | None):
        self.s, self.store, self.engine = settings, store, engine

    def step(self) -> None:
        """One engine task at a time, tickets and investigations alike, in the order they were asked for."""
        for d in self.store.preparing():
            if d.prep_task:
                self._isolated(self._poll_ticket, d, "draft", d.prep_task)
        for inv in self.store.investigations_in("running"):
            if inv.prep_task:
                self._isolated(self._poll_investigation, inv, "investigation", inv.prep_task)
        for task_id in self.store.engine_held():
            self._isolated(self._release_if_over, task_id, "held engine task", task_id)
        if any(d.prep_task for d in self.store.preparing()) or \
                any(i.prep_task for i in self.store.investigations_in("running")) or self.store.engine_held():
            return
        waiting = [(d.created_at, "draft", d) for d in self.store.preparing() if not d.prep_task and d.message_id]
        waiting += [(i.created_at, "investigation", i) for i in self.store.investigations_in("running")
                    if not i.prep_task and i.message_id]
        if not waiting:
            return
        _, what, nxt = min(waiting, key=lambda w: w[0])
        if what == "investigation":
            self._start_investigation(nxt)
            return
        if self.engine is None:
            self.store.prep_finished(nxt.id, "unchecked", "checking against the code is not set up")
            return
        task_id = draft_mark(nxt)
        conversation = self._conversation_for(nxt.conversation_id, nxt.message_id)
        try:
            current = {"key": nxt.target_key, "summary": nxt.target_summary or "",
                       "description": strip_footer(nxt.target_before or "")} if nxt.target_key else None
            got = self.engine.start(task_id, *task_text(task_id, nxt.kind, nxt.summary, nxt.description, conversation,
                                                        current=current, project=self.s.project,
                                                        name=self.s.name))
        except EngineError as e:
            self.store.prep_finished(nxt.id, "unchecked", str(e))
            return
        if got != "busy":
            self.store.prep_started_as(nxt.id, task_id)

    def _release_if_over(self, task_id: str) -> None:
        """A task nobody follows any more holds the workspace until the engine says it has no such task or that it is
        over; a state it cannot tell (EngineUnreachable) keeps it held."""
        if self.engine is None:
            self.store.release_engine_task(task_id)
            return
        task = self.engine.task(task_id)  # EngineUnreachable: still held
        if task is None or task.get("state") in SETTLED or task.get("attempt_live") is False:
            self.store.release_engine_task(task_id)

    @staticmethod
    def _isolated(poll, item, what: str, task_id: str) -> None:
        """One engine task's poll: whatever goes wrong in it is logged with its id and leaves the others to be read.
        Its record keeps its task, so it is polled again and nothing new starts in the engine's one workspace."""
        try:
            poll(item)
        except Exception:  # noqa: BLE001 - one task's bad answer must not hide the others
            log.exception("polling %s %s (engine task %s) failed", what, getattr(item, "id", item), task_id)

    def _conversation_for(self, conversation_id: str, upto: int) -> list[Said]:
        """This conversation only, up to a message: its words and its own attachments."""
        return [Said(m.author or "manager", m.text, True, list(m.attachments)) if m.role == "user"
                else Said(self.s.name, m.text, False)
                for m in self.store.messages(conversation_id) if m.role in ("user", "assistant") and m.id <= upto]

    def _start_investigation(self, inv) -> None:
        if self.engine is None:
            self.store.investigation_failed(inv.id, "deeper investigation is not set up")
            return
        task_id = f"fi-{inv.conversation_id[:12]}-{inv.id}"
        try:
            got = self.engine.start(task_id, *task_text(task_id, "research", inv.question, "",
                                                        self._conversation_for(inv.conversation_id, inv.message_id),
                                                        question=inv.question, project=self.s.project,
                                                        name=self.s.name))
        except EngineError as e:
            self.store.investigation_failed(inv.id, str(e))
            return
        if got != "busy":
            self.store.investigation_started(inv.id, task_id)

    def _poll_investigation(self, inv) -> None:
        assert self.engine is not None and inv.prep_task
        if time.time() - (inv.prep_started or time.time()) > self.s.ticket_engine.timeout_s:
            self.store.hold_engine_task(inv.prep_task)  # the engine may still be at it: nothing new starts meanwhile
            self.store.investigation_failed(inv.id, f"the investigation didn't finish within {self.s.ticket_engine.timeout_s // 60} min")
            return
        task = self.engine.task(inv.prep_task)
        if task is None:
            return
        if task.get("state") == "running" and task.get("attempt_live") is False:
            self.store.investigation_failed(inv.id, "the investigation was cut off")
            return
        if task.get("state") not in SETTLED:
            return
        try:
            report, checked, notes = self.engine.report(inv.prep_task, task)
        except EngineUnreachable:
            raise  # not known yet: logged with the task, read again on the next poll
        except EngineError as e:
            self.store.investigation_failed(inv.id, str(e))
            return
        self.store.investigation_found(inv.id, report, checked, notes)

    def _poll_ticket(self, d: Draft) -> None:
        assert self.engine is not None and d.prep_task
        if time.time() - (d.prep_started or time.time()) > self.s.ticket_engine.timeout_s:
            self.store.hold_engine_task(d.prep_task)  # the engine may still be at it: nothing new starts meanwhile
            self.store.prep_finished(d.id, "unchecked", f"the check didn't finish within {self.s.ticket_engine.timeout_s // 60} min")
            return
        task = self.engine.task(d.prep_task)
        if task is None:
            return
        state = task.get("state")
        if state == "running" and task.get("attempt_live") is False:
            self.store.prep_finished(d.id, "unchecked", "the check was cut off")
            return
        if state not in SETTLED:
            return
        try:
            got = self.engine.result(d.prep_task, task)
        except EngineUnreachable:
            raise  # not known yet: logged with the task, read again on the next poll
        except EngineError as e:
            self.store.prep_finished(d.id, "unchecked", str(e))
            return
        self.store.prep_finished(d.id, got.checked, got.notes, got.summary, got.description)


class Tickets:
    def __init__(self, settings, store: Store, policy: Callable[[], FactoryPolicy]):
        self.s, self.store, self.policy = settings, store, policy

    async def make(self, d: Draft, who: str) -> tuple[int, dict]:
        """Create (or apply) a draft's ticket for a person who pressed the button, in the web chat or in Slack."""
        if d.state == "created":
            return 200, d.public()
        creators = self.s.creators(self.store)
        if creators and who.lower() not in creators:
            return 403, {"error": "Only " + self.s.creators_label() + " can create tickets."}
        if not self.s.youtrack.ready:
            self.store.draft_failed(d.id, "YouTrack isn't connected yet: the assistant has no bot token. The draft "
                                          "is saved and can be created as soon as the token is there.")
            return 503, self.store.draft(d.id).public()
        if not self.store.claim_draft(d.id):
            return 409, {"error": "This ticket is already being created or the draft was dismissed."}
        footer = (f"\n\n---\nCreated by the factory assistant from a conversation with {who}"
                  f"{' (' + self.s.project + ')' if self.s.project else ''}. Draft label: {draft_mark(d)}.")
        try:
            made = await asyncio.to_thread(self._update if d.target_key else self._create, d,
                                           self._edit_footer(d, who) if d.target_key else footer)
        except YouTrackError as e:
            self.store.draft_failed(d.id, str(e))
            if e.status in (401, 403) and self.s.expert:
                self.store.add_capability_request(
                    f"youtrack-write-{e.status}", self.s.project,
                    f"The bot's right to create and change tickets in the YouTrack project {self.s.youtrack.project}",
                    f"{who} pressed \"{'Update' if d.target_key else 'Create'} ticket\", YouTrack refused.",
                    "", f"YouTrack {e.status}: {e}", who, None)
            return 502, self.store.draft(d.id).public()
        except Exception as e:  # noqa: BLE001 - the draft must come back, never stay "creating"
            self.store.draft_failed(d.id, f"The ticket was not created: internal error ({type(e).__name__}).")
            return 500, self.store.draft(d.id).public()
        self.store.draft_created(d.id, made["key"], made["url"], made.get("tagged"), who, made.get("board"))
        return 201, self.store.draft(d.id).public()

    def _edit_footer(self, d: Draft, who: str) -> str:
        """Who changed it and from which conversation, with every mark the ticket already carried kept."""
        kept = "".join(f" Draft label: {m}." for m in marks(d.target_before or "") if m != draft_mark(d))
        return (f"\n\n---\nUpdated by the factory assistant from a conversation with {who}"
                f"{' (' + self.s.project + ')' if self.s.project else ''}. Edit label: {draft_mark(d)}.{kept}")

    def _update(self, d: Draft, footer: str) -> dict:
        """Apply an edit. Refused when the ticket changed since the edit was proposed: someone's change would be
        overwritten. Pressed again after an answer was lost, the ticket already holds this text: that is done."""
        client = Client(self.s.youtrack)
        try:
            key = d.target_key or ""
            cur = client.current(key)
            wanted = d.description + footer
            already = cur["summary"] == d.summary and strip_footer(cur["description"]) == strip_footer(wanted) \
                and draft_mark(d) in marks(cur["description"])
            if not already:
                if (cur["summary"], cur["description"]) != (d.target_summary or "", d.target_before or ""):
                    raise YouTrackError(f"{key} was changed after the edit was proposed, and the edit would overwrite "
                                        "those changes. Ask for the edit to be reviewed again, against the current text.")
                client.update(key, d.summary, wanted)
            return {"key": cur["key"], "url": self.s.youtrack.issue_url(cur["key"]), "tagged": None, "board": None}
        finally:
            client.close()

    def _create(self, d: Draft, footer: str) -> dict:
        client = Client(self.s.youtrack)
        try:
            return client.create(d.summary, d.description + footer, d.kind, marker=draft_mark(d))
        finally:
            client.close()

    def status(self, key: str) -> dict:
        """'Taken' is the factory's own word for it: its bot's claim comment, written after the tag that queued the
        ticket. A state alone proves nothing (a person may have moved it, cancelled it, or taken it themselves)."""
        policy = self.policy()
        bot = Client(self.s.youtrack)
        try:
            t = bot.ticket(key)
            tag = bot.tag_setter(t["id"], policy.queue_tag) if policy.queue_tag in t["tags"] else None
            tag_by, tag_at = tag if tag else (None, 0)
            notes = bot.notes_from(t["id"], policy.bot_user, tag_at) if tag and policy.bot_user else []
            return {"state": t["state"], "queued_state": policy.queued_state, "tag": policy.queue_tag,
                    "assignee": t["assignee"], "tag_by": tag_by, "tag_ok": policy.accepts(tag_by),
                    "factory_users": list(policy.allowed_users), "factory_bot": policy.bot_user,
                    "taken": any(CLAIM_MARK in n for n in notes),
                    "rejected": any(REJECT_MARK in n for n in notes)}
        finally:
            bot.close()
