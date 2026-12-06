"""A research ticket's runs: the agent's answer on the ticket instead of a merge request, kept between runs, and the
workspace left clean after each."""

from __future__ import annotations

import json
import re
from pathlib import Path

from arceus_runner.db import Task
from arceus_runner.gitops import GitError
from arceus_runner.replies import unattributed
from arceus_runner.screening import trusted
from arceus_runner.texts import ANSWER_BYTES, CONTINUE, split_answer


class ResearchRuns:
    """Delivery's research runs (Delivery's store, tracker, git and workspace)."""

    def answer(self, task: Task, show: dict, reviewed: bool) -> None:
        """A research ticket's result: the agent's answer on the ticket, whole, and nothing published.

        The answer is copied out of the workspace before anything is posted, so a retry after a crash or a tracker
        failure posts the same text even once the workspace is cleaned. Each piece goes through comment_once:
        pieces posted before a failure are not posted again. The task is done only once every piece is on the
        ticket. Pieces and the copy are named by the research run (research_run), not by the engine's attempt:
        the engine starts counting again when it lost a task and `/continue` started it anew."""
        run = self.research_run(task)
        text, why = self._kept_answer(task, run)
        if not text:
            self._no_answer(task, show, run, why)
            return
        outside = self.outside_said(show) if reviewed else ""
        head = ("Arceus looked into this ticket and changed no code; the answer passed review with notes for a "
                "person, below." if outside else
                "Arceus looked into this ticket and changed no code; the answer passed review." if reviewed else
                "Arceus looked into this ticket and changed no code.")
        foot = [*([outside] if outside else []),
                f"For a follow-up question, reply with a comment that starts with `{CONTINUE}`, followed by the "
                "question."]
        unpublished = self._research_commits(task, show)
        if unpublished:
            foot.insert(0, f"The agent also committed changes on branch `{task.branch}` in "
                           f"{', '.join(unpublished)}. A research ticket publishes nothing, so they stay on the server.")
        pieces = split_answer(text)
        posted = []
        for i, piece in enumerate(pieces, 1):
            parts = [head] if i == 1 else []
            if len(pieces) > 1:
                parts.append(f"**Answer, part {i} of {len(pieces)}**")
            parts.append(piece)
            if i == len(pieces):
                parts += foot
            posted.append(self.comment_once(task, f"answer:{run}:{i}", "\n\n".join(parts)))
        self._leave_clean(task)
        answered = self.cfg.tracker.states.answered_state
        with self.store.transaction():
            self.store.update_task(task.task_id, state="done", reason="answered", question_id=None,
                                   question_at_ms=None, published_at_ms=posted[0][1] if posted[0] else None)
            if answered:
                self.store.action_intent(f"{task.task_id}:state:answered:{run}", task.task_id, "state",
                                         json.dumps({"state": answered, "while": ["done"]}))
            self.journal_tags_on(task, "answered", str(run))
        self.events.emit("task_done", task_id=task.task_id, kind=task.kind, reviewed=reviewed, run=run,
                         comments=len(pieces), answer_chars=len(text), unpublished_commits=unpublished or None)
        self.retry_pending()

    # -- research runs: the start and one per `/continue`, counted in the journal ------------------------

    def research_run(self, task: Task) -> int:
        """The number of the research ticket's current run: 1 for the start, one more for every `/continue`."""
        return self.store.count_actions(f"{task.task_id}:research-run:") + 1

    def _new_research_run(self, task: Task, cid: str) -> None:
        """A `/continue` starts the next run: counted once, by the comment that asked for it."""
        key = f"{task.task_id}:research-run:{cid}"
        if not task.research or self.store.action(key):
            return
        self.store.action_intent(key, task.task_id, "research-run")
        self.store.action_done(key)

    def _no_answer(self, task: Task, show: dict, run: int, why: str) -> None:
        """The run ended without an answer the runner can post. The agent is asked once, saying why, to write it
        where it belongs; a run that was asked already fails, with what the agent said instead."""
        attempt = len(show.get("attempts") or [])
        key = f"{task.task_id}:answer-asked:{run}"
        act = self.store.action(key)
        if act and act[0] == "done":
            summary = unattributed((show.get("outcome") or {}).get("summary") or "").strip()
            self.fail(task, f"the agent did not leave an answer the runner can post ({why})",
                      f"What the agent said instead: {summary}" if summary else "", attempt=attempt)
            return
        if not act:
            self.store.action_intent(key, task.task_id, "answer-asked")
        if not self.workspace.followup_ready(task):
            return  # asked once the workspace is free
        text = (f"The runner cannot post your answer: {why}. Write the whole answer in Markdown to "
                f"`{self.answer_file(task, run)}`, a plain file of at most {ANSWER_BYTES // 1024} KB, commit nothing, and "
                "declare the outcome succeeded_research again.")
        reply = self.engine.send(task_id=task.task_id, message_id=f"answer-{task.task_id}-{run}", source="other",
                                 author=self.cfg.tracker.bot_user, repo=Path(task.repo_path), text=text,
                                 clearance=trusted(text), extra_dirs=self.workspace.extra_dirs_file(task))
        if reply.rc == 6:
            self.events.emit("send_busy", task_id=task.task_id, reason=reply.why())
            return
        if not reply.accepted:
            self.store.action_done(key, "refused")
            self.fail(task, f"the agent did not leave an answer the runner can post ({why}), and the execution "
                            f"engine did not take the request to write it ({reply.why()})", attempt=attempt)
            return
        with self.store.transaction():
            self.store.update_task(task.task_id, state="dispatched", attempt_started=self.now().isoformat())
            self.store.action_done(key, json.dumps({"attempt": reply.data.get("attempt")}))
        self.events.emit("answer_requested", task_id=task.task_id, run=run, reason=why, tier=reply.tier)

    def _answer_copy(self, task: Task, run: int) -> Path:
        return self.cfg.paths.db.parent / "tasks" / task.task_id / f"answer-{run}.md"

    def _kept_answer(self, task: Task, run: int) -> tuple[str, str]:
        """The run's answer as the runner keeps it, read from the agent's file once and kept with the task's other
        files; the names of the tools behind it left out. ("", why) when there is none to post."""
        copy = self._answer_copy(task, run)
        if copy.exists():
            return copy.read_text(encoding="utf-8"), ""
        text, why = self._read_answer(task, run)
        # Nothing in it may pass for the runner's own comment markers (comment_once finds its comments by them).
        text = re.sub(r"\[arceus:", "[arceus :", unattributed(text)).strip()
        if not text:
            return "", why or "the answer file is empty"
        copy.parent.mkdir(parents=True, exist_ok=True)
        tmp = copy.with_name(copy.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(copy)
        return text, ""

    def _read_answer(self, task: Task, run: int) -> tuple[str, str]:
        """The agent's answer file and, when it cannot be posted, why. Read as untrusted: the agent writes the
        folder, and the runner reads with its own rights and posts what it reads. A symlink (it could point at the
        runner's secrets), a file that is not where it should be, or one past the size limit is not read."""
        f = self.answer_file(task, run)
        try:
            if f.is_symlink() or f.parent.is_symlink():
                why = "the answer file is a symbolic link"
            elif not f.is_file():
                return "", f"there is no answer file at {f}"
            elif f.resolve().parent != f.parent.resolve() or f.parent.parent.resolve() != f.parent.parent:
                why = "the answer file is outside the notes folder"
            elif f.stat().st_nlink > 1:
                why = "the answer file is a hard link to another file"
            elif f.stat().st_size > ANSWER_BYTES:
                why = f"the answer file is larger than {ANSWER_BYTES // 1024} KB"
            else:
                return f.read_text(encoding="utf-8", errors="replace"), ""
            self.events.emit("answer_refused", task_id=task.task_id, reason=why)
            return "", why
        except OSError as e:
            self.events.emit("answer_unreadable", task_id=task.task_id, reason=str(e))
            return "", f"the answer file cannot be read ({e.strerror or e})"

    def _research_commits(self, task: Task, show: dict) -> list[str]:
        """The repositories where a research attempt committed anyway: past their base, the home left out."""
        home = self.cfg.paths.workspace.resolve()
        repos = (show.get("receipt") or {}).get("repos") or show.get("repos") or []
        return sorted(Path(r["path"]).name for r in repos
                      if r.get("path") and Path(r["path"]).resolve() != home
                      and (r.get("reviewed_sha") or "") != (r.get("base_sha") or ""))

    def _leave_clean(self, task: Task) -> None:
        """What a research attempt left uncommitted goes to the stash, so the next task does not find the shared
        workspace dirty (a dirty repository refuses its start). Nothing is deleted."""
        for name in self.workspace.names(task):
            path = self.cfg.paths.workspace / name
            try:
                if not (path / ".git").exists() or self.git.is_clean(path):
                    continue
                self._end_unfinished(task, name, path)
                stash = self.git.stash_all(path, f"arceus: what the research of {task.task_id} left")
                self.events.emit("research_leftovers_stashed", task_id=task.task_id, repo=name, stash=stash)
            except GitError as e:
                self.events.emit("research_leftovers_kept", task_id=task.task_id, repo=name, reason=str(e))
