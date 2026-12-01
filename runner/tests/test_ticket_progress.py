"""The comment that says the agent took a ticket also says, while it works, what it is doing.

Once the runner took a ticket, people could wait for hours without a sign of what the agent was doing; the steps and the
agent's activity were only in Slack and Loki. The claim comment now carries a Progress section the runner edits in place.
"""
from __future__ import annotations

import json
from pathlib import Path
from datetime import timedelta

import pytest

from arceus_runner.progress import task_key
from arceus_runner.ticket_progress import MARKER, _now_words

from .conftest import GL_TOKEN
from .harness import take, World

DID = "dispatch-1"


def claim(w: World) -> dict:
    [c] = [c for c in w.yt.comments["2-1"] if MARKER in c["text"]]
    return c


def running(w: World) -> Path:
    """The engine's record of the attempt, with its instance folder, as Bulava keeps it."""
    instance = w.tmp / "instances" / "acme-1"
    instance.mkdir(parents=True, exist_ok=True)
    f = w.cfg.paths.bulava_state / "tasks" / task_key("ACME-1") / "task.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"task_id": "ACME-1", "state": "running",
                             "attempts": [{"n": 1, "dispatch_id": DID, "instance": str(instance)}]}))
    return instance


def step(instance, stage: str, state: str, ms: int, note: str = "", **extra) -> None:
    with (instance / "run-events.jsonl").open("a") as f:
        f.write(json.dumps({"v": 1, "ms": ms, "dispatch_id": DID, "stage": stage, "state": state,
                            **({"note": note} if note else {}), **extra}, ensure_ascii=False) + "\n")


def tool(w: World, instance, description: str, at: str = "2026-10-20T07:01:00Z") -> None:
    (instance / "claude-session-id").write_text("sess-1\n")
    path = w.tmp / "claude-projects" / "-workspace" / "sess-1.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"type": "assistant", "timestamp": at, "message": {"content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "secret stuff", "description": description}}]}})
                + "\n")


def watch(w: World) -> None:
    w.runner.progress.projects_dir = w.tmp / "claude-projects"


def later(w: World, minutes: float) -> None:
    w.now += timedelta(minutes=minutes)
    w.tick()


def test_the_claim_comment_says_at_once_what_happens(w):
    take(w)
    c = claim(w)
    text = c["text"]
    assert text.startswith("The agent has taken this ticket: branch `agent/ACME-1")
    assert "\n\n---\n**Progress** · updated " in text
    assert "**Now:** Preparing the brief for the agent." in text
    assert "taken" in text and "the agent started" in text
    assert text.rstrip().endswith(MARKER) and text.count(MARKER) == 1
    assert len([x for x in w.bot_comments() if "**Progress**" in x]) == 1


def test_steps_and_the_agents_actions_reach_the_ticket(w):
    take(w)
    watch(w)
    instance = running(w)
    tool(w, instance, "warm up")
    later(w, 1)
    edits = w.yt.comment_edits
    step(instance, "deliver", "delivered", 1_792_479_660_000, "The session confirmed it received the brief")
    tool(w, instance, "Read the router of @j.doe's `app`")
    later(w, 1)
    text = claim(w)["text"]
    assert w.yt.comment_edits == edits + 1
    assert "the brief reached the agent" in text
    assert "**Now:** The agent is working on the change." in text
    assert "`Read the router of @j.doe's 'app'`" in text and "secret stuff" not in text
    assert "(2 tool calls in this attempt)" in text  # the call before the first look counts too

    tool(w, instance, "Edit the inspection list")
    later(w, 1)
    assert w.yt.comment_edits == edits + 1 and "Edit the inspection list" not in claim(w)["text"]
    later(w, 5)
    assert w.yt.comment_edits == edits + 2 and "`Edit the inspection list`" in claim(w)["text"]

    step(instance, "gate.review", "running", 1_792_480_000_000)
    later(w, 1)
    assert "**Now:** Codex is reviewing the change." in claim(w)["text"]
    step(instance, "gate.review", "retrying", 1_792_480_100_000, "Sent back for rework · notes: 6")
    later(w, 1)
    text = claim(w)["text"]
    assert "Codex review: sent back for rework (6 remarks)" in text
    assert "**Now:** The agent is reworking the change after Codex's review." in text
    n = w.yt.comment_edits
    later(w, 30)
    assert w.yt.comment_edits == n


def test_a_restart_does_not_write_the_same_again(w):
    take(w)
    n = w.yt.comment_edits
    w.restart()
    later(w, 10)
    assert w.yt.comment_edits == n
    assert claim(w)["text"].count("**Progress**") == 1


def test_the_end_is_said_once(w):
    take(w)
    w.store.update_task("ACME-1", state="failed", reason="the build never passed")
    later(w, 1)
    text = claim(w)["text"]
    assert "**Now:** Stopped with an error: the reason is in the runner's comment below." in text
    assert "the build never passed" not in text
    assert text.startswith("The agent has taken this ticket") and text.count("**Progress**") == 1
    n = w.yt.comment_edits
    later(w, 10)
    later(w, 10)
    assert w.yt.comment_edits == n


def test_a_removed_comment_is_left_alone(w):
    take(w)
    w.yt.comments["2-1"] = [c for c in w.yt.comments["2-1"] if MARKER not in c["text"]]
    w.store.update_task("ACME-1", state="publishing")
    later(w, 1)
    assert w.events_named("progress_comment_gone")
    n = len(w.events_named("progress_comment_gone"))
    later(w, 10)
    assert len(w.events_named("progress_comment_gone")) == n and w.store.task("ACME-1").state == "publishing"


def test_off_leaves_the_claim_comment_as_posted(tmp_path, secrets):
    w = World(tmp_path, secrets, settings={"tracker": {"progress_comment": False}})
    try:
        take(w)
        later(w, 10)
        assert w.yt.comment_edits == 0 and "**Progress**" not in claim(w)["text"]
    finally:
        w.close()


@pytest.mark.parametrize("step, words", [
    (None, "Preparing the brief for the agent."),
    (("compose", "running"), "Preparing the brief for the agent."),
    (("deliver", "done"), "The agent is working on the change."),
    (("gate.verify", "running"), "Building and running the project's checks."),
    (("gate.check", "running"), "Independent checks of the code and its security."),
    (("gate.review", "running"), "Codex is reviewing the change."),
    (("agent", "waiting"), "Paused: the agent waits for its usage limit to reset; it goes on by itself."),
    (("outcome", "declared"), "The attempt is over; the runner takes its result."),
])
def test_what_now_says(w, step, words):
    take(w)
    assert _now_words(w.store.task("ACME-1"), step) == words


def test_the_code_reviewer_reads_the_claim_without_its_progress(tmp_path, secrets):
    from .test_code_review import ask, publish, reviews

    w = World(tmp_path, secrets, settings={"review_agent": {"enabled": True}})
    try:
        publish(w)
        assert "**Progress**" in claim(w)["text"]
        ask(w)
        [call] = reviews(w)
        text = call["argv"][-1]
        assert "The agent has taken this ticket" in text
        assert "**Progress**" not in text and "**Steps:**" not in text
    finally:
        w.close()


def test_steps_told_before_the_comment_is_read_are_kept(w):
    take(w)
    tp = w.runner.ticket_progress
    del tp.followed["ACME-1"]
    w.runner.task_history.step("ACME-1", 1, "deliver", "delivered", 1_792_479_660_000, "")
    w.runner.task_history.step("ACME-1.review-1", 1, "gate", "running", 1_792_479_660_000, "")
    later(w, 1)
    assert "the brief reached the agent" in claim(w)["text"]
    assert w.runner.task_history.get("ACME-1.review-1") is None


def test_a_restart_keeps_the_agents_latest_actions(w):
    take(w)
    watch(w)
    instance = running(w)
    tool(w, instance, "warm up")
    later(w, 1)
    tool(w, instance, "Read the inspection list")
    later(w, 6)
    assert "(2 tool calls in this attempt)" in claim(w)["text"]
    w.restart()
    watch(w)
    tool(w, instance, "Edit the inspection list")  # while the runner was down: counted once, after the restart
    later(w, 1)
    tool(w, instance, "Run the tests")
    later(w, 6)
    text = claim(w)["text"]
    assert "`Read the inspection list`" in text and "`Edit the inspection list`" in text and "`Run the tests`" in text
    assert "(4 tool calls in this attempt)" in text


def resumed(w: World) -> None:
    """The task failed and someone asked it to continue: the runner posts "picking this up again"."""
    take(w)
    w.settle("ACME-1", "failed", review="needs-user", state_reason="needs-user")
    w.tick()
    later(w, 1)
    assert w.store.task("ACME-1").state == "failed"
    w.yt.clock = w.store.task("ACME-1").failed_at_ms + 1000
    w.yt.comment("2-1", "j.doe", "/continue the build box works again")
    w.tick()
    w.tick()
    later(w, 1)


def again(w: World) -> dict:
    [c] = [c for c in w.yt.comments["2-1"] if "[arceus:continue:" in c["text"]]
    return c


def test_opp_346_a_continue_writes_progress_where_people_read(w):
    """The third attempt's progress went on in the claim comment, a whole discussion above: nobody found it."""
    resumed(w)
    assert w.store.task("ACME-1").state == "dispatched"
    text = again(w)["text"]
    assert text.startswith("The agent is picking this up again, as j.doe asked.")
    assert "\n\n---\n**Progress** · updated " in text and "picked up again" in text
    assert "taken" not in text.split("**Steps:**", 1)[1]
    assert text.rstrip().endswith("]") and text.count("[arceus:continue:") == 1 and MARKER not in text
    first = claim(w)["text"]
    assert "**Progress**" not in first and first.rstrip().endswith(MARKER)
    assert len([x for x in w.bot_comments() if "**Progress**" in x]) == 1


def test_a_continue_says_which_attempt(w):
    resumed(w)
    tp = w.runner.ticket_progress
    w.runner.task_history.get("ACME-1")["attempt"] = 2
    tp.followed["ACME-1"]["digest"] = None
    later(w, 6)
    assert "Attempt 2 started " in again(w)["text"]


@pytest.mark.parametrize("step", [None, ("pipeline", "done"), ("compose", "running")])
def test_now_is_the_agents_work_once_it_uses_tools(w, step):
    """The engine says `pipeline done` once the brief is out and nothing more until the gate: the section
    would say "Preparing the brief" for an hour while the agent built and drove an iOS app."""
    take(w)
    assert _now_words(w.store.task("ACME-1"), step, working=True) == "The agent is working on the change."


def test_a_continue_comment_the_tracker_does_not_list_yet_is_waited_for(w, monkeypatch):
    take(w)
    tp = w.runner.ticket_progress
    real = tp.tracker.comments
    lag = {"on": True}
    monkeypatch.setattr(tp.tracker, "comments", lambda db_id: [
        c for c in real(db_id) if not (lag["on"] and "[arceus:continue:" in c.text)])
    w.settle("ACME-1", "failed", review="needs-user", state_reason="needs-user")
    w.tick()
    later(w, 1)
    w.yt.clock = w.store.task("ACME-1").failed_at_ms + 1000
    w.yt.comment("2-1", "j.doe", "/continue")
    w.tick()
    w.tick()
    later(w, 1)
    assert w.store.task("ACME-1").state == "dispatched"
    assert "**Progress**" not in again(w)["text"]
    lag["on"] = False
    later(w, 1)
    assert tp.followed["ACME-1"]["comment"] == again(w)["id"]
    assert "**Progress**" in again(w)["text"] and "**Progress**" not in claim(w)["text"]


def test_the_old_comment_is_put_back_later_when_the_tracker_failed_and_keeps_a_persons_edit(w, monkeypatch):
    from arceus_runner.http import ServiceError

    take(w)
    cid = claim(w)["id"]
    w.yt.comments["2-1"] = [dict(c, text="Edited by a person. " + c["text"]) if c["id"] == cid else c
                            for c in w.yt.comments["2-1"]]
    tp = w.runner.ticket_progress
    real = tp.tracker.edit_comment
    down = {"on": True}

    def edit(db_id, comment_id, text):
        if down["on"] and comment_id == cid:
            raise ServiceError("youtrack", "unavailable", 503)
        return real(db_id, comment_id, text)

    monkeypatch.setattr(tp.tracker, "edit_comment", edit)
    w.settle("ACME-1", "failed", review="needs-user", state_reason="needs-user")
    w.tick()
    w.yt.clock = w.store.task("ACME-1").failed_at_ms + 1000
    w.yt.comment("2-1", "j.doe", "/continue")
    w.tick()
    w.tick()
    later(w, 1)
    assert "**Progress**" in again(w)["text"] and "**Progress**" in claim(w)["text"]
    down["on"] = False
    later(w, 1)
    text = claim(w)["text"]
    assert "**Progress**" not in text and text.startswith("Edited by a person. The agent has taken this ticket")
    assert text.rstrip().endswith(MARKER) and "leftover" not in tp.followed["ACME-1"]


# -- the same story in the console, whether or not the ticket shows it ----------------------------------------------

def console_lines(w: World) -> tuple[str, list[str], list[str]]:
    """The console's Progress card as text: its actions heading, its action lines and its step lines, each in the
    comment's own form ("- 10:01 `words`", "- 10:00 taken")."""
    pytest.importorskip("starlette")
    from arceus_runner.console import status, views_tasks

    def no_metrics(url, timeout=None):
        raise status.httpx.ConnectError("refused")

    real, status.httpx.get = status.httpx.get, no_metrics
    try:
        t = views_tasks.gather(w.cfg, "ACME-1", w.tmp / "config.yaml", now=w.now.timestamp())
    finally:
        status.httpx.get = real
    v = t["progress"]["view"]
    return (f"**Latest agent actions**{v.calls_words}:", [f"- {a.clock} `{a.words}`" for a in v.actions],
            [f"- {s.clock} {s.words}" for s in v.steps])


def section(text: str, head: str) -> list[str]:
    """The lines of one block of the comment's Progress section."""
    part = text.split(head, 1)[1].split("\n\n", 1)[0] if head in text else ""
    return [x for x in part.splitlines() if x.startswith("- ")]


def work(w: World) -> None:
    """An attempt with more actions than are shown, a repeated one, a secret, a long one and Codex's remarks."""
    take(w)
    watch(w)
    instance = running(w)
    step(instance, "deliver", "delivered", int(w.now.timestamp() * 1000))
    for i in range(8):
        tool(w, instance, f"Edit <b>part {i}</b> of the form", at=(w.now + timedelta(seconds=i)).isoformat())
    tool(w, instance, "Edit <b>part 7</b> of the form", at=(w.now + timedelta(seconds=9)).isoformat())
    tool(w, instance, f"Read with the token {GL_TOKEN} " + "x" * 200, at=(w.now + timedelta(seconds=10)).isoformat())
    step(instance, "gate.review", "retrying", int(w.now.timestamp() * 1000), "Sent back for rework · notes: 3")
    later(w, 6)


def test_the_console_shows_the_comments_lines_with_the_same_times(w):
    work(w)
    today = section(claim(w)["text"], "**Steps:**")
    assert today == console_lines(w)[2] and today[0].endswith(" taken") and len(today[0].split(" ")) == 3
    w.now += timedelta(days=1)  # the next day: every line says its date
    later(w, 6)
    text = claim(w)["text"]
    title, actions, steps = console_lines(w)
    assert title in text and "(10 tool calls in this attempt)" in title
    assert actions == section(text, title) and len(actions) == 6
    assert steps == section(text, "**Steps:**")
    assert any("Codex review: sent back for rework (3 remarks)" in s for s in steps)
    yesterday = (w.now - timedelta(days=1)).astimezone(w.cfg.schedule.tz).strftime("%b %d")
    assert all(x.startswith(f"- {yesterday} ") for x in steps + actions)
    # Oldest first, as the agent made them, like the steps: the newest one is the last line.
    assert [a.split(" ", 2)[2].split("`")[1] for a in actions[:5]] == [
        f"Edit <b>part {i}</b> of the form" for i in (3, 4, 5, 6, 7)]
    assert GL_TOKEN not in text and GL_TOKEN not in " ".join(actions) and "<redacted>" in actions[-1]
    assert actions[-1].endswith("…`")


@pytest.mark.parametrize("settings", [{"tracker": {"progress_comment": False}}, None])
def test_the_story_is_kept_when_the_ticket_does_not_show_it(tmp_path, secrets, monkeypatch, settings):
    """With the section off, or a tracker that cannot edit a comment, the console has the same story."""
    w = World(tmp_path, secrets, settings=settings)
    try:
        if settings is None:
            monkeypatch.delattr(type(w.runner.ticket_progress.tracker), "edit_comment", raising=False)
            monkeypatch.setattr(type(w.runner.ticket_progress), "enabled", property(lambda self: False))
        work(w)
        assert "**Progress**" not in claim(w)["text"] and w.yt.comment_edits == 0
        title, actions, steps = console_lines(w)
        assert "(10 tool calls in this attempt)" in title and len(actions) == 6
        assert [s.split(" ", 2)[2] for s in steps] == [
            "taken", "the agent started", "the brief reached the agent",
            "Codex review: sent back for rework (3 remarks)"]
    finally:
        w.close()


def test_the_edit_failing_does_not_stop_the_story(w, monkeypatch):
    from arceus_runner.http import ServiceError

    def down(*a, **k):
        raise ServiceError("youtrack", "unavailable", 503)

    take(w)
    monkeypatch.setattr(w.runner.ticket_progress.tracker, "edit_comment", down)
    watch(w)
    instance = running(w)
    tool(w, instance, "Read the form")
    step(instance, "gate", "running", int(w.now.timestamp() * 1000))
    later(w, 6)
    _title, actions, steps = console_lines(w)
    assert len(actions) == 1 and actions[0].endswith(" `Read the form`")
    assert steps[-1].endswith("the agent finished a pass; checks started")


def test_a_continue_starts_the_console_story_again_at_once(w, monkeypatch):
    """Even while the tracker does not list the "picking this up again" comment yet; a late line of the attempt before
    never comes back."""
    take(w)
    watch(w)
    instance = running(w)
    tool(w, instance, "Read the old form")
    later(w, 1)
    tp = w.runner.ticket_progress
    real = tp.tracker.comments
    monkeypatch.setattr(tp.tracker, "comments", lambda db_id: [c for c in real(db_id) if "[arceus:continue:" not in c.text])
    w.settle("ACME-1", "failed", review="needs-user", state_reason="needs-user")
    w.tick()
    later(w, 1)
    w.yt.clock = w.store.task("ACME-1").failed_at_ms + 1000
    w.yt.comment("2-1", "j.doe", "/continue")
    w.tick()
    w.tick()
    later(w, 1)
    assert w.store.task("ACME-1").state == "dispatched"
    _title, actions, steps = console_lines(w)
    assert [s.split(" ", 2)[2] for s in steps][:1] == ["picked up again"]
    assert "taken" not in [s.split(" ", 2)[2] for s in steps] and actions == []
    # The old attempt's step, read late, stays out.
    w.runner.task_history.step("ACME-1", 1, "gate", "running", int((w.now - timedelta(hours=1)).timestamp() * 1000), "")
    assert "the agent finished a pass; checks started" not in " ".join(console_lines(w)[2])


def test_a_task_that_ended_keeps_its_steps_and_drops_its_actions(w):
    work(w)
    w.store.update_task("ACME-1", state="failed", reason="the build never passed")
    later(w, 1)
    _title, actions, steps = console_lines(w)
    assert actions == [] and steps[-1].endswith(" failed")
    assert section(claim(w)["text"], "**Steps:**") == steps
    w.runner.ticket_progress.followed.clear()  # the comment's own record forgotten: the story stays
    w.restart()
    later(w, 1)
    assert console_lines(w)[2] == steps


def attempt_files(w: World, n: int, did: str, started, prior: list | None = None) -> tuple[Path, list]:
    """Attempt `n` of the engine's record (keeping the earlier ones), with its own folder and Claude session."""
    instance = w.tmp / "instances" / f"acme-1-{n}"
    instance.mkdir(parents=True, exist_ok=True)
    (instance / "claude-session-id").write_text(f"sess-{n}\n")
    attempts = [*(prior or []), {"n": n, "dispatch_id": did, "instance": str(instance),
                                 "started_at": started.isoformat()}]
    f = w.cfg.paths.bulava_state / "tasks" / task_key("ACME-1") / "task.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"task_id": "ACME-1", "state": "running", "attempts": attempts}))
    return instance, attempts


def engine_step(instance: Path, did: str, stage: str, state: str, at, note: str = "") -> None:
    with (instance / "run-events.jsonl").open("a") as f:
        f.write(json.dumps({"v": 1, "ms": int(at.timestamp() * 1000), "dispatch_id": did, "stage": stage,
                            "state": state, **({"note": note} if note else {})}) + "\n")


def session_tool(w: World, n: int, description: str, at) -> None:
    path = w.tmp / "claude-projects" / "-workspace" / f"sess-{n}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"type": "assistant", "timestamp": at.isoformat(), "message": {"content": [
            {"type": "tool_use", "name": "Bash", "input": {"description": description}}]}}) + "\n")


def test_an_attempt_that_ended_before_any_look_is_read_to_its_end(w):
    """The engine finished the attempt and the runner settled it in the same pass, before the watcher read a line of
    it: its steps and its calls are read once before the story says how it ended."""
    take(w)
    watch(w)
    start = w.now
    instance, _ = attempt_files(w, 1, DID, start)
    engine_step(instance, DID, "deliver", "delivered", start + timedelta(seconds=5))
    for i in range(3):
        session_tool(w, 1, f"Edit part {i}", start + timedelta(seconds=10 + i))
    engine_step(instance, DID, "gate.verify", "done", start + timedelta(seconds=20))
    engine_step(instance, DID, "run", "passed", start + timedelta(seconds=30))
    w.store.update_task("ACME-1", state="done")
    later(w, 1)
    h = w.runner.task_history.get("ACME-1")
    assert h["calls"] == 3 and h["closed"]
    words = [s.split(" ", 2)[2] for s in console_lines(w)[2]]
    assert words[-4:] == ["the brief reached the agent", "build and checks passed", "the attempt finished", "done"]
    later(w, 1)  # read once: nothing told twice
    assert [s.split(" ", 2)[2] for s in console_lines(w)[2]] == words and w.runner.task_history.get("ACME-1")["calls"] == 3


def test_a_continue_keeps_the_new_attempts_early_lines_and_drops_the_old_ones_late_lines(w):
    """Bulava starts the new attempt before the runner records the request as accepted: its first step and action
    are earlier than that record and still the new attempt's. A line the old attempt's journal gets late is not."""
    take(w)
    watch(w)
    old, prior = attempt_files(w, 1, DID, w.now)
    engine_step(old, DID, "deliver", "delivered", w.now)
    session_tool(w, 1, "Read the old form", w.now)
    later(w, 1)
    w.settle("ACME-1", "failed", review="needs-user", state_reason="needs-user")
    w.tick()
    later(w, 1)
    w.yt.clock = w.store.task("ACME-1").failed_at_ms + 1000
    w.yt.comment("2-1", "j.doe", "/continue")
    # The engine's new attempt, written before the runner's pass that accepts the request.
    begun = w.now - timedelta(seconds=40)
    new, _ = attempt_files(w, 2, "dispatch-2", begun, prior)
    engine_step(new, "dispatch-2", "deliver", "delivered", begun + timedelta(seconds=5))
    session_tool(w, 2, "Read the new form", begun + timedelta(seconds=8))
    engine_step(old, DID, "gate", "running", begun + timedelta(seconds=20))  # the old attempt's, read late
    w.tick()
    w.tick()
    later(w, 1)
    assert w.store.task("ACME-1").state == "dispatched"
    _title, actions, steps = console_lines(w)
    words = [s.split(" ", 2)[2] for s in steps]
    # The engine wrote its first step before the runner recorded the request: it reads first.
    assert words[:2] == ["the brief reached the agent", "picked up again"]
    assert "the agent finished a pass; checks started" not in words and "taken" not in words
    assert [a.split(" ", 2)[2] for a in actions] == ["`Read the new form`"]
    clock = begun.astimezone(w.cfg.schedule.tz).strftime("%H:%M")
    text = again(w)["text"]
    assert f"Attempt 2 started {clock}." in text
    assert section(text, "**Steps:**") == steps


def test_the_heading_and_the_attempt_line_take_the_same_start(w):
    take(w)
    watch(w)
    first, prior = attempt_files(w, 1, DID, w.now)
    engine_step(first, DID, "deliver", "delivered", w.now)
    later(w, 1)
    retry = w.now + timedelta(minutes=30)
    second, _ = attempt_files(w, 2, "dispatch-2", retry, prior)
    engine_step(second, "dispatch-2", "deliver", "delivered", retry + timedelta(minutes=2))
    w.now = retry + timedelta(minutes=3)
    later(w, 1)
    clock = retry.astimezone(w.cfg.schedule.tz).strftime("%H:%M")
    text = claim(w)["text"]
    assert f"Attempt 2 started {clock}." in text and f"- {clock} attempt 2 started" in section(text, "**Steps:**")
    assert console_lines(w)[2] == section(text, "**Steps:**")


def test_a_task_settled_in_the_first_pass_after_a_restart_is_read_before_anything_was_kept(w):
    """No story at all yet (a runner that starts on a task it took before), and the engine's attempt is over: the
    pass that settles it still reads its steps and calls before saying how it ended."""
    take(w)
    w.store.conn.execute("DELETE FROM runner_state WHERE key = 'task_progress:ACME-1'")
    w.restart()
    watch(w)
    start = w.now
    instance, _ = attempt_files(w, 1, DID, start)
    engine_step(instance, DID, "deliver", "delivered", start + timedelta(seconds=5))
    session_tool(w, 1, "Edit the form", start + timedelta(seconds=10))
    session_tool(w, 1, "Run the tests", start + timedelta(seconds=11))
    engine_step(instance, DID, "run", "passed", start + timedelta(seconds=30))
    assert w.runner.task_history.get("ACME-1") is None
    w.store.update_task("ACME-1", state="done")  # what reconcile does in that first pass
    later(w, 1)
    h = w.runner.task_history.get("ACME-1")
    assert h is not None and h["calls"] == 2 and h["closed"]
    words = [s.split(" ", 2)[2] for s in console_lines(w)[2]]
    # The engine's steps in their own order, and the end after them (this test's clock dates "taken" at the first look).
    assert [x for x in words if x != "taken"][-3:] == ["the brief reached the agent", "the attempt finished", "done"]


def test_a_long_transcript_is_read_to_its_end_before_the_attempt_closes(w, monkeypatch):
    from arceus_runner import progress
    monkeypatch.setattr(progress, "READ_LIMIT", 400)  # every call on a read of its own
    take(w)
    watch(w)
    start = w.now
    instance, _ = attempt_files(w, 1, DID, start)
    for i in range(6):
        session_tool(w, 1, f"Edit part {i} " + "x" * 150, start + timedelta(seconds=i))
    w.store.update_task("ACME-1", state="done")
    later(w, 1)
    assert w.runner.task_history.get("ACME-1")["calls"] == 6


def test_calls_without_a_description_show_their_count_in_both_places(w):
    take(w)
    watch(w)
    instance, _ = attempt_files(w, 1, DID, w.now)
    path = w.tmp / "claude-projects" / "-workspace" / "sess-1.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"type": "assistant", "timestamp": w.now.isoformat(), "message": {"content": [
        {"type": "tool_use", "name": "TodoWrite", "input": {"todos": []}}]}}) + "\n" for _ in range(3)))
    later(w, 6)
    text = claim(w)["text"]
    title, actions, _steps = console_lines(w)
    assert "**Latest agent actions** (3 tool calls in this attempt):\nNone of them has a description to show." in text
    assert title in text and actions == []


def test_an_engine_retry_switches_the_number_start_count_and_actions_together(w):
    """The engine starts its next attempt by itself: the heading, the count and the latest actions all turn to it at
    the same look, before its first call, after it, and after a restart."""
    take(w)
    watch(w)
    first, prior = attempt_files(w, 1, DID, w.now)
    engine_step(first, DID, "deliver", "delivered", w.now)
    session_tool(w, 1, "Edit the old form", w.now)
    session_tool(w, 1, "Run the old tests", w.now + timedelta(seconds=1))
    later(w, 6)
    assert "(2 tool calls in this attempt)" in claim(w)["text"]
    retry = w.now + timedelta(minutes=1)
    second, _ = attempt_files(w, 2, "dispatch-2", retry, prior)
    engine_step(second, "dispatch-2", "deliver", "delivered", retry + timedelta(seconds=5))
    w.now = retry + timedelta(seconds=10)
    later(w, 1)
    clock = retry.astimezone(w.cfg.schedule.tz).strftime("%H:%M")
    text = claim(w)["text"]
    title, actions, _steps = console_lines(w)
    assert f"Attempt 2 started {clock}." in text and "**Latest agent actions**" not in text
    assert actions == [] and "tool calls" not in title
    session_tool(w, 2, "Edit the new form", retry + timedelta(seconds=20))
    later(w, 6)
    text = claim(w)["text"]
    title, actions, _steps = console_lines(w)
    assert "(1 tool call in this attempt)" in title and title in text
    assert [a.split(" ", 2)[2] for a in actions] == ["`Edit the new form`"] and actions == section(text, title)
    w.restart()
    watch(w)
    session_tool(w, 2, "Run the new tests", retry + timedelta(seconds=30))
    later(w, 6)
    title, actions, _steps = console_lines(w)
    assert "(2 tool calls in this attempt)" in title
    assert [a.split(" ", 2)[2] for a in actions] == ["`Edit the new form`", "`Run the new tests`"]


@pytest.mark.parametrize("restart", [False, True])
def test_the_next_attempt_shows_as_soon_as_its_record_is_read(w, restart):
    """The engine has recorded its next attempt and nothing of it is written yet, in its journal or its transcript:
    the story already says that attempt, its start, no calls and no actions, also after a restart."""
    take(w)
    watch(w)
    first, prior = attempt_files(w, 1, DID, w.now)
    engine_step(first, DID, "deliver", "delivered", w.now)
    for i in range(3):
        session_tool(w, 1, f"Edit part {i}", w.now + timedelta(seconds=i))
    later(w, 6)
    assert "(3 tool calls in this attempt)" in claim(w)["text"]
    retry = w.now + timedelta(minutes=1)
    attempt_files(w, 2, "dispatch-2", retry, prior)
    if restart:
        w.restart()
        watch(w)
    w.now = retry + timedelta(seconds=10)
    later(w, 1)
    clock = retry.astimezone(w.cfg.schedule.tz).strftime("%H:%M")
    text = claim(w)["text"]
    title, actions, steps = console_lines(w)
    assert f"Attempt 2 started {clock}." in text and "**Latest agent actions**" not in text
    assert actions == [] and "tool calls" not in title and steps[-1] == f"- {clock} attempt 2 started"
    h = w.runner.task_history.get("ACME-1")
    assert (h["attempt"], h["calls"], h["recent"]) == (2, 0, [])


def test_steps_read_in_time_order_when_the_engine_was_quicker_than_the_runner(w):
    """Bulava's first step of the new attempt is a minute older than the runner's record of the /continue."""
    take(w)
    watch(w)
    old, prior = attempt_files(w, 1, DID, w.now)
    engine_step(old, DID, "deliver", "delivered", w.now)
    later(w, 1)
    w.settle("ACME-1", "failed", review="needs-user", state_reason="needs-user")
    w.tick()
    later(w, 1)
    w.yt.clock = w.store.task("ACME-1").failed_at_ms + 1000
    w.yt.comment("2-1", "j.doe", "/continue")
    begun = w.now - timedelta(minutes=1, seconds=30)
    new, _ = attempt_files(w, 2, "dispatch-2", begun, prior)
    engine_step(new, "dispatch-2", "deliver", "delivered", begun + timedelta(seconds=5))
    w.tick()
    w.tick()
    later(w, 1)
    _title, _actions, steps = console_lines(w)
    times = [w_.split(" ")[1] for w_ in steps]
    assert times == sorted(times) and "picked up again" in " ".join(steps)
    assert section(again(w)["text"], "**Steps:**") == steps


def test_actions_read_in_time_order_on_the_ticket_and_the_console_alike(w):
    """A call with no time of its own is given the time it was read; it is listed by that time, not where it was."""
    take(w)
    watch(w)
    instance = running(w)
    tool(w, instance, "Read the router", at=w.now.isoformat())
    tool(w, instance, "Edit the form", at="")
    tool(w, instance, "Run the tests", at=(w.now + timedelta(seconds=10)).isoformat())
    later(w, 6)
    text = claim(w)["text"]
    title, actions, _steps = console_lines(w)
    assert actions == section(text, title)
    assert [a.split(" ", 2)[2] for a in actions] == ["`Read the router`", "`Run the tests`", "`Edit the form`"]
    assert actions[0].split(" ")[1] < actions[-1].split(" ")[1]


def test_a_verify_step_says_how_long_its_checks_took(w):
    """The engine's gate.verify step carries the round's time, the passes it reused and its longest check; an older
    engine's step carries none of it and reads as before."""
    take(w)
    watch(w)
    instance = running(w)
    t = int(w.now.timestamp() * 1000)
    step(instance, "gate.verify", "failed", t, "Збірка або перевірки не пройшли",
         duration_ms=1_860_000, reused=2, longest={"criterion": "web: e2e against the stack", "duration_ms": 840_000})
    step(instance, "gate.verify", "done", t + 1000, "Збірка й перевірки пройшли")
    later(w, 6)
    steps = section(claim(w)["text"], "**Steps:**")
    assert any(s.endswith("build or checks failed; the agent fixes them "
                          "(31 min; 2 reused; longest check 14 min)") for s in steps)
    assert "web: e2e" not in claim(w)["text"] and "web: e2e" not in w.cfg.paths.events.read_text()  # names stay here
    assert any(s.endswith("build and checks passed") for s in steps)
