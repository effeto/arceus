"""What every run in the shared workspace does the same way, code reviews (code_review.ReviewAgent) and background
agents (workspace_run.WorkspaceRun) alike: each tick, every run past its start is taken one step further from the
state it is in, and a step that fails is said and tried again on the next tick."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from pathlib import Path

from arceus_runner.engine import EngineError
from arceus_runner.gitops import GitError
from arceus_runner.http import ServiceError
from arceus_runner.times import parse_time

# What one step of a run may fail with and be tried again on the next tick: a service or the engine that does not
# answer, git that refuses, a disk that is full or a file it may not write.
STEP_ERRORS = (ServiceError, EngineError, GitError, OSError)


def step_each(rows: Iterable, steps: dict[str, Callable], failed: Callable[[object, Exception], None]) -> None:
    """Every row one step further, in order, by its state (`row.state`): one that fails is told with `failed` and
    left as it is, and the rows after it go on."""
    for row in rows:
        try:
            steps[row.state](row)
        except STEP_ERRORS as e:
            failed(row, e)


def changed(seen: dict[str, tuple], key: str, reason: str, fields: dict) -> bool:
    """Whether a run's reason to wait (with what it names) differs from the last one told for it: a wait is said once,
    and again only when its reason changes."""
    now = (reason, *sorted((k, str(v)) for k, v in fields.items()))
    if seen.get(key) == now:
        return False
    seen[key] = now
    return True


def write_atomic(path: Path, text: str) -> None:
    """The file whole or not at all: written beside it, then put in its place."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def past(now: datetime, started_at: str | None, timeout: timedelta) -> bool:
    """Whether a run that started at `started_at` (now, when it has not) is past `timeout`."""
    started = parse_time(started_at) if started_at else now
    return now - started > timeout
