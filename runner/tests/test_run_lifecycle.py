"""What code reviews and background runs share (run_lifecycle.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from arceus_runner.engine import EngineError
from arceus_runner.gitops import GitError
from arceus_runner.http import ServiceError
from arceus_runner.run_lifecycle import changed, step_each


def test_each_run_goes_one_step_in_order_and_one_that_fails_is_told_while_the_rest_go_on():
    rows = [SimpleNamespace(id=n, state=s) for n, s in enumerate(["preparing", "running", "running", "publishing"])]
    log = []  # every step tried and every failure told, in the order they happen

    def run(row):
        log.append((row.id, "run"))
        if row.id == 1:
            raise EngineError("the engine does not answer")

    def publish(row):
        log.append((row.id, "publish"))
        raise OSError(28, "full")
    step_each(rows, {"preparing": lambda r: log.append((r.id, "prep")), "running": run, "publishing": publish},
              lambda row, e: log.append((row.id, f"told {type(e).__name__}")))
    assert log == [(0, "prep"), (1, "run"), (1, "told EngineError"), (2, "run"), (3, "publish"), (3, "told OSError")]


@pytest.mark.parametrize("error", [ServiceError("tracker", "down", 503), GitError("refused"), OSError(13, "denied")])
def test_every_error_a_step_may_end_in_is_told(error):
    told = []
    step_each([SimpleNamespace(id=1, state="running")], {"running": lambda r: (_ for _ in ()).throw(error)},
              lambda row, e: told.append(e))
    assert told == [error]


def test_a_bug_is_not_taken_for_a_step_to_try_again():
    with pytest.raises(KeyError):
        step_each([SimpleNamespace(id=1, state="running")], {"running": lambda r: {}["x"]}, lambda row, e: None)


def test_a_wait_is_told_once_and_again_when_its_reason_changes():
    seen: dict = {}
    assert changed(seen, "r1", "workspace_taken", {"holder": "ACME-1"})
    assert not changed(seen, "r1", "workspace_taken", {"holder": "ACME-1"})
    assert changed(seen, "r1", "engine_busy", {"holder": "ACME-1"})        # another reason, the same fields
    assert not changed(seen, "r1", "engine_busy", {"holder": "ACME-1"})
    assert changed(seen, "r1", "engine_busy", {"holder": "ACME-2"})        # the same reason, other fields
    assert changed(seen, "r2", "engine_busy", {"holder": "ACME-2"})        # each run its own
