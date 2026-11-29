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
    done, told = [], []

    def run(row):
        if row.id == 1:
            raise EngineError("the engine does not answer")
        done.append((row.id, "run"))
    step_each(rows, {"preparing": lambda r: done.append((r.id, "prep")), "running": run,
                     "publishing": lambda r: (_ for _ in ()).throw(OSError(28, "full"))},
              lambda row, e: told.append((row.id, type(e).__name__)))
    assert done == [(0, "prep"), (2, "run")]
    assert told == [(1, "EngineError"), (3, "OSError")]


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
    assert changed(seen, "r1", "workspace_taken", {"holder": "ACME-2"})
    assert changed(seen, "r2", "workspace_taken", {"holder": "ACME-2"})  # each run its own
