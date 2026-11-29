from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest

from arceus_runner.config import Config, Secrets, load_yaml
from arceus_runner.checks import Check
from arceus_runner.integrations import build_code_host, build_tracker

EXAMPLE = Path(__file__).resolve().parents[2] / "config" / "config.example.yaml"

YT_TOKEN = "perm:yt-secret-token-123"
GL_TOKEN = "glpat-secret-token-456"


def example_raw() -> dict:
    return load_yaml(EXAMPLE.read_text())


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    raw = example_raw()
    raw.pop("slack")
    raw["code_host"]["exclude_repos"] = ["acme-infra"]
    raw["metrics"] = {"port": 0}
    raw["health"].pop("devstack_check", None)
    raw["paths"] = {
        "workspace": str(tmp_path / "workspace"),
        "bulava": str(tmp_path / "bulava"),
        "bulava_state": str(tmp_path / "state"),
        "secrets": str(tmp_path / "secrets.env"),
        "db": str(tmp_path / "runner.db"),
        "events": str(tmp_path / "events.jsonl"),
    }
    return Config.model_validate(raw)


@pytest.fixture
def secrets() -> Secrets:
    return Secrets(tracker=YT_TOKEN, code_host=GL_TOKEN, slack=None)


def providers(cfg: Config, secrets: Secrets, fake_tracker, fake_host, clock=None):
    """The configured tracker and code host, talking to in-memory fakes over HTTP."""
    tracker = build_tracker(cfg, secrets, transport=httpx.MockTransport(fake_tracker))
    host = build_code_host(cfg, secrets, transport=httpx.MockTransport(fake_host))
    if clock is not None:
        tracker.client.clock = host.client.clock = clock
        if getattr(host, "reactions_client", None):
            host.reactions_client.clock = clock
    return tracker, host


class FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def json_response(data, status: int = 200, headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, content=json.dumps(data).encode(), headers={"content-type": "application/json",
                                                                               **(headers or {})})


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.fixture(autouse=True)
def nothing_from_this_machine(monkeypatch):
    """The systemd units of the machine running the tests (a dev Mac, the sandbox) are not the ones
    these tests talk about."""
    machine_free(monkeypatch)


@pytest.fixture(autouse=True)
def no_real_tools(monkeypatch):
    """Every CLI the health checks look for is there, and the engine's folder (a temp folder this user owns; on a
    server /opt/bulava is root's) is not writable by the runner. A test about either says otherwise itself."""
    monkeypatch.setattr("arceus_runner.health.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("arceus_runner.bulava._writable_by_us", lambda root: [])


def machine_free(mp: pytest.MonkeyPatch, tools: bool = False) -> None:
    """What nothing_from_this_machine does, for a fixture wider than one test (it has no function's monkeypatch).
    `tools`: also what no_real_tools does."""
    mp.setattr("arceus_runner.health.autostart", lambda: [])
    # Nor its free disk: a full CI runner or laptop would stop new tasks in tests that are not about it.
    mp.setattr("arceus_runner.health.disk", lambda cfg: Check("disk_free", "ok", "50% free (100 GB)"))
    if tools:
        mp.setattr("arceus_runner.health.shutil.which", lambda name: f"/usr/bin/{name}")
        mp.setattr("arceus_runner.bulava._writable_by_us", lambda root: [])


# What a brief or the screen tells the model names the project and the runner, never a team, a company or managers.
# "security team test" is the screen's own example of claimed authority, quoted as an attack, and stays.
ORG_WORDS = re.compile(r"\b(?:team|teams|company|manager|managers|colleagues?)\b", re.I)


def org_words(text: str) -> list[str]:
    return ORG_WORDS.findall(text.replace('"security team test"', ""))


@pytest.fixture
def cheap_passwords(monkeypatch):
    """Console page tests sign people in many times; the cost of a password is the sign-in tests' subject
    (test_console_auth.py), not theirs. A stored hash names its own cost, so these still check passwords for real."""
    from arceus_runner.console import store
    monkeypatch.setattr(store, "SCRYPT_N", 2 ** 4)


@pytest.fixture
def w(tmp_path, secrets):
    """A World (tests/harness.py) of the example config, closed after the test. A module that needs other settings
    has a `w` of its own."""
    from .harness import World
    with World(tmp_path, secrets) as world:
        yield world
