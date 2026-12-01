"""What the tests that run the runner whole share: World (a runner against a fake Bulava, fake YouTrack and GitLab and
real git with local origins), and the steps most of them take."""

from __future__ import annotations

import atexit
import copy
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from arceus_runner import loop
from arceus_runner.config import Config
from arceus_runner.dockerops import DockerError
from arceus_runner.db import ReviewStore as TaskStore
from arceus_runner.engine import Engine
from arceus_runner.events import EventLog
from arceus_runner.gitops import Git, GitAuth
from arceus_runner.relevance import Classify, Relevance

from .conftest import GL_TOKEN, FakeClock, example_raw, providers, read_events
from .fakes import FakeGitLab, FakeScreen, FakeYouTrack

FAKE_ENGINE = Path(__file__).with_name("fake_engine.py")
NOW = datetime(2026, 10, 20, 7, 0, tzinfo=UTC)


def git(repo: Path, *args: str) -> str:
    """git in `repo`, as someone with a name and an email: commits never depend on the machine's own git config."""
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                          capture_output=True, text=True).stdout.strip()


REPOS = ("acme-platform", "acme-theme", "acme-infra")
_template: Path | None = None


def _origins_template() -> Path:
    """The origins and their seed clones, made once per test process and copied into each World:
    every test still gets repositories of its own, without paying for git init, commit and push."""
    global _template
    if _template is None:
        root = Path(tempfile.mkdtemp(prefix="arceus-origins-"))
        atexit.register(shutil.rmtree, root, True)
        for name in REPOS:
            origin, seed = root / "origin" / f"{name}.git", root / "seed" / name
            subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
            subprocess.run(["git", "init", "-q", "-b", "main", str(seed)], check=True)
            git(seed, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "init")
            git(seed, "push", "-q", str(origin), "main")
        _template = root
    return _template


class World:
    def __init__(self, tmp: Path, secrets, engine_dir: Path | None = None, engine_env: dict | None = None,
                 settings: dict | None = None, relevance: Classify | None = None):
        self.tmp = tmp
        self.engine_env = dict(engine_env or {})
        if engine_dir is None:
            # The fake engine's tmux server is its own too (fake_engine.tmux): such a test never asks a real tmux.
            # The real engine (test_real_engine.py) starts its workers in a real one.
            fakebin = tmp / "fakebin"
            fakebin.mkdir(parents=True, exist_ok=True)
            (fakebin / "tmux").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_ENGINE}" tmux "$@"\n')
            (fakebin / "tmux").chmod(0o755)
            self.engine_env = {"PATH": f"{fakebin}:/usr/local/bin:/usr/bin:/bin", **self.engine_env}
            engine_dir = tmp / "engine"
            (engine_dir / "bin").mkdir(parents=True)
            for script, cmd in (("dispatch.sh", "dispatch"), ("worker-send.sh", "worker-send"),
                                ("night-shift.sh", "night-shift"), ("claude-usage.sh", "claude-usage"),
                                ("codex-usage.sh", "codex-usage")):
                f = engine_dir / "bin" / script
                f.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_ENGINE}" {cmd} "$@"\n')
                f.chmod(0o755)
        (tmp / "bulava.env").write_text("CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat01-test\n")
        (tmp / "bulava.env").chmod(0o600)

        # origins: a bare repository with one commit on main for every repository of the group
        for part in ("origin", "seed"):
            shutil.copytree(_origins_template() / part, tmp / part)
        self.origins = {name: tmp / "origin" / f"{name}.git" for name in REPOS}
        self.origin = self.origins["acme-platform"]

        raw = example_raw()
        raw.pop("slack")
        raw["mode"] = "live"
        raw["code_host"]["exclude_repos"] = ["acme-infra"]
        raw["paths"] = {
            "workspace": str(tmp / "workspace"), "bulava": str(engine_dir), "bulava_state": str(tmp / "state"),
            "bulava_env": str(tmp / "bulava.env"), "secrets": str(tmp / "secrets.env"),
            "db": str(tmp / "runner.db"), "events": str(tmp / "events.jsonl"),
        }
        raw["bulava"]["mcp_config"] = None
        raw["health"].pop("devstack_check", None)
        for section, values in (settings or {}).items():  # a test's own settings, section by section
            raw[section] = {**raw.get(section, {}), **values} if isinstance(values, dict) else values
        self.cfg = Config.model_validate(raw)
        self.secrets = secrets
        self.clock = FakeClock()
        self.now = NOW
        self.yt = FakeYouTrack()
        self.gl = FakeGitLab()
        self.screen = FakeScreen()
        # The relevance classifier (a FakeRelevance) the runner asks, or None: off. A test switches it with restart().
        self.relevance = Relevance(self.cfg.relevance, relevance) if relevance is not None else None
        for name, origin in self.origins.items():
            self.gl.urls[name] = str(origin)
        self.store = TaskStore(self.cfg.paths.db)
        self.events = EventLog(self.cfg.paths.events, self.cfg.project, redact=secrets.values())
        self.runner = self._runner()

    def _runner(self) -> loop.Runner:
        tracker, host = providers(self.cfg, self.secrets, self.yt, self.gl, self.clock)
        g = Git(GitAuth(self.cfg.code_host.url, "bot", GL_TOKEN), "ACME Agent", "bot@example.com")
        return loop.Runner(self.cfg, self.store, self.events, tracker, host, now=lambda: self.now, mono=self.clock,
                           engine=Engine(self.cfg, extra_env=self.engine_env), git=g, classify=self.screen,
                           relevance=self.relevance)

    def tick(self) -> None:
        self.runner.tick()
        self.clock.advance(600)
        # A tick is 10 minutes, the engine's doctor interval (loop.DOCTOR_EVERY): left alone, every tick would run
        # the doctor and both usage scripts, three processes the test does not ask for. It runs on the first tick;
        # a test that changes what the doctor says calls doctor_due().
        self.runner.next_due["doctor"] = max(self.runner.next_due["doctor"], self.clock() + 10 ** 9)

    def doctor_due(self) -> None:
        """The engine's doctor and usage are read again on the next tick."""
        self.runner.next_due["doctor"] = 0.0

    def close(self) -> None:
        self.events.close()
        self.store.close()

    def __enter__(self) -> World:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def restart(self) -> None:
        self.store.close()
        self.store = TaskStore(self.cfg.paths.db)
        self.runner = self._runner()

    # -- the fake engine's state --
    def engine_state(self) -> dict:
        f = self.cfg.paths.bulava_state / "fake-engine.json"
        return json.loads(f.read_text()) if f.exists() else {"tasks": {}, "calls": [], "next_rc": {}}

    def set_engine(self, fn) -> None:
        s = self.engine_state()
        fn(s)
        self.cfg.paths.bulava_state.mkdir(parents=True, exist_ok=True)
        (self.cfg.paths.bulava_state / "fake-engine.json").write_text(json.dumps(s))

    def calls(self, cmd: str) -> list[dict]:
        return [c for c in self.engine_state()["calls"] if c["cmd"] == cmd]

    @property
    def repo(self) -> Path:
        return self.cfg.paths.workspace / "acme-platform"

    def agent_commits(self, name: str = "feature.txt") -> str:
        (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / name).write_text("work\n")
        git(self.repo, "add", name)
        git(self.repo, "commit", "-q", "-m", f"add {name}")
        return git(self.repo, "rev-parse", "HEAD")

    def settle(self, task_id: str, state: str, review: str = "passed", reviewed: str | None = None, **extra) -> None:
        reviewed = reviewed or git(self.repo, "rev-parse", "HEAD")

        def fn(s):
            t = s["tasks"][task_id]
            t.update(state=state, attempt_live=False, state_reason=extra.pop("state_reason", review), **extra)
            t["attempts"][-1]["ended_at"] = "now"
            # Every repository the engine knows for the task, each at its HEAD now (this one at `reviewed`).
            t["receipt"] = {"review": review, "repos": [{
                "path": r["path"], "branch": t["branch"], "base_sha": r["base_sha"],
                "reviewed_sha": reviewed if Path(r["path"]) == self.repo else git(Path(r["path"]), "rev-parse", "HEAD"),
                "clean": True} for r in t["repos"]]}
        self.set_engine(fn)

    def events_named(self, *names) -> list[dict]:
        return [e for e in read_events(self.cfg.paths.events) if e["event"] in names]

    def bot_comments(self, db_id: str = "2-1") -> list[str]:
        return [c["text"] for c in self.yt.comments.get(db_id, []) if c["author"]["login"] == self.yt.login]

    def remote_branch(self, branch: str, repo: str = "acme-platform") -> str | None:
        out = subprocess.run(["git", "-C", str(self.origins[repo]), "rev-parse", "--verify", "-q",
                              f"refs/heads/{branch}"], capture_output=True, text=True).stdout.strip()
        return out or None


def take(w: World, n: int = 1, author: str = "j.doe", summary: str = "Fix login page") -> str:
    db_id = w.yt.add_issue(n, (f"a{n}", author, "+agent"))
    w.yt.issues[-1]["summary"] = summary
    w.tick()
    return db_id


# -- runs of the background agents and reviews: the engine's side, the same for each kind ----------------------------

def ended(w: World, rid: str, state: str = "done", **record) -> None:
    """The engine's record of task `rid` ends in `state` (with `record` beside it), and a tick reads it."""
    w.set_engine(lambda s: s["tasks"][rid].update(state=state, attempt_live=False, **record))
    w.tick()


def agent_folder(w: World, kind: str, rid: str) -> Path:
    """Where a background run of `kind` (qa, arch, secops) writes its report."""
    return w.cfg.paths.workspace / ".arceus" / kind / rid


def run_result(w: World, rid: str) -> dict:
    return json.loads(w.store.run(rid).result)


def brief_of(w: World, rid: str) -> str:
    """The text the engine was given for task `rid`."""
    [call] = [c for c in w.calls("dispatch") if c["argv"][c["argv"].index("--task-id") + 1] == rid]
    return call["argv"][-1]


T0 = datetime(2026, 10, 20, 7, 0, tzinfo=UTC)  # what FakeDocker's containers were made at, and the cleanup tests' "now"


def iso(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


class FakeDocker:
    def __init__(self):
        self.cs: dict[str, dict] = {}
        self.vols: dict[str, dict] = {}
        self.nets: dict[str, dict] = {}
        self.imgs: dict[str, dict] = {}
        self.deadline = None
        self.calls: list[tuple] = []
        self.fail: set[str] = set()  # ids whose removal fails

    def available(self) -> bool:
        return True

    def add(self, cid: str, *, status: str = "exited", created: datetime, finished: datetime | None = None,
            labels: dict | None = None, binds: tuple = (), volumes: tuple = (), networks: tuple = (),
            image: str = "sha256:postgres", auto_remove: bool = False) -> None:
        self.cs[cid] = {
            "Id": cid, "Name": f"/{cid}", "Created": iso(created), "Image": image,
            "State": {"Status": status, "FinishedAt": iso(finished) if finished else "0001-01-01T00:00:00Z"},
            "Config": {"Labels": labels or {}, "Image": "postgres:16"}, "HostConfig": {"AutoRemove": auto_remove},
            "Mounts": [{"Type": "bind", "Source": b} for b in binds] + [{"Type": "volume", "Name": v} for v in volumes],
            "NetworkSettings": {"Networks": {n: {} for n in networks}},
        }

    def add_volume(self, name: str, labels: dict | None = None, created: datetime = T0 - timedelta(days=1)) -> None:
        self.vols[name] = {"Name": name, "Labels": labels or {}, "CreatedAt": iso(created)}

    def network(self, nid: str) -> dict | None:
        return copy.deepcopy(self.nets.get(nid))

    def volume(self, name: str) -> dict | None:
        return copy.deepcopy(self.vols.get(name))

    def add_network(self, nid: str, name: str, created: datetime, labels: dict | None = None,
                    running: tuple = ()) -> None:
        self.nets[nid] = {"Id": nid, "Name": name, "Created": iso(created), "Labels": labels or {},
                          "Containers": {cid: {} for cid in running}}

    def containers(self) -> list[dict]:
        return copy.deepcopy(list(self.cs.values()))

    def labelled_mounts(self, label: str, disposable: str) -> list[tuple[str, bool, list[str]]]:
        self.calls.append(("ps", label))
        out = []
        for c in self.cs.values():
            labels = c["Config"]["Labels"]
            names = [m["Name"] for m in c["Mounts"] if m.get("Type") == "volume" and len(m["Name"]) == 64]
            if labels.get(label) and names:
                out.append((labels[label], labels.get(disposable) == "true" or c["HostConfig"]["AutoRemove"], names))
        return out

    def container(self, cid: str) -> dict | None:
        return copy.deepcopy(self.cs.get(cid))

    def volumes(self) -> list[dict]:
        return copy.deepcopy(list(self.vols.values()))

    def networks(self) -> list[dict]:
        return copy.deepcopy(list(self.nets.values()))

    def dangling_images(self) -> list[str]:
        return sorted(i for i, img in self.imgs.items() if not img["RepoTags"])

    def add_image(self, iid: str, tags: tuple = (), labels: dict | None = None, size: int = 1 << 30,
                  created: datetime = T0 - timedelta(days=2)) -> None:
        self.imgs[iid] = {"Id": iid, "RepoTags": list(tags), "Config": {"Labels": labels or {}}, "Size": size,
                          "Created": iso(created)}

    def add_dangling(self, n: int, created: datetime = T0 - timedelta(days=2)) -> None:
        """`n` untagged images nothing labels: old builds a newer one took the tag from."""
        for k in range(n):
            self.add_image(f"sha256:{len(self.imgs) + k:064x}", created=created)

    def image(self, iid: str) -> dict | None:
        return copy.deepcopy(self.imgs.get(iid))

    now = T0  # the daemon's clock
    cache: list[tuple[datetime, int]] = []  # build cache records: (last used, bytes)
    says_total = True  # `builder prune` ends with "Total: <size>"

    def prune_build_cache(self, unused_for: timedelta) -> int | None:
        self.calls.append(("builder prune", unused_for))
        if "build-cache" in self.fail:
            raise DockerError("docker builder prune: error")
        old = [r for r in self.cache if self.now - r[0] >= unused_for]  # BuildKit: by the last use
        self.cache = [r for r in self.cache if r not in old]
        return sum(b for _t, b in old) if self.says_total else None

    def images(self) -> list[dict]:
        return copy.deepcopy(list(self.imgs.values()))

    df_rows: dict = {}  # what `docker system df` would say, by type
    sizes: dict = {}  # what `docker system df -v` would say: {"volumes": {name: bytes}, "images": {id: (own, total)}}

    def usage(self) -> dict:
        return copy.deepcopy(self.sizes)

    def disk_usage(self) -> dict:
        """`df_rows` as set; else Docker's totals of what there is (every image here is its own layers)."""
        rows = copy.deepcopy(self.df_rows)
        if self.df_broken is not None:
            return self.df_broken
        # Docker prints every type, "0B" when there is none.
        if "Images" not in rows:
            rows["Images"] = {"Type": "Images", "Size": f"{sum(i['Size'] for i in self.imgs.values())}B"}
        if "Build Cache" not in rows:
            rows["Build Cache"] = {"Type": "Build Cache", "Size": f"{sum(b for _t, b in self.cache)}B",
                                   "Reclaimable": f"{sum(b for _t, b in self.cache)}B"}
        return rows

    df_broken: dict | None = None  # what `docker system df` says instead, once set

    def remove_image(self, iid: str) -> None:
        self.calls.append(("image rm", iid))
        if any(c.get("Image") == iid for c in self.cs.values()):
            raise DockerError("docker image rm: conflict: unable to delete (must be forced) - image is being used")
        del self.imgs[iid]

    def stop(self, cid: str) -> None:
        self.calls.append(("stop", cid))
        self.cs[cid]["State"]["Status"] = "exited"

    def remove_container(self, cid: str, volumes: bool = True) -> None:
        self.calls.append(("rm", cid) if volumes else ("rm (volumes stay)", cid))
        for n in self.nets.values():
            n["Containers"].pop(cid, None)
        if cid in self.fail:
            raise DockerError("docker rm: device or resource busy")
        if self.cs[cid]["State"]["Status"] == "running":
            raise DockerError("docker rm: cannot remove a running container")
        mounts = self.cs.pop(cid)["Mounts"]
        if volumes:  # `rm -v`: its anonymous volumes that no other container uses go with it, as Docker does
            for m in mounts:
                v = self.vols.get(m.get("Name"))
                if v and "com.docker.volume.anonymous" in v["Labels"] and not any(
                        om.get("Name") == v["Name"] for c in self.cs.values() for om in c["Mounts"]):
                    del self.vols[v["Name"]]

    def remove_network(self, nid: str) -> None:
        self.calls.append(("network rm", nid))
        if nid in self.fail:
            raise DockerError("docker network rm: error while removing network")
        del self.nets[nid]

    def remove_volume(self, name: str) -> None:
        self.calls.append(("volume rm", name))
        if any(m.get("Name") == name for c in self.cs.values() for m in c["Mounts"]):
            raise DockerError("docker volume rm: volume is in use")
        del self.vols[name]
