"""A code review's verdict as the runner reads it: the reviewer's file, read defensively into what the runner acts
on, and the checks that decide which findings stand on what they name."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from arceus_runner.integrations import Note
from arceus_runner.replies import unattributed

MAX_FILE_BYTES = 512 * 1024
MAX_TEXT = 3000
MAX_ITEMS = 30
VERDICTS = ("ready", "changes", "unsure")
# Whether the reviewer looked at what people see: "none" when the change alters nothing a person sees or operates.
UI = ("checked", "not_run", "none")
# What a "fit" finding stands on, so that it is the project's way and not the reviewer's taste: a rule written in the
# project's notes or a repository's CLAUDE.md / AGENTS.md, existing code that already does the same job, code in the
# change that does nothing or goes the long way round, a change nobody asked for.
FIT_BASES = ("rule", "existing", "needless", "unasked")
NO_UI = "the reviewer did not say whether it changes what people see and whether it looked"
BUILD = ("passed", "failed", "not_run")
# failed_before: tests fail, and the same ones fail on the target branch without the change: not the MR's doing.
TESTS = ("passed", "failed", "failed_before", "not_run", "none")
_MARKER = re.compile(r"<!--\s*arceus", re.IGNORECASE)
MAX_OPTIONS = 4                       # answers a reviewer may offer to its question


def _clean(value: object, limit: int = MAX_TEXT) -> str:
    """Text the reviewer wrote, as the runner may post it: plain, no reply markers, no model labels, bounded."""
    if not isinstance(value, str):
        return ""
    text = unattributed(_MARKER.sub("<!-- ", value)).strip()
    if len(text) <= limit:
        return text
    # Cut at the last whole word, so a name in the text is never left half there; a text with no space in its
    # second half (a path, a long identifier) is cut where the limit falls.
    head = text[:limit]
    if not text[limit].isspace():
        space = max(head.rfind(" "), head.rfind("\n"))
        if space > limit // 2:
            head = head[:space]
    return head.rstrip() + " …"


def load_verdict(path: Path, labels: set[str], max_suggestions: int) -> tuple[dict[str, dict], str, list[str]]:
    """The reviewer's verdict for each MR of the review, its summary, and one line per thing left out.

    The file is the reviewer's, so it is read defensively: only the MRs of this review, known values
    only (anything else reads as not shown), plain text, a bounded number of entries. A file shaped in
    a way nobody foresaw is no verdict, never an error that would keep the workspace held."""
    try:
        return _load_verdict(path, labels, max_suggestions)
    except (TypeError, AttributeError, ValueError, OSError) as e:
        return {}, "", [f"the verdict file could not be read ({type(e).__name__})"]


def _load_verdict(path: Path, labels: set[str], max_suggestions: int) -> tuple[dict[str, dict], str, list[str]]:
    if not path.is_file() or path.is_symlink():
        return {}, "", ["the reviewer wrote no verdict file"]
    if path.stat().st_size > MAX_FILE_BYTES:
        return {}, "", [f"the verdict file is larger than {MAX_FILE_BYTES} bytes"]
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return {}, "", [f"the verdict file is not JSON ({type(e).__name__})"]
    if not isinstance(data, dict) or not isinstance(data.get("mrs"), list):
        return {}, "", ["the verdict file has no list of merge requests"]
    out: dict[str, dict] = {}
    problems: list[str] = []
    for i, e in enumerate(data["mrs"]):
        label = e.get("mr") if isinstance(e, dict) else None
        if not isinstance(label, str) or label not in labels:
            problems.append(f"entry {i}: {label!r} is not a merge request of this review")
            continue
        if label in out:
            # Two verdicts for one MR: which one the reviewer meant cannot be told, so neither is a pass.
            out[label]["doubts"].append("the reviewer gave it more than one verdict")
            continue
        # What the reviewer wrote for this MR and the runner could not read: the verdict is then not a pass.
        doubts: list[str] = []
        for field in ("findings", "attention", "deploy"):
            if e.get(field) is not None and not isinstance(e.get(field), list):
                doubts.append(f"its `{field}` is not a list, so what the reviewer meant there is not known")
        findings, suggestions = [], 0
        for f in e.get("findings") if isinstance(e.get("findings"), list) else []:
            if not isinstance(f, dict) or not _clean(f.get("text")):
                doubts.append("one of its findings has no readable text")
                continue
            # A blocker counts only with what it breaks and how ordinary use reaches it. Without both, or with an
            # unknown severity, it is "unsupported": not a pass, and not a fix for the agent either.
            breaks, reached_by = _clean(f.get("breaks"), 800), _clean(f.get("reached_by"), 800)
            # A "fit" finding goes to the author only with what it stands on; without it, it is the reviewer's taste
            # and reads as a suggestion.
            basis = f.get("basis") if f.get("basis") in FIT_BASES else ""
            evidence = _clean(f.get("evidence"), 800) if basis else ""
            at = f.get("line")
            fit = f.get("severity") == "fit" and bool(_clean(f.get("file"), 300)) and _backed(basis, evidence) \
                and isinstance(at, int) and not isinstance(at, bool) and at > 0
            if f.get("severity") == "suggestion" or f.get("severity") == "fit" and not fit:
                severity = "suggestion"
                suggestions += 1
                if suggestions > max_suggestions:
                    continue
            elif fit:
                severity = "fit"
            elif f.get("severity") == "blocker" and breaks and reached_by:
                severity = "blocker"
            else:
                severity = "unsupported"
            line = f.get("line") if isinstance(f.get("line"), int) and not isinstance(f.get("line"), bool) else None
            findings.append({"severity": severity, "text": _clean(f.get("text"), 1500),
                             "file": _clean(f.get("file"), 300), "line": line,
                             "breaks": breaks, "reached_by": reached_by} |
                            ({"basis": basis, "evidence": evidence} if severity == "fit" else {}))
        attention = []
        for a in e.get("attention") if isinstance(e.get("attention"), list) else []:
            if not isinstance(a, dict) or not (_clean(a.get("file")) or _clean(a.get("why"))):
                doubts.append("one of its points for a person's attention is not readable")
                continue
            attention.append({"file": _clean(a.get("file"), 300), "why": _clean(a.get("why"), 800)})
        deploy = []
        for a in e.get("deploy") if isinstance(e.get("deploy"), list) else []:
            what = _clean(a.get("what") or a.get("why"), 800) if isinstance(a, dict) else ""
            if not what:
                doubts.append("one of its notes for whoever deploys it is not readable")
                continue
            deploy.append({"file": _clean(a.get("file"), 300), "what": what})
        met = e.get("requirements_met")
        scope = [{"what": _clean(x.get("what"), 400), "asked_by": _clean(x.get("asked_by"), 400),
                  "existing": _clean(x.get("existing"), 400)}
                 for x in (e.get("scope") if isinstance(e.get("scope"), list) else []) if isinstance(x, dict)]
        ui = e.get("ui") if e.get("ui") in UI else None
        if ui is None:
            doubts.append(NO_UI)
        elif ui == "checked" and not _clean(e.get("ui_checked")):
            doubts.append("the reviewer says it looked at what people see, but not at what")
        out[label] = {
            "verdict": e.get("verdict") if e.get("verdict") in VERDICTS else "unsure",
            "requirements_met": met if isinstance(met, bool) else None,
            "build": e.get("build") if e.get("build") in BUILD else "not_run",
            "tests": e.get("tests") if e.get("tests") in TESTS else "not_run",
            # The commands and what they showed: a careful review lists many, and a note has room for them.
            "checked": _clean(e.get("checked")),
            "unsure_because": _clean(e.get("unsure_because"), 1500),
            # With "unsure", the decision people make and the answers they can pick: the ticket leads with them.
            "question": _clean(e.get("question"), 500),
            "options": [o for o in (_clean(x, 400) for x in (e.get("options") if isinstance(e.get("options"), list)
                                                             else [])) if o][:MAX_OPTIONS],
            "ui": ui or "not_run",
            "ui_checked": _clean(e.get("ui_checked"), 1500),
            "scope": scope[:MAX_ITEMS * 2],
            "findings": findings[:MAX_ITEMS],
            "attention": attention[:MAX_ITEMS],
            "deploy": deploy[:MAX_ITEMS],
            "doubts": list(dict.fromkeys(doubts)),
        }
    return out, _clean(data.get("summary")), problems


def _in_change(f: dict, mr: dict, near: int = 3) -> bool:
    """Whether a finding points at a line the change adds or changes (or a few lines from it), in a file it touches.
    A review read before the changed lines were kept is judged by the file alone."""
    if f["file"] not in mr["files"]:
        return False
    if "lines" not in mr:
        return True
    return f["line"] is not None and any(a - near <= f["line"] <= b + near for a, b in mr["lines"].get(f["file"], []))


def _fit_key(mr: dict, f: dict) -> tuple:
    """A finding of fit as the same one in a later review: its merge request and target, where it is and what kind,
    not how it is worded."""
    return mr["repo"], str(mr.get("iid")), mr.get("target"), f.get("file"), f.get("line"), f.get("basis")


def _judged(snap: dict) -> tuple:
    """What a review judged: the commits, and the ticket and people's comments it read them against."""
    return ({(m["repo"], str(m.get("iid")), m["sha"], m.get("target"), m.get("target_sha")) for m in snap.get("mrs", [])},
            snap.get("ticket", {}).get("context"), snap.get("mr_comments"))


_PLACE = re.compile(r"[\w./-]*\w:[1-9]\d*\b")
_QUOTE = re.compile(r"[\"“”'`«»]")
# Something in the code named: a `quoted` name, a path, a call, a snake_case or dotted name.
_CODE = re.compile(r"`[^`]+`|[\w-]+/[\w./-]+|\w+\(|\b\w+_\w+\b|\b\w+\.\w+\b")


def _backed(basis: str, evidence: str) -> bool:
    """Whether a finding of fit's evidence has the shape its basis needs: a rule quoted with the file it is in, the
    place of the existing code, or the plain form or the change beyond the ticket in words."""
    if basis == "rule":
        return bool(_quoted(evidence)) and bool(re.search(r"[\w-]+\.(md|txt|rst|toml|ya?ml|cfg)\b|/", evidence))
    if basis == "existing":
        return bool(_PLACE.search(evidence))
    return bool(_CODE.search(evidence)) and len(evidence.split()) >= 3


_QUOTED = re.compile(r'"([^"]+)"|“([^”]+)”|«([^»]+)»|`([^`]+)`')


def _ticks(text: str) -> list[str]:
    """The `quoted` names of a text, lower case."""
    return [t.strip().lower() for t in re.findall(r"`([^`]+)`", text)]


def _paths(text: str) -> set[str]:
    return {p.lower() for p in re.findall(r"[\w-]+(?:/[\w.-]+)*\.\w+|\bMakefile\b|\bDockerfile\b", text)}


def _plain(text: str) -> str:
    """Text as a rule is compared: markdown marks and line breaks gone, one space between words, lower case."""
    return " ".join(re.sub(r"[*_#>`]", " ", text).split()).lower()


def _quoted(evidence: str) -> str:
    """The longest quote of four words or more in the evidence, as `_plain` spells it; "" when there is none."""
    quotes = [_plain(next(g for g in m.groups() if g)) for m in _QUOTED.finditer(evidence)]
    quotes = [q for q in quotes if len(q.split()) >= 4]
    return max(quotes, key=len) if quotes else ""


def _fit_only(mr: dict) -> bool:
    """A call for changes made only of findings of fit: nothing is broken, nothing failed."""
    v = mr.get("verdict") or {}
    return "failed" not in (v.get("build"), v.get("tests")) \
        and not any(f.get("severity") == "blocker" for f in v.get("findings", []))


def _said(mr_comments: list[tuple[str, Note]]) -> str:
    """What people wrote on the merge requests, as one digest: an edit or a deletion counts."""
    return hashlib.sha256(json.dumps([[repo, str(n.id), n.author, n.body] for repo, n in mr_comments])
                          .encode()).hexdigest()
