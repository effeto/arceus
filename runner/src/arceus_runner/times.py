"""Times as the runner reads and writes them: ISO stamps from the runner, SQLite, the engine and Docker, and the
milliseconds the tracker gives, shown in UTC."""

from __future__ import annotations

import re
from datetime import UTC, datetime


def parse_time(stamp: object) -> datetime:
    """An ISO time as the runner, the engine or SQLite wrote it (`Z` or an offset, or none, which is UTC), always aware.
    Raises ValueError when it is not one."""
    when = datetime.fromisoformat(str(stamp).strip().replace("Z", "+00:00"))
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def docker_time(value: str | None) -> datetime | None:
    """A time Docker wrote (nanoseconds, cut here to micro), or None for its zero time, nothing or no time at all."""
    if not value or value.startswith("0001-01-01"):
        return None
    try:
        return parse_time(re.sub(r"(\.\d{6})\d+", r"\1", value.strip()))
    except ValueError:
        return None


def utc_text(ms: int) -> str:
    """Milliseconds since the epoch, as a person reads them: 2026-10-30 14:02 UTC."""
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d %H:%M UTC")
