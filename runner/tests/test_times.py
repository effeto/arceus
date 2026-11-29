"""Times as the runner reads them (times.py)."""

from __future__ import annotations


def test_a_time_without_a_zone_is_utc_whatever_the_machines_zone(monkeypatch):
    """SQLite and some older records write times without a zone: they are UTC, also on a machine in another zone,
    and they compare with times that have one."""
    import time
    from datetime import UTC, datetime
    from arceus_runner import progress, texts
    from arceus_runner.times import parse_time
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        naive, zoned = "2026-11-08 06:00:00", "2026-11-08T06:00:00Z"
        assert parse_time(naive) == parse_time(zoned) == datetime(2026, 11, 8, 6, tzinfo=UTC)
        assert progress._when(naive) == progress._when(zoned)
        assert texts.parse_ts(naive) == texts.parse_ts(zoned) and max(texts.parse_ts(naive), texts.parse_ts(zoned))
        assert texts.parse_ts("") is None and texts.parse_ts("not a time") is None
    finally:
        monkeypatch.undo()
        time.tzset()
