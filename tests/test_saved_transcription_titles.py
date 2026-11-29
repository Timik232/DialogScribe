"""Dates shown to users: the fallback transcription title carries a wall-clock date, and the
server/DB run in UTC — the title must be rendered in the configured display zone."""

from datetime import datetime, timezone

import pytest

from routers import saved_transcriptions

FROZEN_UTC = datetime(2026, 11, 28, 22, 28, 59, tzinfo=timezone.utc)  # 01:28 MSK on 29.11


class FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):  # noqa: ANN001 - mirrors datetime.now
        base = FROZEN_UTC
        if tz is None:
            return base.replace(tzinfo=None)
        return base.astimezone(tz)


@pytest.fixture
def frozen(monkeypatch):
    monkeypatch.setattr(saved_transcriptions, "datetime", FrozenDatetime)
    return saved_transcriptions


def test_default_title_uses_display_zone(frozen, monkeypatch):
    monkeypatch.setenv("APP_TIMEZONE", "Europe/Moscow")
    assert frozen._generate_default_title(21900) == "29.11.2026 01:28 — 365m 0s"


def test_default_title_default_zone_is_moscow(frozen, monkeypatch):
    monkeypatch.delenv("APP_TIMEZONE", raising=False)
    assert frozen._generate_default_title(21900).startswith("29.11.2026 01:28")


def test_default_title_honours_utc_when_configured(frozen, monkeypatch):
    monkeypatch.setenv("APP_TIMEZONE", "UTC")
    assert frozen._generate_default_title(21900) == "28.11.2026 22:28 — 365m 0s"


def test_invalid_zone_falls_back_to_utc(frozen, monkeypatch):
    monkeypatch.setenv("APP_TIMEZONE", "Mars/Olympus_Mons")
    assert frozen._generate_default_title(21900).startswith("28.11.2026 22:28")


def test_invalid_zone_is_reported_once(frozen, monkeypatch, caplog):
    monkeypatch.setenv("APP_TIMEZONE", "Mars/Olympus_Mons")
    with caplog.at_level("WARNING"):
        frozen._display_tz()
    assert any("APP_TIMEZONE" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    "duration, tail", [(0, "0m 0s"), (59, "0m 59s"), (60, "1m 0s"), (3661, "61m 1s")]
)
def test_default_title_duration(frozen, duration, tail):
    assert frozen._generate_default_title(duration).endswith(tail)
