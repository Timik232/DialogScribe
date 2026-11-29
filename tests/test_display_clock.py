"""User-facing dates: titles rendered on the server must use the display zone, never bare UTC.

Storage and the API stay in naive UTC (the browser converts); a fallback title is rendered
on the server and has no such second step, so ``datetime.utcnow()`` in a title was 3 h off
for MSK and showed the previous day after midnight.
"""

import ast
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from gigaam_transcriber import clock
from routers import _persistence, saved_transcriptions

FROZEN_UTC = datetime(2026, 11, 28, 22, 28, 59, tzinfo=timezone.utc)  # 01:28 MSK on 29.11
ROOT = Path(__file__).resolve().parents[1]


class FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):  # noqa: ANN001 - mirrors datetime.now
        base = FROZEN_UTC
        if tz is None:
            return base.replace(tzinfo=None)
        return base.astimezone(tz)


@pytest.fixture
def frozen(monkeypatch):
    monkeypatch.setattr(clock, "datetime", FrozenDatetime)
    return clock


# ── clock.display_tz ────────────────────────────────────────────────────


def test_default_zone_is_moscow(monkeypatch):
    monkeypatch.delenv("APP_TIMEZONE", raising=False)
    assert clock.display_tz() == ZoneInfo("Europe/Moscow")


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_blank_zone_means_default(monkeypatch, blank):
    monkeypatch.setenv("APP_TIMEZONE", blank)
    assert clock.display_tz() == ZoneInfo("Europe/Moscow")


def test_configured_zone(monkeypatch):
    monkeypatch.setenv("APP_TIMEZONE", " America/New_York ")
    assert clock.display_tz() == ZoneInfo("America/New_York")


@pytest.mark.parametrize(
    "bad", ["Mars/Olympus_Mons", "+03:00", "/etc/localtime", "../../etc/passwd"]
)
def test_invalid_zone_falls_back_to_utc_with_warning(monkeypatch, caplog, bad):
    monkeypatch.setenv("APP_TIMEZONE", bad)
    with caplog.at_level("WARNING"):
        tz = clock.display_tz()
    assert tz == timezone.utc
    assert any("APP_TIMEZONE" in r.message and bad in r.message for r in caplog.records)


def test_local_timestamp(frozen, monkeypatch):
    monkeypatch.setenv("APP_TIMEZONE", "Europe/Moscow")
    assert frozen.local_timestamp() == "29.11.2026 01:28"
    monkeypatch.setenv("APP_TIMEZONE", "UTC")
    assert frozen.local_timestamp() == "28.11.2026 22:28"


# ── every fallback title goes through the clock ─────────────────────────


def test_manual_save_title(frozen, monkeypatch):
    monkeypatch.setenv("APP_TIMEZONE", "Europe/Moscow")
    assert saved_transcriptions._generate_default_title(21900) == "29.11.2026 01:28 — 365m 0s"
    monkeypatch.setenv("APP_TIMEZONE", "UTC")
    assert saved_transcriptions._generate_default_title(21900) == "28.11.2026 22:28 — 365m 0s"
    monkeypatch.delenv("APP_TIMEZONE")
    assert saved_transcriptions._generate_default_title(21900).startswith("29.11.2026 01:28")


@pytest.mark.parametrize(
    "duration, tail", [(0, "0m 0s"), (59, "0m 59s"), (60, "1m 0s"), (3661, "61m 1s")]
)
def test_manual_save_title_duration(frozen, duration, tail):
    assert saved_transcriptions._generate_default_title(duration).endswith(tail)


def test_autosave_title_by_origin(frozen, monkeypatch):
    monkeypatch.setenv("APP_TIMEZONE", "Europe/Moscow")
    assert (
        _persistence._default_title("upload", 3661, None)
        == "Транскрипция 29.11.2026 01:28 — 61m 1s"
    )
    assert (
        _persistence._default_title("microphone", 3661, None)
        == "Запись с микрофона 29.11.2026 01:28 — 61m 1s"
    )
    assert _persistence._default_title("job", 3661, None) == "Обработка 29.11.2026 01:28 — 61m 1s"
    # unknown origin → the generic label, not a crash
    assert (
        _persistence._default_title("carrier-pigeon", 5, None)
        == "Транскрипция 29.11.2026 01:28 — 0m 5s"
    )


def test_autosave_title_with_filename_uses_stem(frozen, monkeypatch):
    monkeypatch.setenv("APP_TIMEZONE", "Europe/Moscow")
    assert (
        _persistence._default_title("upload", 10, "совещание.WAV") == "совещание — 29.11.2026 01:28"
    )
    assert _persistence._default_title("upload", 10, "noext") == "noext — 29.11.2026 01:28"
    long_name = "x" * 100 + ".mp3"
    assert _persistence._default_title("upload", 10, long_name) == f"{'x' * 80} — 29.11.2026 01:28"


def test_no_utcnow_reaches_user_visible_text():
    """Regression guard: a title/caption stamped from datetime.utcnow() is wrong for every
    zone east of London. Everything user-facing must go through gigaam_transcriber.clock."""
    offenders: list[str] = []
    for path in [
        *sorted((ROOT / "routers").glob("*.py")),
        *sorted((ROOT / "gigaam_transcriber").glob("*.py")),
    ]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for func in ast.walk(tree):
            if not isinstance(func, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            utc_now_names = {
                target.id
                for node in ast.walk(func)
                if isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "utcnow"
                for target in node.targets
                if isinstance(target, ast.Name)
            }
            for node in ast.walk(func):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "strftime"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in utc_now_names
                ):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert offenders == [], f"utcnow() formatted into text: {offenders}"
