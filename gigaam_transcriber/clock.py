"""Wall-clock for text that the server itself renders for users (titles, captions).

Storage and the API stay in naive UTC and the browser converts to its own zone. Text the
server renders has no such second step: a bare ``datetime.utcnow()`` in a title is three
hours off for MSK and shows the previous day after midnight. Use ``local_timestamp()``.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger("dialogscribe-api")

DEFAULT_DISPLAY_TIMEZONE = "Europe/Moscow"


def display_tz() -> tzinfo:
    """The zone user-facing text is rendered in: ``APP_TIMEZONE`` (IANA name).

    An unset or blank variable means the default; an unknown name falls back to UTC with a
    warning instead of failing the request that only wanted a title.
    """
    name = os.environ.get("APP_TIMEZONE", "").strip() or DEFAULT_DISPLAY_TIMEZONE
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("APP_TIMEZONE %r is not a valid IANA zone, using UTC", name)
        return timezone.utc


def local_timestamp() -> str:
    """``29.11.2026 01:28`` — now, in the display zone."""
    return datetime.now(display_tz()).strftime("%d.%m.%Y %H:%M")
