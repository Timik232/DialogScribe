"""Source-level tripwire for the «Очистить» control on /transcribe.

Regression background (2026-12-19): a finished transcription stayed on the page
across reloads — it is restored from the persisted ``transcriptionStore`` on
every visit — and there was no way to dismiss it. The store's ``clear()`` existed
but nothing called it.

Asserts on the page SOURCE (string-level invariants) because the page has no
component test runner. The button must clear BOTH the page state and the
persisted store: clearing only ``result`` brings the transcript back on the next
visit, which is the exact bug this control exists to fix.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGE = REPO_ROOT / "frontend" / "src" / "routes" / "transcribe" / "+page.svelte"


def page_source() -> str:
    assert PAGE.exists(), f"missing page source: {PAGE}"
    return PAGE.read_text(encoding="utf-8")


def clear_result_body() -> str:
    src = page_source()
    match = re.search(r"function clearResult\(\): void \{\n(.*?)\n\t\}", src, re.S)
    assert match, "clearResult() was removed from the transcribe page"
    return match.group(1)


class TestClearButtonWired:
    def test_button_calls_clear_result(self):
        src = page_source()
        assert re.search(r"<button[^>]*\bonclick=\{clearResult\}", src), (
            "no <button onclick={clearResult}> on the transcribe page"
        )

class TestClearResetsPageAndStore:
    def test_nulls_page_state(self):
        body = clear_result_body()
        assert "result = null" in body, "clearResult() must null the page result"

    def test_clears_persisted_store(self):
        body = clear_result_body()
        assert "transcriptionStore.clear()" in body, (
            "clearResult() must call transcriptionStore.clear() — otherwise the "
            "result is restored from localStorage on the next visit"
        )
