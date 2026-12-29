"""Conservative Russian hesitation edits over one speaker's original text."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from heapq import merge
from typing import Final

_FILLERS: Final = re.compile(
    r"(?<![\w\-‐‑])(?:"
    r"(?P<phrase>ну|типа|как[ \t]+бы|короче[ \t]+говоря|так[ \t]+сказать|в[ \t]+общем-то)"
    r"|э(?:[\-‐‑]э)+|м(?:[\-‐‑]м)+|эм+|мм+|э+)(?![\w\-‐‑])",
    re.IGNORECASE,
)
_WORD: Final = re.compile(r"\w+(?:[\-‐‑]\w+)*")
_DETACHED_KAK_BY: Final = re.compile(r"как[ \t]+бы[ \t]*,", re.I)
_KOROCHE_GOVORYA: Final = re.compile(r"короче[ \t]+говоря", re.I)
_QUOTES: Final = re.compile(r"""[«»‹›„“”‚‘’"']""")
_CLOSERS: Final = {"«": "»", "‹": "›", "„": "“", "“": "”", "‚": "‘", "‘": "’", '"': '"', "'": "'"}
_TERMINAL: Final = ".!?…"
_OPEN: Final = "([{"
_CLOSE: Final = ")]}»›“”’\"'"
_NU_PARTICLES: Final = frozenset(
    "и да нет не ни уж же вот что чего кто как куда откуда где какой какая какие зачем почему".split()
)
_PRONOUNS: Final = frozenset("я мы ты вы он она они".split())
_CLAUSE_START: Final = frozenset(
    "а но зато однако чтобы что когда если ведь хотя который которая которые потому поскольку".split()
)
_PARENTHESIS_OR_LIST: Final = re.compile(
    r"(?:как\s+(?:и|мы|вы|я|он|она|они)\b|\w+\s+(?:и|или|либо)\s+\w+)", re.I
)
_LETTER_NAMES: Final = re.compile(r"(?:букв\w*|литер\w*|символ\w*|звук\w*|гласн\w*|фонем\w*)", re.I)


@dataclass(frozen=True, slots=True)
class TextEdit:
    start: int
    stop: int
    replacement: str
    fold: bool = False


@dataclass(frozen=True, slots=True)
class _Gap:
    start: int
    stop: int
    leading: bool
    left_comma: bool
    right_comma: bool


def _quoted_ranges(text: str) -> Iterator[tuple[int, int]]:
    closers: list[str] = []
    start = 0
    for marker in _QUOTES.finditer(text):
        i, quote = marker.start(), marker[0]
        if (
            quote in "'’" and 0 < i < len(text) - 1
            and text[i - 1].isalnum() and text[i + 1].isalnum()
        ):
            continue
        if closers and quote == closers[-1]:
            closers.pop()
            if not closers:
                yield start, i + 1
        elif quote in _CLOSERS:
            if not closers:
                start = i
            closers.append(_CLOSERS[quote])
    if closers:
        yield start, len(text)


def _previous_word(text: str, end: int) -> str:
    start = end
    while start and text[start - 1].isalnum():
        start -= 1
    return text[start:end]


def _after_spaces(text: str, index: int) -> int:
    while index < len(text) and text[index] in " \t":
        index += 1
    return index


def _is_filler(token: re.Match[str], text: str, gap: _Gap) -> bool:
    word = token[0].casefold()
    following = _WORD.match(text, gap.stop)
    next_word = following[0].casefold() if following else ""
    if token["phrase"]:
        if word == "ну":
            if next_word in _NU_PARTICLES and not (
                gap.right_comma and _DETACHED_KAK_BY.match(text, gap.stop)
            ):
                return False
            if gap.leading and not gap.right_comma and next_word in _PRONOUNS and following:
                next_token = _WORD.match(text, _after_spaces(text, following.end()))
                return next_token is not None and next_token[0].casefold() not in {"и", "же", "то"}
        if gap.leading and _KOROCHE_GOVORYA.fullmatch(word):
            return True
        return gap.right_comma and (gap.leading or gap.left_comma)

    if token[0].isupper() and len(word) > 1 and word.isalpha():
        return False
    # Bare мм may be a unit even between commas (e.g. a table heading).
    if word == "мм":
        return gap.leading and gap.right_comma and bool(next_word)
    before = gap.start
    if gap.left_comma:
        before -= 1
    end = before
    while end and text[end - 1] in " \t":
        end -= 1
    if _LETTER_NAMES.fullmatch(_previous_word(text, end)):
        return False
    # A bare Э can be a letter or an initial. Require a clear comma cue.
    return word != "э" or (gap.right_comma and (gap.leading or gap.left_comma))


def filler_edits(text: str, dictionary_ranges: list[tuple[int, int]]) -> Iterator[TextEdit]:
    """Recognize fillers and repair only the gaps they leave, in source order."""
    starts: list[int] = []
    stops: list[int] = []
    for start, stop in merge(dictionary_ranges, _quoted_ranges(text)):
        if stops and start <= stops[-1]:
            stops[-1] = max(stop, stops[-1])
        else:
            starts.append(start)
            stops.append(stop)

    def protected(start: int, stop: int) -> bool:
        index = bisect_left(starts, stop) - 1
        return index >= 0 and stops[index] > start

    def repair(gap: _Gap) -> Iterator[TextEdit]:
        left, right = text[gap.start - 1 : gap.start], text[gap.stop : gap.stop + 1]
        replacement = ""
        if left and right and left not in _OPEN + "\r\n" and right not in _TERMINAL + ",;:" + _CLOSE + "\r\n":
            following = _WORD.match(text, gap.stop)
            needs_comma = (gap.left_comma and not gap.right_comma) or (
                gap.left_comma and _PARENTHESIS_OR_LIST.match(text, gap.stop) is not None
            ) or (
                following is not None and (
                    following[0].casefold() in _CLAUSE_START
                    or (
                        following[0].casefold() == "например"
                        and text.startswith(",", _after_spaces(text, following.end()))
                    )
                )
            )
            comma = not gap.leading and (gap.left_comma or gap.right_comma) and needs_comma
            replacement = ", " if comma else " "
        yield TextEdit(gap.start, gap.stop, replacement)
        if gap.leading and right.islower() and not protected(gap.stop, gap.stop + 1):
            yield TextEdit(gap.stop, gap.stop + 1, right.upper())

    pending: _Gap | None = None
    for token in _FILLERS.finditer(text):
        left, right = token.span()
        while left > 0 and text[left - 1] in " \t":
            left -= 1
        right = _after_spaces(text, right)
        left_comma = left > 0 and text[left - 1] == ","
        right_comma = right < len(text) and text[right] == ","
        leading = left == 0 or text[left - 1] in _TERMINAL + _OPEN + "\r\n"
        if pending is not None and pending.stop >= left:
            leading = pending.leading
        if left_comma:
            left -= 1
            while left > 0 and text[left - 1] in " \t":
                left -= 1
        if right_comma:
            right = _after_spaces(text, right + 1)
        gap = _Gap(left, right, leading, left_comma, right_comma)
        if protected(left, right) or not _is_filler(token, text, gap):
            continue
        # A hesitation alone at sentence start owns its pause, not the next sentence.
        if leading:
            while right < len(text) and text[right] in _TERMINAL + ",;: \t":
                right += 1
            if protected(gap.stop, right):
                right = gap.stop
        if pending is not None and left <= pending.stop:
            pending = _Gap(pending.start, max(pending.stop, right), pending.leading, pending.left_comma, right_comma)
        else:
            if pending is not None:
                yield from repair(pending)
            pending = _Gap(left, right, leading, left_comma, right_comma)
    if pending is not None:
        yield from repair(pending)
