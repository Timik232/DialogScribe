"""Owner-scoped transcript settings and one-pass, literal postprocessing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Annotated, Any, Final

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gigaam_transcriber.models import UserSettings

_OUTPUT_CHARS: Final = 1_000_000
_TERM = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
_FILLER_TOKENS = re.compile(
    r"(?<![\w-])(?:э(?:-э)+|м(?:-м)+|эм+|э+|"
    r"(?P<phrase>ну|типа|как[ \t]+бы|короче[ \t]+говоря|так[ \t]+сказать|в[ \t]+общем-то))"
    r"(?![\w-])",
    re.IGNORECASE,
)


class AmbiguousDictionaryError(ValueError):
    """Multiple canonical spellings claim the same case-insensitive alias."""


class TranscriptOutputLimitError(ValueError):
    """Dictionary expansion would exceed the transcript size ceiling."""


class DictionaryTerm(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    term: _TERM
    aliases: list[_TERM] = Field(max_length=10)


class TranscriptOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    clean_fillers: StrictBool = False
    use_dictionary: StrictBool = True
    terms: list[DictionaryTerm] = Field(default_factory=list, max_length=300)


def _aliases(terms: list[DictionaryTerm]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for entry in terms:
        for alias in (entry.term, *entry.aliases):
            if aliases.setdefault(alias.casefold(), entry.term) != entry.term:
                raise AmbiguousDictionaryError("Dictionary aliases must be unambiguous.")
    return aliases


def validate_dictionary(terms: list[DictionaryTerm]) -> None:
    _aliases(terms)


def parse_stored_options(value: Any) -> TranscriptOptions:
    if isinstance(value, dict) and value:
        try:
            options = TranscriptOptions.model_validate(value)
            validate_dictionary(options.terms)
            return options
        except (ValidationError, AmbiguousDictionaryError):
            return TranscriptOptions()
    return TranscriptOptions()


async def load_transcript_options(db: AsyncSession, user_id: str) -> TranscriptOptions:
    result = await db.execute(
        select(UserSettings.transcript_options).where(UserSettings.user_id == user_id)
    )
    return parse_stored_options(result.scalar_one_or_none() if result is not None else None)


@dataclass(slots=True)
class _AliasNode:
    children: dict[str, _AliasNode] = field(default_factory=dict)
    term: str | None = None


def _dictionary(terms: list[DictionaryTerm]) -> _AliasNode:
    root = _AliasNode()
    for alias, term in _aliases(terms).items():
        node = root
        for char in alias:
            child = node.children.get(char)
            if child is None:
                child = node.children[char] = _AliasNode()
            node = child
        node.term = term
    return root


def _word(char: str) -> bool:
    return char.isalnum() or char == "_"


def _replace_dictionary(text: str, root: _AliasNode, limit: int) -> str:
    parts: list[str] = []
    start = end = delta = 0
    while start < len(text):
        if start and _word(text[start - 1]):
            start += 1
            continue
        node = root
        longest = start
        replacement = None
        for index in range(start, len(text)):
            # Walk complete source characters: e.g. ß folds to two letters.
            next_node: _AliasNode | None = node
            for char in text[index].casefold():
                next_node = next_node.children.get(char)
                if next_node is None:
                    break
            if next_node is None:
                break
            node = next_node
            after = index + 1
            if node.term is not None and (after == len(text) or not _word(text[after])):
                longest, replacement = after, node.term
        if replacement is None:
            start += 1
            continue
        if replacement != text[start:longest]:
            delta += len(replacement) - (longest - start)
            if len(text) + delta > limit:
                raise TranscriptOutputLimitError("Processed transcript is too large.")
            parts.extend((text[end:start], replacement))
            end = longest
        start = longest
    if not parts:
        return text
    parts.append(text[end:])
    return "".join(parts)


def _remove_fillers(text: str) -> str:
    edits: list[tuple[int, int, bool]] = []
    for token in _FILLER_TOKENS.finditer(text):
        left, right = token.span()
        while left > 0 and text[left - 1] in " \t":
            left -= 1
        while right < len(text) and text[right] in " \t":
            right += 1
        left_comma = left > 0 and text[left - 1] == ","
        right_comma = right < len(text) and text[right] == ","
        leading = left == 0 or text[left - 1] in "\n\r«([{.!?…"
        if token["phrase"] and not (right_comma and (leading or left_comma)):
            continue
        if left_comma:
            left -= 1
        if right_comma:
            right += 1
            while right < len(text) and text[right] in " \t":
                right += 1
        has_comma = left_comma or right_comma
        if edits and left <= edits[-1][1]:
            prev_left, _, prev_comma = edits.pop()
            edits.append((prev_left, right, prev_comma or has_comma))
        else:
            edits.append((left, right, has_comma))
    if not edits:
        return text

    parts: list[str] = []
    end = 0
    for left, right, has_comma in edits:
        parts.append(text[end:left])
        if (
            left
            and right < len(text)
            and (text[left - 1] not in "\n\r«([{" and text[right] not in "\n\r.,!?;:…»)]}")
        ):
            separator = ", " if has_comma and text[left - 1] not in ".!?…;:" else " "
            parts.append(separator)
        end = right
    parts.append(text[end:])
    cleaned = "".join(parts)
    return cleaned if any(ch.isalnum() for ch in cleaned) else ""


def _render_edited_lines(
    full_text: str, raw_texts: list[str], edited_texts: list[str]
) -> str | None:
    """Keep the original display names in the Live `Speaker: text` format."""
    lines = full_text.splitlines(keepends=True)
    if len(lines) != len(raw_texts):
        return None
    output: list[str] = []
    for line, raw, edited in zip(lines, raw_texts, edited_texts, strict=True):
        content = line.rstrip("\r\n")
        if not content.endswith(raw):
            return None
        prefix = content[: len(content) - len(raw)]
        if prefix and not prefix.endswith(": "):
            return None
        if edited.strip():
            output.append(prefix + edited + line[len(content) :])
    if not output:
        return ""
    original_trailing_newlines = full_text[len(full_text.rstrip("\r\n")) :]
    return "".join(output).rstrip("\r\n") + original_trailing_newlines


def process_transcript(
    full_text: str,
    segments: list[dict[str, Any]],
    options: TranscriptOptions,
    clean_fillers: bool | None = None,
    use_dictionary: bool | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Change only text fields; retain timing, speaker IDs and extra segment data."""
    clean = options.clean_fillers if clean_fillers is None else clean_fillers
    use_terms = options.use_dictionary if use_dictionary is None else use_dictionary
    root = _dictionary(options.terms) if use_terms and options.terms else None
    if not clean and root is None:
        return full_text, segments

    def transform(text: str, limit: int) -> str:
        cleaned = _remove_fillers(text) if clean else text
        return _replace_dictionary(cleaned, root, limit) if root is not None else cleaned

    raw_texts = [segment.get("text") or "" for segment in segments]
    segments_limit = max(_OUTPUT_CHARS, sum(len(text) for text in raw_texts))
    edited_texts: list[str] = []
    processed: list[dict[str, Any]] = []
    for segment, raw in zip(segments, raw_texts, strict=True):
        text = transform(raw, segments_limit)
        segments_limit -= len(text)
        if segments_limit < 0:
            raise TranscriptOutputLimitError("Processed transcript is too large.")
        edited_texts.append(text)
        if text == raw:
            processed.append(segment)
        elif text.strip():
            processed.append({**segment, "text": text})

    if segments and full_text == " ".join(raw_texts):
        text = (
            full_text if processed == segments else " ".join(text for text in edited_texts if text)
        )
    else:
        line_text = _render_edited_lines(full_text, raw_texts, edited_texts) if segments else None
        text = (
            (full_text if processed == segments else line_text)
            if line_text is not None
            else transform(full_text, max(_OUTPUT_CHARS, len(full_text)))
        )
    if len(text) > max(_OUTPUT_CHARS, len(full_text)):
        raise TranscriptOutputLimitError("Processed transcript is too large.")
    if not text.strip() and (full_text.strip() or any(raw.strip() for raw in raw_texts)):
        return full_text, segments
    return text, processed


async def process_saved_input(
    db: AsyncSession | None,
    user_id: str,
    full_text: str,
    segments: list[dict[str, Any]],
    clean_fillers: bool | None,
    use_dictionary: bool | None,
) -> tuple[str, list[dict[str, Any]]]:
    """Resolve owner defaults and process raw input; keep it intact on excess growth."""
    if (not full_text.strip() and not segments) or (
        clean_fillers is False and use_dictionary is False
    ):
        return full_text, segments
    if db is not None and user_id and (clean_fillers is None or use_dictionary is not False):
        options = await load_transcript_options(db, user_id)
    else:
        options = TranscriptOptions()
    try:
        return process_transcript(full_text, segments, options, clean_fillers, use_dictionary)
    except TranscriptOutputLimitError:
        return full_text, segments


def original_snapshot(
    full_text: str, segments: list[dict[str, Any]], speaker_names: dict[str, str] | None = None
) -> dict[str, Any]:
    """Serialize a private persistence snapshot; never include it in a public result."""
    return {"full_text": full_text, "segments_json": segments, "speaker_names": speaker_names or {}}
