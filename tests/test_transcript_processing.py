import pytest


def test_dictionary_replaces_literals_once_with_longest_match_and_boundaries():
    from gigaam_transcriber.transcript_processing import TranscriptOptions, process_transcript

    options = TranscriptOptions(
        terms=[
            {"term": r"Юнит\1", "aliases": ["A.B", "юНИТ\\1"]},
            {"term": "Длинный A.B", "aliases": ["A.B suite"]},
        ]
    )
    raw = {
        "text": "a.b SUITE / a.b / xa.b / A-B / юнит\\1",
        "start": 2,
        "end": 4,
        "speaker": "A.B",
        "confidence": 0.9,
        "extra": ["keep"],
    }
    text, segments = process_transcript(raw["text"], [raw], options)
    assert text == r"Длинный A.B / Юнит\1 / xa.b / A-B / Юнит\1"
    assert segments == [{**raw, "text": text}]
    assert raw["text"].startswith("a.b SUITE")


def test_unicode_casefold_collision_includes_canonical_terms():
    from gigaam_transcriber.transcript_processing import (
        AmbiguousDictionaryError,
        TranscriptOptions,
        validate_dictionary,
    )

    options = TranscriptOptions(
        terms=[
            {"term": "Straße", "aliases": []},
            {"term": "Другой", "aliases": ["  STRASSE  "]},
        ]
    )
    with pytest.raises(AmbiguousDictionaryError):
        validate_dictionary(options.terms)


def test_filler_cleanup_preserves_semantic_words_and_timing():
    from gigaam_transcriber.transcript_processing import TranscriptOptions, process_transcript

    raw = [
        {"text": "Э, ну, пошли, эээ!", "start": 0, "end": 2, "speaker": "A"},
        {"text": "Э-э…", "start": 2, "end": 3, "speaker": "B"},
        {"text": "Вот это важно.", "start": 3, "end": 5, "speaker": "B"},
    ]
    options = TranscriptOptions(clean_fillers=True)
    text, segments = process_transcript(" ".join(s["text"] for s in raw), raw, options)
    assert segments == [{**raw[0], "text": "пошли!"}, raw[2]]
    assert text == "пошли! Вот это важно."
    assert process_transcript(raw[1]["text"], [raw[1]], options) == (raw[1]["text"], [raw[1]])


def test_detachable_fillers_preserve_meaning_and_speaker_prefixes():
    from gigaam_transcriber.transcript_processing import TranscriptOptions, process_transcript

    raw = [
        {"text": "Ну, как бы, идём по короче пути.", "start": 0, "end": 2, "speaker": "A"},
        {"text": "Короче говоря, эээ.", "start": 2, "end": 3, "speaker": "B"},
        {
            "text": "Как бы нам, так сказать, поменять тип данных?",
            "start": 3,
            "end": 5,
            "speaker": "B",
        },
        {
            "text": "В общем-то, поля типа данных, типа, готовы.",
            "start": 5,
            "end": 6,
            "speaker": "A",
        },
    ]
    full_text = "\n".join(f"{'Яндыкс' if s['speaker'] == 'A' else 'Боб'}: {s['text']}" for s in raw)
    options = TranscriptOptions(
        clean_fillers=True,
        terms=[{"term": "Яндекс", "aliases": ["яндыкс"]}],
    )
    text, segments = process_transcript(full_text, raw, options)
    assert text == (
        "Яндыкс: идём по короче пути.\n"
        "Боб: Как бы нам, поменять тип данных?\n"
        "Яндыкс: поля типа данных, готовы."
    )
    assert [segment["start"] for segment in segments] == [0, 3, 5]


def test_dictionary_growth_is_bounded():
    from gigaam_transcriber.transcript_processing import (
        TranscriptOptions,
        TranscriptOutputLimitError,
        process_transcript,
    )

    options = TranscriptOptions(terms=[{"term": "x" * 100, "aliases": ["y"]}])
    with pytest.raises(TranscriptOutputLimitError):
        process_transcript("y " * 12000, [], options)


@pytest.mark.asyncio
async def test_live_save_leaves_empty_input_and_disabled_options_untouched():
    from gigaam_transcriber.transcript_processing import process_saved_input

    assert await process_saved_input(None, "owner", "", [], None, None) == ("", [])
    original = "  Э, оригинал.  "
    assert await process_saved_input(None, "owner", original, [], False, False) == (original, [])
    assert await process_saved_input(None, "owner", original, [], None, None) == (original, [])
