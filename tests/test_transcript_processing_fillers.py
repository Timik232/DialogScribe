import pytest

from gigaam_transcriber.transcript_processing import (
    DictionaryTerm,
    TranscriptOptions,
    process_transcript,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Мы, так сказать, готовы.", "Мы готовы."),
        ("На столе лежали чай, э-э, кофе и какао.", "На столе лежали чай, кофе и какао."),
        ("Мы, э-э, как и договаривались, отправим отчёт.", "Мы, как и договаривались, отправим отчёт."),
        ("Я думаю, э-э, что да.", "Я думаю, что да."),
        ("Ну, начнём.", "Начнём."),
        ("Эээ... Продолжаем.", "Продолжаем."),
        ("Хорошо. Эм, продолжим.", "Хорошо. Продолжим."),
        ("Мы эээ не готовы.", "Мы не готовы."),
        ("Мы м-м ещё не решили.", "Мы ещё не решили."),
        ("Ну мы не согласны.", "Мы не согласны."),
        ("Короче говоря мы не успели.", "Мы не успели."),
        ("Потом, э-э, но не сейчас.", "Потом, но не сейчас."),
        ("Это, ну, например, ошибка.", "Это, например, ошибка."),
        ("Это, э-э, например, уже ошибка.", "Это, например, уже ошибка."),
        ("Мм, обсудим размеры.", "Обсудим размеры."),
        ("Мы уже закончили, эээ!", "Мы уже закончили!"),
    ],
)
def test_cleanup_repairs_only_the_gap_left_by_a_filler(raw: str, expected: str) -> None:
    assert process_transcript(raw, [], TranscriptOptions(clean_fillers=True)) == (expected, [])


@pytest.mark.parametrize(
    "raw",
    [
        "Э. А. Иванов принял заявку. Ответила Э.А. Соколова.",
        "На схеме буква Э, а рядом символ э.",
        "В модуле ЭМ и на плате ММ.",
        "Толщина 5 мм, длина в мм.",
        "Толщина 0,5 мм. Диаметр, мм, указан в таблице.",
        "Он сказал: «Ну, погоди! Эээ... Подожди».",
        'Маша ответила: "Э, я не согласна", не уходи.',
        "«Она сказала „Э-э, не надо“ и ушла».",
        "Песня ‘Э-э, стой’, потом тишина.",
        "Как бы нам не опоздать? Поля типа данных уже есть.",
        "Как бы не так! Он не может так сказать.",
        "Ну и что? Ну нет. Ну, что за день!",
        "Тут ни эха, ни ЭМ. Где-то э-модуль.",
    ],
)
def test_cleanup_preserves_meaningful_or_quoted_text_exactly(raw: str) -> None:
    assert process_transcript(raw, [], TranscriptOptions(clean_fillers=True)) == (raw, [])


def test_dictionary_spans_win_before_cleanup_without_creating_new_matches() -> None:
    options = TranscriptOptions(
        clean_fillers=True,
        terms=[
            DictionaryTerm(term="Так сказать", aliases=[]),
            DictionaryTerm(term="Проект", aliases=["э-э тест"]),
            DictionaryTerm(term="ЭММ", aliases=["группа"]),
            DictionaryTerm(term="Другое", aliases=["проверь отчёт"]),
        ],
    )
    raw = "Так сказать, проверь эээ отчёт. Мы, э-э тест, приняли. Э-э, группа и ЭММ."
    expected = "Так сказать, проверь отчёт. Мы, Проект, приняли. ЭММ и ЭММ."

    assert process_transcript(raw, [], options) == (expected, [])
    assert process_transcript(raw, [], options, use_dictionary=False) == (
        "Проверь отчёт. Мы, тест, приняли. Группа и ЭММ.",
        [],
    )


@pytest.mark.parametrize("as_lines", [False, True])
def test_split_filler_keeps_survivors_metadata_and_rendering(as_lines: bool) -> None:
    raw = [
        {"speaker": "A", "start": 0, "end": 1, "text": "Мы, так", "confidence": 0.8},
        {"speaker": "A", "start": 1, "end": 2, "text": "сказать, готовы.", "extra": ["keep"]},
        {"speaker": "B", "start": 2, "end": 3, "text": "Эээ..."},
        {"speaker": "B", "start": 3, "end": 4, "text": "работаем."},
    ]
    full_text = (
        "Анна: Мы, так\r\nАнна: сказать, готовы.\r\nБорис: Эээ...\r\nБорис: работаем.\r\n"
        if as_lines else "Мы, так сказать, готовы. Эээ... работаем."
    )
    expected = "Анна: Мы\r\nАнна: готовы.\r\nБорис: Работаем.\r\n" if as_lines else "Мы готовы. Работаем."

    assert process_transcript(full_text, raw, TranscriptOptions(clean_fillers=True)) == (
        expected,
        [{**raw[0], "text": "Мы"}, {**raw[1], "text": "готовы."}, {**raw[3], "text": "Работаем."}],
    )


@pytest.mark.parametrize("speakers", [("A", "B"), (None, None), ("", "")])
def test_cleanup_never_completes_an_unconfirmed_speakers_phrase(
    speakers: tuple[str | None, str | None],
) -> None:
    raw = [
        {"speaker": speakers[0], "start": 0, "end": 1, "text": "Мы, так"},
        {"speaker": speakers[1], "start": 1, "end": 2, "text": "сказать, готовы."},
    ]
    full_text = "Мы, так  сказать, готовы."
    assert process_transcript(full_text, raw, TranscriptOptions(clean_fillers=True)) == (full_text, raw)


def test_dictionary_alias_split_between_turns_is_protected_before_cleanup() -> None:
    options = TranscriptOptions(
        clean_fillers=True,
        terms=[DictionaryTerm(term="Проект", aliases=["так сказать, проект"])],
    )
    raw = [
        {"speaker": "A", "start": 0, "end": 1, "text": "Так", "source": "mic"},
        {"speaker": "A", "start": 1, "end": 2, "text": "сказать, проект принимаем."},
    ]
    assert process_transcript("Так сказать, проект принимаем.", raw, options) == (
        "Проект принимаем.",
        [{**raw[0], "text": "Проект"}, {**raw[1], "text": "принимаем."}],
    )


def test_cleanup_of_split_fillers_cannot_empty_the_transcript() -> None:
    raw = [
        {"speaker": "A", "start": 0, "end": 1, "text": "Так"},
        {"speaker": "A", "start": 1, "end": 2, "text": "сказать, эээ."},
    ]
    full_text = "Так сказать, эээ."
    assert process_transcript(full_text, raw, TranscriptOptions(clean_fillers=True)) == (full_text, raw)
    assert process_transcript(
        full_text, raw, TranscriptOptions(clean_fillers=True), clean_fillers=False
    ) == (full_text, raw)


def test_cleanup_does_not_replace_a_transcript_with_orphaned_punctuation() -> None:
    raw = "Эээ, …;"
    assert process_transcript(raw, [], TranscriptOptions(clean_fillers=True)) == (raw, [])
