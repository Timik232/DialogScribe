"""Оценка токенов, бюджет контекста LLM, разбиение текста и поиск чанков."""

import logging
import re
from typing import Optional

import tiktoken

logger = logging.getLogger(__name__)

_MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "gpt-4.1": 1_047_576,
    "gpt-4.1-mini": 1_047_576,
    "gpt-4.1-nano": 1_047_576,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-4": 8_192,
    "gpt-3.5-turbo": 16_385,
    "claude-3-opus": 200_000,
    "claude-3-sonnet": 200_000,
    "claude-3-haiku": 200_000,
    "claude-3.5-sonnet": 200_000,
}

_FALLBACK_CONTEXT_LIMIT = 128_000

_RUSSIAN_STOPWORDS = frozenset({
    "и", "в", "на", "с", "что", "это", "как", "не", "но", "он",
    "она", "они", "мы", "вы", "тут", "где", "когда", "для", "по",
    "из", "за", "от", "до", "о", "а", "к", "у", "же", "ли", "бы",
    "так", "да", "нет", "ещё", "еще", "тоже", "или",
    "только", "уже", "был", "была", "были", "будет", "будут",
    "может", "можно", "нужно", "надо", "вот", "все", "всё",
    "кто", "какой", "какая", "какие", "чей", "чейто",
})

_ENGLISH_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can",
    "this", "that", "these", "those", "it", "its", "i", "me",
    "my", "we", "our", "you", "your", "he", "him", "his", "she",
    "her", "they", "them", "their", "what", "which", "who",
    "when", "where", "how", "why", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "into", "about", "but",
    "or", "and", "not", "no", "if", "then", "so", "than",
})


def estimate_tokens(text: str) -> int:
    """Оценить число токенов по составу текста.

    Один токен соответствует примерно 2 кириллическим,
    4 латинским или 3 прочим символам.
    """
    if not text:
        return 0

    cyrillic = 0
    latin = 0
    other = 0

    for c in text:
        if "\u0400" <= c <= "\u04ff":
            cyrillic += 1
        elif c.isascii() and c.isalpha():
            latin += 1
        else:
            other += 1

    total = cyrillic / 2 + latin / 4 + other / 3
    return int(total) if total > 0 else 0


def estimate_tokens_accurate(text: str, model: str) -> int:
    """Оценка токенов через tiktoken с каскадным fallback.

    1. tiktoken.encoding_for_model(model) — точная токенизация
    2. tiktoken.get_encoding("cl100k_base") — универсальный fallback
    3. estimate_tokens(text) — эвристика по символам

    Добавляет 10% safety margin к результату tiktoken.
    """
    if not text:
        return 0

    try:
        encoding = tiktoken.encoding_for_model(model)
        count = len(encoding.encode(text))
        return int(count * 1.1)
    except KeyError:
        pass

    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        count = len(encoding.encode(text))
        return int(count * 1.1)
    except Exception:
        pass

    return estimate_tokens(text)


def get_model_context_limit(model: str) -> int:
    """Вернуть размер контекстного окна по имени или префиксу модели.

    Если модель неизвестна, вернуть консервативное значение 128000.
    """
    if not model:
        return _FALLBACK_CONTEXT_LIMIT

    model_lower = model.lower().strip()

    if model_lower in _MODEL_CONTEXT_LIMITS:
        return _MODEL_CONTEXT_LIMITS[model_lower]

    for key, limit in _MODEL_CONTEXT_LIMITS.items():
        if model_lower.startswith(key):
            return limit

    return _FALLBACK_CONTEXT_LIMIT


def get_context_budget(
    model: str,
    system_prompt: str,
    text: str,
    history: Optional[list[dict]] = None,
    max_tokens: Optional[int] = None,
) -> dict:
    """Рассчитать доступный контекстный бюджет.

    Резерв на ответ задаётся в max_tokens (по умолчанию 20% от лимита),
    но не превышает 30% лимита.

    Ключи результата:
    - total: полный лимит контекста модели
    - used_prompt: токены system_prompt
    - used_text: токены text
    - used_history: токены history
    - output_reserve: зарезервированные токены для ответа
    - available: доступные токены
    - needs_compression: True, если промпт, текст и история занимают
      не менее 50% лимита
    """
    total = get_model_context_limit(model)
    used_prompt = estimate_tokens_accurate(system_prompt, model) if model else estimate_tokens(system_prompt)
    used_text = estimate_tokens_accurate(text, model) if model else estimate_tokens(text)
    used_history = 0
    if history:
        for msg in history:
            used_history += estimate_tokens_accurate(msg.get("content", ""), model) if model else estimate_tokens(msg.get("content", ""))

    output_reserve = min(
        max_tokens if max_tokens is not None else int(total * 0.2),
        int(total * 0.3),
    )

    used = used_prompt + used_text + used_history
    available = max(0, total - used - output_reserve)

    return {
        "total": total,
        "used_prompt": used_prompt,
        "used_text": used_text,
        "used_history": used_history,
        "output_reserve": output_reserve,
        "available": available,
        "needs_compression": used >= total * 0.5,
    }


def _count_tokens(text: str, model: Optional[str] = None) -> int:
    if model:
        return estimate_tokens_accurate(text, model)
    return estimate_tokens(text)


def split_into_chunks(
    text: str,
    max_tokens: int = 3000,
    overlap_sentences: int = 2,
    model: Optional[str] = None,
) -> list[str]:
    """Разбить текст на чанки по границам предложений с перекрытием.

    Если указан model, токены оцениваются через estimate_tokens_accurate.
    Пустая строка даёт пустой список. Текст в пределах max_tokens
    возвращается одним чанком. Если длинный текст не делится на
    несколько предложений, он разбивается по словам.
    """
    if not text or not text.strip():
        return [text] if text else []

    if _count_tokens(text, model) <= max_tokens:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    sentences = [s for s in sentences if s.strip()]

    if len(sentences) <= 1:
        words = text.split()
        chunk_size = max(1, max_tokens * 2)  # ~2 chars/token for mixed
        chunks = []
        for i in range(0, len(words), chunk_size):
            chunks.append(" ".join(words[i : i + chunk_size]))
        return chunks if chunks else [text]

    chunks: list[str] = []
    current_chunk: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sent_tokens = _count_tokens(sentence, model)
        if current_tokens + sent_tokens > max_tokens and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = current_chunk[-overlap_sentences:] if overlap_sentences > 0 else []
            current_tokens = sum(_count_tokens(s, model) for s in current_chunk)

        current_chunk.append(sentence)
        current_tokens += sent_tokens

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def _extract_keywords(text: str) -> set[str]:
    """Извлечь ключевые слова из текста.

    Латинские слова > 3 символов, кириллические > 2 символов,
    без стоп-слов.
    """
    words = re.findall(r"[a-zA-Z\u0400-\u04ff]+", text.lower())
    keywords = set()
    for w in words:
        is_cyrillic = any("\u0400" <= c <= "\u04ff" for c in w)
        if is_cyrillic:
            if len(w) > 2 and w not in _RUSSIAN_STOPWORDS:
                keywords.add(w)
        else:
            if len(w) > 3 and w not in _ENGLISH_STOPWORDS:
                keywords.add(w)
    return keywords


def find_relevant_chunks(
    chunks: list[str],
    query: str,
    max_chunks: int = 3,
) -> list[str]:
    """Вернуть до max_chunks чанков по убыванию числа общих ключевых слов.

    Если в запросе нет ключевых слов, вернуть первые max_chunks чанков.
    """
    if not chunks or not query or not query.strip():
        return chunks[:max_chunks]

    query_keywords = _extract_keywords(query)
    if not query_keywords:
        return chunks[:max_chunks]

    scored: list[tuple[int, str]] = []
    for chunk in chunks:
        chunk_keywords = _extract_keywords(chunk)
        overlap = len(query_keywords & chunk_keywords)
        if overlap > 0:
            scored.append((overlap, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:max_chunks]]
