"""Optional cross-encoder over authorized RRF candidates only."""

import logging
import os
from typing import TYPE_CHECKING

import anyio
import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter

if TYPE_CHECKING:
    from .library_chat import Passage

logger = logging.getLogger(__name__)
_BATCH = 8


class _Rank(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    index: int
    score: float


_RESPONSE = TypeAdapter(list[_Rank])


async def rerank(question: str, candidates: list["Passage"]) -> list["Passage"]:
    socket = os.getenv("LIBRARY_RERANK_SOCKET")
    if not socket or len(candidates) < 2:
        return candidates
    scores = [0.0] * len(candidates)
    transport = httpx.AsyncHTTPTransport(uds=socket, trust_env=False)
    try:
        with anyio.fail_after(10):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://rerank", timeout=5, trust_env=False,
            ) as client:
                for start in range(0, len(candidates), _BATCH):
                    texts = [f"{p.title}\n{p.excerpt}" for p in candidates[start:start + _BATCH]]
                    response = await client.post("/rerank", json={
                        "query": question, "texts": texts, "raw_scores": True, "truncate": True,
                    })
                    response.raise_for_status()
                    ranks = _RESPONSE.validate_json(response.content)
                    if sorted(rank.index for rank in ranks) != list(range(len(texts))):
                        logger.warning("Incomplete library rerank response; keeping RRF")
                        return candidates
                    for rank in ranks:
                        scores[start + rank.index] = rank.score
    except (httpx.HTTPError, TimeoutError, ValueError, OSError) as exc:
        logger.warning("Library reranking unavailable (%s); keeping RRF", type(exc).__name__)
        return candidates
    return [candidates[i] for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)]
