"""
Cross-encoder reranker.

Takes a list of (section_id, section_text) candidates returned by hybrid
retrieval and rescores each pair (query, section_text) with a small
cross-encoder model. The cross-encoder is significantly more accurate than
similarity-only retrieval because it directly attends to query–passage
relevance rather than independent embeddings.

Default model: cross-encoder/ms-marco-MiniLM-L-6-v2 — small (~80MB), CPU-fast.
Model is loaded lazily on first use so tests can mock without touching disk.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)


DEFAULT_RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


_model_cache = {}


def _get_model(model_name: str):
    if model_name in _model_cache:
        return _model_cache[model_name]
    from sentence_transformers import CrossEncoder
    logger.info("Loading cross-encoder: %s", model_name)
    model = CrossEncoder(model_name)
    _model_cache[model_name] = model
    return model


@dataclass
class RerankedHit:
    section_id: int
    score: float


def rerank(
    query: str,
    candidates: list[tuple[int, str]],
    top_k: int = 10,
    model_name: str = DEFAULT_RERANKER_MODEL,
) -> list[RerankedHit]:
    """
    Rescore (query, candidate_text) pairs and return the top_k by relevance.

    candidates is a list of (section_id, section_text) tuples. Returns a list
    sorted by descending score.
    """
    if not candidates:
        return []

    model = _get_model(model_name)
    pairs = [(query, text) for _, text in candidates]
    scores = model.predict(pairs)

    paired = list(zip([sid for sid, _ in candidates], scores))
    paired.sort(key=lambda x: float(x[1]), reverse=True)
    return [RerankedHit(section_id=sid, score=float(score)) for sid, score in paired[:top_k]]
