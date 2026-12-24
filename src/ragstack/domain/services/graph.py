"""HippoRAG 2's pure parts: phrase identity and seed weights."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping

_NOT_WORD = re.compile(r"[\W_]+")


def normalize_phrase(text: str) -> str:
    return _NOT_WORD.sub(" ", text.casefold()).strip()


def phrase_id(tenant_id: str, text: str) -> str:
    """Same tenant + same normalised text = same node. Only identity is merged, never the facts."""
    return hashlib.sha1(f"{tenant_id}\0{normalize_phrase(text)}".encode()).hexdigest()[:24]


def _minmax(scores: Mapping[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    return {k: 1.0 if hi == lo else (v - lo) / (hi - lo) for k, v in scores.items()}


def phrase_seeds(
    facts: Iterable[tuple[str, str, float]], chunks_per_phrase: Mapping[str, int], top_k: int
) -> dict[str, float]:
    """Seed weight per phrase from the kept facts (subject id, object id, score). A phrase that sits in
    many visible chunks is diluted, as in the reference code. The count is the caller's *visible* count."""
    seeds: dict[str, float] = {}
    for s, o, score in facts:
        for p in {s, o}:
            seeds[p] = seeds.get(p, 0.0) + score / max(1, chunks_per_phrase.get(p, 1))
    return dict(sorted(seeds.items(), key=lambda kv: kv[1], reverse=True)[:top_k])


def passage_seeds(dense_scores: Mapping[str, float], weight: float) -> dict[str, float]:
    """Min-max normalised dense score times a small factor, so passages guide but do not drown phrases."""
    return {k: v * weight for k, v in _minmax(dense_scores).items()}
