"""Chunks → OpenIE triples → embedded facts and phrases, ready for a GraphStore.
`prepare` is slow and can fail but writes nothing; `save` runs after the document is stored; `build` does
both for chunks that have no graph yet."""

from __future__ import annotations

import asyncio

from ragstack.domain.models import Chunk
from ragstack.domain.ports import Embedder, GraphBatch, GraphStore, IndexedFact, Triple
from ragstack.domain.services.graph import phrase_id

from .openie import OpenIE


class GraphIndexer:
    def __init__(
        self,
        openie: OpenIE,
        embedder: Embedder,
        store: GraphStore,
        batch_size: int = 64,
        concurrency: int = 8,
    ) -> None:
        self.openie = openie
        self.embedder = embedder
        self.store = store
        self.batch_size = batch_size
        self._slots = asyncio.Semaphore(concurrency)

    async def _extract(self, chunk: Chunk) -> list[Triple] | None:
        async with self._slots:
            return await self.openie.extract(chunk.text)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            vectors += await self.embedder.embed_documents(texts[i : i + self.batch_size])
        return vectors

    async def prepare(self, tenant_id: str, chunks: list[Chunk]) -> GraphBatch:
        per_chunk = await asyncio.gather(*(self._extract(c) for c in chunks))
        seen: set[tuple[str, str, str, str]] = set()
        pending: list[tuple[str, Triple, str, str]] = []  # chunk id, triple, subject id, object id
        phrase_text: dict[str, str] = {}
        read = [c.id for c, triples in zip(chunks, per_chunk, strict=True) if triples is not None]
        for chunk, triples in zip(chunks, per_chunk, strict=True):
            for t in triples or []:
                s, o = phrase_id(tenant_id, t.subject), phrase_id(tenant_id, t.object)
                key = (chunk.id, s, t.predicate.casefold(), o)
                if key in seen:
                    continue
                seen.add(key)
                pending.append((chunk.id, t, s, o))
                phrase_text.setdefault(s, t.subject)
                phrase_text.setdefault(o, t.object)
        if not pending:
            return GraphBatch(chunk_ids=read)
        fact_vecs = await self._embed([f"{t.subject} {t.predicate} {t.object}" for _, t, _, _ in pending])
        ids = list(phrase_text)
        phrase_vecs = await self._embed([phrase_text[i] for i in ids])
        facts = [IndexedFact(cid, t, s, o, v) for (cid, t, s, o), v in zip(pending, fact_vecs, strict=True)]
        phrases = {i: (phrase_text[i], v) for i, v in zip(ids, phrase_vecs, strict=True)}
        return GraphBatch(facts, phrases, read)

    async def save(self, tenant_id: str, batch: GraphBatch) -> None:
        if batch.chunk_ids:
            await self.store.add(tenant_id, batch)

    async def build(self, tenant_id: str, batch_size: int = 32) -> tuple[int, int]:
        """Index every chunk of the tenant that has no graph, batch by batch, so a stopped run resumes.
        Returns (chunks indexed, chunks whose reply could not be read)."""
        done = failed = 0
        after = ""
        while chunks := await self.store.pending(tenant_id, after, batch_size):
            batch = await self.prepare(tenant_id, chunks)
            await self.save(tenant_id, batch)
            done += len(batch.chunk_ids)
            failed += len(chunks) - len(batch.chunk_ids)
            after = chunks[-1].id
        return done, failed
