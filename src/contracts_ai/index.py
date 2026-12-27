"""Hybrid clause search in Qdrant: multilingual dense vectors and BM25, fused by reciprocal rank."""

import re
import unicodedata
import uuid
from collections import Counter
from zlib import crc32

from qdrant_client import QdrantClient, models

from .parsing import Clause

COLLECTION = "clauses"
STOPWORDS = frozenset(
    "the of and to in or any by this is for be with a an as on that shall such it its at from not are which will may "
    "le la les des du de un une et ou en au aux est sont par pour sur dans que qui ce cette ces son sa ses il elle ne "
    "pas se plus si leur leurs avec sans the what quel quelle quels quelles does do can est-ce".split()
)


def terms(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    words = [w for w in re.findall(r"[a-z0-9]{2,}", folded) if w not in STOPWORDS]
    return [w[:7] for w in words]  # crude stem that works for both languages


def sparse(text: str, *, query: bool) -> models.SparseVector:
    counts = Counter(crc32(t.encode()) for t in terms(text))
    if query:
        return models.SparseVector(indices=list(counts), values=[1.0] * len(counts))
    length = sum(counts.values())
    k1, b, mean_length = 1.2, 0.75, 120
    return models.SparseVector(
        indices=list(counts),
        values=[n * (k1 + 1) / (n + k1 * (1 - b + b * length / mean_length)) for n in counts.values()],
    )


class ClauseIndex:
    def __init__(self, url: str | None = None, dense_model: str | None = None):
        self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        self.embedder = None
        if dense_model:
            from fastembed import TextEmbedding

            self.embedder = TextEmbedding(dense_model, threads=2)
        if not self.client.collection_exists(COLLECTION):
            dense = {}
            if self.embedder:
                size = len(next(iter(self.embedder.embed(["size"]))))
                dense = {"dense": models.VectorParams(size=size, distance=models.Distance.COSINE)}
            self.client.create_collection(
                COLLECTION, vectors_config=dense,
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            if url:
                self.client.create_payload_index(COLLECTION, "contract_id", models.PayloadSchemaType.KEYWORD)

    def add(self, contract_id: str, clauses: list[Clause]) -> None:
        texts = [f"{c.title}\n{c.text}" for c in clauses]
        dense = [v.tolist() for v in self.embedder.embed(texts, batch_size=16)] if self.embedder else None
        self.client.upsert(COLLECTION, [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_OID, f"{contract_id}/{c.id}")),
                vector={"bm25": sparse(texts[i], query=False), **({"dense": dense[i]} if dense else {})},
                payload={"contract_id": contract_id, "clause_id": c.id},
            )
            for i, c in enumerate(clauses)
        ])

    def remove(self, contract_id: str) -> None:
        self.client.delete(COLLECTION, models.FilterSelector(filter=self._only(contract_id)))

    @staticmethod
    def _only(contract_id: str) -> models.Filter:
        return models.Filter(
            must=[models.FieldCondition(key="contract_id", match=models.MatchValue(value=contract_id))]
        )

    def search(self, contract_id: str, query: str, limit: int = 8, mode: str = "hybrid") -> list[str]:
        """Clause ids, best first. Every search is confined to one contract."""
        only = self._only(contract_id)
        lexical = models.Prefetch(query=sparse(query, query=True), using="bm25", filter=only, limit=30)
        if not self.embedder:
            mode = "bm25"
        if mode == "bm25":
            result = self.client.query_points(
                COLLECTION, query=lexical.query, using="bm25", query_filter=only, limit=limit)
        else:
            vector = next(iter(self.embedder.embed([query]))).tolist()
            if mode == "dense":
                result = self.client.query_points(
                    COLLECTION, query=vector, using="dense", query_filter=only, limit=limit)
            else:
                semantic = models.Prefetch(query=vector, using="dense", filter=only, limit=30)
                result = self.client.query_points(
                    COLLECTION, prefetch=[lexical, semantic], limit=limit,
                    query=models.FusionQuery(fusion=models.Fusion.RRF), query_filter=only)
        return [p.payload["clause_id"] for p in result.points]
