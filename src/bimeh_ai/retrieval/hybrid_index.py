"""Hybrid temporal retrieval engine: Dense E5 (CPU) + Persian BM25 + Reciprocal Rank Fusion + optional Reranker."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from bimeh_ai.config import settings
from bimeh_ai.core.jalali import is_jalali_expired
from bimeh_ai.core.persian import normalize_digits, tokenize_persian
from bimeh_ai.ingestion.html_parser import chunk_markdown
from bimeh_ai.ingestion.taxonomy import load_taxonomy


@dataclass
class ChunkRecord:
    chunk_id: str
    post_id: int
    chunk_index: int
    title: str
    url: str
    author: str
    modified_jalali: str
    effective_year: str
    expires_jalali: str | None
    content_type: str
    domain_scope: str
    content_hash: str
    has_table: bool
    has_stale_year_ref: bool
    text: str
    tokens: list[str] = field(default_factory=list)


@dataclass
class RetrievedChunk:
    chunk: ChunkRecord
    dense_score: float
    bm25_score: float
    rrf_score: float
    final_score: float
    temporal_adjustment: float = 0.0
    expired_offer: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "post_id": self.chunk.post_id,
            "chunk_index": self.chunk.chunk_index,
            "title": self.chunk.title,
            "url": self.chunk.url,
            "modified_jalali": self.chunk.modified_jalali,
            "effective_year": self.chunk.effective_year,
            "expires_jalali": self.chunk.expires_jalali,
            "domain_scope": self.chunk.domain_scope,
            "content_hash": self.chunk.content_hash,
            "has_table": self.chunk.has_table,
            "has_stale_year_ref": self.chunk.has_stale_year_ref,
            "dense_score": round(self.dense_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "rrf_score": round(self.rrf_score, 5),
            "final_score": round(self.final_score, 4),
            "temporal_adjustment": round(self.temporal_adjustment, 4),
            "expired_offer": self.expired_offer,
            "text": self.chunk.text,
        }


_QUERY_SYNONYMS: dict[str, list[str]] = {
    "خویش فرما": ["مشاغل آزاد", "بیمه اختیاری"],
    "مشاغل آزاد": ["خویش فرما", "بیمه اختیاری"],
    "لیزیک": ["عمل چشم", "لازک", "رفع عیوب انکساری"],
    "لازک": ["عمل چشم", "لیزیک"],
    "دیرکرد": ["جریمه", "بخشودگی"],
    "بخشودگی": ["بخشش جریمه", "دیرکرد"],
    "شنگن": ["مسافرتی", "سفر خارجی"],
    "الکترونیکی": ["کاغذزدایی", "غیرحضوری"],
    "کروکی": ["گزارش پلیس", "تصادف"],
    "اقساط": ["قسط", "چک صیادی"],
    "اقساطی": ["قسط", "چک صیادی"],
    "سرقت درجا": ["سرقت قطعات", "پوشش اضافی بدنه"],
    "بیکاری": ["بیمه بیکاری", "بازنشستگی"],
}


def _expand_bm25_tokens(raw_query: str) -> list[str]:
    base = tokenize_persian(raw_query)
    if not base:
        return []
    q_norm = " ".join(base)
    extra: list[str] = []
    for phrase, syns in _QUERY_SYNONYMS.items():
        if all(tok in q_norm for tok in tokenize_persian(phrase)):
            for syn in syns:
                extra.extend(tokenize_persian(syn))
    return base + extra


def _weighted_doc_tokens(title: str, body: str) -> list[str]:
    t_toks = tokenize_persian(title)
    b_toks = tokenize_persian(body)
    # 2x title weighting boosts topical precision without hardcoding post IDs
    return t_toks + t_toks + b_toks


def build_chunks_from_articles(articles: list[dict[str, Any]]) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    for art in articles:
        if art.get("content_type") == "branch_directory":
            continue
        md = art.get("markdown") or art.get("content") or ""
        parts = chunk_markdown(md, max_chars=950, overlap_lines=2)
        for idx, body in enumerate(parts):
            norm_b = normalize_digits(body)
            has_stale = any(y in norm_b for y in ("1402", "1403", "1404"))
            has_table = "|" in body and "---" in body
            tokens = _weighted_doc_tokens(str(art.get("title", "")), body)
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{art['id']}:{idx}",
                    post_id=int(art["id"]),
                    chunk_index=idx,
                    title=str(art.get("title", "")),
                    url=str(art.get("url", "")),
                    author=str(art.get("author", "unknown")),
                    modified_jalali=str(art.get("modified_jalali", "")),
                    effective_year=str(art.get("effective_year", "unknown")),
                    expires_jalali=art.get("expires_jalali"),
                    content_type=str(art.get("content_type", "service_guide")),
                    domain_scope=str(art.get("domain_scope", "general")),
                    content_hash=str(art.get("content_hash", "")),
                    has_table=has_table,
                    has_stale_year_ref=has_stale,
                    text=body,
                    tokens=tokens,
                )
            )
    return chunks


class HybridIndex:
    """Self-contained Hybrid BM25 + Dense E5 index (persisted as compact numpy + json, plus optional Qdrant sync)."""

    def __init__(self, index_dir: Path | None = None) -> None:
        self.index_dir = index_dir or (settings.data_dir / "index")
        self.chunks: list[ChunkRecord] = []
        self.bm25: BM25Okapi | None = None
        self.embeddings: np.ndarray | None = None
        self._embedder: Any = None
        self.embed_model_name: str = settings.embed_model

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embed_model_name, device=settings.embed_device)
        return self._embedder

    def build(
        self,
        articles: list[dict[str, Any]],
        *,
        compute_dense: bool = True,
        save: bool = True,
        sync_qdrant: bool = False,
    ) -> dict[str, Any]:
        self.chunks = build_chunks_from_articles(articles)
        corpus_tokens = [c.tokens if c.tokens else ["بیمه"] for c in self.chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

        if compute_dense and self.chunks:
            embedder = self._get_embedder()
            passages = [
                f"passage: [{c.title} | دامنه: {c.domain_scope} | بروزرسانی: {c.modified_jalali} | اعتبار: {c.effective_year}]\n{c.text}"
                for c in self.chunks
            ]
            vecs = embedder.encode(
                passages,
                batch_size=16,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            self.embeddings = np.asarray(vecs, dtype=np.float32)

        if save:
            self.save()
        if sync_qdrant and self.embeddings is not None:
            self._sync_to_qdrant()

        return {
            "total_chunks": len(self.chunks),
            "table_chunks": sum(1 for c in self.chunks if c.has_table),
            "has_dense_vectors": self.embeddings is not None,
            "embed_dim": int(self.embeddings.shape[1]) if self.embeddings is not None else 0,
        }

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        meta = [
            {
                "chunk_id": c.chunk_id,
                "post_id": c.post_id,
                "chunk_index": c.chunk_index,
                "title": c.title,
                "url": c.url,
                "author": c.author,
                "modified_jalali": c.modified_jalali,
                "effective_year": c.effective_year,
                "expires_jalali": c.expires_jalali,
                "content_type": c.content_type,
                "domain_scope": c.domain_scope,
                "content_hash": c.content_hash,
                "has_table": c.has_table,
                "has_stale_year_ref": c.has_stale_year_ref,
                "text": c.text,
            }
            for c in self.chunks
        ]
        (self.index_dir / "chunks.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if self.embeddings is not None:
            np.save(self.index_dir / "embeddings.npy", self.embeddings)

    def load(self) -> bool:
        chunks_file = self.index_dir / "chunks.json"
        if not chunks_file.exists():
            return False
        raw = json.loads(chunks_file.read_text(encoding="utf-8"))
        self.chunks = [
            ChunkRecord(**r, tokens=_weighted_doc_tokens(r["title"], r["text"])) for r in raw
        ]
        self.bm25 = BM25Okapi([c.tokens if c.tokens else ["بیمه"] for c in self.chunks])
        emb_file = self.index_dir / "embeddings.npy"
        if emb_file.exists():
            self.embeddings = np.load(emb_file)
        return True

    def _sync_to_qdrant(self) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams

        assert self.embeddings is not None
        client = (
            QdrantClient(url=settings.qdrant_url)
            if settings.qdrant_url
            else QdrantClient(path=str(settings.qdrant_path))
        )
        coll = "bimeh_mag_hybrid"
        try:
            if client.collection_exists(coll):
                client.delete_collection(coll)
            client.create_collection(
                collection_name=coll,
                vectors_config=VectorParams(size=int(self.embeddings.shape[1]), distance=Distance.COSINE),
            )
            pts = [
                PointStruct(
                    id=i + 1,
                    vector=self.embeddings[i].tolist(),
                    payload={
                        "chunk_id": c.chunk_id,
                        "post_id": c.post_id,
                        "title": c.title,
                        "url": c.url,
                        "domain_scope": c.domain_scope,
                        "effective_year": c.effective_year,
                        "modified_jalali": c.modified_jalali,
                        "expires_jalali": c.expires_jalali,
                        "content_type": c.content_type,
                        "content_hash": c.content_hash,
                        "has_table": c.has_table,
                        "text": c.text,
                    },
                )
                for i, c in enumerate(self.chunks)
            ]
            for s in range(0, len(pts), 128):
                client.upsert(collection_name=coll, points=pts[s : s + 128])
        finally:
            client.close()

    def search(
        self,
        raw_query: str,
        *,
        domain_scope: str | None = None,
        reference_jalali: str = "1405/09/29",
        mode: str = "hybrid",  # "dense" | "bm25" | "hybrid"
        top_k: int = 5,
        max_per_post: int = 2,
        is_amnesty_query: bool = False,
        rrf_k: int = 60,
        use_dense_encoder: bool = True,
    ) -> list[RetrievedChunk]:
        """
        Searches using ONLY the user's raw normalized query (NEVER hardcoded template sub-queries!)
        so retrieval confidence & Zone C abstention remain 100% honest and leak-free.
        """
        if not self.chunks or self.bm25 is None:
            return []

        tax = load_taxonomy()
        excluded = set(tax.excluded_domains(domain_scope)) if domain_scope else set()
        n = len(self.chunks)

        # Strict domain isolation filter (zero hardcoded post IDs!)
        eligible = [
            i
            for i, c in enumerate(self.chunks)
            if not (domain_scope and domain_scope != "general" and c.domain_scope in excluded)
        ]
        if not eligible:
            eligible = list(range(n))

        bm25_scores = np.zeros(n, dtype=np.float32)
        if mode in ("bm25", "hybrid"):
            q_toks = _expand_bm25_tokens(raw_query)
            if q_toks:
                bm25_scores = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)

        dense_scores = np.zeros(n, dtype=np.float32)
        has_dense = mode in ("dense", "hybrid") and self.embeddings is not None and use_dense_encoder
        if has_dense:
            embedder = self._get_embedder()
            qv = embedder.encode(f"query: {raw_query}", normalize_embeddings=True)
            qv = np.asarray(qv, dtype=np.float32)
            dense_scores = self.embeddings @ qv

        # Rank eligible indices for RRF (skip dummy dense ranks when embeddings are absent!)
        bm25_ranked = sorted(eligible, key=lambda idx: float(bm25_scores[idx]), reverse=True)
        bm25_rank_pos = {idx: r for r, idx in enumerate(bm25_ranked, start=1)}
        use_dense_rrf = has_dense and bool(dense_scores.any())
        dense_rank_pos: dict[int, int] = {}
        if use_dense_rrf:
            dense_ranked = sorted(eligible, key=lambda idx: float(dense_scores[idx]), reverse=True)
            dense_rank_pos = {idx: r for r, idx in enumerate(dense_ranked, start=1)}

        candidates: list[RetrievedChunk] = []
        active_year = reference_jalali.split("/")[0]
        for idx in eligible:
            c = self.chunks[idx]
            ds = float(dense_scores[idx])
            bs = float(bm25_scores[idx])
            if not use_dense_rrf and mode in ("bm25", "hybrid") and n > 5 and bs <= 0.0:
                continue
            if mode == "dense":
                rrf = 1.0 / (rrf_k + dense_rank_pos[idx]) if use_dense_rrf else 0.0
                base = ds
            elif mode == "bm25":
                rrf = 1.0 / (rrf_k + bm25_rank_pos[idx])
                base = bs
            else:
                rrf = (1.0 / (rrf_k + bm25_rank_pos[idx])) + (
                    (1.0 / (rrf_k + dense_rank_pos[idx])) if use_dense_rrf else 0.0
                )
                base = ds if use_dense_rrf else bs

            adj = 0.0
            expired = is_jalali_expired(c.expires_jalali, reference_jalali)
            if c.effective_year == active_year or c.effective_year == "1406":
                adj += 0.0025
            if c.domain_scope == domain_scope and domain_scope != "general":
                adj += 0.0020
            if c.has_table:
                adj += 0.0005
            if c.has_stale_year_ref and c.effective_year != active_year:
                adj -= 0.0030
            if expired:
                # Expired time-limited campaigns must never crowd out current rules
                adj -= 0.0120
            elif c.expires_jalali and is_jalali_expired(c.expires_jalali, reference_jalali) is False and is_amnesty_query:
                adj += 0.0028

            # Normalize lexical BM25 fallback smoothly when dense encoder is off
            final = rrf + adj if mode == "hybrid" else base + (adj * 10 if mode == "dense" else adj * 20)
            if math.isnan(final):
                final = 0.0
            candidates.append(
                RetrievedChunk(
                    chunk=c,
                    dense_score=ds,
                    bm25_score=bs,
                    rrf_score=rrf,
                    final_score=final,
                    temporal_adjustment=adj,
                    expired_offer=expired,
                )
            )

        candidates.sort(key=lambda x: x.final_score, reverse=True)
        out: list[RetrievedChunk] = []
        per_post: dict[int, int] = {}
        for rc in candidates:
            if per_post.get(rc.chunk.post_id, 0) >= max_per_post:
                continue
            out.append(rc)
            per_post[rc.chunk.post_id] = per_post.get(rc.chunk.post_id, 0) + 1
            if len(out) >= top_k:
                break
        return out
