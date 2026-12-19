import uuid
from typing import Optional
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer
from agents.schemas import EvidenceItem, KernelResult, MemoryRecord, QueryAnalysis

MEMORY_COLLECTION = "verified_qa_memory"
DEFAULT_MEMORY_MIN_SCORE = 0.84


def _memory_point_id(memory_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"bimeh-memory:{memory_id}"))


def _jalali_to_tuple(jdate: Optional[str]) -> Optional[tuple[int, int, int]]:
    if not jdate:
        return None
    try:
        y, m, d = map(int, jdate.strip().split("/"))
        return (y, m, d)
    except Exception:
        return None


def is_expired(expires_jalali: Optional[str], today_jalali: str) -> bool:
    exp_t = _jalali_to_tuple(expires_jalali)
    now_t = _jalali_to_tuple(today_jalali)
    if exp_t is None or now_t is None:
        return False
    return exp_t < now_t


def ensure_memory_collection(client: QdrantClient, vector_size: int) -> None:
    if not client.collection_exists(MEMORY_COLLECTION):
        client.create_collection(
            collection_name=MEMORY_COLLECTION,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def store_memory_record(
    client: QdrantClient,
    embedder: SentenceTransformer,
    record: MemoryRecord,
) -> str:
    """
    Stores a Q&A record into the isolated verified_qa_memory collection.
    Note: Records default to 'pending_review' unless explicitly promoted to 'verified'
    after passing all deterministic rules.
    """
    dim = embedder.get_embedding_dimension() if hasattr(embedder, 'get_embedding_dimension') else embedder.get_sentence_embedding_dimension()
    ensure_memory_collection(client, dim)

    vec = embedder.encode(f"passage: {record.question_fa}", normalize_embeddings=True).tolist()
    pid = _memory_point_id(record.memory_id)
    client.upsert(
        collection_name=MEMORY_COLLECTION,
        points=[PointStruct(id=pid, vector=vec, payload=record.model_dump())],
    )
    return pid


def search_verified_memory(
    client: QdrantClient,
    embedder: SentenceTransformer,
    analysis: QueryAnalysis,
    today_jalali: str,
    limit: int = 2,
    min_score: float = DEFAULT_MEMORY_MIN_SCORE,
) -> KernelResult:
    """
    Retrieves ONLY verified, non-expired Q&A records matching the exact domain_scope.
    Never mixes unverified or expired answers into the Decision Agent context.
    """
    if not client.collection_exists(MEMORY_COLLECTION):
        return KernelResult(
            kernel_name="kernel_verified_qa_memory",
            domain_scope=analysis.domain_scope,
            found_sufficient_evidence=False,
            top_score=0.0,
            evidences=[],
            abstain_reason="کالکشن حافظه تأییدشده هنوز خالی است.",
        )

    q_vec = embedder.encode(f"query: {analysis.raw_query}", normalize_embeddings=True).tolist()
    q_filter = Filter(
        must=[
            FieldCondition(key="status", match=MatchValue(value="verified")),
            FieldCondition(key="domain_scope", match=MatchValue(value=analysis.domain_scope)),
        ]
    )

    res = client.query_points(
        collection_name=MEMORY_COLLECTION,
        query=q_vec,
        query_filter=q_filter,
        limit=max(limit * 2, 4),
        with_payload=True,
    )

    evidences: list[EvidenceItem] = []
    top_score = 0.0
    for pt in res.points:
        p = dict(pt.payload or {})
        score = round(float(pt.score), 4)
        if score < min_score:
            continue
        if is_expired(p.get("expires_jalali"), today_jalali):
            continue
        src_ids = p.get("source_post_ids") or []
        primary_pid = int(src_ids[0]) if src_ids else 0
        top_score = max(top_score, score)
        evidences.append(
            EvidenceItem(
                post_id=primary_pid,
                title=f"[حافظه تأییدشده] {p.get('question_fa', '')[:80]}",
                url="memory://" + str(p.get("memory_id", "")),
                modified_jalali=p.get("source_max_modified_jalali", today_jalali),
                effective_year="1405",
                score=score,
                excerpt=(p.get("answer_fa") or "")[:500],
                is_from_verified_memory=True,
            )
        )
        if len(evidences) >= limit:
            break

    return KernelResult(
        kernel_name="kernel_verified_qa_memory",
        domain_scope=analysis.domain_scope,
        found_sufficient_evidence=len(evidences) > 0,
        top_score=top_score,
        evidences=evidences,
        abstain_reason=None if evidences else "پاسخ تأییدشده و منقضی‌نشده مشابهی در حافظه یافت نشد.",
    )
