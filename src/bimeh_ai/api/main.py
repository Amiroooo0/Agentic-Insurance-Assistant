"""FastAPI Sovereign Sidecar with OpenAPI 3.1, strict CORS, Cloudflare Tunnel guards, and RTX 4050 GPU queue."""

from __future__ import annotations

import hmac
import json
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Literal

import requests
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from bimeh_ai.auditor.conflict_graph import audit_corpus_zero_hardcode, audit_single_draft
from bimeh_ai.config import settings
from bimeh_ai.core.jalali import jalali_to_gregorian, today_jalali_pair
from bimeh_ai.graph.workflow import run_agent_query
from bimeh_ai.memory.qa_memory import QAMemoryStore
from bimeh_ai.retrieval.hybrid_index import HybridIndex
from bimeh_ai.tools.installment_calc import calculate_installment_plan
from bimeh_ai.tools.jsonld_builder import generate_llms_txt
from bimeh_ai.tools.penalty_calc import PenaltyCalculationInput, calculate_delay_penalty
from bimeh_ai.tools.sodour_yar import (
    VehicleCardFields,
    extract_card_with_ollama_vlm,
    validate_vehicle_card_fields,
)

_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding 60-second rate limiter for GPU-backed endpoints."""

    def __init__(self, limit_per_min: int) -> None:
        self.limit_per_min = limit_per_min
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, client_ip: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            dq = self._buckets.setdefault(client_ip, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.limit_per_min:
                retry_after = max(1, int(round(60.0 - (now - dq[0]))))
                return False, retry_after
            dq.append(now)
            # Prune idle IPs occasionally so memory stays bounded
            if len(self._buckets) > 1024:
                stale = [ip for ip, b in self._buckets.items() if not b or b[-1] <= cutoff]
                for ip in stale:
                    del self._buckets[ip]
            return True, 0


class GPUQueueManager:
    """Bounded serial concurrency gate protecting 6 GB RTX 4050 VRAM from burst requests."""

    def __init__(self, max_concurrent: int, max_queue_depth: int, max_wait_sec: float) -> None:
        self.max_concurrent = max_concurrent
        self.max_queue_depth = max_queue_depth
        self.max_wait_sec = max_wait_sec
        self._sem = threading.Semaphore(max_concurrent)
        self._lock = threading.Lock()
        self._active = 0
        self._waiting = 0

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "active": self._active,
                "waiting": self._waiting,
                "max_concurrent": self.max_concurrent,
                "max_queue_depth": self.max_queue_depth,
            }

    @contextmanager
    def slot(self) -> Iterator[None]:
        with self._lock:
            if self._active >= self.max_concurrent and self._waiting >= self.max_queue_depth:
                raise HTTPException(
                    status_code=429,
                    detail="صف کارت گرافیک در حال حاضر پر است؛ لطفاً چند ثانیه دیگر تلاش کنید.",
                    headers={"Retry-After": "10"},
                )
            self._waiting += 1
        acquired = False
        try:
            acquired = self._sem.acquire(timeout=self.max_wait_sec)
            if not acquired:
                raise HTTPException(
                    status_code=503,
                    detail="زمان انتظار در صف GPU به پایان رسید؛ لطفاً دوباره تلاش کنید.",
                    headers={"Retry-After": "10"},
                )
            with self._lock:
                self._waiting -= 1
                self._active += 1
            yield
        finally:
            if acquired:
                with self._lock:
                    self._active -= 1
                self._sem.release()
            else:
                with self._lock:
                    self._waiting = max(0, self._waiting - 1)


_STATE: dict[str, Any] = {}


def _build_guards() -> None:
    _STATE["rate_limiter"] = SlidingWindowRateLimiter(settings.llm_rate_limit_per_min)
    _STATE["gpu_queue"] = GPUQueueManager(
        max_concurrent=settings.llm_max_concurrent,
        max_queue_depth=settings.llm_max_queue_depth,
        max_wait_sec=settings.llm_max_queue_wait_sec,
    )


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if peer in _LOOPBACK_HOSTS:
        cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
        if cf_ip:
            return cf_ip
    return peer


def _is_tunneled(request: Request) -> bool:
    return bool(request.headers.get("cf-connecting-ip") or request.headers.get("cf-ray"))


def _normalize_model_tag(name: str) -> str:
    n = (name or "").strip()
    return n[:-7] if n.endswith(":latest") else n


def _model_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": settings.ollama_model,
            "label_fa": "Qwen 3.5 (4B)",
            "badge_fa": "پیشنهادی • سریع",
            "score_100": 98.2,
            "p50_sec": 7.8,
            "vram_note": "3.8 GB • 100% GPU",
            "vision": True,
        },
        {
            "id": settings.ollama_reasoning_model,
            "label_fa": "Qwen 3.5 (9B Q4_K_M)",
            "badge_fa": "دقیق‌ترین",
            "score_100": 99.6,
            "p50_sec": 22.8,
            "vram_note": "5.9 GB • CPU/GPU",
            "vision": False,
        },
        {
            "id": settings.ollama_benchmark_model,
            "label_fa": "Gemma 3 (4B QAT)",
            "badge_fa": "چالشگر Google",
            "score_100": 93.2,
            "p50_sec": 9.4,
            "vram_note": "4.9 GB • CPU/GPU",
            "vision": True,
        },
    ]


def _allowed_models() -> set[str]:
    return {
        _normalize_model_tag(m)
        for m in (
            settings.ollama_model,
            settings.ollama_reasoning_model,
            settings.ollama_vision_model,
            settings.ollama_benchmark_model,
        )
        if m
    }


def _is_demo_key_valid(provided: str | None) -> bool:
    expected = (settings.demo_access_key or "").strip()
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.strip().encode("utf-8"), expected.encode("utf-8"))


def _require_demo_key(request: Request) -> None:
    if not _is_demo_key_valid(request.headers.get("x-demo-key")):
        raise HTTPException(
            status_code=401,
            detail="کد دسترسی سرور GPU نامعتبر یا وارد نشده است.",
        )


def _enforce_rate_limit(request: Request) -> None:
    limiter: SlidingWindowRateLimiter = _STATE["rate_limiter"]
    ok, retry_after = limiter.check(_client_ip(request))
    if not ok:
        raise HTTPException(
            status_code=429,
            detail="سقف مجاز درخواست به کارت گرافیک در دقیقه پر شده است؛ لطفاً کمی صبر کنید.",
            headers={"Retry-After": str(retry_after)},
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    idx = HybridIndex()
    idx.load()
    _STATE["index"] = idx
    _STATE["memory"] = QAMemoryStore()
    _build_guards()
    articles_file = settings.data_dir / "corpus" / "articles.json"
    _STATE["articles"] = json.loads(articles_file.read_text(encoding="utf-8")) if articles_file.exists() else []
    yield


app = FastAPI(
    title="Bimeh.com Sovereign Agentic Ops & GEO Sidecar",
    version="1.0.0",
    description="100% sovereign, local-first multi-agent insurance API designed as a drop-in Docker sidecar for .NET Core / Next.js stacks.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Demo-Key"],
)


@app.middleware("http")
async def private_network_and_security_headers(request: Request, call_next):
    origin = request.headers.get("origin", "")
    allowed = set(settings.cors_origin_list())
    # Allows https://kia8506.github.io to talk cleanly to local http://127.0.0.1:8000 in Chromium browsers
    if request.method == "OPTIONS" and request.headers.get("access-control-request-private-network"):
        resp = Response(status_code=204)
        if origin in allowed:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Demo-Key"
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
        return resp
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    if origin in allowed and request.headers.get("access-control-request-private-network"):
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    article_title: str = Field(default="", max_length=300)
    reference_jalali: str | None = None
    use_llm: bool = True
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    model: str | None = None


class DraftAuditRequest(BaseModel):
    title: str = Field(..., max_length=300)
    content: str = Field(..., min_length=20, max_length=40000)
    reference_jalali: str | None = None


class MemoryReviewRequest(BaseModel):
    action: Literal["approve", "reject"]
    edited_answer_fa: str | None = None
    reviewer_note: str = ""


class InstallmentRequest(BaseModel):
    total_premium_toman: int = Field(..., ge=100_000, le=500_000_000)
    months: int = Field(default=6, ge=1, le=24)
    down_payment_pct: float = Field(default=0.0, ge=0, le=80)


class SodourYarRequest(BaseModel):
    case_id: str = "custom"
    image_filename: str | None = None
    claimed_usage_on_order: str | None = None
    fields: VehicleCardFields | None = None


@app.get("/api/v1/health")
def health(request: Request):
    ollama_ok = False
    models: list[str] = []
    try:
        r = requests.get(f"{settings.ollama_host.rstrip('/')}/api/tags", timeout=2)
        if r.status_code == 200:
            ollama_ok = True
            models = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass
    ref_iso, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    idx: HybridIndex = _STATE["index"]
    gpu_q: GPUQueueManager = _STATE["gpu_queue"]
    auth_required = bool((settings.demo_access_key or "").strip())
    installed_norm = {_normalize_model_tag(m) for m in models}
    available_models = [m for m in _model_catalog() if _normalize_model_tag(m["id"]) in installed_norm]
    if not available_models and ollama_ok:
        available_models = _model_catalog()[:1]
    return {
        "status": "ok",
        "version": "1.0.0",
        "reference_iso": ref_iso,
        "reference_jalali": ref_j,
        "indexed_chunks": len(idx.chunks),
        "has_dense_vectors": idx.embeddings is not None,
        "corpus_articles": len(_STATE.get("articles", [])),
        "ollama_connected": ollama_ok,
        "ollama_models": models,
        "available_models": available_models,
        "default_model": settings.ollama_model,
        "auth_required": auth_required,
        "key_valid": _is_demo_key_valid(request.headers.get("x-demo-key")),
        "public_tunnel": _is_tunneled(request),
        "rate_limit_per_min": settings.llm_rate_limit_per_min,
        "gpu_queue": gpu_q.snapshot(),
    }


@app.post("/api/v1/ask")
def ask(req: AskRequest, request: Request):
    selected_model = _normalize_model_tag(req.model) if req.model else None
    if req.use_llm:
        _require_demo_key(request)
        if len(req.query) > 1000:
            raise HTTPException(
                status_code=400,
                detail="حداکثر طول پرسش در حالت GPU زنده ۱۰۰۰ نویسه است.",
            )
        if selected_model and selected_model not in _allowed_models():
            raise HTTPException(
                status_code=400,
                detail="مدل درخواستی در فهرست مدل‌های مجاز سرور قرار ندارد.",
            )
        _enforce_rate_limit(request)

    ref_iso = (
        jalali_to_gregorian(req.reference_jalali).isoformat()
        if req.reference_jalali
        else settings.resolve_reference_iso()
    )
    gpu_q: GPUQueueManager = _STATE["gpu_queue"]
    try:
        if req.use_llm:
            with gpu_q.slot():
                return run_agent_query(
                    req.query,
                    index=_STATE["index"],
                    memory_store=_STATE["memory"],
                    article_title=req.article_title,
                    reference_iso=ref_iso,
                    use_llm=True,
                    retrieval_mode=req.retrieval_mode,
                    ollama_model=selected_model,
                )
        return run_agent_query(
            req.query,
            index=_STATE["index"],
            memory_store=_STATE["memory"],
            article_title=req.article_title,
            reference_iso=ref_iso,
            use_llm=False,
            retrieval_mode=req.retrieval_mode,
            ollama_model=selected_model,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agent execution failed: {exc}") from exc


@app.post("/api/v1/tools/penalty")
def calc_penalty(inp: PenaltyCalculationInput):
    return calculate_delay_penalty(inp).model_dump()


@app.post("/api/v1/tools/installment")
def calc_installment(req: InstallmentRequest):
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    return calculate_installment_plan(
        total_premium_toman=req.total_premium_toman,
        months=req.months,
        down_payment_pct=req.down_payment_pct,
        start_jalali=ref_j,
    ).model_dump()


@app.get("/api/v1/audit/corpus")
def audit_corpus():
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    return audit_corpus_zero_hardcode(_STATE.get("articles", []), reference_jalali=ref_j)


@app.post("/api/v1/audit/draft")
def audit_draft(req: DraftAuditRequest):
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    return audit_single_draft(req.title, req.content, reference_jalali=req.reference_jalali or ref_j)


@app.get("/api/v1/geo/llms.txt", response_class=Response)
def llms_txt():
    txt = generate_llms_txt(_STATE.get("articles", []))
    return Response(content=txt, media_type="text/plain; charset=utf-8")


@app.get("/api/v1/memory")
def list_memory(status: str | None = None):
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    mem: QAMemoryStore = _STATE["memory"]
    return [e.model_dump() for e in mem.list_entries(status=status, reference_jalali=ref_j)]


@app.post("/api/v1/memory/{memory_id}/review")
def review_memory(memory_id: str, req: MemoryReviewRequest, request: Request):
    if _is_tunneled(request) and not settings.allow_public_memory_review:
        raise HTTPException(
            status_code=403,
            detail="تغییر حافظه HITL از طریق لینک عمومی غیرفعال است.",
        )
    _require_demo_key(request)
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    mem: QAMemoryStore = _STATE["memory"]
    updated = mem.review(
        memory_id,
        action=req.action,
        edited_answer_fa=req.edited_answer_fa,
        reviewer_note=req.reviewer_note,
        updated_jalali=ref_j,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Memory entry not found")
    return updated.model_dump()


@app.post("/api/v1/sodour-yar/inspect")
def inspect_card(req: SodourYarRequest, request: Request):
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    if req.fields is not None:
        return validate_vehicle_card_fields(req.case_id, req.fields, reference_jalali=ref_j).model_dump()
    if req.image_filename:
        _require_demo_key(request)
        _enforce_rate_limit(request)
        safe_name = Path(req.image_filename).name
        card_path = settings.data_dir / "synthetic_cards" / safe_name
        if not card_path.exists():
            raise HTTPException(status_code=404, detail="Synthetic card image not found")
        gpu_q: GPUQueueManager = _STATE["gpu_queue"]
        with gpu_q.slot():
            return extract_card_with_ollama_vlm(
                card_path,
                case_id=req.case_id,
                claimed_usage_on_order=req.claimed_usage_on_order,
                reference_jalali=ref_j,
            ).model_dump()
    raise HTTPException(status_code=400, detail="Provide either image_filename or fields.")
