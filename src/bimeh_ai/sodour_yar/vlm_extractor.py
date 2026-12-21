"""Local Ollama Vision OCR client (Qwen2.5-VL) with JSON-schema constrained decoding and VRAM swap guard."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from bimeh_ai.config import settings
from bimeh_ai.core.ollama_utils import (
    ensure_model_ready_async,
    model_matches,
    pick_best_vision_model,
)

CARD_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_readable": {"type": "boolean"},
        "plate": {
            "type": "object",
            "properties": {
                "two_digits": {"type": ["string", "null"]},
                "letter": {"type": ["string", "null"]},
                "three_digits": {"type": ["string", "null"]},
                "iran_code": {"type": ["string", "null"]},
            },
            "required": ["two_digits", "letter", "three_digits", "iran_code"],
        },
        "vehicle_type": {"type": ["string", "null"]},
        "brand_model": {"type": ["string", "null"]},
        "usage": {"type": ["string", "null"]},
        "model_year": {"type": ["integer", "null"]},
        "color": {"type": ["string", "null"]},
        "vin": {"type": ["string", "null"]},
        "engine_number": {"type": ["string", "null"]},
        "chassis_number": {"type": ["string", "null"]},
    },
    "required": [
        "is_readable",
        "plate",
        "vehicle_type",
        "brand_model",
        "usage",
        "model_year",
        "color",
        "vin",
        "engine_number",
        "chassis_number",
    ],
}

EXTRACTION_PROMPT = (
    "Extract all visible fields from this Iranian vehicle registration card (کارت مشخصات خودرو) "
    "strictly according to the JSON schema.\n"
    "Field extraction guide (each Persian label has its printed value directly to its left):\n"
    "- plate: read LEFT to RIGHT -> two_digits (2 digits), letter (single Persian letter like ب, ت, ع, ج, س, ک, الف), "
    "three_digits (3 digits), iran_code (2 digits inside the right-side ایران box).\n"
    "- vehicle_type: exact printed word next to «نوع خودرو:» (e.g. سواری, وانت).\n"
    "- brand_model: exact printed text next to «سیستم / تیپ:».\n"
    "- usage: exact printed word next to «کاربری:» (e.g. شخصی, تاکسی, عمومی, باری). "
    "Read it whenever it is printed and legible; return null ONLY if the value area next to «کاربری:» "
    "is visually occluded, blurred, smudged, or blank (never guess usage from plate color or letter).\n"
    "- model_year: 4-digit Jalali year next to «مدل (سال ساخت):».\n"
    "- color: exact printed word next to «رنگ:».\n"
    "- vin, engine_number, chassis_number: exact alphanumeric values from the bottom technical strip.\n"
    "Rules:\n"
    "1) Use ASCII digits (0-9) for all numbers; keep Persian text fields in Persian.\n"
    "2) Set is_readable=false and use null for unreadable fields ONLY when the whole card is too blurry/glared to read.\n"
    "3) Return valid JSON only."
)


def _parse_json_content(content: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            parsed = json.loads(text[s : e + 1])
        else:
            raise
    if not isinstance(parsed, dict):
        raise ValueError("VLM response JSON must be an object.")
    return parsed


async def resolve_active_vision_model(requested: str | None = None) -> str:
    """Resolve the active vision model, falling back to installed vision models on this laptop."""
    if requested and requested.strip():
        return requested.strip()
    url = f"{settings.ollama_host.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                installed = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
                best = pick_best_vision_model(
                    installed,
                    [settings.ollama_vision_model, "qwen2.5vl:7b", "qwen3.5:4b", settings.ollama_benchmark_model],
                )
                if best:
                    return best
    except Exception:
        pass
    return settings.ollama_vision_model


async def extract_card_raw(image_b64: str, *, model: str | None = None) -> tuple[dict[str, Any], float, str]:
    """Call local Ollama VLM API and return (raw_extracted_dict, latency_ms, model_used)."""
    target_model = await resolve_active_vision_model(model)
    host = settings.ollama_host.rstrip("/")

    # Unload any competing chat model (e.g. qwen3.5-9b) so 100% of VRAM serves the VLM cleanly.
    await ensure_model_ready_async(host, target_model)

    payload: dict[str, Any] = {
        "model": target_model,
        "stream": False,
        "keep_alive": settings.ollama_keep_alive,
        "format": CARD_EXTRACTION_SCHEMA,
        "options": {
            "temperature": 0,
            "num_ctx": 2048,
            "num_predict": 320,
        },
        "messages": [
            {
                "role": "user",
                "content": EXTRACTION_PROMPT,
                "images": [image_b64],
            }
        ],
    }
    if "qwen3" in target_model.lower():
        payload["think"] = False

    url = f"{host}/api/chat"
    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=settings.ollama_timeout_sec) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        body = response.json()

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    content = body.get("message", {}).get("content", "{}")
    return _parse_json_content(content), elapsed_ms, target_model


async def check_ollama_health() -> dict[str, Any]:
    """Verify Ollama reachability and whether a vision model (preferring qwen2.5vl:7b) is installed."""
    url = f"{settings.ollama_host.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(url)
            response.raise_for_status()
            models = [m.get("name", "") for m in response.json().get("models", []) if m.get("name")]
            preferred = [settings.ollama_vision_model, "qwen2.5vl:7b", "qwen3.5:4b", settings.ollama_benchmark_model]
            resolved = pick_best_vision_model(models, preferred)
            return {
                "reachable": True,
                "configured_model": settings.ollama_vision_model,
                "active_model": resolved or settings.ollama_vision_model,
                "model_available": bool(
                    any(model_matches(m, settings.ollama_vision_model) for m in models) or resolved
                ),
                "installed_models": models,
            }
    except Exception as exc:
        return {
            "reachable": False,
            "configured_model": settings.ollama_vision_model,
            "active_model": settings.ollama_vision_model,
            "model_available": False,
            "error": str(exc),
        }
