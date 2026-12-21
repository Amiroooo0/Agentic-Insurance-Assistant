"""Comprehensive tests for integrated Sodor-Yar v2 (normalizer, preprocessor, 9 rules, renderer, API & MCP)."""

from __future__ import annotations

import asyncio
import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

import bimeh_ai.api.main as api_main
import bimeh_ai.mcp_server.server as mcp_server
import bimeh_ai.sodour_yar.pipeline as sy_pipeline
from bimeh_ai.config import settings
from bimeh_ai.core.ollama_utils import pick_best_chat_model, pick_best_vision_model
from bimeh_ai.sodour_yar.card_renderer import render_vehicle_card_bytes
from bimeh_ai.sodour_yar.golden_set import load_golden_cases
from bimeh_ai.sodour_yar.normalizer import (
    classify_plate_letter,
    normalize_extracted_card,
    normalize_year,
    parse_plate_string,
)
from bimeh_ai.sodour_yar.preprocessor import preprocess_image
from bimeh_ai.sodour_yar.rule_engine import evaluate_pre_issuance
from bimeh_ai.sodour_yar.schemas import DeclaredPolicyForm, ExtractedVehicleCard, PlateParts


def _codes(discrepancies) -> set[str]:
    return {d.code for d in discrepancies}


def _plate(two: str, letter: str, three: str, iran: str) -> PlateParts:
    return PlateParts(two_digits=two, letter=letter, three_digits=three, iran_code=iran)


def _dummy_jpeg_bytes(size: tuple[int, int] = (320, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(255, 255, 255)).save(buf, format="JPEG")
    return buf.getvalue()


def test_model_picker_prefers_installed_laptop_models():
    installed = ["qwen3.5-9b:latest", "qwen2.5vl:7b"]
    assert pick_best_chat_model(installed, ["qwen3.5-9b", "qwen3.5:4b"]) == "qwen3.5-9b"
    assert pick_best_vision_model(installed, ["qwen2.5vl:7b", "qwen3.5:4b"]) == "qwen2.5vl:7b"


def test_preprocessor_downscales_rgba_and_preserves_small():
    buf = io.BytesIO()
    Image.new("RGBA", (1680, 1000), color=(120, 180, 220, 255)).save(buf, format="PNG")
    b64, ms = preprocess_image(buf.getvalue())
    assert ms >= 0
    decoded = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert decoded.format == "JPEG"
    assert decoded.mode == "RGB"
    assert decoded.width == settings.sodour_yar_max_image_width
    assert decoded.height == 500

    small_b64, _ = preprocess_image(_dummy_jpeg_bytes((400, 300)))
    small_decoded = Image.open(io.BytesIO(base64.b64decode(small_b64)))
    assert small_decoded.size == (400, 300)


def test_normalizer_and_all_7_golden_rules_offline():
    assert normalize_year("مدل1401") == 1401
    assert parse_plate_string("۱۲-ت-۳۴۵-ایران-۲۲") == _plate("12", "ت", "345", "22")
    assert classify_plate_letter("ت") == "taxi"
    assert classify_plate_letter("ع") == "public"
    assert classify_plate_letter("ک") == "agricultural"
    assert classify_plate_letter("ا") == "government"
    assert classify_plate_letter("ب") is None

    golden = load_golden_cases()
    assert len(golden) == 7
    for case in golden:
        gt = dict(case["ground_truth_card"])
        if case["case_id"] == "CASE_03_HIDDEN_PUBLIC":
            gt["usage"] = None
        if case["case_id"] == "CASE_07_BLURRY_CARD":
            card = ExtractedVehicleCard(is_readable=False)
        else:
            card = normalize_extracted_card({"is_readable": True, **gt})
        form = DeclaredPolicyForm(**case["declared_form"])
        verdict, issues = evaluate_pre_issuance(card, form, current_jalali_year=1405)
        assert verdict == case["expected_verdict"], f"{case['case_id']} verdict mismatch"
        assert _codes(issues) == set(case["expected_error_codes"]), f"{case['case_id']} codes mismatch"
        assert all(i.message.isascii() and i.message_fa for i in issues)


def test_card_renderer_handles_occlude_blur_and_none_fields():
    jpeg = render_vehicle_card_bytes(
        {
            "plate": {"two_digits": "44", "letter": "ت", "three_digits": "210", "iran_code": "11"},
            "vehicle_type": "سواری",
            "brand_model": "سمند سورن",
            "usage": None,
            "model_year": 1400,
            "color": "زرد",
            "vin": "NAZ91123456789034",
            "engine_number": "14800112233",
            "chassis_number": "NAZ91123456789034",
        },
        effects={"occlude_usage": True, "heavy_blur": True},
    )
    img = Image.open(io.BytesIO(jpeg))
    assert img.size == (1000, 630)
    assert img.format == "JPEG"


def test_sodour_yar_v2_api_endpoints_and_aliases(monkeypatch):
    async def _fake_extract(_b64: str, model: str | None = None):
        return (
            {
                "is_readable": True,
                "plate": {"two_digits": "۴۴", "letter": "ت", "three_digits": "۲۱۰", "iran_code": "۱۱"},
                "vehicle_type": "سواری",
                "brand_model": "سمند سورن",
                "usage": "تاکسی",
                "model_year": 1400,
                "color": "زرد",
                "vin": "NAZ91123456789034",
            },
            18.5,
            "qwen2.5vl:7b",
        )

    monkeypatch.setattr(sy_pipeline, "extract_card_raw", _fake_extract)
    monkeypatch.setattr(settings, "demo_access_key", "")
    api_main._build_guards()

    with TestClient(api_main.app) as client:
        # Articles listing
        arts = client.get("/api/v1/articles?limit=5")
        assert arts.status_code == 200
        assert isinstance(arts.json(), list)

        # Golden cases
        gc = client.get("/api/v1/sodour-yar/golden-cases")
        assert gc.status_code == 200
        assert len(gc.json()) == 7

        # Generate card (primary + alias)
        for path in ("/api/v1/sodour-yar/generate-card", "/v1/generate-card"):
            r = client.post(
                path,
                json={"plate": {"two_digits": "12", "letter": "ب", "three_digits": "345", "iran_code": "66"}},
            )
            assert r.status_code == 200
            assert r.headers["content-type"] == "image/jpeg"

        # Invalid plate rejected
        bad_gen = client.post(
            "/api/v1/sodour-yar/generate-card",
            json={"plate": {"two_digits": "1", "letter": "ب", "three_digits": "345", "iran_code": "66"}},
        )
        assert bad_gen.status_code == 400

        # Extract (primary + alias)
        for path in ("/api/v1/sodour-yar/extract", "/v1/extract"):
            r = client.post(path, files={"image": ("card.jpg", _dummy_jpeg_bytes(), "image/jpeg")})
            assert r.status_code == 200
            body = r.json()
            assert body["extracted_card"]["usage"] == "taxi"
            assert body["extracted_card"]["plate"]["letter"] == "ت"
            assert body["model_used"] == "qwen2.5vl:7b"

        # Audit (primary + alias)
        audit_form = {
            "declared_plate_two_digits": "44",
            "declared_plate_letter": "ت",
            "declared_plate_three_digits": "210",
            "declared_plate_iran_code": "11",
            "declared_usage": "شخصی",
            "declared_model_year": "1400",
            "declared_vehicle_type": "سواری",
            "declared_discount_years": "2",
            "declared_discount_percent": "10",
            "has_previous_policy_transfer": "false",
        }
        for path in ("/api/v1/sodour-yar/audit", "/v1/audit"):
            r = client.post(path, files={"image": ("card.jpg", _dummy_jpeg_bytes(), "image/jpeg")}, data=audit_form)
            assert r.status_code == 200
            body = r.json()
            assert body["verdict"] == "REJECT"
            assert {"ERR_USAGE_MISMATCH", "ERR_PLATE_USAGE_CONFLICT"} <= _codes(
                [type("D", (), d) for d in body["discrepancies"]]
            )
            assert all(d["message_fa"] for d in body["discrepancies"])

        # Corrupted upload returns 400
        bad_img = client.post(
            "/api/v1/sodour-yar/audit",
            files={"image": ("bad.txt", b"not-an-image", "text/plain")},
            data=audit_form,
        )
        assert bad_img.status_code == 400

        # Deterministic field re-evaluation endpoint
        eval_resp = client.post(
            "/api/v1/sodour-yar/evaluate-fields",
            json={
                "extracted_card": {
                    "is_readable": True,
                    "plate": {"two_digits": "12", "letter": "ب", "three_digits": "345", "iran_code": "66"},
                    "vehicle_type": "sedan",
                    "usage": "personal",
                    "model_year": 1401,
                    "vin": "NAZ84123456789012",
                },
                "declared_form": {
                    "declared_plate": {"two_digits": "12", "letter": "ب", "three_digits": "345", "iran_code": "66"},
                    "declared_usage": "personal",
                    "declared_model_year": 1401,
                    "declared_vehicle_type": "sedan",
                    "declared_discount_years": 3,
                    "declared_discount_percent": 15,
                    "has_previous_policy_transfer": False,
                },
                "current_jalali_year": 1405,
            },
        )
        assert eval_resp.status_code == 200
        assert eval_resp.json()["verdict"] == "PASS"

        # CORS allows shahriyarmoqimi.github.io
        pre = client.options(
            "/api/v1/sodour-yar/audit",
            headers={
                "Origin": "https://shahriyarmoqimi.github.io",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert pre.status_code == 204
        assert pre.headers.get("access-control-allow-origin") == "https://shahriyarmoqimi.github.io"
        assert pre.headers.get("access-control-allow-private-network") == "true"


def test_mcp_registers_all_11_tools_and_sodour_yar_v2(monkeypatch, tmp_path):
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {t.name for t in tools}
    assert {
        "bimeh.sodour_yar_health",
        "bimeh.sodour_yar_extract_card",
        "bimeh.sodour_yar_audit_pre_issuance",
    }.issubset(names)
    assert len(names) >= 11

    async def _fake_extract(_b64: str, model: str | None = None):
        return (
            {
                "is_readable": True,
                "plate": {"two_digits": "12", "letter": "ب", "three_digits": "345", "iran_code": "66"},
                "vehicle_type": "سواری",
                "usage": "شخصی",
                "model_year": 1401,
                "vin": "NAZ84123456789012",
            },
            11.0,
            "qwen2.5vl:7b",
        )

    monkeypatch.setattr(sy_pipeline, "extract_card_raw", _fake_extract)
    img_path = tmp_path / "card.jpg"
    img_path.write_bytes(_dummy_jpeg_bytes())

    ext = asyncio.run(mcp_server.tool_sodour_yar_extract(str(img_path)))
    assert ext["extracted_card"]["usage"] == "personal"
    assert ext["model_used"] == "qwen2.5vl:7b"

    aud = asyncio.run(
        mcp_server.tool_sodour_yar_audit(
            image_path=str(img_path),
            declared_plate_two_digits="12",
            declared_plate_letter="ب",
            declared_plate_three_digits="345",
            declared_plate_iran_code="66",
            declared_usage="personal",
            declared_model_year=1401,
            declared_vehicle_type="sedan",
            declared_discount_years=3,
            declared_discount_percent=15,
        )
    )
    assert aud["verdict"] == "PASS"
