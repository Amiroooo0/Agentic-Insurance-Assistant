"""Loader & generator for Sodor-Yar's 7 synthetic golden benchmark cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bimeh_ai.config import settings
from bimeh_ai.sodour_yar.card_renderer import render_vehicle_card

GOLDEN_CARDS_DIR = settings.data_dir / "sodour_yar_cards"
GOLDEN_SET_PATH = GOLDEN_CARDS_DIR / "golden_set.json"

CASE_TITLES_FA: dict[str, str] = {
    "CASE_01_CLEAN": "کارت تمیز و منطبق (تأیید)",
    "CASE_02_TAXI_USAGE": "پلاک و کاربری تاکسی با اظهار شخصی (رد)",
    "CASE_03_HIDDEN_PUBLIC": "کاربری مخدوش + پلاک عمومی «ع» (رد)",
    "CASE_04_IMPOSSIBLE_DISCOUNT": "تخفیف ۶ ساله برای مدل ۱۴۰۴ بدون انتقال (رد)",
    "CASE_05_TRANSFER_HITL": "انتقال تخفیف از بیمه‌نامه قبلی (بازبینی انسانی)",
    "CASE_06_PLATE_AND_CLASS": "مغایرت پلاک و کلاس خودرو وانت/سواری (رد)",
    "CASE_07_BLURRY_CARD": "تصویر تار و پرنور (گیت خوانایی / بازبینی)",
}


def load_golden_cases() -> list[dict[str, Any]]:
    """Return golden set cases enriched with Persian titles and web-friendly image URLs."""
    if not GOLDEN_SET_PATH.exists():
        return []
    raw = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for item in raw:
        cid = item["case_id"]
        out.append(
            {
                **item,
                "title_fa": CASE_TITLES_FA.get(cid, cid),
                "image_url": f"./sodour_yar_cards/{cid}.jpg",
                "filename": f"{cid}.jpg",
            }
        )
    return out


def regenerate_golden_cards(target_dir: Path | None = None) -> list[dict[str, Any]]:
    """Re-render all golden set JPEG cards into data/sodour_yar_cards (and optional target dir)."""
    out_dir = target_dir or GOLDEN_CARDS_DIR
    cases = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    for case in cases:
        effects: dict[str, Any] = {}
        if case["case_id"] == "CASE_03_HIDDEN_PUBLIC":
            effects["occlude_usage"] = True
        if case["case_id"] == "CASE_07_BLURRY_CARD":
            effects["heavy_blur"] = True
        render_vehicle_card(case["ground_truth_card"], out_dir / f"{case['case_id']}.jpg", effects=effects)
    return cases
