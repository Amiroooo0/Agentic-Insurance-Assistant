"""Generates 6 crisp, 100% SYNTHETIC Iranian vehicle card (کارت ماشین آزمایشی) PNGs for Sodour-Yar Mini-Lab."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from bimeh_ai.config import settings

SYNTHETIC_CASES = [
    {
        "case_id": "clean_peugeot206",
        "title_fa": "کارت خودروی استاندارد (بدون مغایرت)",
        "plate": "45 ب 712 ایران 11",
        "vin": "NAA8A2B3C4D5E6789",
        "brand_model": "پژو 206 تیپ 5",
        "production_year_jalali": "1402",
        "cylinders": 4,
        "usage": "شخصی",
        "fuel_type": "بنزینی",
        "color": "سفید روغنی",
        "prior_policy_expiry_jalali": "1405/11/15",
        "prior_no_claim_discount_pct": 35,
        "claimed_usage_on_order": "شخصی",
        "expected_status": "ready_for_issuance",
        "injected_defect_fa": "ندارد — تمام فیلدها و کد VIN استاندارد هستند.",
    },
    {
        "case_id": "defect_cylinder_pride",
        "title_fa": "تناقض تعداد سیلندر با تیپ خودرو",
        "plate": "22 س 308 ایران 55",
        "vin": "NAS9C4D5E6F7G8901",
        "brand_model": "پراید 131 SE",
        "production_year_jalali": "1399",
        "cylinders": 6,
        "usage": "شخصی",
        "fuel_type": "بنزینی",
        "color": "نقره‌ای",
        "prior_policy_expiry_jalali": "1405/10/20",
        "prior_no_claim_discount_pct": 25,
        "claimed_usage_on_order": "شخصی",
        "expected_status": "blocked_contradiction",
        "injected_defect_fa": "تعداد سیلندر روی کارت «۶» درج شده در حالی‌که پراید ۱۳۱ خودروی ۴ سیلندر است.",
    },
    {
        "case_id": "defect_usage_taxi_fraud",
        "title_fa": "مغایرت کاربری تاکسی با سفارش شخصی",
        "plate": "67 ت 419 ایران 22",
        "vin": "NAA7M2N3P4R5S6780",
        "brand_model": "سمند EF7",
        "production_year_jalali": "1401",
        "cylinders": 4,
        "usage": "تاکسی",
        "fuel_type": "دوگانه‌سوز",
        "color": "زرد",
        "prior_policy_expiry_jalali": "1405/10/05",
        "prior_no_claim_discount_pct": 20,
        "claimed_usage_on_order": "شخصی",
        "expected_status": "blocked_contradiction",
        "injected_defect_fa": "کاربری سند «تاکسی» است اما سفارش صدور به‌عنوان «شخصی» ثبت شده (ریسک کسری حق‌بیمه و تقلب نرخ).",
    },
    {
        "case_id": "defect_invalid_vin_discount",
        "title_fa": "کد VIN غیرمجاز + پله تخفیف نامعتبر",
        "plate": "81 ج 524 ایران 33",
        "vin": "NAA5O8Q2C3D4E5671",
        "brand_model": "دنا پلاس توربو",
        "production_year_jalali": "1403",
        "cylinders": 4,
        "usage": "شخصی",
        "fuel_type": "بنزینی",
        "color": "مشکی متالیک",
        "prior_policy_expiry_jalali": "1405/12/01",
        "prior_no_claim_discount_pct": 37,
        "claimed_usage_on_order": "شخصی",
        "expected_status": "blocked_contradiction",
        "injected_defect_fa": "نویسه‌های غیرمجاز O و Q در VIN (ممنوع در ISO 3779) و درصد تخفیف غیرمضرب ۵٪ (۳۷٪).",
    },
    {
        "case_id": "warn_lapsed_policy",
        "title_fa": "وقفه بیمه‌ای نیازمند بررسی جریمه دیرکرد",
        "plate": "34 د 901 ایران 77",
        "vin": "NAA4K6L7M8N9P0123",
        "brand_model": "تارا V1",
        "production_year_jalali": "1402",
        "cylinders": 4,
        "usage": "شخصی",
        "fuel_type": "بنزینی",
        "color": "خاکستری",
        "prior_policy_expiry_jalali": "1405/06/10",
        "prior_no_claim_discount_pct": 15,
        "claimed_usage_on_order": "شخصی",
        "expected_status": "hold_for_review",
        "injected_defect_fa": "انقضای بیمه‌نامه قبلی بیش از ۳ ماه قبل — نیاز به محاسبه دیرکرد/بخشودگی پیش از صدور.",
    },
    {
        "case_id": "clean_motorcycle",
        "title_fa": "کارت موتورسیکلت استاندارد",
        "plate": "910-445 ایران 11",
        "vin": "NAP2H3J4K5L6M7892",
        "brand_model": "هوندا کلیک 150",
        "production_year_jalali": "1404",
        "cylinders": 1,
        "usage": "شخصی",
        "fuel_type": "بنزینی",
        "color": "قرمز",
        "prior_policy_expiry_jalali": "1405/11/25",
        "prior_no_claim_discount_pct": 10,
        "claimed_usage_on_order": "شخصی",
        "expected_status": "ready_for_issuance",
        "injected_defect_fa": "ندارد — آماده ارسال به درگاه صدور.",
    },
]


def render_svg_card(case: dict) -> str:
    """Renders crisp, watermarked SYNTHETIC vehicle-card SVG with strict RTL BiDi & real Iranian plate layout."""
    accent = "#0f766e" if case["expected_status"] == "ready_for_issuance" else ("#b45309" if case["expected_status"] == "hold_for_review" else "#b91c1c")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="820" height="480" viewBox="0 0 820 480">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f8fafc"/>
      <stop offset="100%" stop-color="#e2e8f0"/>
    </linearGradient>
    <pattern id="wm" width="240" height="120" patternUnits="userSpaceOnUse" patternTransform="rotate(-22)">
      <text x="10" y="60" font-family="Vazirmatn, Tahoma, sans-serif" font-size="16" fill="rgba(15,23,42,0.055)" font-weight="700">SYNTHETIC • SAMPLE ONLY</text>
    </pattern>
  </defs>
  <rect x="8" y="8" width="804" height="464" rx="22" fill="url(#bg)" stroke="{accent}" stroke-width="3"/>
  <rect x="8" y="8" width="804" height="464" rx="22" fill="url(#wm)"/>
  <rect x="8" y="8" width="804" height="76" rx="20" fill="#0f172a"/>
  <rect x="8" y="58" width="804" height="26" fill="#0f172a"/>
  <text x="784" y="42" text-anchor="start" direction="rtl" unicode-bidi="embed" font-family="Vazirmatn, Tahoma, sans-serif" font-size="20" font-weight="700" fill="#ffffff">کارت مشخصات خودرو — نمونه کاملاً مصنوعی (آزمایشگاه صدور-یار)</text>
  <text x="784" y="68" text-anchor="start" direction="rtl" unicode-bidi="embed" font-family="Vazirmatn, Tahoma, sans-serif" font-size="12" fill="#cbd5e1">بدون هیچ داده واقعی هویتی • صرفاً جهت آزمون OCR و ممیزی منطقی پیش از صدور</text>
  <rect x="30" y="26" width="128" height="36" rx="8" fill="{accent}"/>
  <text x="94" y="50" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="13" font-weight="700" fill="#ffffff">SYNTHETIC</text>

  <!-- Plate badge (strict Iranian plate visual layout) -->
  <rect x="30" y="108" width="268" height="62" rx="8" fill="#ffffff" stroke="#0f172a" stroke-width="2.5"/>
  <rect x="30" y="108" width="34" height="62" rx="6" fill="#1d4ed8"/>
  <text x="47" y="135" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="10" font-weight="700" fill="#ffffff">I.R.</text>
  <text x="47" y="150" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="10" font-weight="700" fill="#ffffff">IRAN</text>
  <text x="180" y="147" text-anchor="middle" direction="rtl" unicode-bidi="embed" font-family="Vazirmatn, Tahoma, sans-serif" font-size="20" font-weight="700" fill="#0f172a">{case['plate']}</text>

  <!-- Fields grid (SVG 2: text-anchor="start" + direction="rtl" right-aligns Persian text at x) -->
  <g font-family="Vazirmatn, Tahoma, sans-serif">
    <text x="784" y="128" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="13" fill="#475569">نام مالک (نمایشی)</text>
    <text x="784" y="156" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="19" font-weight="700" fill="#0f172a">نمونه آزمایشی — فاقد هویت واقعی</text>

    <line x1="30" y1="190" x2="784" y2="190" stroke="#cbd5e1" stroke-width="1.5"/>

    <text x="784" y="220" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="13" fill="#475569">تیپ و مدل وسیله نقلیه</text>
    <text x="784" y="249" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="20" font-weight="700" fill="#0f172a">{case['brand_model']}</text>

    <text x="470" y="220" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="13" fill="#475569">سال ساخت (شمسی)</text>
    <text x="470" y="249" text-anchor="end" direction="ltr" font-family="Consolas, monospace" font-size="21" font-weight="700" fill="#0f172a">{case['production_year_jalali']}</text>

    <text x="200" y="220" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="13" fill="#475569">تعداد سیلندر</text>
    <text x="200" y="249" text-anchor="end" direction="ltr" font-family="Consolas, monospace" font-size="23" font-weight="700" fill="#0f172a">{case['cylinders']}</text>

    <text x="784" y="294" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="13" fill="#475569">کاربری روی سند</text>
    <text x="784" y="322" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="20" font-weight="700" fill="#0f172a">{case['usage']}</text>

    <text x="470" y="294" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="13" fill="#475569">نوع سوخت</text>
    <text x="470" y="322" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="20" font-weight="700" fill="#0f172a">{case['fuel_type']}</text>

    <text x="200" y="294" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="13" fill="#475569">رنگ بدنه</text>
    <text x="200" y="322" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="20" font-weight="700" fill="#0f172a">{case['color']}</text>

    <line x1="30" y1="348" x2="784" y2="348" stroke="#cbd5e1" stroke-width="1.5"/>

    <text x="784" y="378" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="13" fill="#475569">شناسه خودرو (VIN — استاندارد ISO 3779)</text>
    <text x="784" y="408" text-anchor="end" direction="ltr" font-family="Consolas, monospace" font-size="22" font-weight="700" fill="#0f172a">{case['vin']}</text>

    <text x="470" y="378" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="13" fill="#475569">انقضای بیمه‌نامه قبلی</text>
    <text x="470" y="408" text-anchor="end" direction="ltr" font-family="Consolas, monospace" font-size="20" font-weight="700" fill="#0f172a">{case['prior_policy_expiry_jalali']}</text>

    <text x="200" y="378" text-anchor="start" direction="rtl" unicode-bidi="embed" font-size="13" fill="#475569">تخفیف عدم خسارت</text>
    <text x="200" y="408" text-anchor="end" direction="ltr" font-family="Consolas, monospace" font-size="21" font-weight="700" fill="#0f172a">{case['prior_no_claim_discount_pct']}%</text>

    <text x="410" y="450" text-anchor="middle" direction="ltr" font-family="Consolas, monospace" font-size="11.5" fill="#475569">CASE: {case['case_id']}  |  ORDER_USAGE: {case['claimed_usage_on_order']}  |  NHB APPLIED AI LAB</text>
  </g>
</svg>
"""


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out_dir = settings.data_dir / "synthetic_cards"
    out_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = Path("frontend") / "public" / "synthetic_cards"
    pub_dir.mkdir(parents=True, exist_ok=True)

    for case in SYNTHETIC_CASES:
        svg = render_svg_card(case)
        (out_dir / f"{case['case_id']}.svg").write_text(svg, encoding="utf-8")
        (pub_dir / f"{case['case_id']}.svg").write_text(svg, encoding="utf-8")

    (out_dir / "manifest.json").write_text(
        json.dumps(SYNTHETIC_CASES, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Generated {len(SYNTHETIC_CASES)} crisp synthetic SVG vehicle cards -> {out_dir}")


if __name__ == "__main__":
    main()
