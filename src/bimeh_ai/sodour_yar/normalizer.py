"""Digit/glyph cleanup, 4-part Iranian plate parsing, and canonical field normalization."""

from __future__ import annotations

import re
from typing import Any

from bimeh_ai.sodour_yar.schemas import ExtractedVehicleCard, PlateParts

_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_ARABIC_TRANS = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "ؤ": "و",
        "إ": "ا",
        "أ": "ا",
        "\u0640": "",  # tatweel
        "\u200c": " ",  # ZWNJ -> space
    }
)

_PLATE_REGEX = re.compile(r"(\d{2})[-\s/]*([^\d\s\-/_]+)[-\s/]*(\d{3})[-\s/]*(\d{2})")
_YEAR_REGEX = re.compile(r"(?<!\d)(1[34]\d{2})(?!\d)")

# Boundary mapping from restricted Iranian plate letters to canonical English categories
_PLATE_LETTER_CATEGORY: dict[str, str] = {
    "ت": "taxi",
    "ع": "public",
    "ک": "agricultural",
    "الف": "government",
}


def to_latin_digits(text: str) -> str:
    return text.translate(_DIGIT_TRANS)


def normalize_persian_text(text: str | None) -> str:
    if text is None:
        return ""
    cleaned = to_latin_digits(str(text)).translate(_ARABIC_TRANS)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_plate_letter(letter: str | None) -> str | None:
    cleaned = normalize_persian_text(letter).replace(" ", "")
    if not cleaned:
        return None
    if cleaned in {"الف", "ا"}:
        return "الف"
    return cleaned


def classify_plate_letter(letter: str | None) -> str | None:
    """Map restricted Iranian plate letters to canonical English usage categories."""
    normalized = normalize_plate_letter(letter)
    if not normalized:
        return None
    return _PLATE_LETTER_CATEGORY.get(normalized)


def _clean_digits(value: Any, expected_len: int) -> str | None:
    if value is None:
        return None
    digits = re.sub(r"\D", "", to_latin_digits(str(value)))
    if len(digits) != expected_len:
        return None
    return digits


def parse_plate_string(raw: str | None) -> PlateParts:
    if not raw:
        return PlateParts()
    cleaned = normalize_persian_text(raw)
    cleaned = re.sub(r"(ایران|iran|ir)", " ", cleaned, flags=re.IGNORECASE)
    match = _PLATE_REGEX.search(cleaned)
    if not match:
        return PlateParts()
    two_digits, letter, three_digits, iran_code = match.groups()
    return PlateParts(
        two_digits=two_digits,
        letter=normalize_plate_letter(letter),
        three_digits=three_digits,
        iran_code=iran_code,
    )


def normalize_plate_value(raw: Any) -> PlateParts:
    if isinstance(raw, PlateParts):
        return PlateParts(
            two_digits=_clean_digits(raw.two_digits, 2),
            letter=normalize_plate_letter(raw.letter),
            three_digits=_clean_digits(raw.three_digits, 3),
            iran_code=_clean_digits(raw.iran_code, 2),
        )
    if isinstance(raw, dict):
        return PlateParts(
            two_digits=_clean_digits(raw.get("two_digits"), 2),
            letter=normalize_plate_letter(raw.get("letter")),
            three_digits=_clean_digits(raw.get("three_digits"), 3),
            iran_code=_clean_digits(raw.get("iran_code"), 2),
        )
    if isinstance(raw, str):
        return parse_plate_string(raw)
    return PlateParts()


def normalize_usage(raw: str | None) -> str | None:
    text = normalize_persian_text(raw).lower()
    if not text or text in {"null", "none", "unknown", "نامشخص", "مخدوش"}:
        return None
    if "تاکسی" in text or "taxi" in text:
        return "taxi"
    if "باری" in text or "بارکش" in text or "cargo" in text:
        return "cargo"
    if "کشاورزی" in text or "تراکتور" in text or "agri" in text:
        return "agricultural"
    if "آموزش" in text or "training" in text:
        return "training"
    if "دولتی" in text or "gov" in text:
        return "government"
    if "عمومی" in text or "کرایه" in text or "public" in text:
        return "public"
    if "شخصی" in text or "personal" in text or "private" in text:
        return "personal"
    return text


def normalize_vehicle_type(raw: str | None) -> str | None:
    text = normalize_persian_text(raw).lower()
    if not text or text in {"null", "none", "unknown", "نامشخص"}:
        return None
    if "وانت" in text or "pickup" in text:
        return "pickup"
    if "کامیونت" in text or "کامیون" in text or "truck" in text:
        return "truck"
    if "موتور" in text or "motor" in text:
        return "motorcycle"
    if "مینی" in text or "minibus" in text:
        return "minibus"
    if "اتوبوس" in text or "bus" in text:
        return "bus"
    if "سواری" in text or "sedan" in text or "hatchback" in text or "suv" in text:
        return "sedan"
    return text


def normalize_year(raw: Any) -> int | None:
    if raw is None:
        return None
    text = normalize_persian_text(str(raw))
    match = _YEAR_REGEX.search(text)
    if not match:
        return None
    return int(match.group(1))


def normalize_vin(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9]", "", to_latin_digits(str(raw))).upper()
    return cleaned or None


def normalize_extracted_card(raw: dict[str, Any]) -> ExtractedVehicleCard:
    is_readable_raw = raw.get("is_readable", True)
    if isinstance(is_readable_raw, str):
        is_readable = is_readable_raw.strip().lower() not in {"false", "0", "no"}
    else:
        is_readable = bool(is_readable_raw)

    return ExtractedVehicleCard(
        is_readable=is_readable,
        plate=normalize_plate_value(raw.get("plate")),
        vehicle_type=normalize_vehicle_type(raw.get("vehicle_type")),
        brand_model=normalize_persian_text(raw.get("brand_model")) or None,
        usage=normalize_usage(raw.get("usage")),
        model_year=normalize_year(raw.get("model_year")),
        color=normalize_persian_text(raw.get("color")) or None,
        vin=normalize_vin(raw.get("vin")),
        engine_number=normalize_persian_text(raw.get("engine_number")) or None,
        chassis_number=normalize_persian_text(raw.get("chassis_number")) or None,
    )
