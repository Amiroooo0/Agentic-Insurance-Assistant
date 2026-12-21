"""Synthetic Iranian vehicle registration card renderer with bundled Vazirmatn fonts."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from bimeh_ai.config import settings
from bimeh_ai.sodour_yar.normalizer import normalize_plate_value

FONTS_DIR = settings.data_dir / "fonts"
HAS_RAQM = features.check("raqm")


def resolve_font_path(bold: bool = False) -> Path | None:
    candidates = (
        [
            FONTS_DIR / "Vazirmatn-Bold.ttf",
            FONTS_DIR / "Vazirmatn-Regular.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
        if bold
        else [
            FONTS_DIR / "Vazirmatn-Regular.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
        ]
    )
    for path in candidates:
        if path.exists() and path.stat().st_size > 10_000:
            return path
    return None


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = resolve_font_path(bold=bold)
    if font_path is not None:
        return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default(size=size)


def _draw_fa_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    *,
    fill: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    anchor: str,
) -> None:
    """Render Persian text without double-reversing when Pillow has native libraqm support."""
    safe_text = str(text or "")
    if HAS_RAQM and isinstance(font, ImageFont.FreeTypeFont):
        draw.text(xy, safe_text, fill=fill, font=font, anchor=anchor, direction="rtl", language="fa")
    else:
        import arabic_reshaper
        from bidi.algorithm import get_display

        shaped = get_display(arabic_reshaper.reshape(safe_text))
        draw.text(xy, shaped, fill=fill, font=font, anchor=anchor)


def _draw_plate(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, plate_raw: dict[str, Any]) -> None:
    plate = normalize_plate_value(plate_raw)
    letter = plate.letter or "ب"
    two_digits = plate.two_digits or "00"
    three_digits = plate.three_digits or "000"
    iran_code = plate.iran_code or "00"

    # Official Iranian plate colors: yellow for ت/ع/ک, red for الف, white for personal
    if letter in {"ت", "ع", "ک"}:
        bg_color, fg_color = (245, 200, 35), (15, 15, 15)
    elif letter == "الف":
        bg_color, fg_color = (190, 30, 45), (255, 255, 255)
    else:
        bg_color, fg_color = (255, 255, 255), (15, 15, 15)

    draw.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=bg_color, outline=(25, 25, 25), width=3)

    # Blue IR strip on the left
    strip_w = int(w * 0.12)
    draw.rectangle([x + 2, y + 2, x + strip_w, y + h - 2], fill=(20, 65, 165))
    draw.text((x + strip_w // 2, y + h - 18), "IR", fill=(255, 255, 255), font=_load_font(13, bold=True), anchor="mm")

    # Right section for Iran region code
    iran_x = x + int(w * 0.76)
    draw.line([(iran_x, y + 2), (iran_x, y + h - 2)], fill=(25, 25, 25), width=2)

    num_font = _load_font(34, bold=True)
    small_font = _load_font(15, bold=True)

    main_left = x + strip_w
    main_w = iran_x - main_left
    cy = y + h // 2

    draw.text((main_left + main_w * 0.18, cy), two_digits, fill=fg_color, font=num_font, anchor="mm")
    _draw_fa_text(draw, (main_left + main_w * 0.44, cy), letter, fill=fg_color, font=num_font, anchor="mm")
    draw.text((main_left + main_w * 0.76, cy), three_digits, fill=fg_color, font=num_font, anchor="mm")

    iran_cx = iran_x + (x + w - iran_x) // 2
    _draw_fa_text(draw, (iran_cx, y + 18), "ایران", fill=fg_color, font=small_font, anchor="mm")
    draw.text((iran_cx, y + h - 22), iran_code, fill=fg_color, font=num_font, anchor="mm")


def render_vehicle_card_bytes(card: dict[str, Any], effects: dict[str, Any] | None = None) -> bytes:
    """Render a synthetic Iranian vehicle registration card and return JPEG bytes."""
    effects = effects or {}
    width, height = 1000, 630
    img = Image.new("RGB", (width, height), color=(244, 247, 251))
    draw = ImageDraw.Draw(img)

    # Outer frame and header banner
    draw.rounded_rectangle([18, 18, width - 18, height - 18], radius=22, fill=(255, 255, 255), outline=(45, 95, 155), width=4)
    draw.rounded_rectangle([18, 18, width - 18, 108], radius=22, fill=(28, 78, 138))
    draw.rectangle([18, 80, width - 18, 108], fill=(28, 78, 138))

    title_font = _load_font(30, bold=True)
    sub_font = _load_font(18, bold=False)
    label_font = _load_font(22, bold=True)
    value_font = _load_font(24, bold=False)
    mono_font = _load_font(22, bold=True)

    _draw_fa_text(draw, (width - 45, 48), "کارت مشخصات خودرو (نمونه آزمایشی)", fill=(255, 255, 255), font=title_font, anchor="rm")
    draw.text((45, 58), "SYNTHETIC TEST CARD - NO REAL PII", fill=(210, 228, 250), font=sub_font, anchor="lm")

    _draw_plate(draw, x=48, y=132, w=390, h=86, plate_raw=card.get("plate") or {})

    rows_right = [
        ("نوع خودرو:", str(card.get("vehicle_type") or "سواری")),
        ("سیستم / تیپ:", str(card.get("brand_model") or "نامشخص")),
        ("کاربری:", str(card.get("usage") or "نامشخص")),
        ("مدل (سال ساخت):", str(card.get("model_year") or "")),
        ("رنگ:", str(card.get("color") or "نامشخص")),
    ]

    y = 148
    usage_box: tuple[int, int, int, int] | None = None
    for label, val in rows_right:
        _draw_fa_text(draw, (width - 48, y), label, fill=(70, 82, 98), font=label_font, anchor="rm")
        if val.isascii() and val.isdigit():
            draw.text((width - 255, y), val, fill=(15, 23, 42), font=value_font, anchor="rm")
        else:
            _draw_fa_text(draw, (width - 255, y), val, fill=(15, 23, 42), font=value_font, anchor="rm")
        if label == "کاربری:":
            usage_box = (width - 430, y - 22, width - 235, y + 22)
        y += 62

    # Bottom technical strip (VIN / Engine / Chassis)
    draw.line([(45, 468), (width - 45, 468)], fill=(215, 224, 235), width=2)
    draw.text((48, 505), f"VIN: {card.get('vin') or ''}", fill=(15, 23, 42), font=mono_font, anchor="lm")
    draw.text((48, 548), f"ENGINE NO: {card.get('engine_number') or ''}", fill=(55, 65, 81), font=sub_font, anchor="lm")
    draw.text((520, 548), f"CHASSIS NO: {card.get('chassis_number') or ''}", fill=(55, 65, 81), font=sub_font, anchor="lm")

    # Effect 1: Occlude usage text (tests plate-letter fallback rule)
    if effects.get("occlude_usage") and usage_box:
        draw.rounded_rectangle(usage_box, radius=6, fill=(205, 210, 218), outline=(175, 180, 190), width=1)
        patch = img.crop(usage_box).filter(ImageFilter.GaussianBlur(radius=6))
        img.paste(patch, usage_box[:2])

    # Effect 2: Heavy blur + glare (tests readability gate)
    if effects.get("heavy_blur"):
        img = img.filter(ImageFilter.GaussianBlur(radius=11))
        overlay = Image.new("RGB", img.size, (255, 255, 255))
        img = Image.blend(img, overlay, alpha=0.42)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def render_vehicle_card(card: dict[str, Any], out_path: Path, effects: dict[str, Any] | None = None) -> None:
    """Render a synthetic vehicle card and save it to disk."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(render_vehicle_card_bytes(card, effects=effects))
