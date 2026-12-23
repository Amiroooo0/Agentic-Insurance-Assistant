"""Single authoritative Jalali <-> Gregorian date conversion and arithmetic module."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from bimeh_ai.core.persian import normalize_digits

try:
    import jdatetime  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - fallback remains mathematically exact
    jdatetime = None

JALALI_MONTH_NAMES_FA = (
    "",
    "فروردین",
    "اردیبهشت",
    "خرداد",
    "تیر",
    "مرداد",
    "شهریور",
    "مهر",
    "آبان",
    "آذر",
    "دی",
    "بهمن",
    "اسفند",
)

_MONTH_NAME_TO_NUM = {name: idx for idx, name in enumerate(JALALI_MONTH_NAMES_FA) if name}


def _gregorian_to_jalali_fallback(gy: int, gm: int, gd: int) -> tuple[int, int, int]:
    g_d_m = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
    gy2 = gy + 1 if gm > 2 else gy
    days = (
        355666
        + (365 * gy)
        + ((gy2 + 3) // 4)
        - ((gy2 + 99) // 100)
        + ((gy2 + 399) // 400)
        + gd
        + g_d_m[gm - 1]
    )
    jy = -1595 + (33 * (days // 12053))
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        jm = 1 + (days // 31)
        jd = 1 + (days % 31)
    else:
        jm = 7 + ((days - 186) // 30)
        jd = 1 + ((days - 186) % 30)
    return jy, jm, jd


def _jalali_to_gregorian_fallback(jy: int, jm: int, jd: int) -> date:
    jy += 1595
    days = -355668 + (365 * jy) + ((jy // 33) * 8) + (((jy % 33) + 3) // 4) + jd
    days += (jm - 1) * 31 if jm < 7 else ((jm - 7) * 30) + 186
    gy = 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        days -= 1
        gy += 100 * (days // 36524)
        days %= 36524
        if days >= 365:
            days += 1
    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365
    gd = days + 1
    leap = 29 if ((gy % 4 == 0 and gy % 100 != 0) or (gy % 400 == 0)) else 28
    sal_a = (0, 31, leap, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    gm = 0
    while gm < 13 and gd > sal_a[gm]:
        gd -= sal_a[gm]
        gm += 1
    return date(gy, gm, gd)


def parse_jalali(jdate: str) -> tuple[int, int, int]:
    cleaned = normalize_digits(jdate).replace("-", "/").strip()
    parts = cleaned.split("/")
    if len(parts) != 3:
        raise ValueError(f"Invalid Jalali date format: {jdate!r}")
    jy, jm, jd = (int(p) for p in parts)
    if not (1300 <= jy <= 1500 and 1 <= jm <= 12 and 1 <= jd <= 31):
        raise ValueError(f"Jalali date out of range: {jdate!r}")
    return jy, jm, jd


def gregorian_to_jalali(iso_date: str | date | datetime) -> str:
    if isinstance(iso_date, datetime):
        d = iso_date.date()
    elif isinstance(iso_date, date):
        d = iso_date
    else:
        try:
            d = date.fromisoformat(str(iso_date)[:10])
        except Exception:
            return ""
    if jdatetime is not None:
        jd = jdatetime.date.fromgregorian(date=d)
        return f"{jd.year:04d}/{jd.month:02d}/{jd.day:02d}"
    jy, jm, jday = _gregorian_to_jalali_fallback(d.year, d.month, d.day)
    return f"{jy:04d}/{jm:02d}/{jday:02d}"


def jalali_to_gregorian(jdate: str) -> date:
    jy, jm, jd = parse_jalali(jdate)
    if jdatetime is not None:
        return jdatetime.date(jy, jm, jd).togregorian()
    return _jalali_to_gregorian_fallback(jy, jm, jd)


def jalali_days_between(start_jalali: str, end_jalali: str) -> int:
    """Exact signed day delta (end - start) across arbitrary Jalali year & leap boundaries."""
    d_start = jalali_to_gregorian(start_jalali)
    d_end = jalali_to_gregorian(end_jalali)
    return (d_end - d_start).days


def jalali_compare(a: str, b: str) -> int:
    da = jalali_to_gregorian(a)
    db = jalali_to_gregorian(b)
    return -1 if da < db else (1 if da > db else 0)


def is_jalali_expired(expires_jalali: str | None, reference_jalali: str) -> bool:
    if not expires_jalali:
        return False
    try:
        return jalali_to_gregorian(expires_jalali) < jalali_to_gregorian(reference_jalali)
    except Exception:
        return False


def format_jalali_fa(jdate: str) -> str:
    try:
        jy, jm, jd = parse_jalali(jdate)
        persian_digits = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
        return f"{str(jd).translate(persian_digits)} {JALALI_MONTH_NAMES_FA[jm]} {str(jy).translate(persian_digits)}"
    except Exception:
        return jdate


def month_name_to_number(month_name: str) -> int | None:
    return _MONTH_NAME_TO_NUM.get(month_name.strip())


def today_jalali_pair(reference_iso: str | None = None) -> tuple[str, str]:
    iso = (reference_iso or date.today().isoformat())[:10]
    return iso, gregorian_to_jalali(iso)


def shift_jalali(jdate: str, days: int) -> str:
    g = jalali_to_gregorian(jdate) + timedelta(days=days)
    return gregorian_to_jalali(g)
