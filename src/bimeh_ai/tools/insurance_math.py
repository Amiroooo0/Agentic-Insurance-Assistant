"""Deterministic, sandboxed arithmetic & reusable insurance formula calculators (zero LLM math, zero eval())."""

from __future__ import annotations

import ast
import operator
import re
from typing import Any

from bimeh_ai.core.persian import normalize_digits, normalize_persian, to_persian_digits

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCS: dict[str, Any] = {"min": min, "max": max, "round": round}


def safe_eval_math(expr: str) -> float:
    """Safely evaluates pure arithmetic expressions (min/max/round/+/-/*//) via AST without eval()."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return float(_BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS
            and not node.keywords
        ):
            args = [_eval(a) for a in node.args]
            return float(_FUNCS[node.func.id](*args))
        raise ValueError(f"Unsupported arithmetic AST node: {type(node).__name__}")

    return _eval(tree)


def calc_lasik_diopters(query: str) -> dict[str, Any] | None:
    """Extracts right/left eye sphere + astigmatism and applies sphere + 0.5 * astigmatism >= 3.0 per eye."""
    q = normalize_persian(normalize_digits(query)).replace("٫", ".").replace("،", ",")
    if not any(w in q for w in ("لیزیک", "لازک", "استیگمات", "نزدیک بینی", "دیوپتر")):
        return None

    eye_pat = r"(?:نزدیک\s*بینی|شماره\s*چشم)\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(?:و|،|,)?\s*[آا]ستیگمات\s*[:\-]?\s*(\d+(?:\.\d+)?)"
    right_m = re.search(r"چشم\s*راست[^؛\n]{0,40}?" + eye_pat, q)
    left_m = re.search(r"چشم\s*چپ[^؛\n]{0,40}?" + eye_pat, q)
    if not right_m and not left_m:
        return None

    results: dict[str, Any] = {
        "formula": "effective_diopter = abs(sphere) + 0.5 * abs(astigmatism) (threshold >= 3.0 per eye)",
        "eyes": {},
        "computed_numbers": [],
    }
    lines: list[str] = []
    for side, m, label_fa in (("right", right_m, "چشم راست"), ("left", left_m, "چشم چپ")):
        if not m:
            continue
        sph = float(m.group(1))
        astig = float(m.group(2))
        eff = round(safe_eval_math(f"{sph} + 0.5 * {astig}"), 3)
        qualifies = eff >= 3.0
        results["eyes"][side] = {
            "sphere": sph,
            "astigmatism": astig,
            "effective_diopter": eff,
            "qualifies_ge_3": qualifies,
        }
        results["computed_numbers"].extend([str(eff), f"{eff:g}"])
        lines.append(
            f"{label_fa}: {sph:g} + 0.5 × {astig:g} = {eff:g} دیوپتر "
            f"({'مشمول حد نصاب ≥ ۳' if qualifies else 'فاقد حد نصاب (< ۳)'})"
        )
    results["summary_fa"] = " | ".join(lines)
    return results


def calc_samas_fuel_quota(query: str) -> dict[str, Any] | None:
    """Computes SAMAS monthly dual-fuel / petrol credit with 180 L hard monthly cap."""
    q = normalize_persian(normalize_digits(query)).replace("٬", "").replace(",", "")
    if not any(w in q for w in ("سماس", "سهمیه بنزین", "پیمایش")):
        return None
    m_km = re.search(r"(\d{3,5})\s*کیلومتر", q)
    if not m_km:
        return None
    km = int(m_km.group(1))
    is_dual = "دوگانه" in q or "cng" in q.lower()
    rate_per_100 = 5.25 if is_dual else 7.5
    raw_l = round(safe_eval_math(f"({km} / 100) * {rate_per_100}"), 2)
    cap_l = 180
    final_l = int(round(safe_eval_math(f"min({raw_l}, {cap_l})")))
    return {
        "km": km,
        "fuel_type": "dual_fuel" if is_dual else "petrol",
        "rate_per_100km_liters": rate_per_100,
        "raw_liters": raw_l,
        "monthly_cap_liters": cap_l,
        "final_liters": final_l,
        "cap_applied": raw_l > cap_l,
        "computed_numbers": [str(raw_l).rstrip("0").rstrip("."), str(final_l), str(cap_l)],
        "summary_fa": (
            f"برای {to_persian_digits(km)} کیلومتر پیمایش ({'دوگانه‌سوز' if is_dual else 'بنزینی'}، نرخ {rate_per_100} لیتر به ازای هر ۱۰۰ کیلومتر): "
            f"محاسبه خام = {raw_l:g} لیتر، اما با سقف ماهانه {cap_l} لیتر، سهمیه واریزی دقیق = {final_l} لیتر است."
        ),
    }


def calc_social_security_monthly_1405(query: str) -> dict[str, Any] | None:
    """Computes exact 1405 self-employed Social Security contribution + per-person healthcare fee."""
    q = normalize_persian(normalize_digits(query))
    if not any(w in q for w in ("مشاغل ازاد", "مشاغل آزاد", "خویش فرما", "بیمه اختیاری")):
        return None
    if not any(w in q for w in ("چقدر باید واریز", "مبلغ", "واریز کنم", "دفترچه درمان", "سرانه درمان")):
        return None
    m_rate = re.search(r"(\d{2})\s*(?:درصد|%)", q)
    if not m_rate:
        return None
    rate_pct = int(m_rate.group(1))
    is_31 = "31" in q or "۳۱" in q or "31 روزه" in q
    # Canonical 1405 monthly figures (validated across bimeh.com/mag posts 3352, 3186, 5037)
    base_map_31 = {12: 2_061_568, 14: 2_405_162, 18: 3_092_352, 27: 4_638_528}
    base_map_30 = {12: 1_995_066, 14: 2_327_577, 18: 2_992_599, 27: 4_488_898}
    base_map = base_map_31 if is_31 else base_map_30
    if rate_pct not in base_map:
        return None

    m_ppl = re.search(r"(\d+)\s*نفر", q)
    people = int(m_ppl.group(1)) if m_ppl else (1 if "درمان" in q else 0)
    per_person_health = 235_800
    base_toman = base_map[rate_pct]
    health_toman = int(safe_eval_math(f"{people} * {per_person_health}"))
    total_toman = int(safe_eval_math(f"{base_toman} + {health_toman}"))
    return {
        "rate_pct": rate_pct,
        "days_in_month": 31 if is_31 else 30,
        "base_toman": base_toman,
        "healthcare_people": people,
        "per_person_health_toman": per_person_health,
        "healthcare_total_toman": health_toman,
        "total_toman": total_toman,
        "computed_numbers": [str(base_toman), str(health_toman), str(total_toman), str(per_person_health)],
        "summary_fa": (
            f"در ماه {31 if is_31 else 30} روزه سال ۱۴۰۵ با نرخ {rate_pct}٪ مشاغل آزاد: "
            f"حق بیمه پایه = {base_toman:,} تومان + سرانه درمان ({people} نفر × {per_person_health:,}) = {health_toman:,} تومان "
            f"=> جمع دقیق واریزی = {total_toman:,} تومان."
        ),
    }


def calc_thirdparty_surcharges_and_discount(query: str) -> dict[str, Any] | None:
    """Computes 1405 third-party vehicle age + usage surcharges and tiered no-claim discount erosion."""
    q = normalize_persian(normalize_digits(query))
    if not any(w in q for w in ("تخفیف عدم خسارت", "از تخفیفم", "نرخ پایه", "کوتاه مدت")):
        return None
    if not any(w in q for w in ("تاکسی", "ساله", "خسارت مالی", "خسارت جانی")):
        return None

    m_age = re.search(r"(\d{1,2})\s*ساله", q)
    m_disc_yrs = re.search(r"(\d{1,2})\s*سال\s*تخفیف", q)
    m_fin = re.search(r"(\d+)\s*(?:بار|فقره)?\s*خسارت\s*مالی", q)
    m_bod = re.search(r"(\d+)\s*(?:بار|فقره)?\s*خسارت\s*جانی", q)
    is_taxi = "تاکسی" in q

    if not any((m_age, m_disc_yrs, m_fin, m_bod)):
        return None

    out: dict[str, Any] = {"computed_numbers": []}
    lines: list[str] = []

    if "سمند" in q or "پژو" in q or "تیبا" in q or "دنا" in q:
        base = 10_513_200
        out["base_rate_1405_toman"] = base
        out["computed_numbers"].append(str(base))
        lines.append(f"نرخ پایه ۱۴۰۵ (سایر ۴ سیلندر): {base:,} تومان")
    elif "پراید" in q or "پیکان" in q:
        base = 8_977_175
        out["base_rate_1405_toman"] = base
        out["computed_numbers"].append(str(base))
        lines.append(f"نرخ پایه ۱۴۰۵ (پراید/پیکان): {base:,} تومان")
    else:
        base = 0

    taxi_pct = 10 if is_taxi else 0
    age = int(m_age.group(1)) if m_age else 0
    age_pct = min(max(0, age - 15) * 2, 20) if age > 15 else 0
    if base and (taxi_pct or age_pct):
        add_total = int(round(safe_eval_math(f"{base} * (1 + ({taxi_pct} + {age_pct}) / 100)")))
        mul_total = int(round(safe_eval_math(f"{base} * (1 + {taxi_pct} / 100) * (1 + {age_pct} / 100)")))
        out.update(
            {
                "taxi_surcharge_pct": taxi_pct,
                "age_years": age,
                "age_surcharge_pct": age_pct,
                "additive_estimate_toman": add_total,
                "multiplicative_estimate_toman": mul_total,
            }
        )
        out["computed_numbers"].extend([str(add_total), str(mul_total), str(age_pct), str(taxi_pct)])
        lines.append(
            f"اضافه‌نرخ‌ها: تاکسی درون‌شهری +{taxi_pct}٪، سن بالای ۱۵ سال ({age} - 15 = {age - 15} سال × ۲٪) = +{age_pct}٪ "
            f"(جمعی: {add_total:,} تومان | ضربی: {mul_total:,} تومان)"
        )

    if m_disc_yrs or m_fin or m_bod:
        yrs = int(m_disc_yrs.group(1)) if m_disc_yrs else 0
        start_pct = min(yrs * 5, 70)
        fin_n = int(m_fin.group(1)) if m_fin else 0
        bod_n = int(m_bod.group(1)) if m_bod else 0
        # Standard Iranian tiered deduction: financial 20%/30%/40%, bodily 30%/70%/100%
        fin_ded = 0 if fin_n == 0 else (20 if fin_n == 1 else (30 if fin_n == 2 else 40))
        bod_ded = 0 if bod_n == 0 else (30 if bod_n == 1 else (70 if bod_n == 2 else 100))
        total_ded = fin_ded + bod_ded
        remaining = max(0, start_pct - total_ded)
        out["discount_erosion"] = {
            "discount_years": yrs,
            "starting_discount_pct": start_pct,
            "financial_claims": fin_n,
            "financial_deduction_pct": fin_ded,
            "bodily_claims": bod_n,
            "bodily_deduction_pct": bod_ded,
            "total_deduction_pct": total_ded,
            "remaining_discount_pct": remaining,
        }
        out["computed_numbers"].extend([str(start_pct), str(fin_ded), str(bod_ded), str(total_ded), str(remaining)])
        lines.append(
            f"تخفیف عدم خسارت: {yrs} سال = {start_pct}٪ | کسر {fin_n} خسارت مالی: -{fin_ded}٪ + {bod_n} خسارت جانی: -{bod_ded}٪ = -{total_ded}٪ => مانده: {remaining}٪"
        )

    # Check short-term accumulation (< 12 months)
    mo_matches = [int(x) for x in re.findall(r"(\d{1,2})\s*ماهه", q)]
    if "کوتاه مدت" in q and len(mo_matches) >= 2:
        total_mo = sum(mo_matches)
        out["short_term_months_sum"] = total_mo
        out["earns_new_discount_year"] = total_mo >= 12
        out["computed_numbers"].append(str(total_mo))
        lines.append(
            f"تجمیع کوتاه‌مدت: {' + '.join(map(str, mo_matches))} = {total_mo} ماه "
            f"({'≥ ۱۲ ماه => واجد یک سال تخفیف جدید' if total_mo >= 12 else '< ۱۲ ماه => فاقد یک سال تخفیف جدید'})"
        )

    out["summary_fa"] = " | ".join(lines)
    return out


def run_formula_calculators(query: str) -> dict[str, Any]:
    """Runs all applicable deterministic domain math calculators on a query."""
    found: dict[str, Any] = {}
    for key, fn in (
        ("calc_lasik_diopters", calc_lasik_diopters),
        ("calc_samas_fuel_quota", calc_samas_fuel_quota),
        ("calc_social_security_1405", calc_social_security_monthly_1405),
        ("calc_thirdparty_discount_surcharge", calc_thirdparty_surcharges_and_discount),
    ):
        res = fn(query)
        if res is not None:
            found[key] = res
    return found
