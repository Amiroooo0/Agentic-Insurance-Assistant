"""Deterministic 9-rule pre-issuance motor insurance audit engine."""

from __future__ import annotations

import re

from bimeh_ai.config import settings
from bimeh_ai.core.jalali import today_jalali_pair
from bimeh_ai.sodour_yar.messages import get_discrepancy_message, get_discrepancy_message_fa
from bimeh_ai.sodour_yar.normalizer import (
    classify_plate_letter,
    normalize_plate_value,
    normalize_usage,
    normalize_vehicle_type,
)
from bimeh_ai.sodour_yar.schemas import (
    DeclaredPolicyForm,
    DiscrepancyItem,
    ExtractedVehicleCard,
    Severity,
    Verdict,
)

# Standard 17-character VIN excluding I, O, Q (ISO 3779)
_VIN_REGEX = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")


def _default_jalali_year() -> int:
    try:
        _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
        return int(ref_j.split("/")[0])
    except Exception:
        return settings.sodour_yar_current_jalali_year


def _make_issue(
    code: str,
    severity: Severity,
    field: str,
    card_value: str | None = None,
    declared_value: str | None = None,
) -> DiscrepancyItem:
    return DiscrepancyItem(
        code=code,
        severity=severity,
        field=field,
        card_value=card_value,
        declared_value=declared_value,
        message=get_discrepancy_message(code),
        message_fa=get_discrepancy_message_fa(code),
    )


def _plate_category_conflicts(plate_category: str, declared_usage: str) -> bool:
    if plate_category == "taxi":
        return declared_usage != "taxi"
    if plate_category == "public":
        return declared_usage == "personal"
    if plate_category == "agricultural":
        return declared_usage not in {"agricultural", "cargo"}
    if plate_category == "government":
        return declared_usage != "government"
    return False


def _compute_verdict(discrepancies: list[DiscrepancyItem]) -> Verdict:
    if any(d.severity == "CRITICAL" for d in discrepancies):
        return "REJECT"
    if discrepancies:
        return "FLAG_FOR_REVIEW"
    return "PASS"


def evaluate_pre_issuance(
    card: ExtractedVehicleCard,
    form: DeclaredPolicyForm,
    current_jalali_year: int | None = None,
) -> tuple[Verdict, list[DiscrepancyItem]]:
    year_now = current_jalali_year or _default_jalali_year()
    discrepancies: list[DiscrepancyItem] = []

    # Rule 1: Readability Gate
    if not card.is_readable or (not card.plate.is_complete() and card.model_year is None):
        discrepancies.append(_make_issue("UNREADABLE_IMAGE", "HIGH", "image"))
        return "FLAG_FOR_REVIEW", discrepancies

    declared_usage = normalize_usage(form.declared_usage)
    declared_vehicle_type = normalize_vehicle_type(form.declared_vehicle_type)
    declared_plate = normalize_plate_value(form.declared_plate)

    # Rule 2: License Plate Verification
    if not card.plate.is_complete():
        discrepancies.append(
            _make_issue(
                "UNREADABLE_PLATE",
                "HIGH",
                "plate",
                card_value=None,
                declared_value=declared_plate.format_display() or form.declared_plate.format_raw(),
            )
        )
    elif not declared_plate.is_complete():
        discrepancies.append(
            _make_issue(
                "ERR_DECLARED_PLATE_FORMAT",
                "HIGH",
                "plate",
                card_value=card.plate.format_display(),
                declared_value=form.declared_plate.format_raw(),
            )
        )
    elif card.plate.as_tuple() != declared_plate.as_tuple():
        discrepancies.append(
            _make_issue(
                "ERR_PLATE_MISMATCH",
                "CRITICAL",
                "plate",
                card_value=card.plate.format_display(),
                declared_value=declared_plate.format_display(),
            )
        )

    # Rule 3: Direct Usage Mismatch
    if card.usage and declared_usage and card.usage != declared_usage:
        discrepancies.append(
            _make_issue(
                "ERR_USAGE_MISMATCH",
                "CRITICAL",
                "usage",
                card_value=card.usage,
                declared_value=declared_usage,
            )
        )

    # Rule 4: Restricted Plate Category vs Declared Usage (works even if usage field is occluded)
    plate_category = classify_plate_letter(card.plate.letter)
    if plate_category and declared_usage and _plate_category_conflicts(plate_category, declared_usage):
        discrepancies.append(
            _make_issue(
                "ERR_PLATE_USAGE_CONFLICT",
                "CRITICAL",
                "plate.category",
                card_value=plate_category,
                declared_value=declared_usage,
            )
        )

    # Rule 5: Vehicle Type Conflict
    if card.vehicle_type and declared_vehicle_type and card.vehicle_type != declared_vehicle_type:
        discrepancies.append(
            _make_issue(
                "ERR_VEHICLE_CLASS_CONFLICT",
                "CRITICAL",
                "vehicle_type",
                card_value=card.vehicle_type,
                declared_value=declared_vehicle_type,
            )
        )

    # Rule 6: Model Year Mismatch
    if card.model_year is not None and card.model_year != form.declared_model_year:
        discrepancies.append(
            _make_issue(
                "ERR_YEAR_MISMATCH",
                "HIGH",
                "model_year",
                card_value=str(card.model_year),
                declared_value=str(form.declared_model_year),
            )
        )

    # Rule 7: Discount Years vs Vehicle Age (with HITL transfer exception)
    if card.model_year is not None:
        vehicle_age = max(0, year_now - card.model_year)
        max_plausible_years = vehicle_age + 1
        if form.declared_discount_years > max_plausible_years:
            card_age_ctx = f"model_year={card.model_year},max_years={max_plausible_years}"
            if form.has_previous_policy_transfer:
                discrepancies.append(
                    _make_issue(
                        "ERR_DISCOUNT_TRANSFER_VERIFY",
                        "MEDIUM",
                        "declared_discount_years",
                        card_value=card_age_ctx,
                        declared_value=f"years={form.declared_discount_years},transfer=true",
                    )
                )
            else:
                discrepancies.append(
                    _make_issue(
                        "ERR_DISCOUNT_EXCEEDS_AGE",
                        "CRITICAL",
                        "declared_discount_years",
                        card_value=card_age_ctx,
                        declared_value=f"years={form.declared_discount_years},transfer=false",
                    )
                )

    # Rule 8: Discount Percent Schedule Consistency (5% per year, capped at 70%)
    expected_percent = min(
        settings.sodour_yar_max_discount_percent,
        form.declared_discount_years * settings.sodour_yar_discount_step_percent,
    )
    if (
        form.declared_discount_percent > settings.sodour_yar_max_discount_percent
        or form.declared_discount_percent != expected_percent
    ):
        discrepancies.append(
            _make_issue(
                "ERR_DISCOUNT_PERCENT_TABLE",
                "HIGH",
                "declared_discount_percent",
                card_value=f"expected={expected_percent}%",
                declared_value=f"{form.declared_discount_percent}%",
            )
        )

    # Rule 9: VIN Format Validation
    if card.vin and not _VIN_REGEX.match(card.vin):
        discrepancies.append(
            _make_issue(
                "ERR_VIN_FORMAT",
                "LOW",
                "vin",
                card_value=card.vin,
                declared_value="17_alnum_no_IOQ",
            )
        )

    return _compute_verdict(discrepancies), discrepancies
