"""Deterministic installment plan calculator matching bimeh.com installment UX."""

from __future__ import annotations

from pydantic import BaseModel, Field

from bimeh_ai.core.jalali import shift_jalali
from bimeh_ai.retrieval.temporal_registry import load_temporal_registry


class InstallmentPlan(BaseModel):
    total_premium_toman: int
    down_payment_pct: float
    down_payment_toman: int
    months: int
    monthly_amount_toman: int
    total_payable_toman: int
    schedule: list[dict[str, str | int]] = Field(default_factory=list)
    disclaimer_fa: str


def calculate_installment_plan(
    *,
    total_premium_toman: int,
    months: int = 6,
    down_payment_pct: float = 0.0,
    start_jalali: str = "1405/09/29",
) -> InstallmentPlan:
    registry = load_temporal_registry()
    defaults = registry.raw.get("installment_defaults", {})
    months = max(1, min(int(months), 24))
    down_payment_pct = max(0.0, min(float(down_payment_pct), 80.0))
    total = max(0, int(total_premium_toman))
    down = int(round(total * down_payment_pct / 100.0))
    remaining = max(0, total - down)
    base_monthly = remaining // months
    remainder = remaining - (base_monthly * months)

    schedule: list[dict[str, str | int]] = []
    if down > 0:
        schedule.append({"installment_no": 0, "label_fa": "پیش‌پرداخت", "due_jalali": start_jalali, "amount_toman": down})
    for m in range(1, months + 1):
        amt = base_monthly + (remainder if m == months else 0)
        schedule.append(
            {
                "installment_no": m,
                "label_fa": f"قسط {m}",
                "due_jalali": shift_jalali(start_jalali, 30 * m),
                "amount_toman": amt,
            }
        )

    return InstallmentPlan(
        total_premium_toman=total,
        down_payment_pct=down_payment_pct,
        down_payment_toman=down,
        months=months,
        monthly_amount_toman=base_monthly + (remainder if months == 1 else 0),
        total_payable_toman=total,
        schedule=schedule,
        disclaimer_fa=str(defaults.get("disclaimer_fa", "")),
    )
