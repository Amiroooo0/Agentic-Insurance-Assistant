"""Pydantic schemas for Sodor-Yar 4-part Iranian plate pre-issuance auditing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
Verdict = Literal["PASS", "FLAG_FOR_REVIEW", "REJECT"]


class PlateParts(BaseModel):
    two_digits: str | None = None
    letter: str | None = None
    three_digits: str | None = None
    iran_code: str | None = None

    def is_complete(self) -> bool:
        return all([self.two_digits, self.letter, self.three_digits, self.iran_code])

    def as_tuple(self) -> tuple[str | None, str | None, str | None, str | None]:
        return (self.two_digits, self.letter, self.three_digits, self.iran_code)

    def format_display(self) -> str | None:
        if not self.is_complete():
            return None
        return f"{self.two_digits}-{self.letter}-{self.three_digits}-IR{self.iran_code}"

    def format_raw(self) -> str:
        return f"{self.two_digits or ''}-{self.letter or ''}-{self.three_digits or ''}-IR{self.iran_code or ''}"


class ExtractedVehicleCard(BaseModel):
    is_readable: bool = True
    plate: PlateParts = Field(default_factory=PlateParts)
    vehicle_type: str | None = None
    brand_model: str | None = None
    usage: str | None = None
    model_year: int | None = None
    color: str | None = None
    vin: str | None = None
    engine_number: str | None = None
    chassis_number: str | None = None


class DeclaredPolicyForm(BaseModel):
    declared_plate: PlateParts
    declared_usage: str
    declared_model_year: int = Field(ge=1350, le=1430)
    declared_vehicle_type: str
    declared_discount_years: int = Field(ge=0, le=30)
    declared_discount_percent: int = Field(ge=0, le=100)
    has_previous_policy_transfer: bool = False


class DiscrepancyItem(BaseModel):
    code: str
    severity: Severity
    field: str
    card_value: str | None = None
    declared_value: str | None = None
    message: str
    message_fa: str = ""


class TimingBreakdown(BaseModel):
    preprocess_ms: float = 0.0
    vlm_ms: float = 0.0
    rules_ms: float = 0.0
    total_ms: float = 0.0


class AuditResponse(BaseModel):
    verdict: Verdict
    extracted_card: ExtractedVehicleCard
    discrepancies: list[DiscrepancyItem] = Field(default_factory=list)
    timing: TimingBreakdown = Field(default_factory=TimingBreakdown)
    model_used: str = ""
    mode: Literal["live_vlm", "deterministic_fields"] = "live_vlm"
    reference_jalali_year: int = 1405
    fanavaran_ready_payload: dict = Field(default_factory=dict)


class ExtractResponse(BaseModel):
    extracted_card: ExtractedVehicleCard
    timing: TimingBreakdown = Field(default_factory=TimingBreakdown)
    model_used: str = ""


class CardGenerateRequest(BaseModel):
    plate: PlateParts
    vehicle_type: str = "سواری"
    brand_model: str = "پژو ۲۰۷"
    usage: str | None = "شخصی"
    model_year: int = Field(1401, ge=1350, le=1420)
    color: str = "سفید"
    vin: str = "NAZ84123456789012"
    engine_number: str = "12401987654"
    chassis_number: str = "NAZ84123456789012"
    occlude_usage: bool = False
    heavy_blur: bool = False


class EvaluateFieldsRequest(BaseModel):
    extracted_card: ExtractedVehicleCard
    declared_form: DeclaredPolicyForm
    current_jalali_year: int | None = Field(default=None, ge=1390, le=1450)
