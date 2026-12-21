"""Sodor-Yar: Offline-first Iranian motor insurance pre-issuance audit engine.

Separates perception (local Qwen2.5-VL via Ollama with JSON-schema constrained decoding)
from decision-making (a deterministic 9-rule Python engine) so every PASS, FLAG_FOR_REVIEW,
or REJECT verdict is auditable, reproducible, and sovereign.
"""

from bimeh_ai.sodour_yar.card_renderer import render_vehicle_card, render_vehicle_card_bytes
from bimeh_ai.sodour_yar.pipeline import extract_only, run_audit
from bimeh_ai.sodour_yar.rule_engine import evaluate_pre_issuance
from bimeh_ai.sodour_yar.schemas import (
    AuditResponse,
    CardGenerateRequest,
    DeclaredPolicyForm,
    DiscrepancyItem,
    ExtractedVehicleCard,
    ExtractResponse,
    PlateParts,
    TimingBreakdown,
)

__all__ = [
    "AuditResponse",
    "CardGenerateRequest",
    "DeclaredPolicyForm",
    "DiscrepancyItem",
    "ExtractedVehicleCard",
    "ExtractResponse",
    "PlateParts",
    "TimingBreakdown",
    "evaluate_pre_issuance",
    "extract_only",
    "render_vehicle_card",
    "render_vehicle_card_bytes",
    "run_audit",
]
