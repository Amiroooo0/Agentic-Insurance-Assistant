from typing import Literal, Optional
from pydantic import BaseModel, Field

DomainScope = Literal["motorcycle", "car_thirdparty", "car_body", "health", "general"]
IntentType = Literal[
    "delay_penalty_amnesty",
    "accident_injury_claim",
    "accident_property_claim",
    "inspection_panel_support",
    "coverage_and_tariff",
    "general_inquiry",
]


class QueryAnalysis(BaseModel):
    """Output of Layer 1 (Router / Query Analyzer Agent)."""
    raw_query: str
    normalized_query: str
    domain_scope: DomainScope
    intent: IntentType
    sub_queries: list[str] = Field(default_factory=list)
    target_kernels: list[str] = Field(default_factory=list)
    is_amnesty_relevant: bool = False
    is_injury_or_no_crooki: bool = False
    is_private_panel_support: bool = False
    must_exclude_post_ids: list[int] = Field(default_factory=list)
    preferred_post_ids: list[int] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    """Single grounded fact extracted by a small-context Retrieval Kernel."""
    post_id: int
    title: str
    url: str
    modified_jalali: str
    effective_year: str
    score: float
    excerpt: str
    is_from_verified_memory: bool = False


class KernelResult(BaseModel):
    """Output returned by a domain-scoped Retrieval Kernel to the Decision Agent."""
    kernel_name: str
    domain_scope: DomainScope
    found_sufficient_evidence: bool
    top_score: float = 0.0
    evidences: list[EvidenceItem] = Field(default_factory=list)
    audit_warnings: list[str] = Field(default_factory=list)
    abstain_reason: Optional[str] = None


class RuleCheckReport(BaseModel):
    """Deterministic rule evaluation result from the Final Decision Gate."""
    passed: bool
    force_escalate: bool = False
    critical_violations: list[str] = Field(default_factory=list)
    minor_warnings: list[str] = Field(default_factory=list)
    locked_cta_url: Optional[str] = None
    locked_cta_label_fa: Optional[str] = None


class DecisionVerdict(BaseModel):
    """Output of the Decision Agent before/after final answer generation."""
    action: Literal["answer", "escalate_no_evidence", "escalate_sensitive_case"]
    selected_post_ids: list[int] = Field(default_factory=list)
    used_memory_ids: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]
    needs_human_escalation: bool
    escalation_reason_fa: Optional[str] = None
    rule_report: RuleCheckReport


class MemoryRecord(BaseModel):
    """Verified Q&A entry stored in a separate Qdrant collection (verified_qa_memory)."""
    memory_id: str
    question_fa: str
    answer_fa: str
    domain_scope: DomainScope
    intent: IntentType
    source_post_ids: list[int]
    source_max_modified_jalali: str
    expires_jalali: Optional[str] = None
    status: Literal["pending_review", "verified", "expired", "rejected"] = "pending_review"
    created_jalali: str
