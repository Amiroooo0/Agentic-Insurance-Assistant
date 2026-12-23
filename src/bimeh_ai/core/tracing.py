"""Structured execution trace recorder for LangGraph nodes, MCP tool calls, and live SSE streaming."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TraceEvent:
    step_index: int
    node: str
    title_fa: str
    status: str  # "ok" | "warn" | "blocked" | "tool" | "skipped"
    duration_ms: float
    summary_fa: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "node": self.node,
            "title_fa": self.title_fa,
            "status": self.status,
            "duration_ms": round(self.duration_ms, 2),
            "summary_fa": self.summary_fa,
            "details": self.details,
        }


class ExecutionTracer:
    def __init__(self, on_event: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.events: list[TraceEvent] = []
        self._on_event = on_event
        self._t_start = time.perf_counter()

    def record(
        self,
        node: str,
        title_fa: str,
        summary_fa: str,
        *,
        status: str = "ok",
        duration_ms: float = 0.0,
        details: dict[str, Any] | None = None,
    ) -> TraceEvent:
        ev = TraceEvent(
            step_index=len(self.events) + 1,
            node=node,
            title_fa=title_fa,
            status=status,
            duration_ms=duration_ms,
            summary_fa=summary_fa,
            details=details or {},
        )
        self.events.append(ev)
        if self._on_event is not None:
            self._on_event(ev.to_dict())
        return ev

    @property
    def total_ms(self) -> float:
        return round((time.perf_counter() - self._t_start) * 1000.0, 2)

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.events]
