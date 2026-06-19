"""The metric interface shared by all three custom metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from app.schemas import EmailResponse
from eval.scenarios import Scenario


@dataclass
class MetricResult:
    """A single metric's verdict for one email."""

    score: float  # always normalized to 0.0 - 1.0
    detail: str  # short, human-readable rationale / breakdown


@runtime_checkable
class Metric(Protocol):
    """Every metric exposes identifying metadata + a ``score`` method.

    ``name``, ``focus`` and ``definition`` are surfaced verbatim in the report
    and the ``GET /metrics/definitions`` endpoint, so the scoring logic is always
    documented alongside the numbers.
    """

    name: str
    focus: str
    definition: str

    def score(self, scenario: Scenario, email: EmailResponse) -> MetricResult: ...
