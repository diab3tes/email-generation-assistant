"""The three custom metrics, plus a small factory to build them all."""

from __future__ import annotations

from eval.judge import Judge
from eval.metrics.base import Metric, MetricResult
from eval.metrics.fact_coverage import FactCoverageMetric
from eval.metrics.format_compliance import FormatComplianceMetric
from eval.metrics.tone_adherence import ToneAdherenceMetric

__all__ = [
    "Metric",
    "MetricResult",
    "FactCoverageMetric",
    "ToneAdherenceMetric",
    "FormatComplianceMetric",
    "build_metrics",
]


def build_metrics(judge: Judge) -> list[Metric]:
    """Instantiate all three metrics in report order (fact, tone, format)."""
    return [
        FactCoverageMetric(judge),
        ToneAdherenceMetric(judge),
        FormatComplianceMetric(),
    ]
