"""Metric 3 -- Format & Structural Compliance (pure rule-based, deterministic).

A weighted checklist whose weights are INTEGER POINTS summing to exactly 100
(see ``FormatCheckWeights`` in app/config.py). The score is ``earned / 100``, so
it lands cleanly in 0.0-1.0 with no floating-point drift. No model calls, no
cost, fully reproducible.
"""

from __future__ import annotations

import re

from app.config import Settings, get_settings
from app.schemas import EmailResponse
from eval.metrics.base import MetricResult
from eval.scenarios import Scenario

_GREETING_RE = re.compile(
    r"^\s*(dear|hi|hello|hey|good (morning|afternoon|evening)|greetings|to whom)",
    re.IGNORECASE,
)
_SIGNOFF_RE = re.compile(
    r"(regards|sincerely|best|thanks|thank you|cheers|warm(ly)?|respectfully|yours)",
    re.IGNORECASE,
)
_PLACEHOLDER_RE = re.compile(
    r"(\[[^\]]+\]|\{\{?[^}]+\}?\}|<[^>]+>|x{4,}|\btbd\b|\btodo\b)", re.IGNORECASE
)
_ARTIFACT_PHRASES = (
    "as an ai",
    "as a language model",
    "here is the email",
    "here's the email",
    "here is your email",
    "sure, here",
    "i hope this helps",
    "```",
    "subject:",
)


class FormatComplianceMetric:
    name = "format_compliance"
    focus = "Formatting / structure / send-readiness"
    definition = (
        "Deterministic weighted checklist (integer points summing to 100, scored "
        "as earned/100): (15) subject present & sane length, (15) greeting, "
        "(15) sign-off, (15) body within the target word window, (15) no leftover "
        "placeholders, (10) multi-paragraph structure, (15) no LLM artifacts."
    )

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.w = self.settings.format_weights

    def score(self, scenario: Scenario, email: EmailResponse) -> MetricResult:
        subject = (email.subject or "").strip()
        body = email.body or ""
        earned = 0
        fails: list[str] = []

        if subject and 3 <= len(subject) <= 90:
            earned += self.w.subject
        else:
            fails.append("subject missing/odd length")

        if _GREETING_RE.search(body):
            earned += self.w.greeting
        else:
            fails.append("no greeting")

        if _SIGNOFF_RE.search(body[-300:]):
            earned += self.w.sign_off
        else:
            fails.append("no sign-off")

        words = len(re.findall(r"\b\w+\b", body))
        lo, hi = scenario.target_length.word_range
        if lo <= words <= hi:
            earned += self.w.body_length
        else:
            fails.append(f"length {words}w outside {lo}-{hi}")

        if not _PLACEHOLDER_RE.search(body):
            earned += self.w.no_placeholders
        else:
            fails.append("contains placeholder(s)")

        paragraphs = [p for p in re.split(r"\n\s*\n", body.strip()) if p.strip()]
        nonblank_lines = [ln for ln in body.splitlines() if ln.strip()]
        if len(paragraphs) >= 2 or len(nonblank_lines) >= 3:
            earned += self.w.paragraph_structure
        else:
            fails.append("no paragraph structure")

        lowered = body.lower()
        if not any(phrase in lowered for phrase in _ARTIFACT_PHRASES):
            earned += self.w.no_artifacts
        else:
            fails.append("LLM artifact phrase")

        score = earned / 100.0
        detail = "all checks passed" if not fails else "; ".join(fails)
        return MetricResult(score=score, detail=f"{earned}/100 — {detail}")
