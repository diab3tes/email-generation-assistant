"""Quota-efficient LLM-judge panel.

Scores BOTH Fact Coverage and Tone Adherence in a SINGLE judge call per email.
The free-tier judge (gemini-3.1-flash-lite) is capped at ~20 requests/day, so
scoring the two judge-based metrics separately (2 calls/email = 40 for a full
10-scenario x 2-model run) would blow the cap. Folding them into one call
(1/email = 20) fits exactly.

The scoring logic for each metric is identical to FactCoverageMetric and
ToneAdherenceMetric -- only the underlying API call is shared.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.prompts.tone_library import get_tone_rubric
from app.schemas import EmailResponse
from eval.judge import Judge
from eval.metrics.base import MetricResult
from eval.metrics.fact_coverage import _COVERAGE_SCORE, _extract_hard_tokens
from eval.scenarios import Scenario

_SYSTEM = (
    "You are a meticulous email evaluator. You assess two things at once: (1) for "
    "each required fact, whether the email conveys it faithfully ('partial' = "
    "vague or incomplete; 'no' = missing or contradicted), and (2) how well the "
    "email matches the requested tone on a 1-5 scale. Be strict and consistent, "
    "and always return the requested JSON."
)


class _FactVerdict(BaseModel):
    index: int
    coverage: Literal["yes", "partial", "no"]
    note: str = ""


class _PanelVerdict(BaseModel):
    fact_verdicts: list[_FactVerdict]
    tone_score: int = Field(..., ge=1, le=5)
    tone_rationale: str = ""


class LlmPanel:
    """One judge call -> {fact_coverage, tone_adherence} MetricResults."""

    def __init__(self, judge: Judge) -> None:
        self.judge = judge

    def score(self, scenario: Scenario, email: EmailResponse) -> dict[str, MetricResult]:
        facts = scenario.key_facts
        rubric = get_tone_rubric(scenario.tone)
        reference = scenario.reference_email.strip() or "(no reference provided)"
        facts_block = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts))

        prompt = (
            f"TARGET TONE: {scenario.tone}\n"
            f"WHAT THAT TONE LOOKS LIKE: {rubric}\n\n"
            "GOLD-STANDARD REFERENCE EMAIL (expert-written in this exact tone; "
            'treat its tone as roughly 5/5):\n"""\n'
            f"{reference}\n\"\"\"\n\n"
            "CANDIDATE EMAIL TO SCORE:\n"
            f"Subject: {email.subject}\n\"\"\"\n{email.body}\n\"\"\"\n\n"
            f"REQUIRED FACTS:\n{facts_block}\n\n"
            'Return JSON with: (a) "fact_verdicts": one entry per fact '
            '{"index": <int>, "coverage": "yes|partial|no", "note": "<short>"}, '
            '(b) "tone_score": an integer 1-5 for how well the candidate matches '
            'the TARGET TONE (5 = matches the gold standard in tone), and '
            '(c) "tone_rationale": one sentence.'
        )
        data = self.judge.evaluate(
            system_instruction=_SYSTEM, user_prompt=prompt, schema=_PanelVerdict
        )
        verdict = _PanelVerdict(**data)

        # --- Fact Coverage (hybrid: judge verdict + hard-token rule cap) ---
        by_index = {v.index: v for v in verdict.fact_verdicts}
        body = email.body or ""
        per_fact: list[float] = []
        capped: list[str] = []
        for i, fact in enumerate(facts):
            v = by_index.get(i)
            fact_score = _COVERAGE_SCORE.get(v.coverage, 0.0) if v else 0.0
            hard = _extract_hard_tokens(fact)
            missing = [t for t in hard if t not in body]
            if missing and fact_score > 0.5:
                fact_score = 0.5
                capped.append(f"f{i} missing {missing}")
            per_fact.append(fact_score)
        fact_mean = sum(per_fact) / len(per_fact) if per_fact else 1.0
        fully = sum(1 for s in per_fact if s >= 1.0)
        fact_detail = f"{fully}/{len(facts)} fully covered (mean {fact_mean:.2f})"
        if capped:
            fact_detail += " | rule-capped: " + "; ".join(capped)

        # --- Tone Adherence (1-5 -> 0-1) ---
        tone_norm = (verdict.tone_score - 1) / 4.0
        tone_detail = f"{verdict.tone_score}/5 — {verdict.tone_rationale}"

        return {
            "fact_coverage": MetricResult(score=fact_mean, detail=fact_detail),
            "tone_adherence": MetricResult(score=tone_norm, detail=tone_detail),
        }
