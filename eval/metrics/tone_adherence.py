"""Metric 2 -- Tone Adherence (LLM-as-judge, rubric- and reference-calibrated).

The judge is given three things: the target tone, a concrete rubric of that
tone's markers (from the shared tone library), and the human reference email as
a per-scenario gold standard. It then rates the candidate 1-5, which we normalize
to 0-1 via (score - 1) / 4. Running at temperature 0 keeps it reproducible.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.prompts.tone_library import get_tone_rubric
from app.schemas import EmailResponse
from eval.judge import Judge
from eval.metrics.base import MetricResult
from eval.scenarios import Scenario

_JUDGE_SYSTEM = (
    "You are a meticulous writing evaluator who assesses how well an email matches "
    "a requested tone. You are strict, consistent, and explain your reasoning in "
    "one sentence. Always return the requested JSON."
)


class ToneVerdict(BaseModel):
    score: int = Field(..., ge=1, le=5)
    rationale: str = ""


class ToneAdherenceMetric:
    name = "tone_adherence"
    focus = "Tone accuracy vs the requested style"
    definition = (
        "LLM-as-judge at temperature 0. The judge receives the target tone, a "
        "concrete rubric of that tone's markers, and the human reference email as a "
        "per-scenario gold standard, then rates the candidate 1-5. Normalized to "
        "0-1 via (score - 1) / 4."
    )

    def __init__(self, judge: Judge) -> None:
        self.judge = judge

    def score(self, scenario: Scenario, email: EmailResponse) -> MetricResult:
        rubric = get_tone_rubric(scenario.tone)
        reference = scenario.reference_email.strip() or "(no reference provided)"
        prompt = (
            f"TARGET TONE: {scenario.tone}\n"
            f"WHAT THAT TONE LOOKS LIKE: {rubric}\n\n"
            "GOLD-STANDARD REFERENCE EMAIL (expert-written in this exact tone; "
            'treat its tone as roughly 5/5):\n"""\n'
            f"{reference}\n\"\"\"\n\n"
            "CANDIDATE EMAIL TO SCORE:\n"
            f"Subject: {email.subject}\n\"\"\"\n{email.body}\n\"\"\"\n\n"
            "Rate how well the CANDIDATE matches the TARGET TONE on an integer "
            "scale of 1-5 (5 = matches the gold standard's tone; 1 = wrong tone). "
            'Return JSON {"score": <1-5>, "rationale": "<one sentence>"}.'
        )
        data = self.judge.evaluate(
            system_instruction=_JUDGE_SYSTEM, user_prompt=prompt, schema=ToneVerdict
        )
        verdict = ToneVerdict(**data)
        return MetricResult(
            score=(verdict.score - 1) / 4.0,
            detail=f"{verdict.score}/5 — {verdict.rationale}",
        )
