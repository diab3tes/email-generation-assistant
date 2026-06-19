"""Metric 1 -- Fact Coverage / Faithfulness (hybrid: rule + LLM-judge).

For every key fact we combine:
  1. a deterministic check that any "hard tokens" (numbers, dates, money, %)
     in the fact actually appear in the email, and
  2. an LLM-judge entailment verdict: yes / partial / no -> 1.0 / 0.5 / 0.0
     ("no" also covers a fact that is *contradicted* -- i.e. a hallucination).

A fact whose hard tokens are missing is capped at 0.5 even if the judge was
generous. Final score = mean of the per-fact scores.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from app.schemas import EmailResponse
from eval.judge import Judge
from eval.metrics.base import MetricResult
from eval.scenarios import Scenario

# Numbers, dates, times, money, percentages -- the verifiable bits of a fact.
_HARD_TOKEN_RE = re.compile(r"\d[\d.,:/%\-]*")

_COVERAGE_SCORE = {"yes": 1.0, "partial": 0.5, "no": 0.0}


def _extract_hard_tokens(text: str) -> set[str]:
    """Numbers / dates / money / % in ``text``, stripped of trailing punctuation
    so that 'June 25.' yields '25' (which still matches 'June 25' in an email)."""
    tokens: set[str] = set()
    for raw in _HARD_TOKEN_RE.findall(text):
        tok = raw.rstrip(".,:/-")
        if tok and any(char.isdigit() for char in tok):
            tokens.add(tok)
    return tokens

_JUDGE_SYSTEM = (
    "You are a meticulous fact-checking evaluator. For each required fact you "
    "decide whether the email conveys it faithfully. 'partial' = mentioned but "
    "vague or incomplete; 'no' = missing OR contradicted by the email. Be strict "
    "and always return the requested JSON."
)


class FactVerdict(BaseModel):
    index: int
    coverage: Literal["yes", "partial", "no"]
    note: str = ""


class FactVerdicts(BaseModel):
    verdicts: list[FactVerdict]


class FactCoverageMetric:
    name = "fact_coverage"
    focus = "Fact recall / faithfulness"
    definition = (
        "Hybrid. Per key fact: (1) a deterministic check that hard tokens "
        "(numbers, dates, money, %) appear in the email, and (2) an LLM-judge "
        "entailment verdict yes/partial/no -> 1.0/0.5/0.0 ('no' includes "
        "contradictions/hallucinations). A fact whose hard tokens are missing is "
        "capped at 0.5. Score = mean over facts."
    )

    def __init__(self, judge: Judge) -> None:
        self.judge = judge

    def score(self, scenario: Scenario, email: EmailResponse) -> MetricResult:
        facts = scenario.key_facts
        if not facts:
            return MetricResult(score=1.0, detail="no facts required")

        body = email.body or ""
        facts_block = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts))
        prompt = (
            f"EMAIL:\nSubject: {email.subject}\n\"\"\"\n{body}\n\"\"\"\n\n"
            f"REQUIRED FACTS:\n{facts_block}\n\n"
            "For each fact (by index), is it faithfully conveyed in the email? "
            'Return JSON {"verdicts": [{"index": <int>, "coverage": '
            '"yes|partial|no", "note": "<short reason>"}]} with one entry per fact.'
        )
        data = self.judge.evaluate(
            system_instruction=_JUDGE_SYSTEM, user_prompt=prompt, schema=FactVerdicts
        )
        by_index = {v.index: v for v in FactVerdicts(**data).verdicts}

        per_fact: list[float] = []
        capped: list[str] = []
        for i, fact in enumerate(facts):
            verdict = by_index.get(i)
            fact_score = _COVERAGE_SCORE.get(verdict.coverage, 0.0) if verdict else 0.0

            hard_tokens = _extract_hard_tokens(fact)
            missing = [tok for tok in hard_tokens if tok not in body]
            if missing and fact_score > 0.5:
                fact_score = 0.5
                capped.append(f"f{i} missing {missing}")

            per_fact.append(fact_score)

        score = sum(per_fact) / len(per_fact)
        fully = sum(1 for s in per_fact if s >= 1.0)
        detail = f"{fully}/{len(facts)} fully covered (mean {score:.2f})"
        if capped:
            detail += " | rule-capped: " + "; ".join(capped)
        return MetricResult(score=score, detail=detail)
