"""Pydantic data contracts for the API and the generation pipeline."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PromptStrategy(str, Enum):
    """The two prompting strategies compared in the A/B evaluation."""

    BASELINE = "baseline_zero_shot"
    ADVANCED = "advanced_few_shot_cot"


class TargetLength(str, Enum):
    """Approximate length target for the email body."""

    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"

    @property
    def word_range(self) -> tuple[int, int]:
        """Inclusive (min, max) word window used by the format metric."""
        return {
            TargetLength.SHORT: (40, 90),
            TargetLength.MEDIUM: (90, 180),
            TargetLength.LONG: (180, 300),
        }[self]


class GenerateRequest(BaseModel):
    """Input for the email generator: intent, key facts, and tone."""

    model_config = ConfigDict(str_strip_whitespace=True)

    intent: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Core purpose of the email, e.g. 'Follow up after the meeting'.",
    )
    key_facts: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Atomic facts that MUST appear in the final email.",
    )
    tone: str = Field(
        ...,
        min_length=2,
        max_length=50,
        description="Desired style, e.g. formal, casual, urgent, empathetic.",
    )
    target_length: TargetLength = Field(
        default=TargetLength.MEDIUM,
        description="Approximate body length target.",
    )
    strategy: PromptStrategy = Field(
        default=PromptStrategy.ADVANCED,
        description=(
            "Prompting strategy. The API defaults to ADVANCED; the evaluation "
            "harness sets this explicitly per run."
        ),
    )

    @field_validator("key_facts")
    @classmethod
    def _clean_key_facts(cls, value: list[str]) -> list[str]:
        cleaned = [fact.strip() for fact in value if fact and fact.strip()]
        if not cleaned:
            raise ValueError("key_facts must contain at least one non-empty fact")
        return cleaned


class BaselineEmailDraft(BaseModel):
    """Structured output schema for the BASELINE strategy (no chain-of-thought)."""

    subject: str = Field(..., description="Concise, specific subject line.")
    body: str = Field(..., description="Full email body including greeting and sign-off.")


class AdvancedEmailDraft(BaseModel):
    """Structured output schema for the ADVANCED strategy.

    The ``plan`` field is a discardable chain-of-thought scaffold: the model
    reasons here first, which lifts body quality without polluting the email.
    """

    plan: str = Field(
        default="",
        description=(
            "Internal plan (chain-of-thought scaffold). Optional so non-Gemini "
            "models that omit it still parse; Gemini is prompted to include it. "
            "Never shown to end users."
        ),
    )
    subject: str = Field(..., description="Concise, specific subject line.")
    body: str = Field(..., description="Full email body including greeting and sign-off.")


class TokenUsage(BaseModel):
    """Token accounting for one model call."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class EmailResponse(BaseModel):
    """Generator output returned by the API and consumed by the evaluator."""

    subject: str
    body: str
    model: str
    strategy: PromptStrategy
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    plan: str | None = Field(
        default=None,
        description=(
            "Chain-of-thought planning trace (advanced strategy only). Returned by "
            "the API only when debug mode is requested."
        ),
    )
