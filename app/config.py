"""Application configuration.

Centralizes runtime settings, model identifiers, generation parameters, and
metric weights. Environment variables (or a local ``.env`` file) override the
documented defaults. A single cached instance is exposed via ``get_settings()``.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import AliasChoices, BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class CompositeWeights(BaseModel):
    """Weights for blending the three custom metrics into one composite score.

    Faithfulness dominates: a polished email with the wrong facts is worse than
    useless. These are floats, so we validate the sum within a small tolerance
    (``0.4 + 0.3 + 0.3`` is ``1.0000000000000002`` in IEEE-754).
    """

    fact_coverage: float = 0.40
    tone_adherence: float = 0.30
    format_compliance: float = 0.30

    @model_validator(mode="after")
    def _must_sum_to_one(self) -> "CompositeWeights":
        total = self.fact_coverage + self.tone_adherence + self.format_compliance
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"composite weights must sum to 1.0 (got {total})")
        return self


class FormatCheckWeights(BaseModel):
    """Per-check weights for Metric 3 (Format & Structural Compliance).

    Stored as INTEGER POINTS that must sum to exactly 100. The metric computes
    ``earned_points / 100`` so the score lands in a clean 0.0-1.0 range with no
    floating-point drift -- the deterministic answer to "weights must sum to 1.0".
    """

    subject: int = 15
    greeting: int = 15
    sign_off: int = 15
    body_length: int = 15
    no_placeholders: int = 15
    paragraph_structure: int = 10
    no_artifacts: int = 15

    @property
    def total(self) -> int:
        return (
            self.subject
            + self.greeting
            + self.sign_off
            + self.body_length
            + self.no_placeholders
            + self.paragraph_structure
            + self.no_artifacts
        )

    @model_validator(mode="after")
    def _must_sum_to_100(self) -> "FormatCheckWeights":
        if self.total != 100:
            raise ValueError(f"format check weights must sum to 100 (got {self.total})")
        return self


class Settings(BaseSettings):
    """Runtime configuration, loaded from environment / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),  # allow field names like *_model freely
    )

    # --- Authentication --------------------------------------------------
    # Accepts either GEMINI_API_KEY or GOOGLE_API_KEY. Defaults to empty so the
    # package imports without a key (e.g. for rule-based metric unit tests); the
    # Gemini client raises a clear error if a real API call is attempted.
    gemini_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        description="API key for the Google GenAI (Gemini) API.",
    )

    # --- Models ----------------------------------------------------------
    # Gemini's line-up changes quickly, so these strings are verified at runtime
    # against client.models.list() (see services/gemini_client.py) with fallback.
    #
    # The headline A/B experiment compares two PROMPT STRATEGIES on ONE model, so
    # metric movement is attributable to prompt engineering, not model choice.
    generation_model: str = Field(
        default="gemini-2.5-flash",
        description=(
            "Single model used for the Strategy A vs B comparison. Defaults to "
            "gemini-2.5-flash: the advanced strategy depends on a system "
            "instruction + JSON structured output, which Gemma endpoints do not "
            "fully support, so running the A/B on Gemma would confound it."
        ),
    )
    generation_model_fallback: str = Field(
        default="gemini-2.0-flash",
        description="Used if generation_model is unavailable on this API key.",
    )

    judge_model: str = Field(
        default="gemini-3.1-flash-lite",
        description=(
            "LLM-as-a-judge model. gemini-3.1-flash-lite is the strongest neutral "
            "judge callable on this free-tier key (neither model under test), but "
            "it is capped at ~20 requests/day -- so the two judge-based metrics "
            "share a single call per email (see eval/metrics/llm_panel.py) to fit "
            "the cap. Falls back to gemma-4-26b-a4b-it if unavailable."
        ),
    )
    judge_model_fallback: str = Field(
        default="gemma-4-26b-a4b-it",
        description="Used if judge_model is unavailable on this API key.",
    )

    # Alternative generation models, wired in for easy swapping (see README).
    alt_model_gemma: str = "gemma-4-31b-it"  # bare "gemma-4" 404s; this is the real endpoint
    alt_model_gemini_flash_next: str = "gemini-3.1-flash"

    # --- Generation parameters ------------------------------------------
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    max_output_tokens: int = Field(default=2048, gt=0)

    # Judge is deterministic for reproducible scores.
    judge_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    judge_max_output_tokens: int = Field(default=1024, gt=0)

    # --- Reliability -----------------------------------------------------
    max_retries: int = Field(default=5, ge=0)  # higher to ride out free-tier 429s
    retry_base_delay_seconds: float = Field(default=1.0, ge=0.0)
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)

    # --- Cost estimation (USD per 1M tokens) ----------------------------
    # Left at 0.0 by default so cost columns are present but never fabricated.
    # Set these to the current published prices for your chosen model.
    price_input_per_1m: float = Field(default=0.0, ge=0.0)
    price_output_per_1m: float = Field(default=0.0, ge=0.0)

    # --- Scoring ---------------------------------------------------------
    composite_weights: CompositeWeights = Field(default_factory=CompositeWeights)
    format_weights: FormatCheckWeights = Field(default_factory=FormatCheckWeights)

    # --- Paths -----------------------------------------------------------
    scenarios_path: str = "data/scenarios.json"
    results_dir: str = "data/results"

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton ``Settings`` instance."""
    return Settings()
