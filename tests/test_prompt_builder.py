"""Unit tests for prompt assembly + request validation."""

import pytest

from app.prompts.templates import build_prompt
from app.schemas import (
    AdvancedEmailDraft,
    BaselineEmailDraft,
    GenerateRequest,
    PromptStrategy,
)


def _request(strategy: PromptStrategy = PromptStrategy.ADVANCED) -> GenerateRequest:
    return GenerateRequest(
        intent="Follow up after the call",
        key_facts=["Demo is on Tuesday"],
        tone="formal",
        strategy=strategy,
    )


def test_advanced_uses_fewshot_and_cot():
    spec = build_prompt(_request(PromptStrategy.ADVANCED))
    assert spec.response_schema is AdvancedEmailDraft
    assert "Study these examples" in spec.user_prompt  # few-shot block present
    assert '"plan"' in spec.user_prompt  # chain-of-thought instruction present


def test_baseline_is_lean():
    spec = build_prompt(_request(PromptStrategy.BASELINE))
    assert spec.response_schema is BaselineEmailDraft
    assert "Study these examples" not in spec.user_prompt
    assert len(spec.user_prompt) < 600


def test_key_facts_are_cleaned():
    request = GenerateRequest(
        intent="A valid intent", key_facts=["real fact", "  ", ""], tone="casual"
    )
    assert request.key_facts == ["real fact"]


def test_all_blank_facts_rejected():
    with pytest.raises(Exception):
        GenerateRequest(intent="A valid intent", key_facts=["   "], tone="casual")
