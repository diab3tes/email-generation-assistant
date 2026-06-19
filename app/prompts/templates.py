"""Prompt assembly for the email generator.

Two strategies are compared in the A/B evaluation:

* BASELINE  -- a naive zero-shot instruction: no role depth, no examples, no
               tone rubric, no chain-of-thought. ("Just ask the model.")
* ADVANCED  -- Role-conditioned Few-Shot prompting with a structured
               plan-then-write Chain-of-Thought and an injected tone rubric.

Both strategies emit JSON, so parsing and metrics are identical and the only
variable is the prompting technique itself.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from app.prompts.few_shot_examples import FEW_SHOT_EXAMPLES, render_example
from app.prompts.tone_library import get_tone_rubric
from app.schemas import (
    AdvancedEmailDraft,
    BaselineEmailDraft,
    GenerateRequest,
    PromptStrategy,
)


@dataclass(frozen=True)
class PromptSpec:
    """Everything the generation client needs to run one strategy."""

    strategy: PromptStrategy
    system_instruction: str
    user_prompt: str
    response_schema: type[BaseModel]


def _format_key_facts(key_facts: list[str]) -> str:
    return "\n".join(f"- {fact}" for fact in key_facts)


# --- BASELINE strategy ---------------------------------------------------

BASELINE_SYSTEM_INSTRUCTION = "You are a helpful assistant that writes emails."


def _build_baseline(request: GenerateRequest) -> PromptSpec:
    user_prompt = (
        "Write a professional email.\n\n"
        f"Purpose: {request.intent}\n"
        f"Tone: {request.tone}\n"
        "Include the following points:\n"
        f"{_format_key_facts(request.key_facts)}\n\n"
        "Respond with a JSON object containing exactly two string fields: "
        '"subject" and "body".'
    )
    return PromptSpec(
        strategy=PromptStrategy.BASELINE,
        system_instruction=BASELINE_SYSTEM_INSTRUCTION,
        user_prompt=user_prompt,
        response_schema=BaselineEmailDraft,
    )


# --- ADVANCED strategy ---------------------------------------------------

ADVANCED_SYSTEM_INSTRUCTION = (
    "You are an expert executive communications assistant who writes clear, "
    "polished, send-ready business emails.\n\n"
    "Follow these rules without exception:\n"
    "1. Use ONLY the facts provided. Never invent names, dates, numbers, links, "
    "or commitments that are not given.\n"
    "2. Weave EVERY key fact into the email naturally and accurately.\n"
    "3. Match the requested tone precisely, following the tone guide provided.\n"
    "4. Produce a complete email: a specific subject line, an appropriate "
    "greeting, a well-structured body, and a professional sign-off.\n"
    "5. If the sender's name is not provided, close with a professional sign-off "
    "without a bracketed placeholder (e.g. 'Best regards,' and the relevant team "
    "or role if known). Never output placeholders such as [Name] or [Company].\n"
    "6. Do not include meta-commentary (e.g. 'Here is the email') or Markdown "
    "code fences. Output ONLY the requested JSON object."
)


def _build_advanced(request: GenerateRequest) -> PromptSpec:
    examples_block = "\n\n".join(render_example(ex) for ex in FEW_SHOT_EXAMPLES)
    tone_rubric = get_tone_rubric(request.tone)
    min_words, max_words = request.target_length.word_range

    user_prompt = (
        "Study these examples of excellent emails:\n\n"
        f"{examples_block}\n\n"
        "---\n\n"
        "Now write a new email for the following request.\n\n"
        f"Intent: {request.intent}\n"
        f"Tone: {request.tone}\n"
        f"Tone guide: {tone_rubric}\n"
        f"Target length: approximately {min_words}-{max_words} words.\n"
        "Key facts (every one MUST appear):\n"
        f"{_format_key_facts(request.key_facts)}\n\n"
        'First, use the "plan" field to think step by step: (1) list each key fact '
        "and how you will include it, (2) note the specific tone markers you will "
        "use, and (3) outline the structure. Then write the final email.\n\n"
        'Respond with a JSON object containing the fields "plan", "subject", and '
        '"body".'
    )
    return PromptSpec(
        strategy=PromptStrategy.ADVANCED,
        system_instruction=ADVANCED_SYSTEM_INSTRUCTION,
        user_prompt=user_prompt,
        response_schema=AdvancedEmailDraft,
    )


# --- Public API ----------------------------------------------------------

def build_prompt(request: GenerateRequest) -> PromptSpec:
    """Assemble the prompt for the request's chosen strategy."""
    if request.strategy is PromptStrategy.BASELINE:
        return _build_baseline(request)
    return _build_advanced(request)
