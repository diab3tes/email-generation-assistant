"""Test scenarios: the 10 (intent, key_facts, tone) inputs + human references."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from app.schemas import TargetLength


class Scenario(BaseModel):
    """One evaluation case: the generator input plus the ideal human answer."""

    id: str
    intent: str
    key_facts: list[str]
    tone: str
    target_length: TargetLength = TargetLength.MEDIUM
    reference_email: str = Field(
        default="",
        description="Human-written 'ideal' email. Used to calibrate the tone judge.",
    )


def load_scenarios(path: str | Path) -> list[Scenario]:
    """Load and validate scenarios from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Scenario(**item) for item in raw]
