"""LLM-as-judge: a deterministic, cached wrapper for scoring calls.

Every judge call runs at temperature 0 and is cached on disk keyed by a hash of
(model, schema, system, prompt). That makes scores reproducible across re-runs
and keeps cost/latency down -- re-running the eval re-reads cached verdicts
instead of paying for them again.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.config import Settings, get_settings
from app.services.gemini_client import GeminiClient


class Judge:
    def __init__(
        self,
        client: GeminiClient | None = None,
        settings: Settings | None = None,
        cache_dir: str | Path = ".eval_cache",
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or GeminiClient(self.settings)
        self.model = self.client.resolve_model(
            self.settings.judge_model, self.settings.judge_model_fallback
        )
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

    def evaluate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        schema: type[BaseModel],
    ) -> dict[str, Any]:
        """Return the judge's parsed JSON verdict (cached)."""
        cache_key = hashlib.sha256(
            "|".join(
                [self.model, schema.__name__, system_instruction, user_prompt]
            ).encode("utf-8")
        ).hexdigest()
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        data, _usage = self.client.generate_structured(
            model=self.model,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            response_schema=schema,
            temperature=self.settings.judge_temperature,
            max_output_tokens=self.settings.judge_max_output_tokens,
        )
        cache_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return data
