"""EmailGenerator -- the shared generation core.

Both the FastAPI route and the evaluation harness call this exact code path, so
the thing we evaluate is the thing we serve. The optional ``model`` override is
what lets the A/B harness run the same prompt across two different models.
"""

from __future__ import annotations

import time

from app.config import Settings, get_settings
from app.prompts.templates import build_prompt
from app.schemas import EmailResponse, GenerateRequest
from app.services.gemini_client import GeminiClient


class EmailGenerator:
    def __init__(
        self,
        client: GeminiClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or GeminiClient(self.settings)

    def generate(self, request: GenerateRequest, model: str | None = None) -> EmailResponse:
        """Build the prompt for the request's strategy, call the model, and
        return a validated :class:`EmailResponse`."""
        spec = build_prompt(request)
        target_model = self.client.resolve_model(
            model or self.settings.generation_model,
            self.settings.generation_model_fallback,
        )

        start = time.perf_counter()
        data, usage = self.client.generate_structured(
            model=target_model,
            system_instruction=spec.system_instruction,
            user_prompt=spec.user_prompt,
            response_schema=spec.response_schema,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        # Validate the parsed JSON against the strategy's schema (Baseline =
        # subject/body, Advanced = plan/subject/body).
        draft = spec.response_schema.model_validate(data)
        return EmailResponse(
            subject=draft.subject,
            body=draft.body,
            model=target_model,
            strategy=request.strategy,
            usage=usage,
            latency_ms=round(latency_ms, 1),
            plan=getattr(draft, "plan", None),
        )
