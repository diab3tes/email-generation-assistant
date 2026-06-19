"""Thin wrapper around the official ``google-genai`` SDK.

Responsibilities:
* construct the client from settings,
* resolve a requested model against what the API key can actually see (with a
  fallback), so a renamed or unavailable model fails gracefully,
* run generation with structured JSON output and capture token usage,
* smooth over model-family quirks -- Gemma endpoints do not accept a separate
  system instruction or a response schema, so we fold the system text into the
  prompt and parse JSON from the raw output, and
* retry transient (5xx / network) errors with exponential backoff.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import Settings, get_settings
from app.schemas import TokenUsage


class GeminiClient:
    """A small, dependency-light wrapper over ``google.genai.Client``."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.has_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your .env file "
                "(see .env.example) before making model calls."
            )
        self._client = genai.Client(
            api_key=self.settings.gemini_api_key.get_secret_value()
        )
        self._available: set[str] | None = None

    # -- model resolution -------------------------------------------------

    def available_models(self) -> set[str]:
        """Return the set of model ids this API key can access (cached).

        Names are normalized by stripping the ``models/`` prefix. If listing
        fails for any reason we return an empty set and trust the caller's id.
        """
        if self._available is None:
            names: set[str] = set()
            try:
                for model in self._client.models.list():
                    raw = getattr(model, "name", "") or ""
                    if raw:
                        names.add(raw.split("/")[-1])
            except Exception:
                names = set()
            self._available = names
        return self._available

    def resolve_model(self, model: str, fallback: str | None = None) -> str:
        """Return ``model`` if available, else ``fallback`` if available, else
        ``model`` (so the API surfaces a clear error)."""
        available = self.available_models()
        if not available:
            return model
        if model in available:
            return model
        if fallback and fallback in available:
            return fallback
        return model

    # -- generation -------------------------------------------------------

    @staticmethod
    def _is_gemma(model: str) -> bool:
        return "gemma" in model.lower()

    def generate_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        user_prompt: str,
        response_schema: type | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[dict[str, Any], TokenUsage]:
        """Generate JSON content and return ``(parsed_dict, token_usage)``."""
        gemma = self._is_gemma(model)

        # Gemma endpoints reject a system role and a response schema, so fold
        # the system instruction into the prompt and parse JSON from text.
        contents = user_prompt if not gemma else f"{system_instruction}\n\n{user_prompt}"

        config_kwargs: dict[str, Any] = {
            "temperature": self.settings.temperature if temperature is None else temperature,
            "top_p": self.settings.top_p if top_p is None else top_p,
            "max_output_tokens": (
                self.settings.max_output_tokens
                if max_output_tokens is None
                else max_output_tokens
            ),
            "response_mime_type": "application/json",
        }
        # Gemma accepts JSON mode but rejects a system role and a strict response
        # schema, so those two are Gemini-only; for Gemma we fold the system text
        # into the prompt (above) and lean on json-repair for its looser JSON.
        if not gemma:
            config_kwargs["system_instruction"] = system_instruction
            if response_schema is not None:
                config_kwargs["response_schema"] = response_schema

        config = types.GenerateContentConfig(**config_kwargs)
        response = self._generate_with_retry(model=model, contents=contents, config=config)
        return self._extract_json(response), self._extract_usage(response)

    def _generate_with_retry(self, *, model: str, contents: str, config: Any) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            try:
                return self._client.models.generate_content(
                    model=model, contents=contents, config=config
                )
            except genai_errors.ClientError as error:
                # Among 4xx, only 429 (rate limit) is worth retrying; the rest
                # (bad request, invalid model, auth) will never succeed on retry.
                if getattr(error, "code", None) != 429:
                    raise
                last_error = error
                if attempt >= self.settings.max_retries:
                    break
                time.sleep(self._retry_delay_seconds(error, attempt))
            except Exception as error:  # 5xx, timeouts -- transient
                last_error = error
                if attempt >= self.settings.max_retries:
                    break
                time.sleep(self.settings.retry_base_delay_seconds * (2**attempt))
        assert last_error is not None
        raise last_error

    def _retry_delay_seconds(self, error: Exception, attempt: int) -> float:
        """Honor the API's suggested retry delay for 429s; else exponential."""
        match = re.search(r"retry in ([0-9.]+)s", str(error))
        if match:
            return min(float(match.group(1)) + 1.0, 65.0)
        return min(self.settings.retry_base_delay_seconds * (2**attempt), 30.0)

    @staticmethod
    def _extract_json(response: Any) -> dict[str, Any]:
        # 1) The SDK already parsed it against the response schema.
        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            if hasattr(parsed, "model_dump"):
                return parsed.model_dump()
            if isinstance(parsed, dict):
                return parsed

        # 2) Fall back to parsing the raw text (Gemma / fenced output).
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise ValueError("Model returned an empty response.")
        text = _strip_code_fences(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        # Last resort: repair malformed LLM JSON (unescaped newlines, truncation,
        # trailing commas) -- common from models without schema enforcement.
        try:
            from json_repair import repair_json

            repaired = repair_json(text, return_objects=True)
            if isinstance(repaired, dict) and repaired:
                return repaired
        except Exception:
            pass
        raise ValueError(f"Could not parse JSON from model output: {text[:200]}")

    @staticmethod
    def _extract_usage(response: Any) -> TokenUsage:
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return TokenUsage()
        return TokenUsage(
            input_tokens=getattr(meta, "prompt_token_count", 0) or 0,
            output_tokens=getattr(meta, "candidates_token_count", 0) or 0,
            total_tokens=getattr(meta, "total_token_count", 0) or 0,
        )


def _strip_code_fences(text: str) -> str:
    """Remove a leading ```lang fence and trailing ``` if present."""
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()
