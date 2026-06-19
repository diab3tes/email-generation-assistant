"""FastAPI application: the Email Generation Assistant API.

Run locally:  uvicorn app.main:app --reload  ->  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query

from app.config import get_settings
from app.schemas import EmailResponse, GenerateRequest
from app.services.generator import EmailGenerator
from eval.metrics.fact_coverage import FactCoverageMetric
from eval.metrics.format_compliance import FormatComplianceMetric
from eval.metrics.tone_adherence import ToneAdherenceMetric

app = FastAPI(
    title="Email Generation Assistant",
    description=(
        "Generate a polished, send-ready email from an intent, a few key facts, and a "
        "tone — using an advanced (role + few-shot + chain-of-thought) prompt."
    ),
    version="1.0.0",
)


@lru_cache
def _generator() -> EmailGenerator:
    """Lazily build (and reuse) a single EmailGenerator / client."""
    return EmailGenerator()


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": "Email Generation Assistant", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "has_api_key": settings.has_api_key,
        "generation_model": settings.generation_model,
    }


@app.post("/generate", response_model=EmailResponse)
def generate(
    request: GenerateRequest,
    debug: bool = Query(False, description="Include the chain-of-thought plan in the response"),
) -> EmailResponse:
    if not get_settings().has_api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not set on the server.")
    try:
        email = _generator().generate(request)
    except Exception as error:  # surface model/SDK failures cleanly
        raise HTTPException(
            status_code=502, detail=f"Generation failed: {type(error).__name__}: {error}"
        )
    if not debug:
        email.plan = None
    return email


@app.get("/metrics/definitions")
def metrics_definitions() -> dict:
    """Serve the 3 custom-metric definitions (the same ones the evaluator uses)."""
    settings = get_settings()
    metrics = [FactCoverageMetric, ToneAdherenceMetric, FormatComplianceMetric]
    return {
        "composite_weights": settings.composite_weights.model_dump(),
        "metrics": [
            {"name": m.name, "focus": m.focus, "definition": m.definition} for m in metrics
        ],
    }
