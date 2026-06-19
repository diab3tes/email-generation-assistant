"""A/B evaluation driver.

Runs every scenario through both models (Gemma vs Gemini Flash, same advanced
prompt), scores each email with the 3 custom metrics, computes a weighted
composite, and writes:

  * data/results/raw_results.csv  -- one row per (scenario x model)
  * data/results/summary.csv      -- per-model mean scores + the winner
  * data/results/full_results.json -- full emails + judge rationales

Two metrics (fact coverage + tone) are scored by a single judge call per email
via LlmPanel, so a full run fits inside the judge's ~20 requests/day free-tier
cap. Generations are cached on disk (.eval_cache), so the run is resumable: if a
quota window closes mid-run, re-running picks up where it left off.

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --limit 1          # quick end-to-end smoke
    python -m eval.run_eval --scenarios data/scenarios.json --out data/results
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from app.config import get_settings
from app.schemas import EmailResponse, GenerateRequest, PromptStrategy
from app.services.generator import EmailGenerator
from eval.judge import Judge
from eval.metrics.format_compliance import FormatComplianceMetric
from eval.metrics.llm_panel import LlmPanel
from eval.scenarios import load_scenarios

METRIC_COLS = ["fact_coverage", "tone_adherence", "format_compliance", "composite"]
_CACHE_DIR = Path(".eval_cache")


def _cached_generate(
    generator: EmailGenerator, request: GenerateRequest, model: str
) -> tuple[EmailResponse, bool]:
    """Generate an email, caching by (model, inputs) so the run resumes across
    free-tier quota windows instead of redoing completed work. Returns
    ``(email, was_cached)``."""
    key = hashlib.sha256(
        json.dumps(
            {
                "model": model,
                "intent": request.intent,
                "facts": request.key_facts,
                "tone": request.tone,
                "length": request.target_length.value,
                "strategy": request.strategy.value,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    cache_file = _CACHE_DIR / f"gen_{key}.json"
    if cache_file.exists():
        return EmailResponse.model_validate_json(cache_file.read_text(encoding="utf-8")), True
    email = generator.generate(request, model=model)
    _CACHE_DIR.mkdir(exist_ok=True)
    cache_file.write_text(email.model_dump_json(indent=2), encoding="utf-8")
    return email, False


def run(scenarios_path: str, out_dir: str, limit: int | None = None) -> None:
    settings = get_settings()
    if not settings.has_api_key:
        raise SystemExit("GEMINI_API_KEY is not set — add it to .env first.")

    scenarios = load_scenarios(scenarios_path)
    if limit:
        scenarios = scenarios[:limit]

    generator = EmailGenerator(settings=settings)
    judge = Judge(client=generator.client, settings=settings)  # share one client
    panel = LlmPanel(judge)  # fact + tone in ONE judge call (fits the daily cap)
    format_metric = FormatComplianceMetric(settings=settings)  # rule-based, free
    weights = settings.composite_weights

    # Resolve the two candidate models once (with fallback) for clean labels.
    model_a = generator.client.resolve_model(
        settings.alt_model_gemma, settings.generation_model_fallback
    )
    model_b = generator.client.resolve_model(
        settings.generation_model, settings.generation_model_fallback
    )
    candidates = [model_a, model_b]
    print(f"Models under test:  A = {model_a}   B = {model_b}")
    print(f"Judge:              {judge.model}\n")

    rows: list[dict] = []
    full: list[dict] = []
    total = len(scenarios) * len(candidates)
    n = 0
    for scenario in scenarios:
        request = GenerateRequest(
            intent=scenario.intent,
            key_facts=scenario.key_facts,
            tone=scenario.tone,
            target_length=scenario.target_length,
            strategy=PromptStrategy.ADVANCED,
        )
        for model in candidates:
            n += 1
            print(f"[{n}/{total}] {scenario.id} :: {model}", flush=True)
            row: dict = {
                "scenario_id": scenario.id,
                "intent": scenario.intent,
                "tone": scenario.tone,
                "model": model,
            }
            try:
                email, was_cached = _cached_generate(generator, request, model)
                results = panel.score(scenario, email)  # fact_coverage + tone_adherence
                results["format_compliance"] = format_metric.score(scenario, email)
                composite = (
                    weights.fact_coverage * results["fact_coverage"].score
                    + weights.tone_adherence * results["tone_adherence"].score
                    + weights.format_compliance * results["format_compliance"].score
                )
                row.update(
                    {
                        "subject": email.subject,
                        "fact_coverage": round(results["fact_coverage"].score, 4),
                        "tone_adherence": round(results["tone_adherence"].score, 4),
                        "format_compliance": round(results["format_compliance"].score, 4),
                        "composite": round(composite, 4),
                        "latency_ms": email.latency_ms,
                        "input_tokens": email.usage.input_tokens,
                        "output_tokens": email.usage.output_tokens,
                        "error": "",
                    }
                )
                full.append(
                    {
                        **row,
                        "body": email.body,
                        "details": {k: v.detail for k, v in results.items()},
                    }
                )
                cached_tag = " (cached gen)" if was_cached else ""
                print(
                    f"        fact={row['fact_coverage']} "
                    f"tone={row['tone_adherence']} "
                    f"format={row['format_compliance']} "
                    f"composite={row['composite']}{cached_tag}",
                    flush=True,
                )
            except Exception as error:  # record and continue; never abort the run
                row.update(
                    {
                        "subject": "",
                        "fact_coverage": None,
                        "tone_adherence": None,
                        "format_compliance": None,
                        "composite": None,
                        "latency_ms": None,
                        "input_tokens": None,
                        "output_tokens": None,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                full.append({**row, "body": "", "details": {}})
                print(f"        ERROR: {type(error).__name__}: {error}", flush=True)
            rows.append(row)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    raw_path = out / "raw_results.csv"
    frame.to_csv(raw_path, index=False, encoding="utf-8")

    summary = frame.groupby("model")[METRIC_COLS].mean().round(4)
    summary["runs"] = frame.groupby("model").size()
    summary["errors"] = frame.assign(_e=frame["error"].astype(bool)).groupby("model")["_e"].sum()
    summary = summary.reset_index()
    summary_path = out / "summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    (out / "full_results.json").write_text(
        json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== SUMMARY (mean scores per model) ===")
    print(summary.to_string(index=False))
    valid = summary.dropna(subset=["composite"])
    if not valid.empty:
        winner = valid.loc[valid["composite"].idxmax(), "model"]
        print(f"\n>>> Winner by composite score: {winner}")
    print(f"\nWrote:\n  {raw_path}\n  {summary_path}\n  {out / 'full_results.json'}")


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="A/B email-generation evaluation")
    parser.add_argument("--scenarios", default=settings.scenarios_path)
    parser.add_argument("--out", default=settings.results_dir)
    parser.add_argument(
        "--limit", type=int, default=None, help="Only run the first N scenarios"
    )
    args = parser.parse_args()
    run(args.scenarios, args.out, args.limit)


if __name__ == "__main__":
    main()
