# 📬 Email Generation Assistant

Hey — welcome 👋

This repo turns three small inputs — an **intent**, a few **key facts**, and a **tone** — into a polished, send-ready email. Under the hood it leans on Google's Gemini/Gemma models and a deliberately-engineered prompt; on top, it ships with an **evaluation harness** that measures *how good* the emails actually are, using custom metrics built specifically for this task.

It was built as an AI-engineering take-home, but it's structured the way I'd structure a real service: a clean API, a shared generation core, and an evaluation pipeline that's reproducible and easy to reason about.

There are really **two things** in here:

1. **An API** (`app/`) — a FastAPI service with a `/generate` endpoint. Give it an intent, key facts, and a tone; get back a subject line and a body.
2. **An evaluation harness** (`eval/`) — a standalone script that runs 10 test scenarios through **two models**, scores each email with **3 custom metrics**, and writes the results to CSV so you can see, objectively, which model wins.

---

## 🧰 Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language | **Python 3.10+** | Type hints + Pydantic make the data contracts self-documenting. |
| API | **FastAPI** + Uvicorn | Async, fast, and gives us interactive Swagger docs for free. |
| Validation | **Pydantic v2** / pydantic-settings | Strict request/response schemas and clean, env-driven config. |
| LLM | **Google GenAI SDK** (`google-genai`) | The official, unified SDK. We use **Gemini** and **Gemma** models for generation, and a separate **Gemini Flash** model as the LLM judge. |

---

## 🗂️ Project Structure

A quick map so you know where everything lives (⭐ = the bits the assessment cares about most):

```
email-generation-assistant/
├── app/                       # The FastAPI service
│   ├── main.py                #   API entrypoint & routes (/generate, /health, /metrics/definitions)
│   ├── config.py              #   Settings: model IDs, generation params, metric weights
│   ├── schemas.py             #   Request/response models (Pydantic)
│   ├── prompts/               # ⭐ All prompt engineering lives here
│   │   ├── templates.py       #   Prompt assembly (role + few-shot + chain-of-thought)
│   │   ├── few_shot_examples.py
│   │   └── tone_library.py    #   Maps a tone → a concrete, checkable rubric
│   └── services/
│       ├── gemini_client.py   #   Google GenAI SDK wrapper (retries, token usage, model checks)
│       └── generator.py       #   EmailGenerator: turns a prompt into a validated email
├── eval/                      # The evaluation harness
│   ├── run_eval.py            # ⭐ The A/B driver — this is the one you run
│   ├── judge.py               #   LLM-as-judge client (deterministic + cached)
│   ├── report.py              #   Aggregates scores and picks the winner
│   └── metrics/               # ⭐ The 3 custom metrics
│       ├── fact_coverage.py
│       ├── tone_adherence.py
│       └── format_compliance.py
├── data/
│   ├── scenarios.json         # ⭐ The 10 scenarios + human-written reference emails
│   └── results/               #   CSV / JSON output lands here
├── tests/
├── .env.example
├── requirements.txt
├── README.md                  #   you are here
└── REPORT.md                  # ⭐ The final write-up & comparative analysis
```

---

## 🚀 Quickstart

You'll be up and running in about two minutes.

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd email-generation-assistant
```

### 2. Create and activate a virtual environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your API key

Grab a free key from [Google AI Studio](https://aistudio.google.com/apikey), then create your `.env` file:

```bash
cp .env.example .env
```

Open `.env` and drop your key in:

```ini
GEMINI_API_KEY=your_api_key_here
```

> 💡 That's the only required setting. Everything else (model IDs, temperatures, metric weights) has sensible defaults in `app/config.py` and can be overridden via `.env` if you want to tinker.

---

## 🖥️ Running the Application (the API)

Start the server with hot-reload:

```bash
uvicorn app.main:app --reload
```

Now open **<http://127.0.0.1:8000/docs>** in your browser. 🎉

That's the **interactive Swagger UI** — the nicest way to try this out. Hit `POST /generate`, click *"Try it out"*, fill in an intent / key facts / tone, and watch it write the email live. No curl required.

Prefer the terminal? Here's the same thing as a request:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
        "intent": "Follow up after our demo call",
        "key_facts": [
          "The demo was on Tuesday",
          "Send the pricing deck by Friday",
          "Offer a 14-day free trial"
        ],
        "tone": "friendly"
      }'
```

…and roughly what comes back:

```json
{
  "subject": "Great Connecting on Tuesday — Next Steps",
  "body": "Hi there,\n\nThank you for taking the time to join our demo on Tuesday...",
  "model": "gemini-2.5-flash",
  "strategy": "advanced_few_shot_cot",
  "usage": { "input_tokens": 812, "output_tokens": 173, "total_tokens": 985 },
  "latency_ms": 1240.5
}
```

---

## 🧪 Running the Evaluation Pipeline (the assessment core)

This is the heart of the project. One command:

```bash
python -m eval.run_eval
```

**Here's what happens when you run it:**

1. It loads the **10 scenarios** from `data/scenarios.json` — each one a unique `(intent, key_facts, tone)` triple paired with a **human-written reference email** (the "ideal" answer).
2. For every scenario, it generates an email with **both models** using our advanced prompt — **`gemma-4`** (Model A) vs **`gemini-2.5-flash`** (Model B). Same prompt, same inputs, different model: a clean A/B.
3. It scores every single email with the **3 custom metrics** (more on those below). For tone, the judge — **`gemini-3.1-flash-lite`** — is even handed the human reference email as a *per-scenario gold standard*, so it knows what a 5/5 looks like for that specific case.
4. It writes everything out:
   - **`data/results/raw_results.csv`** — every scenario × every model, with all 3 metric scores.
   - **`data/results/summary.csv`** — per-model averages, the composite score, and the overall **winner**.

It makes a few dozen API calls in total, so on the free tier expect it to take a couple of minutes. Judge calls are cached, so re-runs are fast and deterministic.

> 🔁 **Bonus mode:** the same harness can hold the *model* fixed and compare *prompt strategies* instead (baseline zero-shot vs. our advanced prompt) — a neat way to show how much the prompt engineering itself contributes. See the flags in `eval/run_eval.py`.

> 🔧 **A note on model names:** all model IDs live in `app/config.py` (overridable via `.env`), and the client checks them against the models your key can actually call. Free-tier quotas vary a lot — on the key used here, `gemini-3.1-pro` / `2.5-pro` were quota-0 and `gemma-4` needed its full id, so the run resolved to **`gemma-4-31b-it`** (Model A) vs **`gemini-2.5-flash`** (Model B), judged by **`gemini-3.1-flash-lite`** (capped at ~20 requests/day, so the two judge-based metrics share a single call per email). Swapping in different models is a one-line change.

---

## 📐 The 3 Custom Metrics (in a nutshell)

Off-the-shelf metrics like BLEU don't tell you whether an *email* is good. So these are built specifically for this task, each returning a clean **0.0 – 1.0** score:

| # | Metric | What it measures | How it works |
|---|---|---|---|
| 1 | **Fact Coverage** | Did the email faithfully include *every* key fact (and invent nothing)? | **Hybrid** — a deterministic check for hard tokens (numbers, dates, names) + an LLM-judge entailment check per fact. |
| 2 | **Tone Adherence** | Does the email actually *sound* like the requested tone? | **LLM-as-judge** against a concrete tone rubric, calibrated with the human reference email. |
| 3 | **Format & Structural Compliance** | Is it a real, send-ready email (subject, greeting, sign-off, no leftover `[placeholders]`)? | **Pure rule-based** Python — a weighted checklist scored deterministically. |

The headline number is a **composite score** (a weighted blend that leans hardest on Fact Coverage, because a beautiful email with the wrong facts is worse than useless). Full definitions and the exact scoring logic are documented in **`REPORT.md`**, live in the code under `eval/metrics/`, and served at `GET /metrics/definitions`.

---

## ✍️ A Word on the Prompt (the "advanced technique")

The generator uses **role-conditioned few-shot prompting with a structured "plan-then-write" chain-of-thought**, all constrained to **JSON output** for reliability:

- **Role** — the model is cast as an expert executive communications assistant, with hard rules (use *only* the given facts, no placeholders, match the tone).
- **Few-shot** — a handful of curated *(input → ideal email)* examples anchor format and tone far better than instructions alone.
- **Chain-of-thought** — the model first drafts a short internal `plan` (which facts to weave in, which tone markers to use, the structure), *then* writes the email. The plan lifts quality but never pollutes the output.

You can read the whole thing in `app/prompts/templates.py`.

---

## 🎯 Assessment Deliverables — Where to Find Everything

If you're grading this against the brief, here's the direct map:

| What the brief asks for | Where it lives |
|---|---|
| **The Prompt Template** (advanced technique) | [`app/prompts/templates.py`](app/prompts/templates.py) — plus [`few_shot_examples.py`](app/prompts/few_shot_examples.py) and [`tone_library.py`](app/prompts/tone_library.py) |
| **The 3 Custom Metric definitions & logic** | Code: [`eval/metrics/`](eval/metrics/) · Plain-English write-up: [`REPORT.md`](REPORT.md) · Live endpoint: `GET /metrics/definitions` |
| **The 10 scenarios + human reference emails** | [`data/scenarios.json`](data/scenarios.json) |
| **The raw Evaluation Data (CSV)** | [`data/results/raw_results.csv`](data/results/raw_results.csv) (per-scenario) + [`data/results/summary.csv`](data/results/summary.csv) (per-model averages & winner) |
| **The Final Report & Comparative Analysis** | [`REPORT.md`](REPORT.md) — the prompt template, metric definitions, raw data, and the "which model won / why" analysis, all in one place |

---

## 🩺 Troubleshooting

- **`401` / authentication errors** → your `GEMINI_API_KEY` isn't set, or the `.env` file isn't in the project root.
- **`404 model not found`** → that model ID isn't enabled on your key. Swap it in `app/config.py` / `.env` (see the model-names note above).
- **`uvicorn: command not found`** → your virtual environment isn't activated. Re-run the activate step from the Quickstart.
- **Rate limits on the free tier** → the eval makes several calls in a burst; the client retries with backoff, but if you hit a wall, just re-run it (cached results are reused).

---

Thanks for reading — and for taking the time to dig into this. If anything's unclear, the code is heavily commented and `REPORT.md` tells the full story. Enjoy poking at it. 🙂
