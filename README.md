# 🏠 Multi-Agent System with LangGraph — HDB Property Assistant

A multi-agent assistant for Singapore HDB property questions. A supervisor routes each
question to a specialist agent (SQL analytics, neighbourhood amenities, or general web
research). Every run is traced in **Langfuse** and **LangSmith**, and answer quality is
scored with **Ragas**.

![Python](https://img.shields.io/badge/python-3.11+-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-green)
![Langfuse](https://img.shields.io/badge/observability-Langfuse%20%2B%20LangSmith-orange)
![Ragas](https://img.shields.io/badge/evaluation-Ragas-purple)

## Table of Contents
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Run the app](#run-the-app)
- [Observability](#observability)
- [Run the evaluation](#run-the-evaluation)
- [Example questions](#example-questions)
- [Notes & limitations](#notes--limitations)
- [Possible extensions](#possible-extensions)

## Architecture

```
                    ┌─────────────────────┐
   user question ─▶ │ ROUTER (supervisor) │
                    └──────────┬──────────┘
          ┌────────────────────┼────────────────────┐
          ▼                    ▼                    ▼
    ┌───────────┐     ┌─────────────────┐     ┌───────────┐
    │ SQL_AGENT │     │ AMENITIES_AGENT │     │ WEB_AGENT │
    └─────┬─────┘     └────────┬────────┘     └─────┬─────┘
          └────────────────────┼────────────────────┘
                               ▼
                         ┌──────────┐    tool results go back to
                         │  TOOLS   │ ─▶ the same specialist, which
                         └──────────┘    then writes the final answer
```

| Node | Responsibility | Tools |
|------|----------------|-------|
| `ROUTER` | Classifies the question and picks one agent | — |
| `SQL_AGENT` | Resale price statistics | `query_resale_db` (read-only SQLite) |
| `AMENITIES_AGENT` | Schools, MRT, malls, supermarkets | `search_hdb_amenities`, Tavily |
| `WEB_AGENT` | General research | Tavily |
| `TOOLS` | Executes tool calls with timeouts and error capture | — |

### Design notes
- **Self-contained data layer** — `property_data.db` is created and seeded automatically
  on startup with the standard-library `sqlite3` module. No external database needed.
- **Safe SQL** — only a single `SELECT`/`WITH` statement is accepted; write/DDL keywords
  are blocked; the DB is opened read-only with `PRAGMA query_only`; results are capped at
  50 rows.
- **Specialist loop** — after tools run, control returns to the agent that requested them.
- **Resilient tool node** — tool errors and timeouts are returned to the model as
  messages instead of crashing the run.

## Tech Stack

| Area | Technology |
|------|------------|
| Orchestration | Python, LangGraph, LangChain |
| LLM access | OpenRouter (`ChatOpenAI`) |
| Search | Tavily |
| Data | SQLite (`sqlite3`) |
| Observability | Langfuse (`CallbackHandler`) + LangSmith |
| Evaluation | Ragas (`Faithfulness`, `ResponseRelevancy`) |
| Packaging | uv / pip |

## Project Structure

```
.
├── notebook/
│   ├── toto_generator.ipynb
│   ├── langgraph_react_agent.ipynb
│   └── langgraph_mas.ipynb
│
├── graph.py              # Multi-agent graph, SQLite seeding, tools, tracing helpers
├── evaluate.py           # Standalone Ragas evaluation script
├── property_data.db      # Auto-generated on first run (git-ignored)
├── pyproject.toml        # uv project configuration + dependencies
├── uv.lock
├── .python-version
├── .env.example          # Template for your secrets (copy to .env)
├── .gitignore
└── README.md
```

## Setup

### 1. Clone
```bash
git clone https://github.com/samihmejhoudi/Multi-Agent-System-with-LangGraph.git
cd Multi-Agent-System-with-LangGraph
```

### 2. Install dependencies

**With uv (recommended):**
```bash
uv sync
```

**With pip:**
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

> The code supports Langfuse v2 (`langfuse.callback`) and falls back to the v3 import
> path (`langfuse.langchain`) if v2 is not installed.

### 3. Configure `.env`
```bash
cp .env.example .env             # Windows: copy .env.example .env
```
Then fill in your keys:

| Variable | Where to get it |
|----------|-----------------|
| `OPENROUTER_API_KEY` | https://openrouter.ai/keys |
| `TAVILY_API_KEY` | https://app.tavily.com |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | https://cloud.langfuse.com → Project settings → API keys |
| `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` | https://smith.langchain.com → Settings → API keys |
| `OPENROUTER_MODEL` *(optional)* | Any OpenRouter model id; default `moonshotai/kimi-k2-thinking` |
| `EVAL_LLM_MODEL`, `EVAL_EMBED_MODEL` *(optional)* | Ragas judge LLM and embeddings |

Tracing keys are optional: if a platform's keys are missing, the app still runs and skips
that platform. `.env` is git-ignored, so your secrets stay local.

## Run the app

```bash
uv run python graph.py
uv run python graph.py "Which town has the highest average resale price for 5 ROOM flats?"
```
(Without uv: `python graph.py`.)

In PyCharm: open `graph.py` → *Run*. To change the question, add it as a script
parameter in the run configuration.

## Observability

Every graph run is traced in two places:

- **Langfuse** — the `CallbackHandler` is attached in `get_run_config()` and passed to
  `graph.ainvoke(..., config=...)`.
- **LangSmith** — enabled automatically through the `LANGSMITH_*` environment variables.

Open either dashboard after a run to inspect the router decision, each agent step, tool
calls, latency and token usage.

## Run the evaluation

```bash
uv run python evaluate.py
```

The script:
1. Runs 3 sample questions (SQL, amenities, web) through the compiled `graph`.
2. Collects the final answer and all tool outputs as the retrieved contexts.
3. Scores them with Ragas using OpenRouter as the evaluator LLM:
   - **Faithfulness** — are the answer's claims supported by the retrieved context?
   - **ResponseRelevancy** — does the answer actually address the question?
4. Prints per-query and mean scores and saves them to `ragas_results_<timestamp>.csv`
   (git-ignored).

## Example questions
| Question | Routed to |
|----------|-----------|
| *What is the average resale price of a 4 ROOM flat in BUKIT PANJANG?* | `SQL_AGENT` |
| *Which schools and MRT stations are near Tampines?* | `AMENITIES_AGENT` |
| *What is the HDB Minimum Occupation Period?* | `WEB_AGENT` |

## Notes & limitations
- The SQLite data is **synthetic sample data** for demonstration, not real HDB
  transactions. To use real data, load the data.gov.sg resale dataset into the same
  `resale_prices` table.
- Ragas scores from an LLM judge vary slightly between runs; treat them as a trend signal.

## Possible extensions
- Load the real data.gov.sg resale dataset
- Add conversation memory with a LangGraph checkpointer
- Log Ragas scores to Langfuse as dataset runs