# Research Agent

Agentic AI research-intelligence system that transforms a research topic into a structured research landscape.

## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Copy env file and set your keys (needed for live pipeline runs)
cp .env.example .env
# Edit .env with your LLM API key (Groq or OpenRouter)

# 3. Run tests
make test
# or: PYTHONPATH=src uv run pytest tests/

# 4. Start everything (backend :8000 + UI :3000)
make dev
# then open http://localhost:3000
```

Individual pieces:

```bash
make api   # FastAPI only (docs at http://127.0.0.1:8000/docs)
make web   # Next.js UI only (http://localhost:3000, expects API on :8000)
```

Run the pipeline headlessly (no UI):

```bash
PYTHONPATH=src uv run python -c "
import asyncio
from research_agent.workflows.graph import run_research
state = asyncio.run(run_research('RAG'))
print(state['research_landscape']['overview'])
"
```

Evaluate against reference topics:

```bash
# Offline (no network/quota): scores saved landscape JSONs
PYTHONPATH=src uv run python -m research_agent.eval.run_eval \
  --from-landscapes src/research_agent/eval/fixtures/

# Live, single topic (uses arXiv + LLM quota)
PYTHONPATH=src uv run python -m research_agent.eval.run_eval --topic RAG
```

## Project Structure

```text
research_agent/
├── Makefile
├── pyproject.toml
├── src/research_agent/
│   ├── api/          # FastAPI jobs API (POST /research, polling, landscape)
│   ├── config/       # Settings (pydantic-settings)
│   ├── models/       # Pydantic schemas
│   ├── discovery/    # arXiv client, query expansion, dedup
│   ├── ranking/      # BM25, embeddings, LLM rerank, diversity selection
│   ├── extraction/   # PDF parsing, structured insights, evidence
│   ├── mapping/      # Themes, relationships, timeline, reading path, landscape
│   ├── graph/        # NetworkX knowledge graph
│   ├── workflows/    # LangGraph orchestration (run_research entrypoint)
│   ├── storage/      # SQLite + SQLAlchemy
│   ├── llm/          # LLM client wrapper (Groq/OpenRouter compatible)
│   └── utils/        # Logging helpers
├── eval/
│   ├── topics.yaml   # Reference topics + must-have papers + expected themes
│   ├── metrics.py    # Offline scoring (recall, P@K/R@K, coverage, ...)
│   ├── run_eval.py   # Runner (live + --from-landscapes offline mode)
│   └── fixtures/     # Sample landscape for quota-free iteration
├── web/              # Next.js + Tailwind UI (topic form, progress, landscape views)
│   ├── app/          # / (form) and /research/[id] (poll + render)
│   ├── components/   # Progress stepper, landscape sections
│   └── lib/api.ts    # Typed client for the FastAPI backend
├── tests/
└── data/             # Local run artifacts (gitignored)
```

## Requirements

- Python >= 3.11
- uv
- Node >= 18 + npm (for `web/`)
- Tesseract OCR (for PDF fallback)
