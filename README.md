# Research Agent

Agentic AI research-intelligence system that transforms a research topic into a structured research landscape.

## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Copy env file and set your keys
cp .env.example .env
# Edit .env with your LLM API key

# 3. Initialize database
python -c "from research_agent.storage.db import init_db; init_db()"

# 4. Run tests
uv run pytest

# 5. Start the pipeline
uv run python -m research_agent
```

## Project Structure

```text
src/research_agent/
├── config/       # Settings (pydantic-settings)
├── models/       # Pydantic schemas
├── discovery/    # arXiv client, query expansion, dedup
├── ranking/      # BM25, embeddings, LLM rerank
├── extraction/   # PDF parsing, structured insights
├── mapping/      # Themes, relationships, timeline
├── graph/        # NetworkX knowledge graph
├── workflows/    # LangGraph orchestration
├── storage/      # SQLite + SQLAlchemy
├── llm/          # LLM client wrapper
└── utils/        # Logging helpers
```

## Requirements

- Python >= 3.11
- uv
- Tesseract OCR (for PDF fallback)
