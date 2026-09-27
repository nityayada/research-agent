from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# settings.py lives at <repo>/src/research_agent/config/settings.py, so the
# repository root is three levels up. Loading .env from there is what lets
# LLM_API_KEY etc. actually reach the pipeline.
_REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # LLM
    LLM_PROVIDER: str = "groq"
    LLM_BASE_URL: str | None = None
    LLM_API_KEY: str | None = None
    # Groq retired llama-3.3-70b-versatile on 2026-08-16 (free/developer
    # tier); keep the default pointed at a live model. gpt-oss-120b supports
    # JSON Schema/Object structured output modes.
    LLM_MODEL: str = "openai/gpt-oss-120b"
    # Reasoning effort for models that support it (gpt-oss: low/medium/high).
    # "low" keeps output-token burn (and quota pressure) minimal; reasoning
    # content is not needed for extraction/classification calls.
    LLM_REASONING_EFFORT: str = "low"
    # Input budget (characters) for a single analysis LLM call. The old code
    # truncated every paper to 3000 chars — 7.6% of a typical paper — which
    # made results/limitations/architecture structurally unreachable. The
    # digest builder selects section-aware chunks up to this budget instead
    # (18k chars ≈ one chunk per section for a 15-page paper, so breadth —
    # including the conclusion — survives).
    LLM_ANALYSIS_CHAR_BUDGET: int = 18000

    # Embeddings
    EMBED_MODEL: str = "all-MiniLM-L6-v2"

    # Storage
    # Sync SQLAlchemy ORM: use the sync sqlite driver (aiosqlite URLs are
    # rewritten to sqlite:// by storage.db.get_engine for compatibility).
    DATABASE_URL: str = "sqlite:///./data/app.db"

    # ArXiv
    ARXIV_MAX_RESULTS: int = 50
    ARXIV_DELAY: float = 3.0
    # Comma-separated arXiv categories to restrict discovery to (keeps
    # unrelated fields like astro surveys out of CS/ML topics). Empty disables.
    ARXIV_CATEGORIES: str = "cs.CL,cs.LG,cs.AI,cs.IR"
    # Contact email for the arXiv User-Agent header (arXiv ToU asks for
    # identification so sysadmins can reach out instead of blocking).
    ARXIV_CONTACT_EMAIL: str | None = None

    # OpenAlex
    # Contact email for OpenAlex's polite pool (higher rate limits). Falls back
    # to ARXIV_CONTACT_EMAIL, then a generic placeholder.
    OPENALEX_MAILTO: str | None = None

    # Ranking
    BM25_WEIGHT: float = 0.4
    SEMANTIC_WEIGHT: float = 0.6
    # Weight for the citation-count signal (OpenAlex) blended into the final
    # combined score, so highly-cited/milestone papers outrank equal-relevance
    # recent ones. The citation term is log-scaled and normalized to 0..1.
    CITATION_WEIGHT: float = 0.25
    TOP_K_CANDIDATES: int = 50
    # Papers ranked into the parse pool (download+extract this many), then the
    # best FINAL_PAPER_COUNT survivors are selected. Parsing a superset makes
    # the final count resilient to PDF download/OCR failures. Kept deliberately
    # small: extraction is the dominant cost of a run (provider OTPM budgets),
    # so a leaner pool keeps runs fast while canonical/milestone papers are
    # still guaranteed a slot by the select node.
    PARSE_POOL_COUNT: int = 6
    FINAL_PAPER_COUNT: int = 5

    # Paths
    PROJECT_ROOT: Path = _REPO_ROOT
    DATA_DIR: Path = PROJECT_ROOT / "data"
    # On-disk cache of parsed PDF *text* keyed by arXiv id (never the PDF
    # binary, per arXiv ToU). Re-hashing the same paper on a repeated topic
    # skips the curl download + MuPDF/OCR parse.
    PARSED_CACHE_DIR: Path = DATA_DIR / "parsed"
    PROMPTS_DIR: Path = PROJECT_ROOT / "prompts"
    DOCS_DIR: Path = PROJECT_ROOT / "docs"

    # Observability
    LOG_LEVEL: str = "INFO"

    @property
    def arxiv_category_list(self) -> list[str] | None:
        cats = [c.strip() for c in self.ARXIV_CATEGORIES.split(",") if c.strip()]
        return cats or None

    @property
    def arxiv_user_agent(self) -> str:
        base = "ResearchAgent/1.0"
        if self.ARXIV_CONTACT_EMAIL:
            return f"{base} (mailto:{self.ARXIV_CONTACT_EMAIL})"
        return base

    @property
    def openalex_mailto(self) -> str:
        return self.OPENALEX_MAILTO or self.ARXIV_CONTACT_EMAIL or "researchagent@example.com"

    @property
    def llm_client_kwargs(self) -> dict:
        kwargs: dict = {
            "model": self.LLM_MODEL,
        }
        if self.LLM_BASE_URL:
            kwargs["base_url"] = self.LLM_BASE_URL
        if self.LLM_API_KEY:
            kwargs["api_key"] = self.LLM_API_KEY
        return kwargs


settings = Settings()
