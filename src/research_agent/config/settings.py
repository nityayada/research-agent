from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).parents[2] / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # LLM
    LLM_PROVIDER: str = "groq"
    LLM_BASE_URL: str | None = None
    LLM_API_KEY: str | None = None
    LLM_MODEL: str = "llama-3.3-70b-versatile"

    # Embeddings
    EMBED_MODEL: str = "all-MiniLM-L6-v2"

    # Storage
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/app.db"

    # ArXiv
    ARXIV_MAX_RESULTS: int = 50
    ARXIV_DELAY: float = 3.0

    # Ranking
    BM25_WEIGHT: float = 0.4
    SEMANTIC_WEIGHT: float = 0.6
    TOP_K_CANDIDATES: int = 50
    FINAL_PAPER_COUNT: int = 15

    # Paths
    PROJECT_ROOT: Path = Path(__file__).parents[2]
    DATA_DIR: Path = PROJECT_ROOT / "data"
    PROMPTS_DIR: Path = PROJECT_ROOT / "prompts"
    DOCS_DIR: Path = PROJECT_ROOT / "docs"

    # Observability
    LOG_LEVEL: str = "INFO"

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
