from pathlib import Path
from typing import Literal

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
    # Fallback models on the SAME provider, tried in order when the primary
    # fails at the model level (retired, overloaded, unsupported params).
    # Same-account quota exhaustion is NOT fixed by this list — all models on
    # one account share one quota pool (see the secondary provider below).
    LLM_FALLBACK_MODELS: str = "openai/gpt-oss-20b,qwen/qwen3.8-27b"
    # Optional second provider with its own quota (e.g. OpenRouter). Blank =
    # single-provider mode; the router skips unconfigured providers. The
    # explicit *Secondary* block wins when fully set; otherwise a bare
    # OPENROUTER_API_KEY is enough to add OpenRouter as the failure-over
    # provider (provider-level fallback across account keys — a spent same-
    # account quota needs a *different* key, not just another model id).
    LLM_SECONDARY_PROVIDER: str = ""
    LLM_SECONDARY_BASE_URL: str = ""
    LLM_SECONDARY_API_KEY: str | None = None
    LLM_SECONDARY_MODELS: str = ""
    OPENROUTER_API_KEY: str | None = None
    LLM_OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    # Models tried on OpenRouter when it is the fallback provider.
    LLM_OPENROUTER_MODELS: str = (
        "openai/gpt-oss-120b,openai/gpt-4o-mini,meta-llama/llama-3.3-70b-instruct"
    )
    # Optional per-section deep pass for the top-N ranked papers (extra LLM
    # calls per section; 0 = off). Needs the new evidence prompt to matter.
    LLM_DEEP_PASS_TOP_N: int = 0
    # Input budget (characters) for a single analysis LLM call. The old code
    # truncated every paper to 3000 chars — 7.6% of a typical paper — which
    # made results/limitations/architecture structurally unreachable. The
    # digest builder selects section-aware chunks up to this budget instead
    # (15k chars ≈ curated one-chunk-per-section coverage for a 15-page paper,
    # including the conclusion, while keeping output-token burn low on
    # budget-limited tiers).
    #
    # This is the ceiling on how much paper text may be *offered* to a call. The
    # digest actually sent for extraction is smaller, because the prompt and
    # schema share the same per-request cap — see
    # LLM_EXTRACTION_REQUEST_CHAR_BUDGET.
    LLM_ANALYSIS_CHAR_BUDGET: int = 15000

    # Total input-character budget for ONE extraction request: digest +
    # prompt template + response schema + figure labels.
    #
    # The digest budget above was set when the prompt and schema were small, so
    # they are not part of that number. They are not free at request time: the
    # measured request for a 15-page paper was 9,256 tokens against a provider
    # cap of 8,000, which trips a 413 and forces a shrink of the *paper text* —
    # losing the method and complexity sections that architecture extraction
    # depends on. The fixed overhead is now measured (extraction_request_
    # overhead_chars) and subtracted from this budget to size the digest, so
    # growing the prompt can no longer silently crowd out the paper.
    #
    # 21.5k chars ≈ 7.4k tokens, leaving headroom under the 8k per-request cap.
    LLM_EXTRACTION_REQUEST_CHAR_BUDGET: int = 21500

    # --- Figure OCR (evidence from diagrams) --------------------------------
    # OCR is what reads a raster architecture diagram: its block labels are
    # drawn as pixels and appear nowhere in the extracted text ("Add & Norm",
    # "Positional Encoding" in Attention Is All You Need). Vector diagrams are
    # already in the text layer and are never OCR'd.
    #
    # This is the only figure-related OCR and it is deliberately narrow: labels
    # only, never topology. OCR cannot report arrows, so an OCR-derived edge is
    # never treated as verified.
    FIGURE_OCR_ENABLED: bool = True
    # Per-paper cap on detected figures. A paper's first figures are its
    # architecture; deep result plots are not worth OCR budget.
    MAX_FIGURES_PER_PAPER: int = 6
    # 300 DPI matches the page-level ocr_fallback and reliably reads small
    # diagram labels; ~0.2-0.4s per region on the measured corpus.
    FIGURE_OCR_DPI: int = 300
    # Character budget for the figure-context block appended to the extraction
    # prompt. Kept small and separate from the digest budget: the figure block
    # is added on top of whatever the digest took, and
    # extraction_request_overhead_chars() charges it against the request budget
    # so labels never silently crowd out the paper text.
    FIGURE_CONTEXT_CHAR_BUDGET: int = 2000

    # --- Vision reading of drawn figures (opt-in) -------------------------
    # OCR and the text layer cover vector diagrams and plot axes, but not a
    # raster architecture whose block labels exist only as pixels: 20 of the 41
    # raster figures in the measured corpus carry under 200 characters of
    # extractable text, which is why those papers still reduce to a skeleton.
    # Reading the cropped region with a vision model is the only way to see
    # those labels.
    #
    # Off by default and inert without a key: the measured cost is ~17 figures
    # across 13 papers for a full backfill, so it is a deliberate opt-in rather
    # than something every run pays for. Whatever a vision model returns is
    # stored as `vision_text` and then verified by the *same* deterministic
    # _check_figure_claim path as OCR -- it grants component verification, never
    # edge verification, so a diagram reading can never invent a connection.
    FIGURE_VISION_ENABLED: bool = False
    # Independent of the text model because the configured providers
    # (gpt-oss/qwen via Groq) have no vision input at all.
    FIGURE_VISION_MODEL: str = ""
    FIGURE_VISION_BASE_URL: str = ""
    FIGURE_VISION_API_KEY: str = ""
    # Render resolution for the crop. 200 DPI reads block labels on a
    # full-page-width diagram without the token cost of 300.
    FIGURE_VISION_DPI: int = 200
    # Per-paper cap, mirroring MAX_FIGURES_PER_PAPER's reasoning: a paper's
    # first figures are its architecture and deep result plots are not.
    FIGURE_VISION_MAX_FIGURES: int = 4
    # Only read a figure when its existing text is too thin to attribute nodes
    # from. Below this many characters of stored text, OCR/text layers cannot
    # supply component names, which is exactly the gap vision fills.
    FIGURE_VISION_MIN_TEXT_CHARS: int = 400

    # --- Phase 2: token budgets, pacing, and observability -----------------
    # Max output tokens requested per analysis/extraction call.
    #
    # Must leave room for the reasoning gpt-oss emits *before* its answer, since
    # reasoning and content share this one budget. At 2048 the model spent
    # ~1100 tokens reasoning and then returned a schema-valid object holding only
    # 7 keys — every list field and all 6 evidence items silently missing — which
    # the caller could only see as "no evidence". 4096 is what the extraction
    # prompt actually needs for a component graph plus its citations.
    LLM_MAX_OUTPUT_TOKENS: int = 4096
    # Request-level timeout so a slow/unresponsive provider fails fast.
    LLM_REQUEST_TIMEOUT: float = 60.0
    # Transient (rate-limit/network) retries per model before failing over.
    LLM_MAX_TRANSIENT_RETRIES: int = 2
    # Max concurrent LLM analysis calls during extraction (pacing: stays well
    # inside provider output-tokens-per-minute budget limits).
    LLM_MAX_CONCURRENT_ANALYSES: int = 3
    # Optional stagger between analysis calls per paper (ms), 0 = none.
    LLM_PER_PAPER_DELAY_MS: int = 0
    # Budget for the cheap candidate-classification (rerank) call: enough for
    # a role/relevance verdict per candidate without full-text analysis cost.
    LLM_CLASSIFICATION_MAX_TOKENS: int = 1536
    # Reuse stored analysis/classification results across runs when the cache
    # key matches (paper content hash + prompt + schema + model/provider).
    LLM_CACHE_ENABLED: bool = True
    # Wait-or-spill: when a primary-provider call would wait longer than this
    # many seconds in the token bucket, spill it to a later-configured provider
    # (a spent key is only fixed by a different key). Only active when a spill
    # target actually exists; the last provider still waits.
    LLM_SPILL_WAIT_S: float = 15.0

    # --- Research chat (topic-scoped Q&A over a completed run) -------------
    # Off the pipeline by design: chat has its own provider chain, its own token
    # bucket, and its own failure handling. It must never read the Groq pipeline
    # bucket and must never set `llm_degraded`, so a user's question cannot burn
    # or distort pipeline quota/health signals.
    #
    # Values default to the secondary (NVIDIA) provider: that endpoint already
    # owns a separate key and was latency-verified for chat (nemotron-3-super
    # ~1.1s mean with thinking disabled; gpt-oss-20b ~2.0s with reasoning low).
    CHAT_BASE_URL: str = ""
    CHAT_MODEL: str = "nvidia/nemotron-3-super-120b-a12b"
    CHAT_FALLBACK_MODELS: str = "openai/gpt-oss-20b"
    CHAT_API_KEY: str | None = None
    # Chat answers are short and must not eat a long reasoning preamble, so the
    # output cap is well below the pipeline's extraction budget.
    CHAT_MAX_OUTPUT_TOKENS: int = 512
    CHAT_MAX_QUESTION_CHARS: int = 500
    # Follow-up rewrites look back at the last N turns to resolve pronouns.
    CHAT_MAX_TURNS: int = 6
    # How many top-scoring chunks/abstract blocks are offered as evidence.
    CHAT_RETRIEVE_K: int = 8
    # Absolute MiniLM cosine gate (0..1) on the best retrieval hit. Below this
    # the question is refused WITHOUT an LLM call: off-topic questions are
    # out_of_scope, on-topic-but-unsupported ones are not_in_papers.
    CHAT_MIN_RETRIEVAL_SCORE: float = 0.35
    # Hard per-run request cap (process-lifetime, like the topic idempotency
    # index). Exceeding it surfaces "chat is rate-limited", never a quota hint.
    CHAT_RATE_LIMIT_PER_RUN: int = 20
    CHAT_REQUEST_TIMEOUT: float = 60.0
    # Ceiling on packed chunk text offered to the model in one question, so a
    # wide corpus cannot crowd out the safety instruction or bloat the prompt.
    CHAT_CONTEXT_CHARS: int = 12000

    # Embeddings
    EMBED_MODEL: str = "all-MiniLM-L6-v2"

    # Storage
    # Sync SQLAlchemy ORM: use the sync sqlite driver (aiosqlite URLs are
    # rewritten to sqlite:// by storage.db.get_engine for compatibility).
    DATABASE_URL: str = "sqlite:///./data/app.db"

    # ArXiv
    ARXIV_MAX_RESULTS: int = 50
    ARXIV_DELAY: float = 3.0
    # --- Exact-title probe -------------------------------------------------
    # POST /research awaits an arXiv title lookup before it can create the job,
    # so whatever this probe costs is what the user waits for. arXiv answers 429
    # from a rate-limited IP, and the discovery retry budget (30s + 60s) then
    # turns one probe into ~150s -- longer than the browser/proxy tolerates, which
    # surfaced as ECONNRESET and a "backend unreachable" message while the API was
    # healthy. The probe is capped below that, and capped in its own right:
    # failing to recognise a title only means the run proceeds in field mode.
    EXACT_MATCH_TIMEOUT: float = 20.0
    # One attempt, deliberately: this lookup is a convenience, not the
    # discovery phase, so it must not spend the backoff budget that real paper
    # fetching needs.
    EXACT_MATCH_MAX_ATTEMPTS: int = 1
    # Comma-separated arXiv categories to restrict discovery to (keeps
    # unrelated fields like astro surveys out of CS/ML topics). Empty disables.
    ARXIV_CATEGORIES: str = "cs.CL,cs.LG,cs.AI,cs.IR"
    # Contact email for the arXiv User-Agent header (arXiv ToU asks for
    # identification so sysadmins can reach out instead of blocking).
    ARXIV_CONTACT_EMAIL: str | None = None
    # Discovery result cache TTL. A clean, non-empty feed is deterministic
    # enough to serve later runs or the exact-title probe without a second
    # round-trip, but a TTL stops a hot topic going stale.
    ARXIV_CACHE_HOURS: float = 24.0

    # Citation counts come from Semantic Scholar (discovery/citation_client.py),
    # which needs no API key and no polite-pool email. There is deliberately no
    # citation-provider setting: the OpenAlex integration it replaced left only
    # an unused mailto behind, and a setting nothing reads is a lie about what
    # the pipeline does.

    # Ranking
    BM25_WEIGHT: float = 0.4
    SEMANTIC_WEIGHT: float = 0.6
    # Weight for the citation-count signal (Semantic Scholar) blended into the
    # final combined score, so highly-cited/milestone papers outrank
    # equal-relevance recent ones. The citation term is log-scaled and
    # normalized to 0..1.
    CITATION_WEIGHT: float = 0.25
    TOP_K_CANDIDATES: int = 50
    # Papers ranked into the parse pool (download+extract this many), then the
    # best FINAL_PAPER_COUNT survivors are selected. Parsing a superset makes
    # the final count resilient to PDF download/OCR failures -- which is why the
    # pool must stay comfortably ABOVE the final count, not equal to it. Kept
    # small for cost reasons: extraction is the dominant expense of a run
    # (provider OTPM and daily-token budgets), so every extra pool slot is paid
    # for even when the paper later fails or drops out.
    # Quality over breadth vs. cost. "quick" (Phase-3 default) parses 7 to
    # find 5 final papers; "standard" is the pre-Phase-3 8/12 size, kept for
    # corpora where breadth matters more than provider budget. A request-level
    # profile on POST /research wins over this env default.
    CORPUS_PROFILE: Literal["quick", "standard"] = "quick"
    QUICK_PARSE_POOL_COUNT: int = 7
    QUICK_FINAL_PAPER_COUNT: int = 5
    PARSE_POOL_COUNT: int = 12
    FINAL_PAPER_COUNT: int = 8
    # Single-paper mode. The query already named the paper, so there is nothing
    # to rank and nothing to compare it against: one paper in, one paper out.
    PAPER_PARSE_POOL_COUNT: int = 1
    PAPER_FINAL_PAPER_COUNT: int = 1
    # Relevance floor. FINAL_PAPER_COUNT is a ceiling, never a quota: a topic
    # with three genuinely relevant papers must return three, not three plus
    # two off-topic fillers. The bar is relative to the best candidate so a
    # broad topic still yields a full set while a narrow one shrinks honestly.
    MIN_TOPIC_RELEVANCE: float = 0.4
    RELEVANCE_FLOOR_MARGIN: float = 0.3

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
    def arxiv_cache_dir(self) -> Path:
        """Where successful discovery pages live between runs (siblings to the
        parsed-text cache, so a throwaway PARSED_CACHE_DIR stays throwaway)."""
        return self.PARSED_CACHE_DIR / "arxiv"

    @property
    def arxiv_user_agent(self) -> str:
        base = "ResearchAgent/1.0"
        if self.ARXIV_CONTACT_EMAIL:
            return f"{base} (mailto:{self.ARXIV_CONTACT_EMAIL})"
        return base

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

    @property
    def chat_base_url(self) -> str:
        """Chat's own endpoint. Falls back to the secondary (NVIDIA) provider
        so the feature works without a real second .env rewrite — the key is
        already there and this endpoint was latency-verified for chat."""
        return (self.CHAT_BASE_URL or self.LLM_SECONDARY_BASE_URL or "").rstrip("/")

    @property
    def chat_api_key(self) -> str | None:
        return self.CHAT_API_KEY or self.LLM_SECONDARY_API_KEY

    @property
    def chat_model_chain(self) -> list[str]:
        """Primary + fallbacks, deduplicated, in configured order."""
        chain: list[str] = []
        for raw in [self.CHAT_MODEL, *self.CHAT_FALLBACK_MODELS.split(",")]:
            model = raw.strip()
            if model and model not in chain:
                chain.append(model)
        return chain


settings = Settings()
