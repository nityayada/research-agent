from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

# Explicit sentinel for honestly-absent information. The pipeline must emit
# this instead of inventing content — and must never render it as a blank or
# a fake conclusion.
NOT_REPORTED = "Not explicitly reported in the paper."


class PaperRole(str, Enum):
    FOUNDATIONAL = "foundational"
    CORE_METHOD = "core_method"
    MAJOR_IMPROVEMENT = "major_improvement"
    SURVEY = "survey"
    EVALUATION = "evaluation"
    APPLICATION = "application"
    RECENT_DIRECTION = "recent_direction"


class ArchitectureTypology(str, Enum):
    """Closed typology for structured architecture components.

    A component's typology is only ever reported when the extractor assigned a
    member of this enum; anything else (or an absent name) is dropped/coerced
    to OTHER rather than surfaced as a made-up type.
    """

    ENCODER = "encoder"
    DECODER = "decoder"
    ATTENTION = "attention"
    FEEDFORWARD = "feedforward"
    EMBEDDING = "embedding"
    NORMALIZATION = "normalization"
    POOLING = "pooling"
    POSITIONAL_ENCODING = "positional_encoding"
    CONVOLUTION = "convolution"
    RECURRENT = "recurrent"
    MIXTURE_OF_EXPERTS = "mixture_of_experts"
    OTHER = "other"


# Display labels for the structured architecture typology vocabulary.
TYPOLOGY_LABELS: dict[ArchitectureTypology, str] = {
    ArchitectureTypology.ENCODER: "Encoder",
    ArchitectureTypology.DECODER: "Decoder",
    ArchitectureTypology.ATTENTION: "Attention",
    ArchitectureTypology.FEEDFORWARD: "Feed-forward",
    ArchitectureTypology.EMBEDDING: "Embedding",
    ArchitectureTypology.NORMALIZATION: "Normalization",
    ArchitectureTypology.POOLING: "Pooling",
    ArchitectureTypology.POSITIONAL_ENCODING: "Positional encoding",
    ArchitectureTypology.CONVOLUTION: "Convolution",
    ArchitectureTypology.RECURRENT: "Recurrent",
    ArchitectureTypology.MIXTURE_OF_EXPERTS: "Mixture of experts",
    ArchitectureTypology.OTHER: "Other",
}


# Display labels for the supported paper-role vocabulary. A role is only ever
# reported when the LLM reranker assigned a member of this enum — anything
# else is never surfaced as a research_role.
ROLE_LABELS: dict[PaperRole, str] = {
    PaperRole.FOUNDATIONAL: "Foundational",
    PaperRole.CORE_METHOD: "Methodological",
    PaperRole.MAJOR_IMPROVEMENT: "Recent development",
    PaperRole.SURVEY: "Survey / overview",
    PaperRole.EVALUATION: "Benchmark / evaluation",
    PaperRole.APPLICATION: "Application",
    PaperRole.RECENT_DIRECTION: "Recent development",
}


class PaperAnalysisStatus(str, Enum):
    """Per-paper lifecycle: discovery -> selection -> extraction -> analysis.

    ANALYSIS_DEGRADED is the honest state for a paper whose full-text analysis
    could not run because the LLM provider exhausted its quota — it is not a
    success and it is not a generic failure: the cause is known and retryable.
    """

    DISCOVERED = "discovered"
    SELECTED = "selected"
    PDF_EXTRACTED = "pdf_extracted"
    ANALYSIS_PENDING = "analysis_pending"
    ANALYZING = "analyzing"
    ANALYSIS_COMPLETE = "analysis_complete"
    ANALYSIS_DEGRADED = "analysis_degraded"
    ANALYSIS_FAILED = "analysis_failed"


class SelectionSignals(BaseModel):
    """Selection signals measured from the actual rank/select data — never
    LLM-invented. Each value is the real signal that fed ranking/selection, or
    None when that signal was unavailable. diversity marks a paper that won its
    slot through the theme-anchored diversity pass rather than raw score."""

    semantic_relevance: float | None = None
    keyword_relevance: float | None = None
    citation_relevance: float | None = None
    recency: float | None = None
    diversity: bool = False


class SelectionReason(BaseModel):
    """Grounds WHY a paper made the final set: the dominant force (primary)
    plus the measured relevance and the assigned research role. research_role
    is set only when the reranker actually assigned a supported role."""

    # One of: canonical_milestone, topic_relevance, citation_relevance,
    # recent_development, research_role, diversity, top_relevance.
    primary: str = ""
    topic_relevance: str | None = None
    research_role: str | None = None
    note: str | None = None


class LandscapeMode(str, Enum):
    """What the user asked to be explained, fixed once at submit time.

    Decided in the API from the raw query, never re-guessed downstream: an
    exact title match means SINGLE_PAPER, anything else TOPIC. The mode changes
    the corpus size, the narrative rules, and whether a claim may be presented
    as generally true, so it has to be stable for the whole run.
    """

    # One named paper. Explained on its own terms; no cross-paper synthesis.
    SINGLE_PAPER = "single_paper"
    # A field or question, answered only from the papers actually retrieved.
    TOPIC = "topic"


class CorpusTier(str, Enum):
    """How much a claim can be grounded, given how many papers survived.

    This is a fact about the corpus, not an opinion about it: the same field
    query yields different tiers run to run, and the narrative has to admit the
    difference. A tier never licenses a completeness claim -- no retrieval
    sample is the field.
    """

    # Exactly one paper. Nothing can be corroborated, so nothing may be
    # generalized and the answer must be explicitly scoped to that paper.
    SOLE_SOURCE = "sole_source"
    # 2-3 papers. Cross-paper agreement is possible but thin, so synthesis has
    # to name the papers it compares rather than speak for a field.
    THIN = "thin"
    # 4+ papers. Enough to compare several at once, still a retrieved sample.
    SYNTHESIZABLE = "synthesizable"


class CorpusPaper(BaseModel):
    """One paper in the final corpus, as the landscape stage sees it.

    Carries the date and area because both are load-bearing for synthesis:
    relationships need a "since" year, and theme coverage needs to know which
    parts of the topic the sample actually touched.
    """

    paper_id: str
    title: str
    published_date: str | None = None
    year: int | None = None
    research_area: list[str] = []
    is_canonical: bool = False


class CorpusContext(BaseModel):
    """The resolved corpus, built once by select and read by every later stage.

    The point is that the prompt, the validator, and the renderer all describe
    the same corpus from one object. Previously the landscape prompt was handed
    a bare topic string and nothing else, so it filled the gap with whatever it
    already knew about the field.
    """

    mode: LandscapeMode
    tier: CorpusTier
    # What the run asked for, before failures shrank the set.
    parse_pool_size: int = 0
    final_target: int = 0
    # What actually survived extraction. Never larger than final_target.
    corpus_size: int = 0
    papers: list[CorpusPaper] = []
    # Areas present in the sample, for theme-coverage claims.
    covered_areas: list[str] = []

    def ids(self) -> list[str]:
        return [p.paper_id for p in self.papers]

    def supports_synthesis(self) -> bool:
        """Whether any cross-paper claim is possible at all. A sole source can
        only ever carry direct evidence, so claim validation consults this
        instead of assuming a multi-paper corpus.

        Checks ``corpus_size`` as well as ``tier``: this is a safety gate, and a
        hand-built or migrated context can carry a tier that disagrees with the
        count it was given. The count is the fact; the label is a summary of it.
        """
        return self.tier is not CorpusTier.SOLE_SOURCE and self.corpus_size > 1

    def scope_statement(self) -> str:
        """One sentence describing what this answer is based on.

        Required in both modes and never optional: in SINGLE_PAPER it scopes
        the answer to the named paper, in TOPIC it states the sample size so a
        handful of papers is not read as the field.
        """
        if self.mode is LandscapeMode.SINGLE_PAPER:
            name = self.papers[0].title if self.papers else "the selected paper"
            return f"Based on a single paper: {name}."
        areas = ", ".join(self.covered_areas[:4])
        scope = f" covering {areas}" if areas else ""
        return (
            f"Based on {self.corpus_size} retrieved paper"
            f"{'s' if self.corpus_size != 1 else ''}{scope}. "
            "This is a sample of the literature, not an exhaustive survey."
        )


class RunStatus(str, Enum):
    """Overall run truth (reported in run_metadata, never implied by `completed`)."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


class FailureCategory(str, Enum):
    """Shared LLM-failure taxonomy (router, storage, API, UI all use this)."""

    QUOTA_EXHAUSTED = "quota_exhausted"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    INVALID_RESPONSE = "invalid_response"
    MALFORMED_JSON = "malformed_json"
    CONTEXT_LENGTH = "context_length"
    AUTH_OR_CONFIG = "auth_or_config"
    RETIRED_MODEL = "retired_model"
    UNKNOWN = "unknown"


class PaperMetadata(BaseModel):
    model_config = {"from_attributes": True}

    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    published_date: str | None = None
    updated_date: str | None = None
    categories: list[str] = Field(default_factory=list)
    arxiv_url: str | None = None
    pdf_url: str | None = None
    citation_count: int | None = None
    is_canonical: bool = False
    bm25_score: float | None = None
    semantic_score: float | None = None
    combined_score: float | None = None
    llm_relevance: float | None = None
    llm_role: PaperRole | None = None
    llm_reason: str | None = None
    fetched_at: datetime | None = None
    selection_reason: SelectionReason | None = None
    selection_signals: SelectionSignals | None = None


class EvidenceSourceType(str, Enum):
    """Where a claim's supporting span was read from.

    The distinction is load-bearing: a label inside a diagram is genuinely not
    in the PDF text layer, so scoring it ``mismatched`` would report a true
    claim as fabricated — while a *connection* between two such labels is not
    established by either source and must stay unverified.
    """

    # Verbatim from the extracted PDF text layer (page_texts / full_text).
    FULL_TEXT = "full_text"
    # Read from a stored figure's OCR text (raster diagram label).
    FIGURE_OCR = "figure_ocr"
    # Read from a figure/table caption line captured during parsing.
    CAPTION = "caption"
    # Read from a parsed table's own cells or header line.
    TABLE = "table"
    # Backed by a citation/reference span in the paper.
    CITATION = "citation"
    # Backed by paper metadata (title, authors, date) rather than its prose.
    METADATA = "metadata"
    # No supporting span — the relationship is a structural guess.
    INFERRED = "inferred"


class Evidence(BaseModel):
    claim: str
    source_paper_id: str | None = None
    page: int | None = None
    section: str | None = None
    paragraph_id: str | None = None
    # Traceability into the stored extraction: which chunk the claim came from
    # and the verbatim source span. An item whose quote does not verify
    # verbatim against the supplied text is dropped, never stored.
    chunk_id: str | None = None
    quote: str | None = None
    # Where this claim's supporting span was read. Defaults to the text layer,
    # the only surface that must pass verbatim quote matching; a figure-backed
    # claim is verified against the stored figure instead, so declaring one
    # cannot be used to dodge a text check it would have failed.
    source_type: EvidenceSourceType = EvidenceSourceType.FULL_TEXT
    # Required when source_type is a figure/caption type, so the claim names
    # which stored figure to check rather than "some figure somewhere".
    figure_id: str | None = None


class VerificationStatus(str, Enum):
    """How well a node or edge is actually grounded.

    Kept separate from :class:`EvidenceSourceType` on purpose: *what* a claim
    was read from is not the same as *how strongly* it is supported. A node can
    be component-verified from OCR while every edge around it is unknown.
    """

    # The component's existence/label is confirmed in a stored source.
    COMPONENT_VERIFIED = "component_verified"
    # Direction/connection is stated in the paper text.
    TEXT_SUPPORTED = "text_supported"
    # Structurally plausible but not stated anywhere in the sources.
    INFERRED = "inferred"
    # The paper does not establish this relationship.
    UNKNOWN = "unknown"


class VerificationSource(str, Enum):
    """Which stored source actually contained a node's label.

    ``VerificationStatus`` answers "is this grounded?" and this answers "by
    what?". The distinction is not cosmetic. ``vision_text`` is one of the
    texts a figure-sourced node is checked against, so a vision read makes a
    node ``component_verified`` and the label is then verified against the very
    output that produced it. That is circular, and it means the status alone
    cannot distinguish a correct diagram read from a hallucinated one.

    Recording the source makes the circular cases nameable: a node supported by
    ``figure_vision`` alone is the set worth inspecting by hand, because it is
    the only evidence class where a wrong label confirms itself. This is
    computed from stored rows, never taken from the model — the node schema the
    extractor is given does not include this field.
    """

    # The label appears verbatim in the paper's own text.
    PAPER_TEXT = "paper_text"
    # The PDF's text layer already contained the label (vector diagrams), so
    # this was never an OCR or vision question.
    FIGURE_TEXT_LAYER = "figure_text_layer"
    # Tesseract read the label off the raster.
    FIGURE_OCR = "figure_ocr"
    # A vision model read the label off the crop. The only self-confirming
    # source, and therefore the only one worth flagging for review.
    FIGURE_VISION = "figure_vision"
    # The paper's own caption words the label.
    CAPTION = "caption"


class ArchitectureRelationship(str, Enum):
    """The kind of connection an edge asserts.

    A closed vocabulary keeps the frontend from having to colour and label
    edges by string matching, and keeps a hallucinated relationship from being
    stored verbatim. ``DATA_FLOW`` and ``CONTAINS`` are the two that paper prose
    usually states outright; ``STACKED`` and ``PARALLEL`` are the ones most
    often inferred from a diagram, which is why they are named explicitly
    instead of being lumped into ``OTHER``.
    """

    DATA_FLOW = "data_flow"
    CONTAINS = "contains"
    RESIDUAL = "residual"
    STACKED = "stacked"
    PARALLEL = "parallel"
    ATTENDS = "attends"
    OTHER = "other"


class ArchitectureNode(BaseModel):
    """One component in the architecture graph.

    Node existence can be verified from a figure (OCR/caption) because that
    only claims "a block with this label is drawn here" — the weakest possible
    claim, and one OCR alone can honestly support.
    """

    id: str
    name: str = ""
    typology: ArchitectureTypology = ArchitectureTypology.OTHER
    # Subsystem this node sits in ("encoder", "decoder", "backbone"), used for
    # group rendering. Not a claim about structure by itself.
    group: str | None = None
    role: str = ""
    description: str = ""
    # N-layer style repeat count when the paper states it ("stack of N = 6").
    repeat_count: int | None = None
    source_type: EvidenceSourceType = EvidenceSourceType.FULL_TEXT
    verification_status: VerificationStatus = VerificationStatus.UNKNOWN
    # Which stored source contained this label, resolved after the fact from
    # the figure rows. None means the node did not verify, which is deliberately
    # distinct from verifying against something unremarkable.
    verified_via: VerificationSource | None = None
    quote: str | None = None
    section: str | None = None
    page: int | None = None
    chunk_id: str | None = None
    # The stored paper_figures row this node was read from, when figure-derived.
    figure_id: str | None = None


class ArchitectureEdge(BaseModel):
    """A directed relationship between two nodes.

    An edge is the thing OCR cannot establish: two labels appearing in the same
    diagram says nothing about their order, direction, or membership.
    Verification is therefore independent of the endpoints' own verification.
    """

    id: str = ""
    source: str
    target: str
    relationship: ArchitectureRelationship = ArchitectureRelationship.DATA_FLOW
    source_type: EvidenceSourceType = EvidenceSourceType.FULL_TEXT
    verification_status: VerificationStatus = VerificationStatus.UNKNOWN
    quote: str | None = None
    section: str | None = None
    page: int | None = None
    chunk_id: str | None = None
    # Verbatim spans that support this specific connection, when the paper
    # states it. An edge with no quote can never be text_supported.
    evidence_refs: list[str] = Field(default_factory=list)


class ArchitectureGraph(BaseModel):
    """Structured architecture: components plus their directed connections.

    Separate from the prose ``architecture`` string, which stays the fallback
    for papers with too little information to graph. ``partial`` tells the
    frontend to label the diagram as a partial reconstruction rather than
    implying the figure was fully reproduced.
    """

    type: str = "unknown"
    nodes: list[ArchitectureNode] = Field(default_factory=list)
    edges: list[ArchitectureEdge] = Field(default_factory=list)
    # Subsystem names in draw order; "encoder"/"decoder" are conventions the
    # model picks from the paper's own wording, not hardcoded Transformer parts.
    groups: list[str] = Field(default_factory=list)
    # True when nodes exist but topology is incomplete or unverified.
    partial: bool = True
    notes: list[str] = Field(default_factory=list)


class ArchitectureComponent(BaseModel):
    """One structured piece of a paper's architecture, with verbatim evidence.

    ``name``/``typology``/``role`` are the claim; ``quote`` is the verbatim
    span that supports it (validated against the source text like any other
    evidence — an unverifiable span is never stored). ``section``/``page``
    point the reader at where to check it in the paper.

    ``chunk_id`` closes a prompt/schema mismatch: the extraction prompt has
    always asked for a component's source chunk, but the JSON schema and this
    model had no field for it, so the value was silently discarded.
    """

    name: str = ""
    typology: ArchitectureTypology = ArchitectureTypology.OTHER
    role: str = ""
    description: str = ""
    quote: str | None = None
    section: str | None = None
    page: int | None = None
    # Which stored chunk this component was read from. Dropped when the value
    # doesn't match a real chunk, so provenance can never be invented.
    chunk_id: str | None = None
    # Set when the component's label came from a figure rather than text.
    source_type: EvidenceSourceType = EvidenceSourceType.FULL_TEXT
    figure_id: str | None = None


class PaperInsight(BaseModel):
    paper_id: str
    title: str
    year: int | None = None
    problem: str = ""
    research_question: str = ""
    key_idea: str = ""
    method: str = ""
    architecture: str = ""
    architecture_components: list[ArchitectureComponent] = Field(default_factory=list)
    # None until a paper yields at least one usable node; the prose
    # "architecture" string remains the honest fallback otherwise.
    architecture_graph: ArchitectureGraph | None = None
    datasets: list[str] = Field(default_factory=list)
    baselines: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    results: list[str] = Field(default_factory=list)
    main_contribution: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    # Future work the AUTHORS state, verbatim in intent. Deliberately optional:
    # most papers state none, and an empty list is the honest answer, whereas
    # making it required would push the model to invent a "future work" bullet
    # for every paper. Landscape synthesis prefers this over any prediction
    # (see synthesis/claims.py) — an absent list means "not stated", never
    # "none exist".
    future_work: list[str] = Field(default_factory=list)
    research_area: list[str] = Field(default_factory=list)
    related_concepts: list[str] = Field(default_factory=list)
    paper_role: PaperRole | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    is_metadata_only: bool = False
    # --- analysis state & provenance (honest status, never implied) ---
    status: PaperAnalysisStatus = PaperAnalysisStatus.ANALYSIS_COMPLETE
    source_scope: Literal["full_text", "abstract_only"] = "full_text"
    model: str | None = None
    provider: str | None = None
    analyzed_at: str | None = None
    schema_version: str | None = None
    prompt_version: str | None = None
    analysis_error: str | None = None
    analysis_fail_category: str | None = None
    # Evidence grouped by the insight field it supports ("method",
    # "results", ...); derived from each item's field tag. The flat
    # `evidence` list is kept for backward compatibility.
    field_evidence: dict[str, list[Evidence]] = Field(default_factory=dict)
    # What they measured and what it showed, in prose (the flat
    # datasets/baselines/metrics lists are the itemized counterpart).
    evaluation_summary: str = ""
    # Labelled abstract-derived fallback shown only when full-text analysis
    # failed. Excluded from completeness math and theme input by contract.
    abstract_only_summary: str = ""
    # Why the paper made the final set, grounded in the actual rank/select
    # forces (see SelectionReason/SelectionSignals) — never the LLM's opinion.
    why_selected: str | None = None
    selection_reason: SelectionReason | None = None
    selection_signals: SelectionSignals | None = None


class ResearchTheme(BaseModel):
    theme: str
    description: str = ""
    papers: list[str] = Field(default_factory=list)
    concepts: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class RelationshipBasis(str, Enum):
    """Why a relationship is being asserted, and therefore how much it counts.

    A relationship between two papers is the easiest thing in this pipeline to
    invent: the pair is always plausible and nothing in the papers' own text has
    to say so. The basis records what actually supports it, so the UI can
    distinguish a cited link from a guess instead of rendering both as fact.
    """

    # One paper's text explicitly names the other as prior work it extends,
    # builds on, or compares against. The strongest basis available here.
    STATED = "stated"
    # Supported by a span that occurs verbatim in the cited paper's own
    # extracted fields.
    QUOTED = "quoted"
    # The model's judgment, with no supporting span found in either paper.
    # Kept rather than dropped so the graph still shows the shape of the field,
    # but never presented as established.
    INFERRED = "inferred"


class Relationship(BaseModel):
    source: str
    relation: str
    target: str
    # Recomputed from the evidence actually found, not taken from the model: a
    # self-reported confidence is the one number here with nothing behind it.
    confidence: float = 0.0
    evidence: list[Evidence] = Field(default_factory=list)
    basis: RelationshipBasis = RelationshipBasis.INFERRED
    # Years come from the papers themselves so a relationship can be read as
    # temporal ("extends X, 2017") instead of undated.
    source_year: int | None = None
    target_year: int | None = None

    @property
    def is_grounded(self) -> bool:
        """True when a supporting span was found in a real paper. Inferred edges
        are visible but must not be read as established history."""
        return self.basis is not RelationshipBasis.INFERRED


class ClaimCategory(str, Enum):
    """What kind of statement a claim is, which decides what it needs to survive.

    The overview used to be one free-text LLM call, so a sentence the papers
    supported and a sentence the model supplied from memory were the same kind of
    object. Categorizing first means each kind can be held to a different bar,
    and two of them can be withheld entirely.
    """

    # A statement about one paper, traceable to that paper's own text.
    DIRECT_EVIDENCE = "direct_evidence"
    # A statement that only holds because two or more papers agree or differ.
    # Meaningless with a single source, so it is refused there.
    SYNTHESIS = "synthesis"
    # Context the corpus does not establish, e.g. why the area matters.
    # Suppressed by default: it is the category most likely to be filled in
    # from the model's own knowledge of the field.
    BACKGROUND = "background"
    # Forward-looking guesses. Excluded from the landscape entirely unless a
    # caller explicitly asks, because a projection stated as a finding is the
    # hardest kind of sentence to notice and the easiest to get wrong.
    SPECULATION = "speculation"


class ClaimAnchor(BaseModel):
    """One paper, and the field of it, that a claim rests on.

    Anchors are what make a claim checkable: ``paper_id`` must be in the corpus
    and ``field`` must be a field the extraction actually produced, so a claim
    cannot cite a paper that is not in the run or a part of it that was never
    read. ``quote``, when given, must occur verbatim in that field.
    """

    paper_id: str
    # One of the insight's own populated fields (key_idea, method, ...).
    field: str = ""
    quote: str | None = None


class ClaimUnit(BaseModel):
    """A single statement plus everything needed to check it.

    The text is still written by the model; what changed is that it cannot be
    emitted on its own. A claim without resolvable anchors is dropped, so the
    renderer has nothing to turn into prose that was not anchored to a paper.
    """

    claim: str
    category: ClaimCategory
    anchors: list[ClaimAnchor] = Field(default_factory=list)
    # Free-text label for grouping in the UI, e.g. "method", "open problem".
    aspect: str | None = None
    # What to do with a valid claim the renderer could not place.
    dropped_reason: str | None = None

    def paper_ids(self) -> list[str]:
        seen: list[str] = []
        for anchor in self.anchors:
            if anchor.paper_id not in seen:
                seen.append(anchor.paper_id)
        return seen


class OverviewAudit(BaseModel):
    """Result of checking rendered prose against the rules the renderer follows.

    Exists because the renderer is deterministic and therefore *should* be
    clean; a non-clean audit means a bug in the renderer, not bad luck from a
    model. It is recorded rather than raised so the run still completes and the
    reason is visible.
    """

    ok: bool = True
    violations: list[str] = Field(default_factory=list)
    # Claims that were valid but suppressed (background off, speculation off).
    suppressed: int = 0
    # Claims dropped for failing validation.
    rejected: int = 0
    # Claims that made it into the prose.
    rendered: int = 0


class ReadingStep(BaseModel):
    paper_id: str
    title: str
    reason_to_read: str = ""
    prerequisite: list[str] = Field(default_factory=list)
    what_to_learn: str = ""


class ResearchState(BaseModel):
    topic: str = ""
    expanded_queries: list[str] = Field(default_factory=list)
    candidate_papers: list[PaperMetadata] = Field(default_factory=list)
    ranked_papers: list[PaperMetadata] = Field(default_factory=list)
    selected_papers: list[PaperMetadata] = Field(default_factory=list)
    documents: list[dict] = Field(default_factory=list)
    paper_insights: list[PaperInsight] = Field(default_factory=list)
    themes: list[ResearchTheme] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    timeline: list[dict] = Field(default_factory=list)
    reading_path: list[ReadingStep] = Field(default_factory=list)
    research_landscape: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    run_id: str | None = None
    run_metadata: dict[str, Any] = Field(default_factory=dict)


class ChatState(str, Enum):
    """The honest outcome of one question against a completed run.

    ``answered`` is the only state that implies the model spoke. The other
    three are deterministic gates or failure states and must never read as a
    model answer.
    """

    ANSWERED = "answered"
    # Question is off-topic for the run's corpus (fails the paper-level gate).
    OUT_OF_SCOPE = "out_of_scope"
    # Question is on-topic but the selected papers carry no supporting text
    # (fails the chunk-level gate).
    NOT_IN_PAPERS = "not_in_papers"
    # Could not answer: provider failure, no corpus to retrieve from, or the
    # response failed validation. `reason` says which.
    UNAVAILABLE = "unavailable"


class ChatFailureReason(str, Enum):
    """Why a question landed on ``unavailable`` (or was refused by the API).

    Kept machine-readable so the UI can show the right message instead of
    guessing, and so an operator can tell a spent key from a dead model from an
    empty corpus.
    """

    RATE_LIMITED = "rate_limited"
    LLM_ERROR = "llm_error"
    INVALID_REQUEST = "invalid_request"
    NO_CORPUS = "no_corpus"
    INVALID_ANSWER = "invalid_answer"


class ChatCitation(BaseModel):
    """One validated evidence anchor for an answer sentence.

    Only the model supplies ``chunk_id`` (+ optional ``quote``); the paper
    metadata (title/section/page) is attached server-side from the retrieved
    record, never trusted from the model.
    """

    index: int
    chunk_id: str
    paper_id: str
    title: str = ""
    section: str | None = None
    page: int | None = None
    # A short span the model claims this sentence came from; must occur
    # verbatim in the cited chunk or the citation is dropped.
    quote: str | None = None


class ChatTurn(BaseModel):
    question: str
    answer: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    state: ChatState
    answer: str = ""
    citations: list[ChatCitation] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    reason: str | None = None
    warnings: list[str] = Field(default_factory=list)
