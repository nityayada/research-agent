const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "/api";

/** "paper" = the query named one paper exactly; "field" = topic landscape. */
export type RunMode = "paper" | "field";

/**
 * Corpus profile that sizes a field run: quick = 5 final / 7 parse (the
 * cost-efficient default), standard = 8 / 12. Carried on a job so the reader
 * knows how many papers the run was aiming for.
 */
export type CorpusProfile = "quick" | "standard";

/** The paper an exact-title query resolved to, when it did. */
export interface ExactMatch {
  paper_id: string | null;
  title: string | null;
  pdf_url: string | null;
  published: string;
}

export interface JobCreated {
  research_id: string;
  status: string;
  cached?: boolean;
  warning?: string | null;
  run_mode?: RunMode | null;
  profile?: CorpusProfile | null;
  exact_match?: ExactMatch | null;
}

/**
 * A run's free-form metadata bag.
 *
 * Values include nested maps, not just scalars: `stage_ms`, `stage_count`, and
 * `stage_ms_by_paper` are all objects keyed by stage (the last keyed again by
 * paper id). The type allows records so callers can read those without
 * asserting. `timing_unattributed` is a boolean flag set when a timing was
 * recorded with no run bound, which indicates a wiring bug rather than a
 * measurement.
 */
export type RunMetadata = Record<
  string,
  number | string | string[] | boolean | null | undefined | Record<string, number>
>;

export interface JobStatus {
  research_id: string;
  topic: string;
  status: "queued" | "running" | "completed" | "failed";
  stage: string;
  progress: number;
  error: string | null;
  errors: string[];
  run_metadata: RunMetadata;
  run_mode?: RunMode | null;
  profile?: CorpusProfile | null;
  exact_match?: ExactMatch | null;
  /**
   * Seconds this run has spent with at least one call blocked on the provider's
   * token budget (union of wait intervals — wall-clock-shaped, comparable to
   * the run's own duration).
   *
   * Separate from `run_metadata.llm_degraded` on purpose: a minute-level
   * throttle is transient and the run is healthy, so showing it as degraded
   * would report a working run as broken. The UI shows this as "waiting on the
   * provider", not as a failure.
   */
  llm_wait_s?: number;
}

export interface KeyPaper {
  paper_id: string;
  title: string;
  year: number | null;
  role: string | null;
  why_it_matters: string | null;
}

export interface Theme {
  theme: string;
  description: string;
  papers: string[];
  concepts: string[];
}

export interface TimelineEntry {
  year: number | null;
  paper_id: string;
  title: string;
  role: string | null;
  research_area: string[];
  milestone: string;
}

/**
 * Why a relationship is asserted. A relationship between two papers is the
 * easiest claim in the pipeline to invent -- the pair is always plausible and
 * neither paper has to say so -- so the basis is what distinguishes a documented
 * link from a guess. `inferred` edges are visible but must not read as history.
 */
export type RelationshipBasis = "stated" | "quoted" | "inferred";

export interface Relationship {
  source: string;
  relation: string;
  target: string;
  /** Recomputed server-side from the basis, never taken from the model. */
  confidence: number;
  evidence: EvidenceItem[];
  basis: RelationshipBasis;
  source_year: number | null;
  target_year: number | null;
}

export interface ReadingStep {
  paper_id: string;
  title: string;
  reason_to_read: string;
  prerequisite: string[];
  what_to_learn: string;
}

export interface Landscape {
  topic: string;
  overview: string;
  topic_overview?: string;
  key_papers: KeyPaper[];
  themes: Theme[];
  evolution: string;
  timeline: TimelineEntry[];
  relationships: Relationship[];
  reading_path: ReadingStep[];
  current_directions: { paper_id: string; title: string; key_idea: string }[];
  sources: { paper_id: string; title: string; year: number | null }[];
}

export interface SelectionSignals {
  semantic_relevance: number | null;
  keyword_relevance: number | null;
  citation_relevance: number | null;
  recency: number | null;
  diversity: boolean;
}

export interface SelectionReason {
  primary: string;
  topic_relevance: string | null;
  research_role: string | null;
  note: string | null;
}

export interface ArchitectureComponent {
  name: string;
  typology: string;
  role: string;
  description: string;
  quote?: string | null;
  section?: string | null;
  page?: number | null;
}

export type ArchitectureTypology =
  | "encoder"
  | "decoder"
  | "attention"
  | "feedforward"
  | "embedding"
  | "normalization"
  | "pooling"
  | "positional_encoding"
  | "convolution"
  | "recurrent"
  | "mixture_of_experts"
  | "other";

/**
 * How well a claim is grounded. Deliberately separate from `source_type`:
 * *what* a claim was read from is not *how strongly* it is supported, so a
 * block read from a figure can be `component_verified` while every edge around
 * it is `unknown`.
 */
export type VerificationStatus =
  | "component_verified"
  | "text_supported"
  | "inferred"
  | "unknown";

/** Where the supporting span was read from. */
export type EvidenceSourceType =
  | "full_text"
  | "figure_ocr"
  | "caption"
  | "table"
  | "citation"
  | "metadata"
  | "inferred";

/**
 * One claim plus the span that supports it. `source_type` and `figure_id` are
 * what let the UI be honest about *where* a claim came from: a claim read off a
 * diagram is not backed by paper prose, and the view needs to say so rather than
 * presenting both identically. `figure_id` is always set for `figure_ocr` and
 * `caption` claims and null otherwise.
 */
export interface EvidenceItem {
  claim: string;
  section?: string | null;
  page?: number | null;
  chunk_id?: string | null;
  quote?: string | null;
  source_type: EvidenceSourceType;
  figure_id: string | null;
}

/** The closed relationship vocabulary the backend allows on an edge. */
export type ArchitectureRelationship =
  | "data_flow"
  | "contains"
  | "residual"
  | "stacked"
  | "parallel"
  | "attends"
  | "other";

export type VerificationSource =
  | "paper_text"
  | "figure_text_layer"
  | "figure_ocr"
  | "figure_vision"
  | "caption";

export interface ArchitectureNode {
  id: string;
  name: string;
  typology: ArchitectureTypology;
  group: string | null;
  role: string;
  description: string;
  repeat_count: number | null;
  source_type: EvidenceSourceType;
  verification_status: VerificationStatus;
  // Which stored source actually held this label. null when the node did not
  // verify, or when it was stored before provenance was recorded. A node whose
  // source is "figure_vision" was confirmed by the model that produced the
  // label, so its status alone cannot rule out a misread.
  verified_via: VerificationSource | null;
  quote: string | null;
  section: string | null;
  page: number | null;
  chunk_id: string | null;
  figure_id: string | null;
}

export interface ArchitectureEdge {
  id: string;
  source: string;
  target: string;
  relationship: ArchitectureRelationship;
  source_type: EvidenceSourceType;
  verification_status: VerificationStatus;
  quote: string | null;
  section: string | null;
  page: number | null;
  chunk_id: string | null;
  evidence_refs: string[];
}

export interface ArchitectureGraph {
  type: string;
  nodes: ArchitectureNode[];
  edges: ArchitectureEdge[];
  groups: string[];
  /** True when nodes exist but the topology is incomplete or unverified. */
  partial: boolean;
  notes: string[];
}

export interface PaperFigure {
  figure_key: string;
  figure_number: number | null;
  page: number;
  caption: string;
  source_kind: string;
  has_ocr: boolean;
  ocr_status: string;
  /** An OCR failure is surfaced rather than hidden: a figure with no labels
   * looks identical to a paper that has no figure at all. */
  ocr_error: string | null;
  ocr_text: string;
}

export interface PaperInsight {
  paper_id: string;
  title: string;
  year: number | null;
  problem: string;
  research_question: string;
  key_idea: string;
  method: string;
  architecture: string;
  architecture_components: ArchitectureComponent[];
  /** Null, not empty, when the paper yielded too little to graph. */
  architecture_graph: ArchitectureGraph | null;
  /**
   * Nodes confirmed only by a vision model's reading of a crop. They hold up,
   * but nothing independent corroborates them, so they are the claims worth a
   * human glance. Empty when the paper has none.
   */
  vision_only_nodes: string[];
  datasets: string[];
  baselines: string[];
  metrics: string[];
  results: string[];
  main_contribution: string[];
  limitations: string[];
  assumptions: string[];
  // Future work the authors state. Empty means the paper states none — it is
  // never a prediction, and the UI must not render it as an open problem.
  future_work: string[];
  research_area: string[];
  related_concepts: string[];
  paper_role: string | null;
  evidence: EvidenceItem[];
  combined_score: number | null;
  llm_relevance: number | null;
  llm_reason: string | null;
  is_metadata_only?: boolean;
  why_selected?: string | null;
  selection_reason?: SelectionReason | null;
  selection_signals?: SelectionSignals | null;
  model?: string | null;
  provider?: string | null;
  source_scope?: string | null;
}

export interface InsightsResponse {
  insights: PaperInsight[];
}

export interface PaperRecord {
  paper_id: string;
  title: string;
  authors: string[];
  abstract: string;
  published_date: string | null;
  categories: string[];
  arxiv_url: string | null;
  pdf_url: string | null;
  citation_count: number | null;
  is_canonical: boolean;
  combined_score: number | null;
  llm_relevance: number | null;
  selection_reason?: SelectionReason | null;
  selection_signals?: SelectionSignals | null;
}

export interface PapersResponse {
  papers: PaperRecord[];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      cache: "no-store",
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch (err) {
    // The fetch itself never completed, so no status exists to report. Name the
    // likely cause instead of leaving a bare "Failed to fetch" that reads like
    // a crash.
    const reason = err instanceof Error ? err.message : String(err);
    throw new ApiUnreachableError(path, reason);
  }
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`API ${res.status} ${path}: ${detail}`);
  }
  return (await res.json()) as T;
}

export type RequestedMode = "auto" | "paper" | "field";

/**
 * Thrown when the request never got a verdict from the API: the dev proxy gave
 * up on a slow call and reset the socket.
 *
 * Distinct from an `API 5xx` because the diagnosis is completely different. A
 * reset socket means the API is up and something took too long — not "restart the
 * backend" — and showing the generic error sent users looking for a crash that
 * did not happen.
 */
export class ApiUnreachableError extends Error {
  readonly path: string;
  constructor(path: string, cause?: string) {
    super(cause ? `No response from the API at ${path} (${cause})` : `No response from the API at ${path}`);
    this.name = "ApiUnreachableError";
    this.path = path;
  }
}

export function submitTopic(
  topic: string,
  mode: RequestedMode = "auto",
  profile?: CorpusProfile,
): Promise<JobCreated> {
  return request<JobCreated>("/research", {
    method: "POST",
    body: JSON.stringify({ topic, mode, profile }),
  });
}

export function getStatus(researchId: string): Promise<JobStatus> {
  return request<JobStatus>(`/research/${researchId}`);
}

export function getLandscape(researchId: string): Promise<Landscape> {
  return request<Landscape>(`/research/${researchId}/landscape`);
}

export function getInsights(researchId: string): Promise<InsightsResponse> {
  return request<InsightsResponse>(`/research/${researchId}/insights`);
}

export interface FiguresResponse {
  paper_id: string;
  figures: PaperFigure[];
}

/**
 * Figure metadata and OCR text for one paper. No figure images: none are
 * stored, so this endpoint is the only way a client can see a figure, and it
 * deliberately cannot return pixels.
 */
export function getFigures(researchId: string, paperId: string): Promise<FiguresResponse> {
  return request<FiguresResponse>(`/research/${researchId}/papers/${paperId}/figures`);
}

export function getPapers(researchId: string): Promise<PapersResponse> {
  return request<PapersResponse>(`/research/${researchId}/papers`);
}

export type ChatState = "answered" | "out_of_scope" | "not_in_papers" | "unavailable";

export interface ChatCitation {
  index: number;
  chunk_id: string;
  paper_id: string;
  title: string;
  section?: string | null;
  page?: number | null;
  quote?: string | null;
}

export interface ChatTurn {
  question: string;
  answer: string;
}

export interface ChatResponse {
  state: ChatState;
  answer: string;
  citations: ChatCitation[];
  retrieved_chunk_ids: string[];
  reason?: string | null;
  warnings: string[];
}

export function postChat(
  researchId: string,
  question: string,
  history: ChatTurn[] = []
): Promise<ChatResponse> {
  return request<ChatResponse>(`/research/${researchId}/chat`, {
    method: "POST",
    body: JSON.stringify({ question, history }),
  });
}
