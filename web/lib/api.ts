const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "/api";

export interface JobCreated {
  research_id: string;
  status: string;
  cached?: boolean;
  warning?: string | null;
}

export interface JobStatus {
  research_id: string;
  topic: string;
  status: "queued" | "running" | "completed" | "failed";
  stage: string;
  progress: number;
  error: string | null;
  errors: string[];
  run_metadata: Record<string, number | string | string[] | boolean>;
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

export interface Relationship {
  source: string;
  relation: string;
  target: string;
  confidence: number;
  evidence: { claim: string }[];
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
  key_papers: KeyPaper[];
  themes: Theme[];
  evolution: string;
  timeline: TimelineEntry[];
  relationships: Relationship[];
  reading_path: ReadingStep[];
  current_directions: { paper_id: string; title: string; key_idea: string }[];
  sources: { paper_id: string; title: string; year: number | null }[];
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
  datasets: string[];
  baselines: string[];
  metrics: string[];
  results: string[];
  main_contribution: string[];
  limitations: string[];
  assumptions: string[];
  research_area: string[];
  related_concepts: string[];
  paper_role: string | null;
  evidence: { claim: string; section?: string | null; page?: number | null }[];
  combined_score: number | null;
  llm_relevance: number | null;
  llm_reason: string | null;
  is_metadata_only?: boolean;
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
}

export interface PapersResponse {
  papers: PaperRecord[];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    cache: "no-store",
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    const detail = await res.text().catch(() => res.statusText);
    throw new Error(`API ${res.status} ${path}: ${detail}`);
  }
  return (await res.json()) as T;
}

export function submitTopic(topic: string): Promise<JobCreated> {
  return request<JobCreated>("/research", {
    method: "POST",
    body: JSON.stringify({ topic }),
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

export function getPapers(researchId: string): Promise<PapersResponse> {
  return request<PapersResponse>(`/research/${researchId}/papers`);
}
