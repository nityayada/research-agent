"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import ArchitectureDiagram from "@/components/ArchitectureDiagram";
import ArchitectureGraphView from "@/components/ArchitectureGraphView";
import {
  getFigures,
  getInsights,
  getPapers,
  getStatus,
  type PaperFigure,
  type PaperInsight,
  type PaperRecord,
} from "@/lib/api";

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="rounded-xl border border-app-border bg-app-surface p-5">
      <h2 className="mb-3 text-xl font-semibold text-app-heading">{title}</h2>
      {children}
    </section>
  );
}

function ListBlock({ items, empty }: { items: string[]; empty?: string }) {
  if (!items || items.length === 0) return <p className="text-sm text-app-muted">{empty ?? "—"}</p>;
  return (
    <ul className="space-y-1 text-sm text-app-ink">
      {items.map((item, i) => (
        <li key={i} className="flex gap-2">
          <span className="text-app-muted">•</span>
          <span>{item}</span>
        </li>
      ))}
    </ul>
  );
}

function Badge({ children, tone = "soft" }: { children: React.ReactNode; tone?: "soft" | "accent" | "plain" }) {
  const tones = {
    soft: "bg-app-surface-2 text-app-ink",
    accent: "bg-app-accent-soft text-app-accent",
    plain: "bg-app-surface-2 text-app-muted",
  };
  return (
    <span className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs ${tones[tone]}`}>
      {children}
    </span>
  );
}

const ROLE_LABELS: Record<string, string> = {
  foundational: "Foundational",
  core_method: "Methodological",
  major_improvement: "Recent development",
  survey: "Survey / overview",
  evaluation: "Benchmark / evaluation",
  application: "Application",
  recent_direction: "Recent development",
};

const TYPOLOGY_LABELS: Record<string, string> = {
  encoder: "Encoder",
  decoder: "Decoder",
  attention: "Attention",
  feedforward: "Feed-forward",
  embedding: "Embedding",
  normalization: "Normalization",
  pooling: "Pooling",
  positional_encoding: "Positional encoding",
  convolution: "Convolution",
  recurrent: "Recurrent",
  mixture_of_experts: "Mixture of experts",
  other: "Other",
};

function ComponentsBlock({ components }: { components: PaperInsight["architecture_components"] }) {
  if (!components || components.length === 0) {
    return <p className="text-sm text-app-muted">No structured components extracted.</p>;
  }
  return (
    <ul className="mt-4 space-y-3">
      {components.map((c, i) => (
        <li key={i} className="rounded-lg border border-app-border bg-app-card p-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-semibold text-app-heading">{c.name}</span>
            <Badge tone="accent">{TYPOLOGY_LABELS[c.typology] ?? c.typology}</Badge>
            {c.role && <span className="text-xs text-app-muted">{c.role}</span>}
          </div>
          {c.description && <p className="mt-1 text-sm text-app-ink">{c.description}</p>}
          {(c.quote || c.section || c.page != null) && (
            <p className="mt-1.5 text-xs text-app-muted">
              {c.quote && <span className="italic text-app-ink">&ldquo;{c.quote}&rdquo;</span>}
              {c.quote && (c.section || c.page != null) ? "  ·  " : ""}
              {c.section}
              {c.section && c.page != null ? " · " : ""}
              {c.page != null ? `p.${c.page}` : ""}
            </p>
          )}
        </li>
      ))}
    </ul>
  );
}

const REASON_LABELS: Record<string, string> = {
  canonical_milestone: "Canonical / milestone",
  topic_relevance: "Topical relevance",
  citation_relevance: "Citation impact",
  recent_development: "Recent development",
  research_role: "Research role",
  diversity: "Role diversity",
  top_relevance: "Top-ranked",
};

const EMPTY_FULL_TEXT = "Not available from current analysis.";
const EMPTY_ABSTRACT_ONLY = "Abstract-only — full-text analysis unavailable.";

export default function PaperDetailPage() {
  const params = useParams<{ id: string; paperId: string }>();
  const id = params.id;
  const paperId = params.paperId;
  const [topic, setTopic] = useState<string | null>(null);
  const [insight, setInsight] = useState<PaperInsight | null>(null);
  const [paper, setPaper] = useState<PaperRecord | null>(null);
  const [figures, setFigures] = useState<PaperFigure[]>([]);
  const [llmError, setLlmError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!id || !paperId) return;
    let cancelled = false;
    (async () => {
      try {
        const s = await getStatus(id);
        if (cancelled) return;
        setTopic(s.topic);
        const metaErr = s.run_metadata?.llm_error;
        if (typeof metaErr === "string" && metaErr) setLlmError(metaErr);
        if (s.status !== "completed") {
          setError(`Run is ${s.status}; wait for it to finish first.`);
          return;
        }
        const [insightsRes, papersRes] = await Promise.all([
          getInsights(id),
          getPapers(id).catch(() => null),
        ]);
        if (cancelled) return;
        const found = insightsRes.insights.find((i) => i.paper_id === paperId);
        if (!found) {
          setError(`No insight found for paper ${paperId}`);
          return;
        }
        setInsight(found);
        setPaper(papersRes?.papers.find((p) => p.paper_id === paperId) ?? null);
        // Figure metadata is supplementary: a paper with no stored figures
        // still renders, just without the figure-sourced labels panel.
        getFigures(id, paperId)
          .then((r) => {
            if (!cancelled) setFigures(r.figures);
          })
          .catch(() => {});
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : "Failed to load paper");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [id, paperId]);

  if (error) {
    return (
      <div className="space-y-4">
        <p
          role="alert"
          className="rounded-lg border border-app-danger/40 bg-app-danger-soft p-4 text-app-danger"
        >
          {error}
        </p>
        <Link href={`/research/${id}`} className="inline-block text-app-accent underline underline-offset-2">
          ← Back to landscape
        </Link>
      </div>
    );
  }

  if (!insight) {
    return (
      <div className="space-y-4">
        <h1 className="text-2xl font-bold text-app-heading">Loading paper…</h1>
        <p className="text-sm text-app-muted">Polling job {id}…</p>
      </div>
    );
  }

  const scores = [
    { label: "Combined", value: insight.combined_score },
    { label: "LLM relevance", value: insight.llm_relevance },
  ];
  const hasScores = scores.some((s) => typeof s.value === "number");
  const authors = paper?.authors ?? [];
  const citations = paper?.citation_count ?? null;
  const categories = paper?.categories ?? [];
  const coreFields = [
    insight.problem,
    insight.research_question,
    insight.key_idea,
    insight.method,
    insight.architecture,
  ];
  const isMetadataOnly = insight.is_metadata_only === true;
  const isPartial = !isMetadataOnly && coreFields.some((f) => !f);
  const coreFieldBlank = isMetadataOnly ? EMPTY_ABSTRACT_ONLY : EMPTY_FULL_TEXT;
  const signals = insight.selection_signals;
  const signalValues = [
    { label: "Semantic relevance", value: signals?.semantic_relevance },
    { label: "Keyword relevance", value: signals?.keyword_relevance },
    { label: "Citation relevance", value: signals?.citation_relevance },
    { label: "Recency", value: signals?.recency },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold leading-snug text-app-heading">{insight.title}</h1>
        {(authors.length > 0 || insight.year) && (
          <p className="mt-2 text-sm text-app-muted">
            {authors.length > 0 && <>{authors.join(", ")} · </>}
            {insight.year}
          </p>
        )}
        <p className="mt-2 flex flex-wrap items-center gap-1.5">
          <span className="text-sm text-app-muted">{topic ?? "Research"}</span>
          {insight.paper_role && <Badge>{insight.paper_role}</Badge>}
          {paper?.is_canonical && <Badge tone="accent">canonical</Badge>}
          {typeof citations === "number" && (
            <Badge tone="plain">{citations.toLocaleString()} citations</Badge>
          )}
          {categories.length > 0 && (
            <span className="text-xs text-app-muted">{categories.slice(0, 3).join(" · ")}</span>
          )}
          {insight.paper_id && (
            <a
              href={`https://arxiv.org/abs/${insight.paper_id}`}
              target="_blank"
              rel="noopener noreferrer"
              className="text-sm text-app-accent underline decoration-app-accent/40 underline-offset-2 transition-colors hover:decoration-app-accent"
            >
              arXiv:{insight.paper_id} ↗
            </a>
          )}
        </p>
        {insight.provider && insight.model && (
          <p className="mt-2 text-xs text-app-muted">
            Analysis by <span className="font-medium text-app-ink">{insight.provider}/{insight.model}</span>
            {insight.source_scope === "abstract_only" && " · abstract-only"}
          </p>
        )}
      </div>

      {isMetadataOnly && (
        <p
          role="note"
          className="rounded-lg border border-app-warn/40 bg-app-warn-soft p-4 text-sm leading-relaxed text-app-ink"
        >
          <span className="mr-1 font-semibold text-app-warn">
            {llmError
              ? "LLM quota exhausted — full-text analysis is incomplete."
              : "Abstract-only — full-text analysis unavailable."}
          </span>
          This page is derived from the paper&apos;s abstract. Content marked below is
          inferred from the paper&apos;s stated objective, not full-text analysis.
          {llmError ? ` (${llmError})` : " Full-text analysis didn&apos;t run to completion."}
          {paper?.is_canonical && (
            <> It is a milestone paper that was guaranteed a slot.</>
          )}
        </p>
      )}

      {isPartial && (
        <p
          role="note"
          className="rounded-lg border border-app-accent/40 bg-app-accent-soft p-4 text-sm leading-relaxed text-app-ink"
        >
          <span className="mr-1 font-semibold text-app-accent">Partial insight.</span>
          Some sections of this paper&apos;s extraction were incomplete.
          {paper?.is_canonical && (
            <> It is a milestone paper that was guaranteed a slot.</>
          )}
        </p>
      )}

      {(insight.paper_role || insight.why_selected || insight.selection_reason || signals || hasScores || insight.llm_reason) && (
        <Section title="Why this paper was selected">
          {insight.why_selected && (
            <p className="mb-3 text-sm leading-relaxed text-app-ink">{insight.why_selected}</p>
          )}
          {(insight.selection_reason?.primary || insight.selection_reason?.research_role) && (
            <div className="flex flex-wrap items-center gap-2">
              {insight.selection_reason.primary && (
                <Badge tone="accent">
                  {REASON_LABELS[insight.selection_reason.primary] ?? insight.selection_reason.primary}
                </Badge>
              )}
              {insight.selection_reason.research_role && (
                <Badge>{ROLE_LABELS[insight.selection_reason.research_role] ?? insight.selection_reason.research_role}</Badge>
              )}
            </div>
          )}
          {signals && (
            <div className="mt-3 flex flex-wrap items-center gap-2 text-sm">
              {signalValues
                .filter((s): s is { label: string; value: number } => typeof s.value === "number")
                .map((s) => (
                  <Badge key={s.label} tone="plain">
                    {s.label}: {s.value.toFixed(3)}
                  </Badge>
                ))}
              {signals.diversity && <Badge tone="plain">Diversity pick</Badge>}
            </div>
          )}
          {hasScores && (
            <div className="mt-2 flex flex-wrap items-center gap-2 text-sm">
              {scores
                .filter((s): s is { label: string; value: number } => typeof s.value === "number")
                .map((s) => (
                  <Badge key={`${s.label}-${s.value}`} tone="plain">
                    {s.label}: {s.value.toFixed(3)}
                  </Badge>
                ))}
            </div>
          )}
          {insight.selection_reason?.topic_relevance && (
            <p className="mt-3 text-sm text-app-muted">{insight.selection_reason.topic_relevance}</p>
          )}
          {insight.llm_reason && (
            <p className="mt-3 text-xs text-app-muted">
              <span className="font-semibold">Reranker assessment: </span>
              {insight.llm_reason}
            </p>
          )}
        </Section>
      )}

      <Section title="About the problem">
        <p className="text-sm text-app-ink">{insight.problem || coreFieldBlank}</p>
      </Section>

      <Section title="Research question">
        <p className="text-sm text-app-ink">{insight.research_question || coreFieldBlank}</p>
      </Section>

      <Section title="Key idea">
        <p className="text-sm text-app-ink">{insight.key_idea || coreFieldBlank}</p>
      </Section>

      <Section title="Approach / Method">
        <p className="text-sm text-app-ink">{insight.method || coreFieldBlank}</p>
      </Section>

      <Section title="Architecture">
        {insight.architecture_graph && insight.architecture_graph.nodes.length > 0 ? (
          <>
            <ArchitectureGraphView graph={insight.architecture_graph} figures={figures} />
            {insight.architecture && (
              <p className="mt-4 text-sm leading-relaxed text-app-ink">{insight.architecture}</p>
            )}
          </>
        ) : (
          <>
            <ArchitectureDiagram text={insight.architecture} emptyText={coreFieldBlank} />
            <p className="mt-3 text-xs text-app-muted">
              No verified component graph for this paper — the architecture above is the
              model&apos;s prose description.
            </p>
          </>
        )}
        <ComponentsBlock components={insight.architecture_components} />
      </Section>

      <Section title={`Evaluation (${insight.datasets.length + insight.baselines.length + insight.metrics.length} items)`}>
        <div className="grid gap-4 sm:grid-cols-3">
          <div>
            <h3 className="mb-1 text-sm font-semibold text-app-heading">Datasets</h3>
            <ListBlock items={insight.datasets} />
          </div>
          <div>
            <h3 className="mb-1 text-sm font-semibold text-app-heading">Baselines</h3>
            <ListBlock items={insight.baselines} />
          </div>
          <div>
            <h3 className="mb-1 text-sm font-semibold text-app-heading">Metrics</h3>
            <ListBlock items={insight.metrics} />
          </div>
        </div>
      </Section>

      <Section title="Results">
        <ListBlock items={insight.results} />
      </Section>

      <Section title={`Limitations & assumptions (${insight.limitations.length + insight.assumptions.length})`}>
        <div className="grid gap-4 sm:grid-cols-2">
          <div>
            <h3 className="mb-1 text-sm font-semibold text-app-heading">Limitations</h3>
            <ListBlock items={insight.limitations} />
          </div>
          <div>
            <h3 className="mb-1 text-sm font-semibold text-app-heading">Assumptions</h3>
            <ListBlock items={insight.assumptions} />
          </div>
        </div>
      </Section>

      {/* Only when the authors actually stated it. The label is deliberate: this
          is what the paper says, not what the field is expected to do next, and
          the two must never be presented as the same kind of claim. */}
      {insight.future_work?.length > 0 && (
        <Section title={`Future work stated by the authors (${insight.future_work.length})`}>
          <ListBlock items={insight.future_work} />
        </Section>
      )}

      {insight.research_area.length > 0 && (
        <Section title="Research areas">
          <ListBlock items={insight.research_area} />
        </Section>
      )}

      {insight.related_concepts.length > 0 && (
        <Section title="Related concepts">
          <ListBlock items={insight.related_concepts} />
        </Section>
      )}

      <Section title={`Evidence (${insight.evidence.length})`}>
        {insight.evidence.length === 0 ? (
          <p className="text-sm text-app-muted">No evidence citations extracted.</p>
        ) : (
          <ul className="space-y-2 text-sm">
            {insight.evidence.map((e, i) => (
              <li key={i} className="rounded-lg border border-app-border bg-app-card p-3">
                <p className="text-app-ink">{e.claim || "—"}</p>
                {e.quote && (
                  <p className="mt-1 text-xs italic text-app-muted">&ldquo;{e.quote}&rdquo;</p>
                )}
                {(e.section || e.page != null) && (
                  <p className="mt-1 text-xs text-app-muted">
                    {e.section}
                    {e.section && e.page != null ? " · " : ""}
                    {e.page != null ? `p.${e.page}` : ""}
                  </p>
                )}
              </li>
            ))}
          </ul>
        )}
      </Section>
    </div>
  );
}