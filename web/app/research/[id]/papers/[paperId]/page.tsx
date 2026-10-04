"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import ArchitectureDiagram from "@/components/ArchitectureDiagram";
import ArchitectureGraphView from "@/components/ArchitectureGraphView";
import Notice from "@/components/Notice";
import {
  getFigures,
  getInsights,
  getPapers,
  getStatus,
  type PaperFigure,
  type PaperInsight,
  type PaperRecord,
} from "@/lib/api";

function Section({
  title,
  meta,
  children,
}: {
  title: string;
  meta?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="border-t border-app-border pt-8">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="font-serif text-title text-app-heading">{title}</h2>
        {meta && <p className="tabular text-micro text-app-faint">{meta}</p>}
      </div>
      <div className="mt-4">{children}</div>
    </section>
  );
}

function ListBlock({ items, empty }: { items: string[]; empty?: string }) {
  if (!items || items.length === 0)
    return <p className="text-small italic text-app-faint">{empty ?? "—"}</p>;
  return (
    <ul className="space-y-1.5 text-small leading-relaxed text-app-ink">
      {items.map((item, i) => (
        <li key={i} className="flex gap-2.5">
          <span aria-hidden="true" className="mt-[0.45em] h-1 w-1 shrink-0 rounded-full bg-app-border-strong" />
          <span className="min-w-0">{item}</span>
        </li>
      ))}
    </ul>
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
    return (
      <p className="mt-6 text-small italic text-app-faint">
        No structured components were extracted.
      </p>
    );
  }
  return (
    <dl className="mt-8 space-y-6 border-t border-app-border pt-6">
      {components.map((c, i) => (
        <div key={i} className="border-l border-app-border pl-4">
          <dt className="flex flex-wrap items-baseline gap-x-2.5">
            <span className="font-serif text-body text-app-ink">{c.name}</span>
            <span className="text-micro text-app-accent">
              {TYPOLOGY_LABELS[c.typology] ?? c.typology}
            </span>
            {c.role && <span className="text-micro text-app-faint">{c.role}</span>}
          </dt>
          <dd>
            {c.description && (
              <p className="mt-1 text-small leading-relaxed text-app-muted">{c.description}</p>
            )}
            {(c.quote || c.section || c.page != null) && (
              <p className="mt-1.5 text-micro text-app-faint">
                {c.quote && <span className="italic text-app-muted">&ldquo;{c.quote}&rdquo;</span>}
                {c.quote && (c.section || c.page != null) ? "  ·  " : ""}
                {c.section}
                {c.section && c.page != null ? " · " : ""}
                {c.page != null ? `p.${c.page}` : ""}
              </p>
            )}
          </dd>
        </div>
      ))}
    </dl>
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

/**
 * A machine score. Kept out of the prose flow and out of a pill — these are
 * retrieval internals, so they sit in a muted hairline block where they can be
 * read without competing with the paper's own claims.
 */
function ScoreGrid({ rows }: { rows: { label: string; value: number }[] }) {
  return (
    <dl className="mt-4 grid gap-x-8 gap-y-1.5 border-t border-app-border pt-4 sm:grid-cols-2">
      {rows.map((r) => (
        <div key={r.label} className="flex items-baseline justify-between gap-4">
          <dt className="text-micro text-app-faint">{r.label}</dt>
          <dd className="tabular text-micro text-app-muted">{r.value.toFixed(3)}</dd>
        </div>
      ))}
    </dl>
  );
}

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
      <div className="max-w-app-reading space-y-6">
        <Notice tone="danger" title="This paper could not be opened">
          {error}
        </Notice>
        <Link
          href={`/research/${id}`}
          className="focus-ring inline-block rounded-xs text-small text-app-accent underline decoration-app-accent/35 underline-offset-[3px] hover:decoration-app-accent"
        >
          ← Back to landscape
        </Link>
      </div>
    );
  }

  if (!insight) {
    return (
      <div className="max-w-app-reading space-y-4">
        <div aria-hidden="true" className="space-y-3">
          <span className="skeleton block h-8 w-4/5" />
          <span className="skeleton block h-4 w-2/5" />
        </div>
        <p role="status" aria-live="polite" className="text-small text-app-muted">
          <span className="shimmer-text">Loading paper</span>
        </p>
      </div>
    );
  }

  const scores = [
    { label: "Combined", value: insight.combined_score },
    { label: "LLM relevance", value: insight.llm_relevance },
  ].filter((s): s is { label: string; value: number } => typeof s.value === "number");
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
  const signalRows = [
    { label: "Semantic relevance", value: signals?.semantic_relevance },
    { label: "Keyword relevance", value: signals?.keyword_relevance },
    { label: "Citation relevance", value: signals?.citation_relevance },
    { label: "Recency", value: signals?.recency },
  ].filter((s): s is { label: string; value: number } => typeof s.value === "number");

  return (
    <div className="max-w-app-reading space-y-12">
      <header>
        <p className="text-micro text-app-faint">
          {topic && (
            <>
              <Link
                href={`/research/${id}`}
                className="focus-ring rounded-xs transition-colors hover:text-app-accent"
              >
                {topic}
              </Link>
              <span aria-hidden="true"> · </span>
            </>
          )}
          Paper
        </p>
        <h1 className="mt-2 font-serif text-display leading-[1.15] text-app-heading">
          {insight.title}
        </h1>
        {(authors.length > 0 || insight.year) && (
          <p className="mt-3 text-small leading-relaxed text-app-muted">
            {authors.length > 0 && <>{authors.join(", ")}</>}
            {authors.length > 0 && insight.year && <span aria-hidden="true"> · </span>}
            {insight.year}
          </p>
        )}
        <div className="mt-3 flex flex-wrap items-baseline gap-x-3 gap-y-1 text-micro text-app-faint">
          {insight.paper_role && <span>{ROLE_LABELS[insight.paper_role] ?? insight.paper_role}</span>}
          {paper?.is_canonical && <span className="text-app-accent">Canonical</span>}
          {typeof citations === "number" && (
            <span className="tabular">{citations.toLocaleString()} citations</span>
          )}
          {categories.length > 0 && <span>{categories.slice(0, 3).join(" · ")}</span>}
          {insight.paper_id && (
            <a
              href={`https://arxiv.org/abs/${insight.paper_id}`}
              target="_blank"
              rel="noopener noreferrer"
              className="focus-ring rounded-xs font-mono transition-colors hover:text-app-accent"
            >
              arXiv:{insight.paper_id}
            </a>
          )}
        </div>
        {insight.provider && insight.model && (
          <p className="mt-3 text-micro text-app-faint">
            Analysis by <span className="text-app-muted">{insight.provider}/{insight.model}</span>
            {insight.source_scope === "abstract_only" && " · abstract-only"}
          </p>
        )}
      </header>

      {isMetadataOnly && (
        <Notice
          tone="accent"
          title={
            llmError
              ? "LLM quota exhausted — full-text analysis is incomplete."
              : "Abstract-only — full-text analysis unavailable."
          }
        >
          This page is derived from the paper&apos;s abstract. Content below is inferred from the
          paper&apos;s stated objective, not full-text analysis.
          {llmError ? ` (${llmError})` : " Full-text analysis didn't run to completion."}
          {paper?.is_canonical && <> It is a milestone paper that was guaranteed a slot.</>}
        </Notice>
      )}

      {isPartial && (
        <Notice tone="accent" title="Partial insight">
          Some sections of this paper&apos;s extraction were incomplete.
          {paper?.is_canonical && <> It is a milestone paper that was guaranteed a slot.</>}
        </Notice>
      )}

      {(insight.paper_role || insight.why_selected || insight.selection_reason || signals || scores.length > 0 || insight.llm_reason) && (
        <Section title="Why this paper was selected">
          {insight.why_selected && (
            <p className="text-body leading-relaxed text-app-ink">{insight.why_selected}</p>
          )}
          {insight.selection_reason?.primary && (
            <p className="mt-3 text-small text-app-accent">
              {REASON_LABELS[insight.selection_reason.primary] ??
                insight.selection_reason.primary}
            </p>
          )}
          {insight.selection_reason?.topic_relevance && (
            <p className="mt-3 text-small leading-relaxed text-app-muted">
              {insight.selection_reason.topic_relevance}
            </p>
          )}
          {insight.llm_reason && (
            <p className="mt-4 border-l border-app-border pl-4 text-small leading-relaxed text-app-muted">
              <span className="text-app-faint">Reranker assessment </span>
              {insight.llm_reason}
            </p>
          )}
          {(signalRows.length > 0 || scores.length > 0) && (
            <ScoreGrid rows={[...signalRows, ...scores]} />
          )}
          {signals?.diversity && (
            <p className="mt-3 text-micro text-app-faint">Selected for role diversity.</p>
          )}
        </Section>
      )}

      <Section title="The problem">
        <p className="text-body leading-relaxed text-app-ink">{insight.problem || coreFieldBlank}</p>
      </Section>

      <Section title="Research question">
        <p className="text-body leading-relaxed text-app-ink">
          {insight.research_question || coreFieldBlank}
        </p>
      </Section>

      <Section title="Key idea">
        <p className="text-body leading-relaxed text-app-ink">{insight.key_idea || coreFieldBlank}</p>
      </Section>

      <Section title="Approach">
        <p className="text-body leading-relaxed text-app-ink">{insight.method || coreFieldBlank}</p>
      </Section>

      <Section title="Architecture">
        {insight.architecture_graph && insight.architecture_graph.nodes.length > 0 ? (
          <>
            <ArchitectureGraphView graph={insight.architecture_graph} figures={figures} />
            {insight.architecture && (
              <p className="mt-6 text-body leading-relaxed text-app-ink">
                {insight.architecture}
              </p>
            )}
          </>
        ) : (
          <>
            <ArchitectureDiagram text={insight.architecture} emptyText={coreFieldBlank} />
            <p className="mt-3 text-micro text-app-faint">
              No verified component graph for this paper — the architecture above is the
              model&apos;s prose description.
            </p>
          </>
        )}
        <ComponentsBlock components={insight.architecture_components} />
      </Section>

      <Section
        title="Evaluation"
        meta={`${insight.datasets.length + insight.baselines.length + insight.metrics.length} items`}
      >
        <div className="grid gap-6 sm:grid-cols-3">
          <div>
            <h3 className="text-small font-medium text-app-heading">Datasets</h3>
            <div className="mt-2">
              <ListBlock items={insight.datasets} />
            </div>
          </div>
          <div>
            <h3 className="text-small font-medium text-app-heading">Baselines</h3>
            <div className="mt-2">
              <ListBlock items={insight.baselines} />
            </div>
          </div>
          <div>
            <h3 className="text-small font-medium text-app-heading">Metrics</h3>
            <div className="mt-2">
              <ListBlock items={insight.metrics} />
            </div>
          </div>
        </div>
      </Section>

      <Section title="Results">
        <ListBlock items={insight.results} />
      </Section>

      <Section
        title="Limitations and assumptions"
        meta={`${insight.limitations.length + insight.assumptions.length} items`}
      >
        <div className="grid gap-6 sm:grid-cols-2">
          <div>
            <h3 className="text-small font-medium text-app-heading">Limitations</h3>
            <div className="mt-2">
              <ListBlock items={insight.limitations} />
            </div>
          </div>
          <div>
            <h3 className="text-small font-medium text-app-heading">Assumptions</h3>
            <div className="mt-2">
              <ListBlock items={insight.assumptions} />
            </div>
          </div>
        </div>
      </Section>

      {/* Only when the authors actually stated it. The label is deliberate: this
          is what the paper says, not what the field is expected to do next, and
          the two must never be presented as the same kind of claim. */}
      {insight.future_work?.length > 0 && (
        <Section title="Future work stated by the authors" meta={`${insight.future_work.length} items`}>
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

      <Section title="Evidence" meta={`${insight.evidence.length} citations`}>
        {insight.evidence.length === 0 ? (
          <p className="text-small italic text-app-faint">No evidence citations were extracted.</p>
        ) : (
          <ol className="space-y-5">
            {insight.evidence.map((e, i) => (
              <li key={i} className="border-l border-app-border pl-4">
                {e.claim && (
                  <p className="text-small leading-relaxed text-app-ink">{e.claim}</p>
                )}
                {e.quote && (
                  <p className="mt-1.5 font-serif text-small italic leading-relaxed text-app-muted">
                    &ldquo;{e.quote}&rdquo;
                  </p>
                )}
                {(e.section || e.page != null) && (
                  <p className="mt-1 text-micro text-app-faint">
                    {e.section}
                    {e.section && e.page != null ? " · " : ""}
                    {e.page != null ? `p.${e.page}` : ""}
                  </p>
                )}
              </li>
            ))}
          </ol>
        )}
      </Section>
    </div>
  );
}