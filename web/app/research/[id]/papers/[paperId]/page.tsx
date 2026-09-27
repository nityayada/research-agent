"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import ArchitectureDiagram from "@/components/ArchitectureDiagram";
import {
  getInsights,
  getPapers,
  getStatus,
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

export default function PaperDetailPage() {
  const params = useParams<{ id: string; paperId: string }>();
  const id = params.id;
  const paperId = params.paperId;
  const [topic, setTopic] = useState<string | null>(null);
  const [insight, setInsight] = useState<PaperInsight | null>(null);
  const [paper, setPaper] = useState<PaperRecord | null>(null);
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
      </div>

      {isMetadataOnly && (
        <p
          role="note"
          className="rounded-lg border border-app-warn/40 bg-app-warn-soft p-4 text-sm leading-relaxed text-app-ink"
        >
          <span className="mr-1 font-semibold text-app-warn">Metadata-only summary.</span>
          Full-text analysis wasn&apos;t available for this paper
          {llmError ? (
            <>
              {" "}({llmError})
            </>
          ) : (
            " (LLM quota exhausted or a parse issue)"
          )}
          , so this page is derived from its abstract.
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

      {(insight.paper_role || hasScores || insight.llm_reason) && (
        <Section title="Why this paper was selected">
          {hasScores && (
            <div className="flex flex-wrap items-center gap-2 text-sm">
              {scores
                .filter((s): s is { label: string; value: number } => typeof s.value === "number")
                .map((s) => (
                  <Badge key={s.label} tone="plain">
                    {s.label}: {s.value.toFixed(3)}
                  </Badge>
                ))}
            </div>
          )}
          {insight.llm_reason && (
            <p className="mt-3 text-sm text-app-muted">{insight.llm_reason}</p>
          )}
        </Section>
      )}

      <Section title="About the problem">
        <p className="text-sm text-app-ink">{insight.problem || "—"}</p>
      </Section>

      <Section title="Research question">
        <p className="text-sm text-app-ink">{insight.research_question || "—"}</p>
      </Section>

      <Section title="Key idea">
        <p className="text-sm text-app-ink">{insight.key_idea || "—"}</p>
      </Section>

      <Section title="Approach / Method">
        <p className="text-sm text-app-ink">{insight.method || "—"}</p>
      </Section>

      <Section title="Architecture">
        <ArchitectureDiagram text={insight.architecture} />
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