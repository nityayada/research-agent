"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
  getInsights,
  getLandscape,
  getPapers,
  getStatus,
  type JobStatus,
  type Landscape,
  type PaperInsight,
  type PaperRecord,
} from "@/lib/api";

const MAX_ERRORS = 5;
const POLL_MS = 2000;

function Chevron({ open }: { open: boolean }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      className={`h-4 w-4 shrink-0 text-app-muted transition-transform ${open ? "rotate-90" : ""}`}
      aria-hidden
    >
      <path d="m9 6 6 6-6 6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function summaryFor(insight: PaperInsight | undefined): string | null {
  if (!insight) return null;
  return insight.key_idea || insight.problem || (insight.method ? `Method: ${insight.method}` : null);
}

export default function PaperSidebar({ researchId }: { researchId: string }) {
  const pathname = usePathname();
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [landscape, setLandscape] = useState<Landscape | null>(null);
  const [paperMeta, setPaperMeta] = useState<Record<string, PaperRecord>>({});
  const [insightByPaper, setInsightByPaper] = useState<Record<string, PaperInsight>>({});
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [dismissedId, setDismissedId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const activePaperId = pathname.split("/papers/")[1] ?? null;

  // A viewed paper stays expanded (auto-open on navigation) until the user
  // explicitly collapses it; other papers expand only via the chevron. All
  // derived from state so no setState-in-effect cascades.
  const isOpen = (paperId: string) =>
    expandedId === paperId || (activePaperId === paperId && dismissedId !== paperId);

  function onToggle(paperId: string) {
    const wasExpanded = isOpen(paperId);
    if (wasExpanded) {
      setExpandedId(null);
      if (activePaperId === paperId) setDismissedId(paperId);
    } else {
      setExpandedId(paperId);
      setDismissedId(null);
    }
  }

  useEffect(() => {
    if (!researchId) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    let consecutiveErrors = 0;

    async function poll() {
      if (cancelled) return;
      try {
        const s = await getStatus(researchId);
        if (cancelled) return;
        consecutiveErrors = 0;
        setStatus(s);
        if (s.status === "completed") {
          const [land, papers, insights] = await Promise.all([
            getLandscape(researchId),
            getPapers(researchId).catch(() => null),
            getInsights(researchId).catch(() => null),
          ]);
          if (cancelled) return;
          setLandscape(land);
          const meta: Record<string, PaperRecord> = {};
          for (const p of papers?.papers ?? []) meta[p.paper_id] = p;
          setPaperMeta(meta);
          const insightsById: Record<string, PaperInsight> = {};
          for (const i of insights?.insights ?? []) insightsById[i.paper_id] = i;
          setInsightByPaper(insightsById);
          return;
        }
        if (s.status === "failed") {
          if (!cancelled) setError(s.error ?? "Pipeline failed");
          return;
        }
        timer = setTimeout(poll, POLL_MS);
      } catch {
        if (cancelled) return;
        consecutiveErrors += 1;
        if (consecutiveErrors >= MAX_ERRORS) return;
        timer = setTimeout(poll, POLL_MS);
      }
    }

    poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [researchId]);

  const papers = landscape?.key_papers ?? [];

  return (
    <>
      {papers.length > 0 && (
        <div className="mb-4 flex gap-2 overflow-x-auto pb-2 lg:hidden">
          {papers.map((p) => {
            const active = activePaperId === p.paper_id;
            return (
              <Link
                key={p.paper_id}
                href={`/research/${researchId}/papers/${p.paper_id}`}
                className={`shrink-0 max-w-56 rounded-lg border px-3 py-2 text-sm transition-colors ${
                  active
                    ? "border-app-accent bg-app-accent-soft text-app-ink"
                    : "border-app-border bg-app-card text-app-ink"
                }`}
              >
                {p.title}
              </Link>
            );
          })}
        </div>
      )}

      <aside className="sticky top-18 hidden max-h-[calc(100vh-6rem)] w-80 shrink-0 flex-col overflow-hidden rounded-xl border border-app-border bg-app-card lg:flex">
        <div className="border-b border-app-border p-4">
          <div className="flex items-center justify-between gap-2">
            <Link
              href={`/research/${researchId}`}
              className="text-sm font-medium text-app-accent transition-colors hover:underline"
            >
              ← Landscape overview
            </Link>
            <Link href="/" className="text-sm text-app-muted transition-colors hover:text-app-accent">
              New topic
            </Link>
          </div>
          <div className="mt-2 flex items-center justify-between gap-2">
            <p className="min-w-0 truncate text-sm font-semibold text-app-heading">
              {status?.topic ?? "Researching…"}
            </p>
            {status && status.status !== "completed" && (
              <span className="shrink-0 rounded-full bg-app-accent-soft px-2 py-0.5 text-xs text-app-accent">
                {status.status === "running"
                  ? `${Math.round(status.progress * 100)}%`
                  : status.status}
              </span>
            )}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-3">
          {error ? (
            <p className="text-sm text-app-danger">{error}</p>
          ) : papers.length === 0 ? (
            status?.status !== "completed" ? (
              <p className="px-2 py-6 text-center text-sm text-app-muted">
                Papers will appear here once discovery finishes.
              </p>
            ) : (
              <p className="px-2 py-6 text-center text-sm text-app-muted">No papers found.</p>
            )
          ) : (
            <ol className="space-y-1.5">
              <li className="px-2 pb-1 text-xs font-semibold uppercase tracking-wide text-app-muted">
                Papers ({papers.length})
              </li>
              {papers.map((p, i) => {
                const meta = paperMeta[p.paper_id];
                const insight = insightByPaper[p.paper_id];
                const active = activePaperId === p.paper_id;
                const open = isOpen(p.paper_id);
                const summary = open ? summaryFor(insight) : null;
                return (
                  <li key={p.paper_id}>
                    <div
                      className={`rounded-lg border transition-colors ${
                        active
                          ? "border-app-accent bg-app-accent-soft"
                          : "border-transparent hover:border-app-border hover:bg-app-surface"
                      }`}
                    >
                      <div className="flex items-center">
                        <Link
                          href={`/research/${researchId}/papers/${p.paper_id}`}
                          aria-current={active ? "page" : undefined}
                          className="flex-1 px-3 py-2"
                        >
                          <span className="flex items-start gap-2">
                            <span
                              className={`mt-0.5 text-xs font-semibold ${
                                active ? "text-app-accent" : "text-app-muted"
                              }`}
                            >
                              {i + 1}.
                            </span>
                            <span className="min-w-0">
                              <span className="line-clamp-2 text-sm font-medium leading-snug text-app-ink">
                                {p.title}
                              </span>
                              <span className="mt-1 flex flex-wrap items-center gap-1.5">
                                <span className="text-xs text-app-muted">{p.year ?? "—"}</span>
                                {meta?.is_canonical && (
                                  <span className="rounded bg-app-accent-soft px-1.5 py-0.5 text-[10px] font-semibold uppercase text-app-accent">
                                    canonical
                                  </span>
                                )}
                                {insight?.is_metadata_only && (
                                  <span className="rounded bg-app-warn-soft px-1.5 py-0.5 text-[10px] font-semibold uppercase text-app-warn">
                                    metadata
                                  </span>
                                )}
                                {typeof meta?.citation_count === "number" && (
                                  <span className="text-[10px] text-app-muted">
                                    {meta.citation_count.toLocaleString()} cites
                                  </span>
                                )}
                              </span>
                            </span>
                          </span>
                        </Link>
                        {summaryFor(insight) && (
                          <button
                            type="button"
                            onClick={() => onToggle(p.paper_id)}
                            aria-expanded={open}
                            aria-label={open ? "Hide summary" : "Show summary"}
                            className="px-2 py-2 transition-colors hover:text-app-accent"
                          >
                            <Chevron open={open} />
                          </button>
                        )}
                      </div>
                      {open && summary && (
                        <div className="border-t border-app-border/60 px-3 pb-3 pt-2">
                          <p className="text-xs text-app-muted">
                            {insight?.paper_role && (
                              <span className="mb-1 block font-semibold uppercase tracking-wide text-app-accent">
                                {insight.paper_role}
                              </span>
                            )}
                            <span className="line-clamp-3 leading-relaxed text-app-ink/80">
                              {summary}
                            </span>
                          </p>
                        </div>
                      )}
                    </div>
                  </li>
                );
              })}
            </ol>
          )}
        </div>
      </aside>
    </>
  );
}