"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { LoadingLabel, SkeletonList } from "@/components/Skeleton";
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
      strokeWidth="1.75"
      className={`h-3.5 w-3.5 shrink-0 text-app-faint transition-transform duration-200 ${
        open ? "rotate-90" : ""
      }`}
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
  const [drawerOpen, setDrawerOpen] = useState(false);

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

  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDrawerOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [drawerOpen]);

  const papers = landscape?.key_papers ?? [];
  const waiting = !status || status.status !== "completed";

  const list = (
    <PaperList
      researchId={researchId}
      papers={papers}
      paperMeta={paperMeta}
      insightByPaper={insightByPaper}
      activePaperId={activePaperId}
      isOpen={isOpen}
      onToggle={onToggle}
      error={error}
      waiting={waiting}
      completed={status?.status === "completed"}
      onNavigate={() => setDrawerOpen(false)}
    />
  );

  return (
    <>
      <div className="sticky top-14 z-30 flex items-center justify-between gap-3 border-b border-app-border bg-app-bg/95 px-5 py-2.5 backdrop-blur lg:hidden">
        <p className="min-w-0 truncate font-serif text-small text-app-heading">
          {status?.topic ?? "Researching…"}
        </p>
        <button
          type="button"
          onClick={() => setDrawerOpen(true)}
          aria-expanded={drawerOpen}
          className="focus-ring shrink-0 rounded-sm border border-app-border px-2.5 py-1 text-micro text-app-muted transition-colors hover:border-app-border-strong hover:text-app-heading"
        >
          Papers{papers.length > 0 ? ` (${papers.length})` : ""}
        </button>
      </div>

      {drawerOpen && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <button
            type="button"
            aria-label="Close papers"
            onClick={() => setDrawerOpen(false)}
            className="absolute inset-0 bg-app-heading/25"
          />
          <aside
            role="dialog"
            aria-modal="true"
            aria-label="Papers"
            className="absolute inset-y-0 left-0 flex w-[min(20rem,85vw)] flex-col border-r border-app-border bg-app-surface"
          >
            <div className="flex items-center justify-between border-b border-app-border px-4 py-3">
              <span className="font-serif text-small text-app-heading">Papers</span>
              <button
                type="button"
                onClick={() => setDrawerOpen(false)}
                className="focus-ring rounded-xs text-micro text-app-muted hover:text-app-heading"
              >
                Close
              </button>
            </div>
            <div className="flex-1 overflow-y-auto">{list}</div>
          </aside>
        </div>
      )}

      <aside className="sticky top-14 hidden max-h-[calc(100vh-3.5rem)] w-[19rem] shrink-0 flex-col border-r border-app-border lg:flex">
        <div className="border-b border-app-border px-5 py-4">
          <p className="font-serif text-heading leading-snug text-app-heading">
            {status?.topic ?? "Researching…"}
          </p>
          <nav className="mt-2 flex items-center gap-3 text-micro">
            <Link
              href={`/research/${researchId}`}
              className="focus-ring rounded-xs text-app-muted transition-colors hover:text-app-accent"
            >
              Overview
            </Link>
            <span aria-hidden="true" className="h-3 w-px bg-app-border" />
            <Link
              href="/"
              className="focus-ring rounded-xs text-app-muted transition-colors hover:text-app-accent"
            >
              New topic
            </Link>
          </nav>
        </div>
        <div className="flex-1 overflow-y-auto px-2 py-3">{list}</div>
      </aside>
    </>
  );
}

function PaperList({
  researchId,
  papers,
  paperMeta,
  insightByPaper,
  activePaperId,
  isOpen,
  onToggle,
  error,
  waiting,
  completed,
  onNavigate,
}: {
  researchId: string;
  papers: Landscape["key_papers"];
  paperMeta: Record<string, PaperRecord>;
  insightByPaper: Record<string, PaperInsight>;
  activePaperId: string | null;
  isOpen: (id: string) => boolean;
  onToggle: (id: string) => void;
  error: string | null;
  waiting: boolean;
  completed: boolean;
  onNavigate: () => void;
}) {
  if (error) {
    return <p role="alert" className="px-3 py-4 text-small text-app-danger">{error}</p>;
  }

  if (waiting) {
    return (
      <div className="space-y-5 px-3 py-4">
        <LoadingLabel>Papers are being gathered</LoadingLabel>
        <SkeletonList rows={5} />
      </div>
    );
  }

  if (papers.length === 0) {
    return (
      <p className="px-3 py-6 text-small leading-relaxed text-app-muted">
        {completed
          ? "No papers were selected for this topic."
          : "Papers will appear here once discovery finishes."}
      </p>
    );
  }

  return (
    <ol className="space-y-px">
      {papers.map((p, i) => {
        const meta = paperMeta[p.paper_id];
        const insight = insightByPaper[p.paper_id];
        const active = activePaperId === p.paper_id;
        const open = isOpen(p.paper_id);
        const summary = open ? summaryFor(insight) : null;
        return (
          <li key={p.paper_id}>
            <div
              className={`relative border-l-2 pl-3 pr-1 transition-colors ${
                active
                  ? "border-l-app-accent bg-app-accent-soft/50"
                  : "border-l-transparent hover:border-l-app-border-strong"
              }`}
            >
              <div className="flex items-start">
                <Link
                  href={`/research/${researchId}/papers/${p.paper_id}`}
                  aria-current={active ? "page" : undefined}
                  onClick={onNavigate}
                  className="focus-ring min-w-0 flex-1 rounded-xs py-2"
                >
                  <span className="flex items-baseline gap-2">
                    <span className="tabular text-micro text-app-faint">{i + 1}</span>
                    <span className="min-w-0">
                      <span className="line-clamp-3 font-serif text-small leading-snug text-app-ink">
                        {p.title}
                      </span>
                      <span className="mt-0.5 flex flex-wrap items-center gap-x-2 text-micro text-app-faint">
                        {p.year && <span className="tabular">{p.year}</span>}
                        {meta?.is_canonical && (
                          <span className="text-app-accent">canonical</span>
                        )}
                        {insight?.is_metadata_only && (
                          <span className="text-app-warn">abstract only</span>
                        )}
                        {typeof meta?.citation_count === "number" && (
                          <span className="tabular">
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
                    aria-label={open ? `Hide summary of ${p.title}` : `Show summary of ${p.title}`}
                    className="focus-ring mt-2.5 rounded-xs p-1 transition-colors hover:text-app-heading"
                  >
                    <Chevron open={open} />
                  </button>
                )}
              </div>
              {open && summary && (
                <div className="pb-3 pl-6 pr-2">
                  {insight?.paper_role && (
                    <p className="mb-1 text-micro text-app-muted">{insight.paper_role}</p>
                  )}
                  <p className="line-clamp-4 text-micro leading-relaxed text-app-muted">
                    {summary}
                  </p>
                </div>
              )}
            </div>
          </li>
        );
      })}
    </ol>
  );
}