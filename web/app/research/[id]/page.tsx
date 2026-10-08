"use client";

import { useParams, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import LandscapeView from "@/components/Landscape";
import Notice from "@/components/Notice";
import ResearchProgress from "@/components/ResearchProgress";
import ResearchChat from "@/components/ResearchChat";
import CopyButton from "@/components/CopyButton";
import {
  getLandscape,
  getStatus,
  submitTopic,
  type JobStatus,
  type Landscape,
} from "@/lib/api";

export default function ResearchPage() {
  const params = useParams<{ id: string }>();
  const id = params.id;
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [landscape, setLandscape] = useState<Landscape | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expanding, setExpanding] = useState(false);
  const router = useRouter();

  const degraded = status?.run_metadata?.llm_degraded === true;
  const isPaperMode = status?.run_mode === "paper";
  const noRelevantPapers = status?.run_metadata?.failure_reason === "no_relevant_papers";
  const searchedQueries =
    (status?.run_metadata?.searched_queries as string[] | undefined) ?? [];

  // "Attention Is All You Need" resolved to one paper, but the user may have
  // meant the field around it. This is the escape hatch for that.
  async function viewAsFieldLandscape() {
    if (!status || expanding) return;
    setExpanding(true);
    setError(null);
    try {
      const job = await submitTopic(status.topic, "field");
      router.push(`/research/${job.research_id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start field landscape");
      setExpanding(false);
    }
  }

  const degradedNotice = (
    <Notice
      tone="accent"
      title="LLM quota exhausted — full-text analysis is incomplete."
    >
      This run is finishing in degraded mode. Paper insights are metadata-only summaries drawn
      from abstracts, not full-text analysis. Retry after the quota resets for complete results.
    </Notice>
  );

  useEffect(() => {
    if (!id) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    let consecutiveErrors = 0;
    const POLL_MS = 2000;
    const MAX_CONSECUTIVE_ERRORS = 5;

    async function poll() {
      if (cancelled) return;
      try {
        const s = await getStatus(id);
        if (cancelled) return;
        consecutiveErrors = 0;
        setStatus(s);
        if (s.status === "completed") {
          const l = await getLandscape(id);
          if (!cancelled) setLandscape(l);
          return;
        }
        if (s.status === "failed") {
          if (!cancelled) setError(s.error ?? "Pipeline failed");
          return;
        }
        timer = setTimeout(poll, POLL_MS);
      } catch (err) {
        if (cancelled) return;
        consecutiveErrors += 1;
        if (consecutiveErrors >= MAX_CONSECUTIVE_ERRORS) {
          if (!cancelled) setError(err instanceof Error ? err.message : "Request failed");
          return;
        }
        timer = setTimeout(poll, POLL_MS);
      }
    }

    poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [id]);

  if (error) {
    return (
      <div className="max-w-app-reading space-y-6">
        <Notice tone="danger" title="This run did not finish">
          {error}
        </Notice>
        {(status?.errors?.length ?? 0) > 0 && (
          <details className="group">
            <summary className="focus-ring inline-flex cursor-pointer list-none items-center gap-1.5 rounded-xs text-small text-app-muted transition-colors hover:text-app-heading">
              <span className="font-medium text-app-ink">
                Pipeline log ({status?.errors?.length})
              </span>
              <Chevron />
            </summary>
            <ul className="mt-3 space-y-1 border-l border-app-border pl-4 font-mono text-micro text-app-muted">
              {status?.errors?.map((e, i) => (
                <li key={i} className="break-words">{e}</li>
              ))}
            </ul>
          </details>
        )}
      </div>
    );
  }

  if (!status || (status.status !== "failed" && !landscape && !error)) {
    return (
      <div className="max-w-app-reading space-y-8">
        <header>
          <p className="text-micro uppercase tracking-wide text-app-faint">Researching</p>
          <h1 className="mt-1 font-serif text-display leading-[1.15] text-app-heading">
            {status?.topic ?? "…"}
          </h1>
        </header>
        {degraded && degradedNotice}
        {isPaperMode && (
          <Notice title="Single-paper analysis">
            This query is exactly one paper&apos;s title, so only that paper is analyzed.
          </Notice>
        )}
        {status && <ResearchProgress status={status} />}
        {!status && (
          <div aria-hidden="true" className="space-y-2">
            <span className="skeleton block h-4 w-2/5" />
            <span className="skeleton block h-4 w-4/5" />
          </div>
        )}
      </div>
    );
  }

  const isEmpty = landscape !== null && (landscape.key_papers?.length ?? 0) === 0;
  const filtered = Number(status?.run_metadata?.candidates_filtered ?? 0);
  const runErrors = status?.errors ?? [];
  const meta = status?.run_metadata ?? {};
  // pipeline_status arrives as a nested object, which would print as
  // "[object Object]". Flatten its stage keys inline instead, so a stage that
  // came back partial (e.g. overview=partial because claims lost their
  // anchors) is actually visible in the warnings panel.
  const pipelineStatus = (meta.pipeline_status ?? {}) as unknown as Record<
    string,
    unknown
  >;
  const metaEntries: [string, unknown][] = [
    ...Object.entries(meta).filter(([k]) => k !== "pipeline_status"),
    ...Object.entries(pipelineStatus).map(
      ([k, v]) => [`stage.${k}`, v] as [string, unknown],
    ),
  ];

  return (
    <div className="max-w-app-reading space-y-8">
      <header className="border-b border-app-border pb-6">
        <p className="text-micro uppercase tracking-wide text-app-faint">Research landscape</p>
        <h1 className="mt-1 font-serif text-display leading-[1.15] text-app-heading">
          {landscape?.topic ?? status?.topic}
        </h1>
        <div className="mt-3 flex items-center gap-3 text-micro text-app-faint">
          <span className="font-mono">{id}</span>
          <CopyButton value={id} label="Copy run ID" />
        </div>
      </header>

      {degraded && degradedNotice}

      {isPaperMode && (
        <Notice
          title="Analyzed as a single paper"
          action={
            <button
              type="button"
              onClick={viewAsFieldLandscape}
              disabled={expanding}
              className="focus-ring rounded-sm border border-app-accent px-3 py-1.5 text-small text-app-accent transition-colors hover:bg-app-accent hover:text-app-surface disabled:opacity-50"
            >
              {expanding ? "Starting…" : "View as field landscape"}
            </button>
          }
        >
          {status?.exact_match?.title}
        </Notice>
      )}

      {noRelevantPapers && (
        <div className="space-y-5">
          <Notice title="No relevant papers found">
            Nothing on arXiv cleared the relevance bar for this query, so no landscape was
            generated. Rather than filling the page with loosely related papers, this run
            stopped.
          </Notice>
          {searchedQueries.length > 0 && (
            <div>
              <h2 className="text-small font-medium text-app-heading">Searches tried</h2>
              <ul className="mt-2 space-y-1">
                {searchedQueries.map((q) => (
                  <li key={q} className="font-mono text-micro text-app-muted">{q}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {!noRelevantPapers && filtered > 0 && (
        <Notice>
          {filtered} candidate paper{filtered === 1 ? "" : "s"} filtered out as not relevant to
          this query.
        </Notice>
      )}

      {(runErrors.length > 0 || isEmpty) && !noRelevantPapers && (
        <details className="group">
          <summary className="focus-ring inline-flex cursor-pointer list-none items-center gap-1.5 rounded-xs text-small transition-colors hover:text-app-heading">
            <span className="font-medium text-app-ink">
              {isEmpty ? "Pipeline finished with no papers — see what failed" : "Pipeline warnings"}
            </span>
            <Chevron />
          </summary>
          <div className="mt-3 space-y-4 border-l border-app-border pl-4">
            {metaEntries.length > 0 && (
              <p className="tabular break-words font-mono text-micro text-app-muted">
                {metaEntries.map(([k, v]) => `${k}=${Array.isArray(v) ? v.length : v}`).join(" · ")}
              </p>
            )}
            {runErrors.length > 0 ? (
              <ul className="space-y-1 font-mono text-micro text-app-muted">
                {runErrors.map((e, i) => (
                  <li key={i} className="break-words">{e}</li>
                ))}
              </ul>
            ) : (
              <p className="text-small text-app-muted">
                No stage errors recorded — the pipeline likely found no candidates. Check the
                backend logs and your LLM model setting.
              </p>
            )}
          </div>
        </details>
      )}

      {landscape && !isEmpty && !noRelevantPapers && (
        <LandscapeView landscape={landscape} researchId={id} />
      )}
      {status?.status === "completed" && landscape && !isEmpty && !noRelevantPapers && (
        <ResearchChat researchId={id} enabled={status.status === "completed"} />
      )}
    </div>
  );
}

function Chevron() {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 12 12"
      className="h-2.5 w-2.5 shrink-0 transition-transform group-open:rotate-90"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M4.5 2.5 8 6l-3.5 3.5" />
    </svg>
  );
}