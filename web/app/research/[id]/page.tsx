"use client";

import { useParams, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import LandscapeView from "@/components/Landscape";
import ProgressStepper from "@/components/ProgressStepper";
import { getLandscape, getStatus, submitTopic, type JobStatus, type Landscape } from "@/lib/api";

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
  const searchedQueries = (status?.run_metadata?.searched_queries as string[] | undefined) ?? [];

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
  const DegradedBanner = (
    <p
      role="note"
      className="rounded-lg border border-app-warn/40 bg-app-warn-soft p-4 text-sm leading-relaxed text-app-ink"
    >
      <span className="mr-1 font-semibold text-app-warn">LLM quota exhausted — full-text analysis is incomplete.</span>
      This run is completing in degraded mode — paper insights are metadata-only
      summaries drawn from abstracts, not full-text analysis. Retry after the
      quota resets for complete results.
    </p>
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
      <div className="space-y-4">
        <p
          role="alert"
          className="rounded-lg border border-app-danger/40 bg-app-danger-soft p-4 text-app-danger"
        >
          {error}
        </p>
        {(status?.errors?.length ?? 0) > 0 && (
          <ul className="max-h-64 space-y-1 overflow-auto rounded-lg border border-app-border p-4 font-mono text-xs text-app-ink">
            {status?.errors?.map((e, i) => (
              <li key={i}>• {e}</li>
            ))}
          </ul>
        )}
      </div>
    );
  }

  if (!status || (status.status !== "failed" && !landscape && !error)) {
    return (
      <div className="space-y-4">
        <h1 className="text-2xl font-bold text-app-heading">
          Researching{status ? `: ${status.topic}` : "…"}
        </h1>
        {degraded && DegradedBanner}
        {isPaperMode && (
          <p
            role="note"
            className="rounded-lg border border-app-border bg-app-surface p-3 text-sm text-app-ink"
          >
            <span className="font-semibold">Single-paper analysis</span> — this query is exactly one
            paper&apos;s title, so only that paper is analyzed.
          </p>
        )}
        <ProgressStepper stage={status?.stage ?? "queued"} progress={status?.progress ?? 0} />
        <p className="text-sm text-app-muted">Polling job {id}…</p>
      </div>
    );
  }

  const isEmpty =
    landscape !== null && (landscape.key_papers?.length ?? 0) === 0;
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
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight text-app-heading">
          Research Landscape: {landscape?.topic ?? status?.topic}
        </h1>
      </div>
      {degraded && DegradedBanner}
      {isPaperMode && (
        <div className="rounded-lg border border-app-border bg-app-surface p-4 text-sm text-app-ink">
          <p>
            <span className="font-semibold">Analyzed as a single paper:</span>{" "}
            {status?.exact_match?.title}
          </p>
          <button
            type="button"
            onClick={viewAsFieldLandscape}
            disabled={expanding}
            className="mt-2 rounded-lg border border-app-accent px-3 py-1 text-sm text-app-accent transition-colors hover:bg-app-accent hover:text-white disabled:opacity-50"
          >
            {expanding ? "Starting…" : "View as field landscape"}
          </button>
        </div>
      )}
      {noRelevantPapers && (
        <div className="rounded-lg border border-app-warn/40 bg-app-warn-soft p-4">
          <h2 className="font-semibold text-app-warn">No relevant papers found</h2>
          <p className="mt-1 text-sm text-app-ink">
            Nothing on arXiv cleared the relevance bar for this query, so no landscape was
            generated. Rather than filling the page with loosely related papers, this run stopped.
          </p>
          {searchedQueries.length > 0 && (
            <div className="mt-2">
              <p className="text-xs font-medium text-app-muted">Searches tried:</p>
              <ul className="mt-1 flex flex-wrap gap-1">
                {searchedQueries.map((q) => (
                  <li
                    key={q}
                    className="rounded bg-app-surface px-2 py-0.5 font-mono text-xs text-app-ink"
                  >
                    {q}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
      {!noRelevantPapers && filtered > 0 && (
        <p className="rounded-lg border border-app-border bg-app-surface p-3 text-sm text-app-muted">
          {filtered} candidate paper{filtered === 1 ? "" : "s"} filtered out as not relevant to
          this query.
        </p>
      )}
      {(runErrors.length > 0 || isEmpty) && !noRelevantPapers && (
        <div className="rounded-lg border border-app-warn/40 bg-app-warn-soft p-4">
          <h2 className="font-semibold text-app-warn">
            {isEmpty ? "Pipeline finished with no papers — see what failed" : "Pipeline warnings"}
          </h2>
          {metaEntries.length > 0 && (
            <p className="mt-1 font-mono text-xs text-app-muted">
              {metaEntries.map(([k, v]) => `${k}=${Array.isArray(v) ? v.length : v}`).join(" · ")}
            </p>
          )}
          {runErrors.length > 0 ? (
            <ul className="mt-2 max-h-64 space-y-1 overflow-auto font-mono text-xs text-app-muted">
              {runErrors.map((e, i) => (
                <li key={i}>• {e}</li>
              ))}
            </ul>
          ) : (
            <p className="mt-1 text-sm text-app-muted">
              No stage errors recorded — the pipeline likely found no candidates.
              Check the backend logs and your LLM model setting.
            </p>
          )}
        </div>
      )}
      {landscape && !isEmpty && !noRelevantPapers && (
        <LandscapeView landscape={landscape} researchId={id} />
      )}
    </div>
  );
}