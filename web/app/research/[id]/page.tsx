"use client";

import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import LandscapeView from "@/components/Landscape";
import ProgressStepper from "@/components/ProgressStepper";
import { getLandscape, getStatus, type JobStatus, type Landscape } from "@/lib/api";

export default function ResearchPage() {
  const params = useParams<{ id: string }>();
  const id = params.id;
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [landscape, setLandscape] = useState<Landscape | null>(null);
  const [error, setError] = useState<string | null>(null);

  const degraded = status?.run_metadata?.llm_degraded === true;
  const DegradedBanner = (
    <p
      role="note"
      className="rounded-lg border border-app-warn/40 bg-app-warn-soft p-4 text-sm leading-relaxed text-app-ink"
    >
      <span className="mr-1 font-semibold text-app-warn">LLM quota exhausted.</span>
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
        <ProgressStepper stage={status?.stage ?? "queued"} progress={status?.progress ?? 0} />
        <p className="text-sm text-app-muted">Polling job {id}…</p>
      </div>
    );
  }

  const isEmpty = landscape !== null && (landscape.key_papers?.length ?? 0) === 0;
  const runErrors = status?.errors ?? [];
  const metaEntries = Object.entries(status?.run_metadata ?? {});

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight text-app-heading">
          Research Landscape: {landscape?.topic ?? status?.topic}
        </h1>
      </div>
      {degraded && DegradedBanner}
      {(runErrors.length > 0 || isEmpty) && (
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
      {landscape && <LandscapeView landscape={landscape} researchId={id} />}
    </div>
  );
}