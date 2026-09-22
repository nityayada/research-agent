"use client";

import Link from "next/link";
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

  useEffect(() => {
    if (!id) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;

    async function poll() {
      try {
        const s = await getStatus(id);
        if (cancelled) return;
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
        timer = setTimeout(poll, 2000);
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : "Request failed");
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
      <div className="mx-auto max-w-3xl space-y-4 px-4 py-12">
        <p role="alert" className="rounded-lg bg-red-50 p-4 text-red-700 dark:bg-red-950 dark:text-red-300">
          {error}
        </p>
        {(status?.errors?.length ?? 0) > 0 && (
          <ul className="max-h-64 space-y-1 overflow-auto rounded-lg border border-red-200 p-4 font-mono text-xs text-red-700 dark:border-red-800 dark:text-red-300">
            {status?.errors?.map((e, i) => (
              <li key={i}>• {e}</li>
            ))}
          </ul>
        )}
        <Link href="/" className="inline-block text-blue-600 underline dark:text-blue-400">
          ← Try another topic
        </Link>
      </div>
    );
  }

  if (!status || (status.status !== "failed" && !landscape && !error)) {
    return (
      <div className="mx-auto max-w-3xl space-y-4 px-4 py-12">
        <h1 className="text-2xl font-bold">Researching{status ? `: ${status.topic}` : "…"}</h1>
        <ProgressStepper stage={status?.stage ?? "queued"} progress={status?.progress ?? 0} />
        <p className="text-sm text-zinc-500">Polling job {id}…</p>
      </div>
    );
  }

  const isEmpty =
    landscape !== null && (landscape.key_papers?.length ?? 0) === 0;
  const runErrors = status?.errors ?? [];
  const metaEntries = Object.entries(status?.run_metadata ?? {});

  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-12">
      <div>
        <Link href="/" className="text-sm text-blue-600 underline dark:text-blue-400">
          ← New topic
        </Link>
        <h1 className="mt-2 text-3xl font-bold">
          Research Landscape: {landscape?.topic ?? status?.topic}
        </h1>
      </div>
      {(runErrors.length > 0 || isEmpty) && (
        <div className="rounded-lg border border-amber-300 bg-amber-50 p-4 dark:border-amber-800 dark:bg-amber-950">
          <h2 className="font-semibold text-amber-800 dark:text-amber-200">
            {isEmpty ? "Pipeline finished with no papers — see what failed" : "Pipeline warnings"}
          </h2>
          {metaEntries.length > 0 && (
            <p className="mt-1 font-mono text-xs text-amber-700 dark:text-amber-300">
              {metaEntries.map(([k, v]) => `${k}=${Array.isArray(v) ? v.length : v}`).join(" · ")}
            </p>
          )}
          {runErrors.length > 0 ? (
            <ul className="mt-2 max-h-64 space-y-1 overflow-auto font-mono text-xs text-amber-700 dark:text-amber-300">
              {runErrors.map((e, i) => (
                <li key={i}>• {e}</li>
              ))}
            </ul>
          ) : (
            <p className="mt-1 text-sm text-amber-700 dark:text-amber-300">
              No stage errors recorded — the pipeline likely found no candidates.
              Check the backend logs and your LLM model setting.
            </p>
          )}
        </div>
      )}
      {landscape && <LandscapeView landscape={landscape} />}
    </div>
  );
}
