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
      <div className="mx-auto max-w-3xl px-4 py-12">
        <p role="alert" className="rounded-lg bg-red-50 p-4 text-red-700 dark:bg-red-950 dark:text-red-300">
          {error}
        </p>
        <Link href="/" className="mt-4 inline-block text-blue-600 underline dark:text-blue-400">
          ← Try another topic
        </Link>
      </div>
    );
  }

  if (!status || !landscape) {
    return (
      <div className="mx-auto max-w-3xl space-y-4 px-4 py-12">
        <h1 className="text-2xl font-bold">Researching{status ? `: ${status.topic}` : "…"}</h1>
        <ProgressStepper stage={status?.stage ?? "queued"} progress={status?.progress ?? 0} />
        <p className="text-sm text-zinc-500">Polling job {id}…</p>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-12">
      <div>
        <Link href="/" className="text-sm text-blue-600 underline dark:text-blue-400">
          ← New topic
        </Link>
        <h1 className="mt-2 text-3xl font-bold">Research Landscape: {landscape.topic}</h1>
      </div>
      <LandscapeView landscape={landscape} />
    </div>
  );
}
