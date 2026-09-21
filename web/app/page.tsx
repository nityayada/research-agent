"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { submitTopic } from "@/lib/api";

export default function Home() {
  const router = useRouter();
  const [topic, setTopic] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = topic.trim();
    if (!trimmed || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      const job = await submitTopic(trimmed);
      router.push(`/research/${job.research_id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit topic");
      setSubmitting(false);
    }
  }

  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-zinc-50 px-4 dark:bg-black">
      <main className="w-full max-w-2xl">
        <h1 className="text-4xl font-bold tracking-tight text-zinc-900 dark:text-zinc-50">
          Research Agent
        </h1>
        <p className="mt-3 text-lg text-zinc-600 dark:text-zinc-400">
          Enter a research topic and get a structured landscape: key papers,
          themes, timeline, relationships, and a reading path.
        </p>
        <form onSubmit={onSubmit} className="mt-8 flex flex-col gap-4 sm:flex-row">
          <input
            type="text"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            placeholder="e.g. RAG"
            maxLength={500}
            aria-label="Research topic"
            className="h-12 flex-1 rounded-lg border border-zinc-300 bg-white px-4 text-zinc-900 outline-none focus:border-zinc-900 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-50"
          />
          <button
            type="submit"
            disabled={!topic.trim() || submitting}
            className="h-12 rounded-lg bg-zinc-900 px-6 font-medium text-white transition-colors hover:bg-zinc-700 disabled:opacity-50 dark:bg-zinc-50 dark:text-zinc-900 dark:hover:bg-zinc-300"
          >
            {submitting ? "Starting…" : "Generate Landscape"}
          </button>
        </form>
        {error && (
          <p role="alert" className="mt-4 rounded-lg bg-red-50 p-3 text-sm text-red-700 dark:bg-red-950 dark:text-red-300">
            Backend unreachable: {error}. Is the API running on port 8000?
          </p>
        )}
      </main>
    </div>
  );
}
