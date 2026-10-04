"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { ApiUnreachableError, submitTopic, type RequestedMode } from "@/lib/api";

const EXAMPLE_TOPICS = ["RAG", "Transformer", "LoRA", "Diffusion Models"];
const EXAMPLE_PAPERS = ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers"];

const MODES: { value: RequestedMode; label: string; hint: string }[] = [
  {
    value: "auto",
    label: "Auto",
    hint: "Paper title → single-paper analysis. Topic → field landscape.",
  },
  { value: "paper", label: "Single paper", hint: "Analyze exactly one paper." },
  { value: "field", label: "Field", hint: "Build a multi-paper landscape." },
];

const FEATURES = [
  {
    title: "Key papers",
    desc: "A curated set of the most important papers, ranked by relevance and citations.",
    icon: (
      <path d="M4 19V4.5A1.5 1.5 0 0 1 5.5 3h11A1.5 1.5 0 0 1 18 4.5V19M4 19c0 1.1.9 2 2 2h13M9 8l3 3 6-6" strokeLinecap="round" strokeLinejoin="round" />
    ),
  },
  {
    title: "Themes & relationships",
    desc: "See how the field is organized: research themes, citation links, and paper roles.",
    icon: (
      <>
        <circle cx="6" cy="6" r="2.4" />
        <circle cx="18" cy="6" r="2.4" />
        <circle cx="12" cy="17" r="2.4" />
        <path d="M6 8.4v3.2a3.8 3.8 0 0 0 3.4 3.7M18 8.4v3.2a3.8 3.8 0 0 1-3.4 3.7" strokeLinecap="round" />
      </>
    ),
  },
  {
    title: "Timeline & evolution",
    desc: "How ideas evolved, milestone by milestone, from foundations to current work.",
    icon: (
      <>
        <path d="M3.5 12h17" />
        <circle cx="7" cy="12" r="2.6" />
        <circle cx="13.5" cy="12" r="2.6" />
        <circle cx="18.5" cy="12" r="2.6" />
        <path d="M7 12v-7M13.5 12v4.5M18.5 12v-3.5" strokeLinecap="round" />
      </>
    ),
  },
  {
    title: "Reading path",
    desc: "A recommended order to read the papers, with what to learn from each.",
    icon: (
      <>
        <path d="M4 5.5h16M4 12h16M4 18.5h16" strokeLinecap="round" />
        <path d="M7.5 3.5v4M7.5 10v4M7.5 16.5v4" strokeDasharray="2 2.4" />
      </>
    ),
  },
];

/**
 * Explain a failed submit in terms of what the user can actually do.
 *
 * The old text claimed the backend was down for every failure, which was wrong
 * for the case it was written for: a socket reset means the API was healthy and
 * the request simply outlasted the proxy's patience. Telling someone to restart
 * a running server sends them after the wrong problem.
 */
function describeSubmitFailure(err: unknown): string {
  if (err instanceof ApiUnreachableError) {
    return (
      "The API did not respond to this request. It is probably still running — " +
      "this usually means the request took too long (arXiv is rate limiting " +
      "lookups right now). Wait a moment and try again, or pick Field mode to " +
      "skip the title lookup."
    );
  }
  if (err instanceof Error) return err.message;
  return "Failed to submit topic";
}

export default function Home() {
  const router = useRouter();
  const [topic, setTopic] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [warning, setWarning] = useState<string | null>(null);
  const [mode, setMode] = useState<RequestedMode>("auto");

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = topic.trim();
    if (!trimmed || submitting) return;
    setSubmitting(true);
    setError(null);
    setWarning(null);
    try {
      const job = await submitTopic(trimmed, mode);
      if (job.warning) setWarning(job.warning);
      router.push(`/research/${job.research_id}`);
    } catch (err) {
      setError(describeSubmitFailure(err));
      setSubmitting(false);
    }
  }

  return (
    <div className="relative overflow-hidden">
      <div
        aria-hidden
        className="pointer-events-none absolute -top-32 left-1/2 h-105 w-105 -translate-x-1/2 rounded-full bg-app-accent/15 blur-3xl"
      />

      <main className="relative mx-auto max-w-3xl px-4 pb-20 pt-16 sm:px-6 sm:pt-24">
        <p className="mx-auto mb-4 w-fit rounded-full border border-app-border bg-app-surface px-3 py-1 text-xs font-medium tracking-wide text-app-muted">
          AI research synthesis
        </p>

        <h1 className="text-center text-4xl font-bold tracking-tight text-app-heading sm:text-5xl">
          Turn a topic into a{" "}
          <span className="text-app-accent">research landscape</span>
        </h1>
        <p className="mx-auto mt-4 max-w-xl text-center text-lg text-app-muted">
          Enter a research topic and get key papers, themes, a timeline,
          relationships, and a reading path — all in one place.
        </p>

        <form onSubmit={onSubmit} className="mx-auto mt-10 flex max-w-xl flex-col gap-3 sm:flex-row">
          <input
            type="text"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            placeholder="e.g. Transformer, or a paper title"
            maxLength={500}
            aria-label="Research topic"
            className="h-13 flex-1 rounded-xl border border-app-border bg-app-surface px-4 text-app-ink shadow-sm outline-none transition-colors placeholder:text-app-muted focus:border-app-accent focus:ring-2 focus:ring-app-accent/25"
          />
          <button
            type="submit"
            disabled={!topic.trim() || submitting}
            className="h-13 rounded-xl bg-app-accent px-6 font-medium text-white shadow-sm transition-colors hover:bg-app-accent-strong disabled:cursor-not-allowed disabled:opacity-50"
          >
            {submitting ? "Starting…" : mode === "paper" ? "Analyze Paper" : "Generate Landscape"}
          </button>
        </form>

        <fieldset className="mx-auto mt-4 max-w-xl">
          <legend className="sr-only">Research mode</legend>
          <div className="flex flex-wrap items-center justify-center gap-2">
            {MODES.map((m) => (
              <button
                key={m.value}
                type="button"
                aria-pressed={mode === m.value}
                title={m.hint}
                onClick={() => setMode(m.value)}
                className={`rounded-full border px-3 py-1 text-sm transition-colors ${
                  mode === m.value
                    ? "border-app-accent bg-app-accent text-white"
                    : "border-app-border bg-app-surface text-app-ink hover:border-app-accent hover:text-app-accent"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
          <p className="mt-2 text-center text-xs text-app-muted">
            {MODES.find((m) => m.value === mode)?.hint}
          </p>
        </fieldset>

        <div className="mx-auto mt-4 flex max-w-xl flex-wrap items-center justify-center gap-2">
          <span className="text-sm text-app-muted">Try:</span>
          {EXAMPLE_TOPICS.map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTopic(t)}
              className="rounded-full border border-app-border bg-app-surface px-3 py-1 text-sm text-app-ink transition-colors hover:border-app-accent hover:text-app-accent"
            >
              {t}
            </button>
          ))}
          {EXAMPLE_PAPERS.map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => {
                setTopic(t);
                setMode("auto");
              }}
              className="rounded-full border border-app-border bg-app-surface px-3 py-1 text-sm text-app-ink transition-colors hover:border-app-accent hover:text-app-accent"
            >
              {t}
            </button>
          ))}
        </div>

        {error ? (
          <p
            role="alert"
            className="mx-auto mt-6 max-w-xl rounded-lg border border-app-danger/40 bg-app-danger-soft p-3 text-sm text-app-danger"
          >
            {error}
          </p>
        ) : warning ? (
          <p
            role="note"
            className="mx-auto mt-6 max-w-xl rounded-lg border border-app-warn/40 bg-app-warn-soft p-3 text-sm text-app-ink"
          >
            {warning}
          </p>
        ) : (
          submitting && (
            <p className="mx-auto mt-6 max-w-xl text-center text-sm text-app-muted">
              Discovery takes a few minutes — the progress page updates live.
            </p>
          )
        )}

        <div className="mx-auto mt-16 grid max-w-3xl gap-4 sm:grid-cols-2">
          {FEATURES.map((f) => (
            <div
              key={f.title}
              className="rounded-xl border border-app-border bg-app-card p-5 transition-colors hover:border-app-accent/50"
            >
              <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-lg bg-app-accent-soft text-app-accent">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" className="h-5 w-5" aria-hidden>
                  {f.icon}
                </svg>
              </div>
              <h2 className="font-semibold text-app-heading">{f.title}</h2>
              <p className="mt-1 text-sm text-app-muted">{f.desc}</p>
            </div>
          ))}
        </div>
      </main>

      <footer className="relative border-t border-app-border py-6 text-center text-xs text-app-muted">
        Thank you to arXiv for use of its open access interoperability.
      </footer>
    </div>
  );
}