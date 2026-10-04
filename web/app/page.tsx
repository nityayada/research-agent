"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import Notice from "@/components/Notice";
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

/**
 * What a run actually produces, in the order it produces it. Rendered as a
 * hairline-separated list rather than four icon cards: this is a table of
 * contents for the output, not a feature grid, and it reads as one column of
 * the same document as the rest of the page.
 */
const OUTPUTS: { title: string; desc: string }[] = [
  {
    title: "Key papers",
    desc: "A ranked set of the most relevant work, with why each was selected.",
  },
  {
    title: "Themes and relationships",
    desc: "How the field is organized, and where the citation links run.",
  },
  { title: "Timeline", desc: "Milestones from the foundations through recent work." },
  { title: "Reading path", desc: "A suggested order, with what to learn from each paper." },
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
    <div className="mx-auto w-full max-w-app-shell px-5 pb-20 pt-12 sm:px-8 sm:pt-20">
      <div className="grid gap-12 lg:grid-cols-[minmax(0,34rem)_18rem] lg:gap-16">
        <div>
          <h1 className="font-serif text-display leading-[1.12] text-app-heading">
            Read a field, or one paper, properly.
          </h1>
          <p className="mt-4 max-w-app-reading text-body leading-relaxed text-app-muted">
            Give it a topic and it searches arXiv, reads what it finds, and lays out the key
            papers, the themes they share, how the work developed, and an order worth reading
            them in. Every claim is anchored to a specific paper.
          </p>

          <form onSubmit={onSubmit} className="mt-10 flex flex-col gap-3 sm:flex-row">
            <input
              type="text"
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              placeholder="A topic, or the title of a paper"
              maxLength={500}
              aria-label="Research topic"
              className="focus-ring h-12 flex-1 rounded-md border border-app-border bg-app-surface px-4 text-app-ink transition-colors placeholder:text-app-faint hover:border-app-border-strong"
            />
            <button
              type="submit"
              disabled={!topic.trim() || submitting}
              className="focus-ring h-12 shrink-0 rounded-md bg-app-accent px-6 font-medium text-app-surface transition-colors hover:bg-app-accent-strong disabled:cursor-not-allowed disabled:opacity-40"
            >
              {submitting
                ? "Starting…"
                : mode === "paper"
                  ? "Analyze paper"
                  : "Build landscape"}
            </button>
          </form>

          <fieldset className="mt-6">
            <legend className="sr-only">Research mode</legend>
            <div className="flex flex-wrap gap-x-5 gap-y-2">
              {MODES.map((m) => (
                <label
                  key={m.value}
                  className="group flex cursor-pointer items-center gap-2 text-small"
                >
                  <input
                    type="radio"
                    name="mode"
                    value={m.value}
                    checked={mode === m.value}
                    onChange={() => setMode(m.value)}
                    className="sr-only"
                  />
                  <span
                    aria-hidden="true"
                    className="flex h-3.5 w-3.5 items-center justify-center rounded-full border border-app-border-strong transition-colors group-has-[:checked]:border-app-accent group-has-[:focus-visible]:outline group-has-[:focus-visible]:outline-2 group-has-[:focus-visible]:outline-offset-2 group-has-[:focus-visible]:outline-app-accent"
                  >
                    <span className="h-1.5 w-1.5 scale-0 rounded-full bg-app-accent transition-transform group-has-[:checked]:scale-100" />
                  </span>
                  <span className="text-app-muted transition-colors group-hover:text-app-heading group-has-[:checked]:text-app-heading">
                    {m.label}
                  </span>
                </label>
              ))}
            </div>
            <p className="mt-2 text-micro text-app-faint">
              {MODES.find((m) => m.value === mode)?.hint}
            </p>
          </fieldset>

          <div className="mt-6 flex flex-wrap items-baseline gap-x-2 gap-y-1 text-small">
            <span className="text-app-faint">Try</span>
            {EXAMPLE_TOPICS.map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => setTopic(t)}
                className="focus-ring rounded-xs text-app-muted underline decoration-app-border underline-offset-4 transition-colors hover:text-app-heading hover:decoration-app-border-strong"
              >
                {t}
              </button>
            ))}
            <span aria-hidden="true" className="text-app-border-strong">
              ·
            </span>
            {EXAMPLE_PAPERS.map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => {
                  setTopic(t);
                  setMode("auto");
                }}
                className="focus-ring max-w-full truncate rounded-xs text-left text-app-muted underline decoration-app-border underline-offset-4 transition-colors hover:text-app-heading hover:decoration-app-border-strong"
              >
                {t}
              </button>
            ))}
          </div>

          {error ? (
            <div className="mt-8 max-w-app-reading">
              <Notice tone="danger" title="Could not start that run">
                {error}
              </Notice>
            </div>
          ) : warning ? (
            <div className="mt-8 max-w-app-reading">
              <Notice>{warning}</Notice>
            </div>
          ) : (
            submitting && (
              <p className="mt-8 text-small text-app-muted">
                <span className="shimmer-text">Starting discovery</span> — this takes a few
                minutes. The progress page updates as each stage finishes.
              </p>
            )
          )}
        </div>

        <aside className="lg:pt-3">
          <h2 className="text-small font-medium text-app-heading">What a run produces</h2>
          <dl className="mt-4 space-y-5">
            {OUTPUTS.map((o) => (
              <div key={o.title} className="border-t border-app-border pt-3">
                <dt className="text-small text-app-ink">{o.title}</dt>
                <dd className="mt-1 text-small leading-relaxed text-app-muted">{o.desc}</dd>
              </div>
            ))}
          </dl>
        </aside>
      </div>

      <footer className="mt-20 border-t border-app-border pt-6 text-micro text-app-faint">
        Thank you to arXiv for use of its open access interoperability.
      </footer>
    </div>
  );
}