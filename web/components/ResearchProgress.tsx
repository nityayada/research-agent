"use client";

import { useEffect, useState } from "react";
import Disclosure from "@/components/Disclosure";
import type { JobStatus } from "@/lib/api";

type Meta = JobStatus["run_metadata"];

type StepState = "done" | "active" | "pending";

type Step = {
  key: string;
  label: string;
  /**
   * Every backend stage string that counts as this step.
   *
   * The graph has twelve nodes but nine reader-facing stages, so a few backend
   * steps are folded together — citation scoring belongs to discovery, and
   * corpus selection belongs to ranking. The fold is declared here, on the
   * client, rather than by changing the pipeline's own stage names.
   */
  stages: string[];
};

const STEPS: Step[] = [
  { key: "queries", label: "Expand queries", stages: ["starting", "expanding queries"] },
  {
    key: "discover",
    label: "Discover papers",
    stages: ["discovering papers", "scoring citations"],
  },
  { key: "rank", label: "Rank candidates", stages: ["ranking papers", "selecting final papers"] },
  { key: "parse", label: "Parse PDFs", stages: ["parsing PDFs"] },
  { key: "extract", label: "Extract insights", stages: ["extracting insights"] },
  { key: "map", label: "Map themes & relationships", stages: ["mapping themes"] },
  { key: "timeline", label: "Build timeline", stages: ["building timeline"] },
  { key: "path", label: "Reading path", stages: ["building reading path"] },
  { key: "landscape", label: "Landscape", stages: ["finalizing", "completed"] },
];

const MODE_LABELS: Record<string, string> = {
  field: "Field scan",
  paper: "Single paper",
};

function num(meta: Meta, key: string): number | null {
  const v = meta[key];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function count(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString()} ${n === 1 ? one : many}`;
}

/**
 * The one fact worth reporting per step, drawn only from counters the pipeline
 * has actually written. Anything not yet known is omitted rather than shown as
 * a zero or an em dash, so a number on screen always means the work happened.
 */
function detailFor(key: string, meta: Meta): string | null {
  const parts: string[] = [];

  if (key === "queries") {
    const q = meta.searched_queries;
    if (Array.isArray(q) && q.length > 0) parts.push(count(q.length, "query", "queries"));
  }

  if (key === "discover") {
    const raw = num(meta, "raw_count");
    const candidates = num(meta, "candidate_count");
    const removed = num(meta, "removed_count");
    const cited = num(meta, "cited_count");
    if (raw != null) parts.push(`${raw.toLocaleString()} results`);
    if (candidates != null) parts.push(`${candidates.toLocaleString()} after dedupe`);
    if (removed != null && removed > 0) parts.push(`${removed.toLocaleString()} duplicates dropped`);
    if (cited != null) parts.push(`${cited.toLocaleString()} with citation data`);
  }

  if (key === "rank") {
    const passed = num(meta, "candidates_passed");
    const filtered = num(meta, "candidates_filtered");
    if (passed != null && filtered != null) {
      parts.push(`kept ${passed.toLocaleString()} of ${(passed + filtered).toLocaleString()}`);
    }
    const pool = num(meta, "parse_pool") ?? num(meta, "selected_count") ?? num(meta, "ranked_count");
    if (pool != null) parts.push(`${pool.toLocaleString()} selected for reading`);
  }

  if (key === "parse" || key === "extract") {
    const parsed = num(meta, "parsed_count");
    const failed = num(meta, "failed_papers");
    if (parsed != null) parts.push(`${parsed.toLocaleString()} PDFs read`);
    if (failed != null && failed > 0) parts.push(`${failed.toLocaleString()} could not be read`);
  }

  if (key === "landscape") {
    const size = num(meta, "corpus_size");
    if (size != null) parts.push(`${size.toLocaleString()} papers in the reading path`);
  }

  return parts.length > 0 ? parts.join(" · ") : null;
}

function stepStates(stage: string): StepState[] {
  const current = STEPS.findIndex((s) => s.stages.includes(stage));
  if (current === -1) return STEPS.map(() => "pending");
  return STEPS.map((_, i) => (i < current ? "done" : i === current ? "active" : "pending"));
}

/**
 * Seconds of provider throttling, or null when there is nothing to report.
 *
 * Read from the top-level field rather than run_metadata because throttle time
 * is a property of the request stream, not of the run's own counters, and
 * keeping it separate is what stops it being mistaken for degradation.
 */
function waitSecondsFor(status: JobStatus): number | null {
  const value = status.llm_wait_s;
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

function formatWait(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const mins = Math.floor(seconds / 60);
  const rest = Math.round(seconds % 60);
  return rest > 0 ? `${mins}m ${rest}s` : `${mins}m`;
}

export default function ResearchProgress({ status }: { status: JobStatus }) {
  const meta = status.run_metadata ?? {};
  const states = stepStates(status.stage);
  const done = states.every((s) => s === "done");
  const modeKey: string = status.run_mode ?? (typeof meta.mode === "string" ? meta.mode : "");
  const mode = MODE_LABELS[modeKey];
  const started = num(meta, "started_epoch");
  const waitSeconds = waitSecondsFor(status);

  return (
    <section aria-labelledby="progress-heading" className="max-w-app-reading">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <h2 id="progress-heading" className="font-serif text-title text-app-heading">
          {done ? "Wrapping up" : "Thinking"}
        </h2>
        {started != null && (
          <Elapsed since={started} running={!done} label={done ? "Finished in" : "Elapsed"} />
        )}
      </div>

      <p className="mt-1 text-small text-app-muted">
        {mode && <>{mode} · </>}
        <span className="shimmer-text">
          {done ? "Assembling the landscape" : "Working through the literature"}
        </span>
      </p>

      {/*
        Provider throttle, reported as its own signal rather than folded into
        the degraded banner. A minute-level token-budget wait is transient: the
        window resets on its own and the run is healthy, so it must never read
        as a failure. Without this line a run that spent 8 of 25 minutes asleep
        in the token bucket looks identical to a run that has stalled.
      */}
      {waitSeconds != null && waitSeconds >= 1 && (
        <p className="mt-2 text-small text-app-muted">
          <span className="text-app-accent">Waiting on the provider</span> ·{" "}
          {formatWait(waitSeconds)} of this run spent paused for rate limits. It is
          still progressing.
        </p>
      )}

      <div className="mt-5 h-px w-full overflow-hidden bg-app-border" aria-hidden="true">
        <div className="h-full w-1/4 bg-app-accent [animation:app-slide_1.7s_ease-in-out_infinite]" />
      </div>

      <div className="mt-5">
        <Disclosure
          align="end"
          label={
            <span className="font-medium text-app-ink">
              {done ? "Show run details" : "Show progress"}
            </span>
          }
        >
          <ol className="space-y-0">
            {STEPS.map((step, i) => {
              const state = states[i];
              const detail = state === "active" || state === "done" ? detailFor(step.key, meta) : null;
              return (
                <li key={step.key} className="relative flex gap-3 pb-3.5 last:pb-0">
                  {i < STEPS.length - 1 && (
                    <span
                      aria-hidden="true"
                      className="absolute left-[5px] top-4 bottom-0 w-px bg-app-border"
                    />
                  )}
                  <Mark state={state} />
                  <div className="min-w-0 flex-1">
                    <p
                      className={`text-small leading-snug ${
                        state === "pending" ? "text-app-faint" : "text-app-heading"
                      }`}
                    >
                      {step.label}
                      {state === "active" && <span className="sr-only"> (in progress)</span>}
                    </p>
                    {detail && (
                      <p
                        aria-live="polite"
                        className="tabular mt-0.5 text-micro text-app-muted"
                      >
                        {detail}
                      </p>
                    )}
                  </div>
                </li>
              );
            })}
          </ol>
        </Disclosure>
      </div>
    </section>
  );
}

function Mark({ state }: { state: StepState }) {
  if (state === "done") {
    return (
      <span aria-hidden="true" className="mt-1 flex h-3 w-3 shrink-0 items-center justify-center">
        <svg viewBox="0 0 12 12" className="h-3 w-3 text-app-accent" fill="none" stroke="currentColor" strokeWidth="1.5">
          <path d="M2.5 6.4 5 9l4.5-6.2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </span>
    );
  }
  if (state === "active") {
    return (
      <span aria-hidden="true" className="mt-1 flex h-3 w-3 shrink-0 items-center justify-center">
        <span className="pulse-dot block h-1.5 w-1.5 rounded-full bg-app-accent" />
      </span>
    );
  }
  return (
    <span aria-hidden="true" className="mt-1 flex h-3 w-3 shrink-0 items-center justify-center">
      <span className="block h-1.5 w-1.5 rounded-full border border-app-border-strong" />
    </span>
  );
}

/**
 * Isolated so the once-a-second tick re-renders only this label, not the whole
 * progress tree.
 */
function Elapsed({ since, running, label }: { since: number; running: boolean; label: string }) {
  const [now, setNow] = useState<number | null>(null);

  useEffect(() => {
    const tick = () => setNow(Date.now() / 1000);
    tick();
    if (!running) return;
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, [running]);

  const seconds = Math.max(0, Math.floor((now ?? since) - since));
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  const text = `${mins}:${String(secs).padStart(2, "0")}`;

  return (
    <span className="tabular text-micro text-app-faint">
      {label} {text}
    </span>
  );
}