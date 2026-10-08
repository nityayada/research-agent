"use client";

import Link from "next/link";
import { useState } from "react";
import type { ChatCitation, ChatResponse, ChatTurn } from "@/lib/api";
import { postChat } from "@/lib/api";
import CopyButton from "@/components/CopyButton";

function citationLabel(i: number, c: ChatCitation) {
  const title = c.title || c.paper_id;
  if (c.section && c.page != null) {
    return `${i}. ${title} — ${c.section}, p.${c.page}`;
  }
  if (c.section) {
    return `${i}. ${title} — ${c.section}`;
  }
  if (c.page != null) {
    return `${i}. ${title} — p.${c.page}`;
  }
  return `${i}. ${title}`;
}

export default function ResearchChat({
  researchId,
  enabled,
}: {
  researchId: string;
  enabled: boolean;
}) {
  const [history, setHistory] = useState<ChatTurn[]>([]);
  const [question, setQuestion] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [last, setLast] = useState<ChatResponse | null>(null);

  async function ask(e: React.FormEvent) {
    e.preventDefault();
    if (!enabled || pending) return;
    const q = question.trim();
    if (!q) return;
    setPending(true);
    setError(null);
    try {
      const resp = await postChat(researchId, q, history);
      setLast(resp);
      setHistory((h) => [...h, { question: q, answer: resp.answer }]);
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to ask question");
    } finally {
      setPending(false);
    }
  }

  const rateLimited =
    last?.state === "unavailable" && last?.reason === "rate_limited";

  return (
    <section className="mt-8 border-t border-app-border pt-8">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="font-serif text-title text-app-heading">Ask about this landscape</h2>
        <p className="tabular text-micro text-app-faint">
          Answers are evidence-grounded to the selected papers.
        </p>
      </div>
      <div className="mt-5 space-y-4">
        {history.length > 0 && (
          <div className="space-y-4">
            {history.map((t, i) => (
              <div key={i} className="space-y-2">
                <div>
                  <p className="text-small font-medium text-app-heading">Q:</p>
                  <p className="mt-0.5 text-small leading-relaxed text-app-ink whitespace-pre-line">
                    {t.question}
                  </p>
                </div>
                <div>
                  <p className="text-small font-medium text-app-heading">A:</p>
                  <p className="mt-0.5 text-small leading-relaxed text-app-ink whitespace-pre-line">
                    {t.answer}
                  </p>
                </div>
              </div>
            ))}
          </div>
        )}
        {last && history.length === 0 && (
          <div className="space-y-2">
            <div>
              <p className="text-small font-medium text-app-heading">Q:</p>
              <p className="mt-0.5 text-small leading-relaxed text-app-ink whitespace-pre-line">
                {question || history[history.length - 1]?.question}
              </p>
            </div>
            <div>
              <p className="text-small font-medium text-app-heading">A:</p>
              <p className="mt-0.5 text-small leading-relaxed text-app-ink whitespace-pre-line">
                {last.answer}
              </p>
            </div>
          </div>
        )}
        {last?.state === "out_of_scope" && (
          <div className="border-l-2 border-app-accent py-0.5 pl-4 text-small text-app-muted">
            This question is off-topic for the papers in this landscape.
          </div>
        )}
        {last?.state === "not_in_papers" && (
          <div className="border-l-2 border-app-accent py-0.5 pl-4 text-small text-app-muted">
            The selected papers do not contain evidence that supports answering this question.
          </div>
        )}
        {last?.state === "unavailable" && !rateLimited && (
          <div className="border-l-2 border-app-danger py-0.5 pl-4 text-small text-app-muted">
            {last.answer || "The chat provider could not answer this question."}
          </div>
        )}
        {rateLimited && (
          <div className="border-l-2 border-app-accent py-0.5 pl-4 text-small text-app-muted">
            Chat is rate-limited for this run. Please wait and try again later.
          </div>
        )}
        {last?.citations?.length ? (
          <div className="space-y-1">
            <p className="text-micro text-app-faint">Citations</p>
            <ul className="space-y-1">
              {last.citations.map((c) => (
                <li key={c.chunk_id + c.index} className="text-micro text-app-muted">
                  <Link
                    href={`/research/${researchId}/papers/${c.paper_id}`}
                    className="underline decoration-app-accent/30 underline-offset-2 hover:decoration-app-accent"
                  >
                    {citationLabel(c.index, c)}
                  </Link>
                  {c.quote && (
                    <span className="ml-1 text-app-faint">“{c.quote}”</span>
                  )}
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        {last?.warnings?.length ? (
          <div className="text-micro text-app-faint">
            {last.warnings.join(" · ")}
          </div>
        ) : null}
        {error && (
          <div className="border-l-2 border-app-danger py-0.5 pl-4 text-small text-app-muted">
            {error}
          </div>
        )}
      </div>
      <form onSubmit={ask} className="mt-4 flex flex-col gap-2 sm:flex-row">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={!enabled || pending}
          placeholder={
            enabled ? "Ask a question about these papers…" : "Run must be completed to ask questions"
          }
          className="focus-ring flex-1 rounded-sm border border-app-border bg-app-surface px-3 py-2 text-small text-app-ink placeholder:text-app-faint disabled:cursor-not-allowed disabled:opacity-60"
        />
        <button
          type="submit"
          disabled={!enabled || pending || !question.trim()}
          className="focus-ring rounded-sm border border-app-border-strong px-4 py-2 text-small font-medium text-app-ink transition-colors hover:bg-app-surface-2 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {pending ? "Asking…" : "Ask"}
        </button>
      </form>
      <div className="mt-2 flex justify-end">
        {last && (
          <CopyButton
            value={last.answer}
            label="Copy answer"
          />
        )}
      </div>
    </section>
  );
}
