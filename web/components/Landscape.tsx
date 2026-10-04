import Link from "next/link";
import type { Landscape } from "@/lib/api";

/**
 * Coerce an incoming landscape into the full shape before rendering.
 *
 * The API is typed to always return a complete Landscape, but a run that found
 * no papers (or an older/cached payload) can return an empty object. Reading
 * `landscape.key_papers.length` on that crashed the whole page, so defensively
 * back every collection with `[]` instead of trusting the type at runtime.
 */
function normalize(landscape: Landscape): Landscape {
  const list = <T,>(value: T[] | undefined): T[] => (Array.isArray(value) ? value : []);
  return {
    topic: landscape?.topic ?? "",
    overview: landscape?.overview ?? "",
    topic_overview: landscape?.topic_overview,
    key_papers: list(landscape?.key_papers),
    themes: list(landscape?.themes),
    evolution: landscape?.evolution ?? "",
    timeline: list(landscape?.timeline),
    relationships: list(landscape?.relationships),
    reading_path: list(landscape?.reading_path),
    current_directions: list(landscape?.current_directions),
    sources: list(landscape?.sources),
  };
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="rounded-xl border border-app-border bg-app-surface p-5">
      <h2 className="mb-3 text-xl font-semibold text-app-heading">{title}</h2>
      {children}
    </section>
  );
}

export default function LandscapeView({
  landscape,
  researchId,
}: {
  landscape: Landscape;
  researchId?: string;
}) {
  landscape = normalize(landscape);

  return (
    <div className="space-y-6">
      <Section title="Overview">
        {landscape.topic_overview ? (
          <>
            <p className="whitespace-pre-line text-app-ink">{landscape.topic_overview}</p>
            <p className="mt-3 text-sm text-app-muted">{landscape.overview}</p>
          </>
        ) : (
          <p className="text-app-ink">{landscape.overview}</p>
        )}
      </Section>

      <Section title={`Key Papers (${landscape.key_papers.length})`}>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-app-border text-app-muted">
                <th className="py-2 pr-4">Title</th>
                <th className="py-2 pr-4">Year</th>
                <th className="py-2 pr-4">Role</th>
                <th className="py-2">Why it matters</th>
              </tr>
            </thead>
            <tbody>
              {landscape.key_papers.map((p) => (
                <tr key={p.paper_id} className="border-b border-app-border">
                  <td className="py-2 pr-4 font-medium">
                    {researchId ? (
                      <Link
                        href={`/research/${researchId}/papers/${p.paper_id}`}
                        className="text-app-accent underline decoration-app-accent/40 underline-offset-2 transition-colors hover:decoration-app-accent"
                      >
                        {p.title}
                      </Link>
                    ) : (
                      p.title
                    )}
                  </td>
                  <td className="py-2 pr-4">{p.year ?? "—"}</td>
                  <td className="py-2 pr-4">
                    {p.role && (
                      <span className="rounded-full bg-app-surface-2 px-2 py-0.5 text-xs text-app-muted">
                        {p.role}
                      </span>
                    )}
                  </td>
                  <td className="py-2 text-app-muted">{p.why_it_matters}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>

      <Section title={`Research Themes (${landscape.themes.length})`}>
        <div className="grid gap-3 sm:grid-cols-2">
          {landscape.themes.map((t) => (
            <div key={t.theme} className="rounded-lg border border-app-border bg-app-card p-3">
              <h3 className="font-medium text-app-heading">{t.theme}</h3>
              <p className="mt-1 text-sm text-app-muted">{t.description}</p>
              <p className="mt-2 text-xs text-app-muted">
                {t.papers.length} papers · {t.concepts.join(", ")}
              </p>
            </div>
          ))}
        </div>
      </Section>

      <Section title="Evolution">
        <p className="mb-3 font-mono text-sm text-app-muted">{landscape.evolution}</p>
        <ol className="relative space-y-3 border-l border-app-border pl-4">
          {landscape.timeline.map((e) => (
            <li key={e.paper_id}>
              <span className="text-sm font-medium text-app-ink">{e.year ?? "?"} — {e.title}</span>
              <p className="text-sm text-app-muted">{e.milestone}</p>
            </li>
          ))}
        </ol>
      </Section>

      <Section title={`Paper Relationships (${landscape.relationships.length})`}>
        <ul className="space-y-2 text-sm">
          {landscape.relationships.map((r, i) => (
            <li key={`${r.source}-${r.target}-${i}`}>
              <code className="rounded bg-app-surface-2 px-1 text-app-ink">{r.source}</code>
              <span className="mx-2 font-medium text-app-ink">—{r.relation}→</span>
              <code className="rounded bg-app-surface-2 px-1 text-app-ink">{r.target}</code>
              {/* Years make an "extends" edge readable as a lineage, and an
                  edge pointing backwards in time is visible rather than
                  implied. */}
              {r.source_year != null && r.target_year != null && (
                <span className="ml-2 text-xs text-app-muted">
                  {r.source_year} → {r.target_year}
                </span>
              )}
              {/* The basis is the whole point: a bare inference must not be
                  displayed as documented history, so it is labelled rather
                  than left to the confidence number to convey. */}
              <span
                className={`ml-2 rounded px-1.5 py-0.5 text-xs ${
                  r.basis === "inferred"
                    ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    : "bg-app-surface-2 text-app-muted"
                }`}
                title={
                  r.basis === "inferred"
                    ? "No span in either paper supports this link. It is a guess about the shape of the field, not a documented connection."
                    : r.basis === "stated"
                      ? "One paper's text explicitly names the other as prior work."
                      : "Supported by a span found verbatim in one of the two papers."
                }
              >
                {r.basis === "inferred" ? "inferred, unverified" : r.basis}
              </span>
            </li>
          ))}
        </ul>
      </Section>

      <Section title={`Reading Path (${landscape.reading_path.length})`}>
        <ol className="space-y-3">
          {landscape.reading_path.map((s, i) => (
            <li key={s.paper_id} className="rounded-lg border border-app-border bg-app-card p-3">
              <p className="font-medium text-app-ink">
                {i + 1}. {s.title}
              </p>
              <p className="mt-1 text-sm text-app-muted">{s.reason_to_read}</p>
              <p className="mt-1 text-sm text-app-ink">
                <span className="font-medium">Learn: </span>{s.what_to_learn}
              </p>
              {s.prerequisite.length > 0 && (
                <p className="mt-1 text-xs text-app-muted">Prerequisites: {s.prerequisite.join(", ")}</p>
              )}
            </li>
          ))}
        </ol>
      </Section>

      <Section title="Current Directions">
        <ul className="space-y-2">
          {landscape.current_directions.map((c) => (
            <li key={c.paper_id} className="text-sm">
              <span className="font-medium text-app-ink">{c.title}</span>
              <span className="text-app-muted"> — {c.key_idea}</span>
            </li>
          ))}
        </ul>
      </Section>

      <Section title={`Sources (${landscape.sources.length})`}>
        <ul className="space-y-1 text-sm">
          {landscape.sources.map((s) => (
            <li key={s.paper_id}>
              <a
                href={`https://arxiv.org/abs/${s.paper_id}`}
                target="_blank"
                rel="noopener noreferrer"
                className="text-app-accent underline decoration-app-accent/40 underline-offset-2 transition-colors hover:decoration-app-accent"
              >
                {s.title}
              </a>
              <span className="ml-2 text-app-muted">({s.year ?? "?"})</span>
            </li>
          ))}
        </ul>
        <p className="mt-4 text-xs text-app-muted">
          Thank you to arXiv for use of its open access interoperability.
        </p>
      </Section>
    </div>
  );
}