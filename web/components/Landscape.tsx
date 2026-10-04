import Link from "next/link";
import SourceChip from "@/components/SourceChip";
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

/**
 * A chapter of the report, not a card.
 *
 * The previous version boxed every section and then boxed the items inside
 * them, which produced three levels of nesting for what is really one continuous
 * document. A hairline rule and a serif heading give the same grouping with
 * one level of depth.
 */
function Section({
  title,
  meta,
  children,
}: {
  title: string;
  meta?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="border-t border-app-border pt-8">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="font-serif text-title text-app-heading">{title}</h2>
        {meta && <p className="tabular text-micro text-app-faint">{meta}</p>}
      </div>
      <div className="mt-5">{children}</div>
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
    <div className="space-y-12">
      <Section title="Overview">
        {landscape.topic_overview ? (
          <>
            <p className="whitespace-pre-line text-body leading-relaxed text-app-ink">
              {landscape.topic_overview}
            </p>
            <p className="mt-4 text-small leading-relaxed text-app-muted">
              {landscape.overview}
            </p>
          </>
        ) : (
          <p className="text-body leading-relaxed text-app-ink">{landscape.overview}</p>
        )}
      </Section>

      <Section title="Key papers" meta={`${landscape.key_papers.length} papers`}>
        {landscape.key_papers.length === 0 ? (
          <p className="text-small text-app-muted">No papers were selected for this topic.</p>
        ) : (
          <ol className="space-y-5">
            {landscape.key_papers.map((p, i) => (
              <li key={p.paper_id} className="flex gap-4">
                <span className="tabular shrink-0 pt-1 text-micro text-app-faint">{i + 1}</span>
                <div className="min-w-0">
                  <h3 className="font-serif text-heading leading-snug text-app-ink">
                    {researchId ? (
                      <Link
                        href={`/research/${researchId}/papers/${p.paper_id}`}
                        className="focus-ring rounded-xs decoration-app-accent/35 underline-offset-[3px] transition-colors hover:decoration-app-accent"
                      >
                        {p.title}
                      </Link>
                    ) : (
                      p.title
                    )}
                  </h3>
                  <p className="mt-1 flex flex-wrap items-baseline gap-x-2 text-micro text-app-faint">
                    {p.year && <span className="tabular">{p.year}</span>}
                    {p.role && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>{p.role}</span>
                      </>
                    )}
                  </p>
                  {p.why_it_matters && (
                    <p className="mt-1.5 text-small leading-relaxed text-app-muted">
                      {p.why_it_matters}
                    </p>
                  )}
                </div>
              </li>
            ))}
          </ol>
        )}
      </Section>

      <Section title="Themes" meta={`${landscape.themes.length} themes`}>
        {landscape.themes.length === 0 ? (
          <p className="text-small text-app-muted">No themes were identified.</p>
        ) : (
          <dl className="space-y-6">
            {landscape.themes.map((t) => (
              <div key={t.theme} className="border-l border-app-border pl-4">
                <dt className="font-serif text-heading text-app-ink">{t.theme}</dt>
                <dd>
                  <p className="mt-1 text-small leading-relaxed text-app-muted">
                    {t.description}
                  </p>
                  <p className="mt-2 text-micro text-app-faint">
                    {t.papers.length} {t.papers.length === 1 ? "paper" : "papers"}
                    {t.concepts.length > 0 && ` · ${t.concepts.join(", ")}`}
                  </p>
                </dd>
              </div>
            ))}
          </dl>
        )}
      </Section>

      <Section title="Evolution">
        {landscape.evolution && (
          <p className="mb-6 text-body leading-relaxed text-app-ink">{landscape.evolution}</p>
        )}
        {landscape.timeline.length === 0 ? (
          <p className="text-small text-app-muted">No milestones were identified.</p>
        ) : (
          <ol className="relative space-y-5 border-l border-app-border pl-5">
            {landscape.timeline.map((e) => (
              <li key={e.paper_id} className="relative">
                <span
                  aria-hidden="true"
                  className="absolute -left-[1.4375rem] top-1.5 h-1.5 w-1.5 rounded-full bg-app-border-strong"
                />
                <p className="tabular text-micro text-app-faint">{e.year ?? "?"}</p>
                <h3 className="mt-0.5 font-serif text-body text-app-ink">{e.title}</h3>
                <p className="mt-1 text-small leading-relaxed text-app-muted">{e.milestone}</p>
              </li>
            ))}
          </ol>
        )}
      </Section>

      <Section title="Relationships" meta={`${landscape.relationships.length} links`}>
        {landscape.relationships.length === 0 ? (
          <p className="text-small text-app-muted">No relationships were mapped.</p>
        ) : (
          <ul className="space-y-3">
            {landscape.relationships.map((r, i) => (
              <li
                key={`${r.source}-${r.target}-${i}`}
                className="flex flex-wrap items-baseline gap-x-2 gap-y-1 text-small"
              >
                <span className="font-mono text-micro text-app-muted">{r.source}</span>
                <span className="text-app-faint">
                  <span className="text-app-muted">{r.relation}</span>
                  <span aria-hidden="true"> → </span>
                </span>
                <span className="font-mono text-micro text-app-muted">{r.target}</span>
                {/* Years make an "extends" edge readable as a lineage, and an
                    edge pointing backwards in time is visible rather than
                    implied. */}
                {r.source_year != null && r.target_year != null && (
                  <span className="tabular text-micro text-app-faint">
                    {r.source_year} → {r.target_year}
                  </span>
                )}
                {/* The basis is the whole point: a bare inference must not be
                    displayed as documented history, so it is labelled in words
                    rather than left to a colour to convey. */}
                <span
                  className={`text-micro ${
                    r.basis === "inferred" ? "text-app-warn" : "text-app-faint"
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
        )}
      </Section>

      <Section title="Reading path" meta={`${landscape.reading_path.length} papers`}>
        {landscape.reading_path.length === 0 ? (
          <p className="text-small text-app-muted">No reading order could be built.</p>
        ) : (
          <ol className="space-y-6">
            {landscape.reading_path.map((s, i) => (
              <li key={s.paper_id} className="flex gap-4 border-t border-app-border pt-5 first:border-0 first:pt-0">
                <span className="tabular shrink-0 pt-0.5 text-body text-app-faint">{i + 1}</span>
                <div className="min-w-0">
                  <h3 className="font-serif text-heading leading-snug text-app-ink">{s.title}</h3>
                  {s.reason_to_read && (
                    <p className="mt-1.5 text-small leading-relaxed text-app-muted">
                      {s.reason_to_read}
                    </p>
                  )}
                  {s.what_to_learn && (
                    <p className="mt-2 text-small leading-relaxed text-app-ink">
                      <span className="text-app-faint">What to learn </span>
                      {s.what_to_learn}
                    </p>
                  )}
                  {s.prerequisite.length > 0 && (
                    <p className="mt-1.5 text-micro text-app-faint">
                      Prerequisites: {s.prerequisite.join(", ")}
                    </p>
                  )}
                </div>
              </li>
            ))}
          </ol>
        )}
      </Section>

      <Section title="Current directions" meta={`${landscape.current_directions.length} papers`}>
        {landscape.current_directions.length === 0 ? (
          <p className="text-small text-app-muted">No current directions were identified.</p>
        ) : (
          <ul className="space-y-3">
            {landscape.current_directions.map((c) => (
              <li key={c.paper_id} className="text-small leading-relaxed">
                <span className="font-serif text-body text-app-ink">{c.title}</span>
                <span className="text-app-muted"> — {c.key_idea}</span>
              </li>
            ))}
          </ul>
        )}
      </Section>

      <Section title="Sources" meta={`${landscape.sources.length} papers`}>
        {landscape.sources.length === 0 ? (
          <p className="text-small text-app-muted">No sources were recorded for this run.</p>
        ) : (
          <ol className="space-y-2">
            {landscape.sources.map((s, i) => (
              <li key={s.paper_id} className="flex gap-3 text-small">
                {researchId ? (
                  <SourceChip index={i + 1} paperId={s.paper_id} runId={researchId} />
                ) : (
                  <span className="tabular shrink-0 text-micro text-app-faint">[{i + 1}]</span>
                )}
                <span className="min-w-0">
                  <a
                    href={`https://arxiv.org/abs/${s.paper_id}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="focus-ring rounded-xs text-app-ink underline decoration-app-border underline-offset-[3px] transition-colors hover:text-app-accent hover:decoration-app-accent"
                  >
                    {s.title}
                  </a>
                  {s.year != null && <span className="tabular text-app-faint"> {s.year}</span>}
                </span>
              </li>
            ))}
          </ol>
        )}
        <p className="mt-6 text-micro text-app-faint">
          Thank you to arXiv for use of its open access interoperability.
        </p>
      </Section>
    </div>
  );
}