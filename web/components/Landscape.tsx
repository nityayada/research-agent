import type { Landscape } from "@/lib/api";

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
      <h2 className="mb-3 text-xl font-semibold text-zinc-900 dark:text-zinc-50">{title}</h2>
      {children}
    </section>
  );
}

export default function LandscapeView({ landscape }: { landscape: Landscape }) {
  return (
    <div className="space-y-6">
      <Section title="Overview">
        <p className="text-zinc-700 dark:text-zinc-300">{landscape.overview}</p>
      </Section>

      <Section title={`Key Papers (${landscape.key_papers.length})`}>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-zinc-200 text-zinc-500 dark:border-zinc-700">
                <th className="py-2 pr-4">Title</th>
                <th className="py-2 pr-4">Year</th>
                <th className="py-2 pr-4">Role</th>
                <th className="py-2">Why it matters</th>
              </tr>
            </thead>
            <tbody>
              {landscape.key_papers.map((p) => (
                <tr key={p.paper_id} className="border-b border-zinc-100 dark:border-zinc-800">
                  <td className="py-2 pr-4 font-medium">{p.title}</td>
                  <td className="py-2 pr-4">{p.year ?? "—"}</td>
                  <td className="py-2 pr-4">
                    {p.role && (
                      <span className="rounded-full bg-zinc-100 px-2 py-0.5 text-xs dark:bg-zinc-800">
                        {p.role}
                      </span>
                    )}
                  </td>
                  <td className="py-2 text-zinc-600 dark:text-zinc-400">{p.why_it_matters}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>

      <Section title={`Research Themes (${landscape.themes.length})`}>
        <div className="grid gap-3 sm:grid-cols-2">
          {landscape.themes.map((t) => (
            <div key={t.theme} className="rounded-md border border-zinc-200 p-3 dark:border-zinc-700">
              <h3 className="font-medium">{t.theme}</h3>
              <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-400">{t.description}</p>
              <p className="mt-2 text-xs text-zinc-500">
                {t.papers.length} papers · {t.concepts.join(", ")}
              </p>
            </div>
          ))}
        </div>
      </Section>

      <Section title="Evolution">
        <p className="mb-3 font-mono text-sm text-zinc-600 dark:text-zinc-400">{landscape.evolution}</p>
        <ol className="relative space-y-3 border-l border-zinc-200 pl-4 dark:border-zinc-700">
          {landscape.timeline.map((e) => (
            <li key={e.paper_id}>
              <span className="text-sm font-medium">{e.year ?? "?"} — {e.title}</span>
              <p className="text-sm text-zinc-600 dark:text-zinc-400">{e.milestone}</p>
            </li>
          ))}
        </ol>
      </Section>

      <Section title={`Paper Relationships (${landscape.relationships.length})`}>
        <ul className="space-y-2 text-sm">
          {landscape.relationships.map((r, i) => (
            <li key={`${r.source}-${r.target}-${i}`}>
              <code className="rounded bg-zinc-100 px-1 dark:bg-zinc-800">{r.source}</code>
              <span className="mx-2 font-medium text-zinc-700 dark:text-zinc-300">—{r.relation}→</span>
              <code className="rounded bg-zinc-100 px-1 dark:bg-zinc-800">{r.target}</code>
              <span className="ml-2 text-xs text-zinc-500">({Math.round(r.confidence * 100)}%)</span>
            </li>
          ))}
        </ul>
      </Section>

      <Section title={`Reading Path (${landscape.reading_path.length})`}>
        <ol className="space-y-3">
          {landscape.reading_path.map((s, i) => (
            <li key={s.paper_id} className="rounded-md border border-zinc-200 p-3 dark:border-zinc-700">
              <p className="font-medium">
                {i + 1}. {s.title}
              </p>
              <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-400">{s.reason_to_read}</p>
              <p className="mt-1 text-sm">
                <span className="font-medium">Learn: </span>{s.what_to_learn}
              </p>
              {s.prerequisite.length > 0 && (
                <p className="mt-1 text-xs text-zinc-500">Prerequisites: {s.prerequisite.join(", ")}</p>
              )}
            </li>
          ))}
        </ol>
      </Section>

      <Section title="Current Directions">
        <ul className="space-y-2">
          {landscape.current_directions.map((c) => (
            <li key={c.paper_id} className="text-sm">
              <span className="font-medium">{c.title}</span>
              <span className="text-zinc-600 dark:text-zinc-400"> — {c.key_idea}</span>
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
                className="text-blue-600 underline dark:text-blue-400"
              >
                {s.title}
              </a>
              <span className="ml-2 text-zinc-500">({s.year ?? "?"})</span>
            </li>
          ))}
        </ul>
        <p className="mt-4 text-xs text-zinc-500 dark:text-zinc-400">
          Thank you to arXiv for use of its open access interoperability.
        </p>
      </Section>
    </div>
  );
}
