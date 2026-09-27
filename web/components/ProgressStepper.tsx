const PIPELINE_STAGES = [
  "expand queries",
  "discover papers",
  "rank candidates",
  "parse PDFs",
  "extract insights",
  "map themes & relationships",
  "build timeline",
  "reading path",
  "landscape",
];

export default function ProgressStepper({
  stage,
  progress,
}: {
  stage: string;
  progress: number;
}) {
  const done = stage === "completed";
  const activeIndex = done
    ? PIPELINE_STAGES.length
    : Math.min(
        PIPELINE_STAGES.length - 1,
        Math.floor(progress * PIPELINE_STAGES.length),
      );

  return (
    <div className="rounded-xl border border-app-border bg-app-surface p-4">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-sm font-medium text-app-ink">
          Stage: {stage}
        </span>
        <span className="text-sm text-app-muted">{Math.round(progress * 100)}%</span>
      </div>
      <div className="h-2 overflow-hidden rounded-full bg-app-border">
        <div
          className="h-full rounded-full bg-app-accent transition-all"
          style={{ width: `${Math.round(progress * 100)}%` }}
        />
      </div>
      <ol className="mt-3 grid gap-x-6 gap-y-1 sm:grid-cols-2">
        {PIPELINE_STAGES.map((name, i) => (
          <li
            key={name}
            className={`text-sm ${
              i < activeIndex || done
                ? "text-app-ink"
                : i === activeIndex
                  ? "font-medium text-app-accent"
                  : "text-app-muted"
            }`}
          >
            {i < activeIndex || done ? "✓ " : i === activeIndex ? "→ " : "· "}
            {name}
          </li>
        ))}
      </ol>
    </div>
  );
}