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
    <div className="rounded-lg border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
      <div className="mb-2 flex items-center justify-between">
        <span className="text-sm font-medium text-zinc-700 dark:text-zinc-300">
          Stage: {stage}
        </span>
        <span className="text-sm text-zinc-500">{Math.round(progress * 100)}%</span>
      </div>
      <div className="h-2 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-700">
        <div
          className="h-full rounded-full bg-zinc-900 transition-all dark:bg-zinc-50"
          style={{ width: `${Math.round(progress * 100)}%` }}
        />
      </div>
      <ol className="mt-3 space-y-1">
        {PIPELINE_STAGES.map((name, i) => (
          <li
            key={name}
            className={`text-sm ${
              i < activeIndex || done
                ? "text-zinc-900 dark:text-zinc-100"
                : i === activeIndex
                  ? "font-medium text-zinc-900 dark:text-zinc-100"
                  : "text-zinc-400 dark:text-zinc-600"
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
