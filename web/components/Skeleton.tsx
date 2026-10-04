export function SkeletonLine({ width = "100%" }: { width?: string }) {
  return <span className="skeleton block" style={{ width }} />;
}

/**
 * Placeholder rows that match the shape of the content they stand in for.
 *
 * Widths are fixed rather than random because a jittering placeholder makes the
 * page feel unstable, and the row rhythm is what tells the reader how much
 * text is on its way.
 */
export function SkeletonList({ rows = 3 }: { rows?: number }) {
  return (
    <div aria-hidden="true" className="space-y-2.5">
      {Array.from({ length: rows }, (_, i) => (
        <SkeletonLine key={i} width={i === rows - 1 ? "55%" : i % 3 === 1 ? "88%" : "100%"} />
      ))}
    </div>
  );
}

/**
 * Screen-reader announcement for loading state.
 *
 * `role="status"` + `aria-live="polite"` means a screen reader hears the count
 * once when it appears instead of every re-render, and the shimmer itself is
 * hidden from assistive tech because it carries no information.
 */
export function LoadingLabel({ children }: { children: React.ReactNode }) {
  return (
    <span role="status" aria-live="polite" className="sr-only">
      {children}
    </span>
  );
}