import Link from "next/link";

/**
 * A citation marker that points somewhere.
 *
 * Deliberately not a pill: a rounded chip per source turns the reference list
 * into a bag of badges. This is a superscript-style link with a hover
 * underline, which stays legible as a list grows and reads as a link.
 */
export default function SourceChip({
  index,
  paperId,
  runId,
}: {
  index: number;
  paperId: string;
  runId: string;
}) {
  return (
    <Link
      href={`/research/${runId}/papers/${paperId}`}
      className="focus-ring tabular rounded-xs font-mono text-micro text-app-accent underline decoration-app-accent/30 underline-offset-2 transition-colors hover:decoration-app-accent"
    >
      [{index}]
    </Link>
  );
}