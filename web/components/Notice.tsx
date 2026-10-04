import type { ReactNode } from "react";

type Tone = "neutral" | "accent" | "danger";

const TONES: Record<Tone, string> = {
  neutral: "border-app-border-strong",
  accent: "border-app-accent",
  danger: "border-app-danger",
};

/**
 * An inline note, set as a rule in the margin rather than a filled box.
 *
 * The previous version was a tinted panel, which made ordinary run metadata
 * compete with real errors for attention — a box implies "you need to act on
 * this". A hairline rule says "worth knowing" without the alarm, so severity is
 * carried by the rule's weight and the label rather than by colour alone.
 */
export default function Notice({
  tone = "neutral",
  title,
  children,
  action,
}: {
  tone?: Tone;
  title?: ReactNode;
  children: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div
      role={tone === "danger" ? "alert" : "note"}
      className={`border-l-2 ${TONES[tone]} py-0.5 pl-4 text-small leading-relaxed text-app-muted`}
    >
      {title && (
        <p className="mb-0.5 font-medium text-app-heading">
          {title}
        </p>
      )}
      <div className={title ? "text-app-ink" : undefined}>{children}</div>
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}