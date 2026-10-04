"use client";

import { useId, useState, type ReactNode } from "react";

/**
 * A show/hide region built on a button rather than `<details>`.
 *
 * `<details>` cannot be styled reliably across the disclosure triangle, and
 * this needs to sit inside a flex row with a control on the right, so the
 * expanded state is owned here. `aria-expanded` plus `aria-controls` are what
 * let a screen reader announce the change; the height animation is pure CSS.
 */
export default function Disclosure({
  label,
  children,
  defaultOpen = false,
  align = "start",
  summary,
}: {
  label: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  align?: "start" | "end";
  summary?: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const panelId = useId();

  return (
    <div className={align === "end" ? "text-right" : undefined}>
      <button
        type="button"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen((v) => !v)}
        className={`focus-ring group inline-flex items-center gap-1.5 rounded-xs text-small text-app-muted transition-colors hover:text-app-heading ${
          align === "end" ? "flex-row-reverse" : ""
        }`}
      >
        {label}
        <Chevron open={open} />
      </button>
      <div className="collapse-grid" data-open={open}>
        <div id={panelId} className="collapse-inner">
          <div className="mt-3">{summary}</div>
          {children}
        </div>
      </div>
    </div>
  );
}

function Chevron({ open }: { open: boolean }) {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 12 12"
      className={`h-2.5 w-2.5 shrink-0 transition-transform duration-200 ${
        open ? "rotate-90" : ""
      }`}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M4.5 2.5 8 6l-3.5 3.5" />
    </svg>
  );
}