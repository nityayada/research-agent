"use client";

interface ArchitectureNode {
  label: string;
  caption?: string;
}

type DiagramMode = "flow" | "parts";

interface Parsed {
  nodes: ArchitectureNode[];
  mode: DiagramMode;
}

const ARROW_SEP = /\s*(?:→|->|⇒|=>|-->|—>|\|)\s*/g;
const MAX_LINE_CHARS = 26;
const MAX_LABEL_LINES = 3;
const MAX_CAPTION_LINES = 3;

// Prose that enumerates the pieces of an architecture ("The framework consists
// of A, B, and C", "Three modules: A; B; C") rather than a data-flow chain.
const PROSE_INTRO = /\b(?:consists? of|comprised of|composed of|made up of|is built from|includes?|comprises)\b/i;
const PROSE_HEADER = /\b(?:modules?|components?|parts?|stages?|steps?|layers?|blocks?|subsystems?)\s*[:—-]\s*/i;

function wrap(text: string, max = MAX_LINE_CHARS, maxLines = MAX_LABEL_LINES): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  const lines: string[] = [];
  let current = "";
  for (const word of words) {
    if (current && current.length + 1 + word.length > max) {
      lines.push(current);
      current = word;
    } else {
      current = current ? `${current} ${word}` : word;
    }
  }
  if (current) lines.push(current);
  if (lines.length > maxLines) {
    const kept = lines.slice(0, maxLines);
    kept[maxLines - 1] = `${kept[maxLines - 1].replace(/…$/, "")}…`;
    return kept;
  }
  return lines.length ? lines : [text];
}

function stripBullets(text: string): string {
  return text
    .split("\n")
    .map((line) => line.replace(/^\s*(?:[-•*]|\d+[.)])\s*/, "").trim())
    .filter(Boolean)
    .join("\n")
    .replace(/[{}]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function splitIntoParts(text: string): string[] {
  // Normalize the Oxford comma form "A, B, and C" so "and" never glues the
  // last component to the previous one, then split on commas/semicolons.
  const normalized = text.replace(/\s+and\s+/gi, ", ");
  return normalized
    .split(/\s*(?:,|;|&)\s*/)
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => s.replace(/\.+$/, "").trim());
}

function parsePartsText(text: string): ArchitectureNode[] | null {
  const cleaned = stripBullets(text);
  if (!cleaned) return null;

  const tryBody = (body: string): ArchitectureNode[] | null => {
    const segments = splitIntoParts(body);
    if (segments.length < 2) return null;
    return segments.map(partsToNode);
  };

  // Header form wins ("Components: A, B, C"), then verb form
  // ("The framework consists of A, B, and C").
  const header = cleaned.match(PROSE_HEADER);
  if (header) {
    const nodes = tryBody(cleaned.slice((header.index ?? 0) + header[0].length));
    if (nodes) return nodes;
  }
  const intro = cleaned.match(PROSE_INTRO);
  if (intro && intro.index != null) {
    const nodes = tryBody(cleaned.slice(intro.index + intro[0].length));
    if (nodes) return nodes;
  }
  return null;
}

function partsToNode(segment: string): ArchitectureNode {
  // "a pre-transformer for preprocessing" / "an encoder to produce tokens"
  const clause = segment.match(/^(?:a |an |the )?(.+?)\s+(for|to)\s+(.+)$/i);
  if (clause) {
    const label = clause[1].trim();
    const caption = `${clause[2].toLowerCase()} ${clause[3].trim()}`;
    const existing = toNode(label);
    return { ...existing, caption: caption };
  }
  return toNode(segment);
}

function parseArchitecture(text: string): Parsed | null {
  const cleaned = stripBullets(text);
  if (!cleaned) return null;

  const byArrows = cleaned.split(ARROW_SEP).map((s) => s.trim()).filter(Boolean);
  if (byArrows.length >= 2) return { nodes: byArrows.map(toNode), mode: "flow" };

  // Prose enumeration like "…consists of A, B, and C" renders as a parts
  // stack (no arrows): flow order isn't implied by "and".
  const proseParts = parsePartsText(text);
  if (proseParts) return { nodes: proseParts, mode: "parts" };

  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
  const stripped = lines.map((l) => l.replace(/^\s*(?:[-•*]|\d+[.)])\s*/, "").trim()).filter(Boolean);
  if (stripped.length >= 2) return { nodes: stripped.map(toNode), mode: "flow" };

  return null;
}

function toNode(segment: string): ArchitectureNode {
  const match = segment.match(/^(.+?)\s*\(([^)]+)\)\s*$/);
  if (match) return { label: match[1].trim(), caption: match[2].trim() };
  return { label: segment };
}

const BLOCK_W = 320;
const GAP = 30;
const PAD_Y = 12;
const LINE_H = 18;
const CAPTION_LINE_H = 15;

export default function ArchitectureDiagram({
  text,
  emptyText,
}: {
  text: string;
  emptyText?: string;
}) {
  const parsed = parseArchitecture(text);
  if (!parsed || parsed.nodes.length < 2) {
    return (
      <div>
        <p className="mb-2 text-xs text-app-muted">
          Couldn&apos;t sketch a diagram from the extracted text — shown as written.
        </p>
        <p className="whitespace-pre-wrap rounded-lg border border-app-border bg-app-card p-4 text-sm leading-relaxed text-app-ink">
          {text || emptyText || "—"}
        </p>
      </div>
    );
  }

  const nodes = parsed.nodes;
  const mode = parsed.mode;
  const rendered = nodes.map((n) => ({
    labelLines: wrap(n.label),
    captionLines: n.caption ? wrap(n.caption, 30, MAX_CAPTION_LINES) : null,
  }));

  const heights = rendered.map((r) => {
    const labelH = r.labelLines.length * LINE_H;
    const captionH = r.captionLines ? r.captionLines.length * CAPTION_LINE_H + 5 : 0;
    return PAD_Y * 2 + labelH + captionH;
  });

  const positions: number[] = [];
  // Parts stacks don't carry arrows, so pack them tighter than a flow chain.
  const gap = mode === "flow" ? GAP : Math.round(GAP * 0.45);
  const totalHeight =
    heights.reduce((acc, h, i) => {
      positions[i] = acc;
      return acc + h + gap;
    }, 0) - gap;

  const centerX = BLOCK_W / 2 + 30;

  return (
    <div>
      <p className="mb-3 text-xs text-app-muted">
        {mode === "flow"
          ? "Auto-drawn from the extracted architecture text — arrows show data flow."
          : "Auto-drawn from the extracted architecture text — components of the design."}
      </p>
      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 380 ${totalHeight + 10}`}
          role="img"
          aria-label="Architecture flow diagram"
          className="h-auto w-full"
        >
          {rendered.map((r, i) => {
            const y = positions[i];
            const h = heights[i];
            return (
              <g key={i}>
                <rect
                  x={centerX - BLOCK_W / 2}
                  y={y}
                  width={BLOCK_W}
                  height={h}
                  rx={10}
                  className="fill-app-surface stroke-app-border"
                  strokeWidth={1.5}
                />
                {r.labelLines.map((line, li) => (
                  <text
                    key={`l${li}`}
                    x={centerX}
                    y={y + PAD_Y + LINE_H / 2 + li * LINE_H}
                    textAnchor="middle"
                    className="fill-app-ink"
                    fontSize={13}
                    fontWeight={600}
                  >
                    {line}
                  </text>
                ))}
                {r.captionLines &&
                  r.captionLines.map((line, li) => (
                    <text
                      key={`c${li}`}
                      x={centerX}
                      y={y + PAD_Y + r.labelLines.length * LINE_H + 5 + (li + 1) * CAPTION_LINE_H - CAPTION_LINE_H / 2}
                      textAnchor="middle"
                      className="fill-app-muted"
                      fontSize={11}
                    >
                      {line}
                    </text>
                  ))}
                {mode === "flow" && i < nodes.length - 1 && (
                  <g className="stroke-app-accent" strokeWidth={2} fill={undefined} key={`a${i}`}>
                    <line
                      x1={centerX}
                      y1={y + h}
                      x2={centerX}
                      y2={y + h + gap}
                    />
                    <path d={`M ${centerX} ${y + h + gap} l -4.5 -8 h 9 Z`} className="fill-app-accent" stroke={undefined} />
                  </g>
                )}
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}