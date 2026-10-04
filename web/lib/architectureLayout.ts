import type {
  ArchitectureEdge,
  ArchitectureGraph,
  ArchitectureNode,
  ArchitectureRelationship,
  EvidenceSourceType,
  VerificationStatus,
} from "./api";

/**
 * Turn a verified architecture graph into laid-out React Flow nodes and edges.
 *
 * Kept separate from the React component so the layout — the part with the
 * actual decisions in it — can be reasoned about and tested without a DOM.
 *
 * The layout is by *group lane* rather than by graph theory. An architecture
 * diagram is overwhelmingly a set of subsystems ("encoder", "decoder",
 * "backbone") each containing a chain of blocks, and a lane per group with a
 * vertical order inside it matches how a reader expects to see the paper. A
 * force layout would drift the same graph differently on every render and
 * would imply distances the paper never stated.
 */

export interface LaidOutNode {
  id: string;
  type: "arch";
  position: { x: number; y: number };
  data: NodeData;
}

/**
 * Declared as a type alias, not an interface: React Flow's `Node<T>` constrains
 * `T` to `Record<string, unknown>`, and only type aliases get the implicit index
 * signature that satisfies it.
 */
export type NodeData = {
  node: ArchitectureNode;
  width: number;
};

export interface LaidOutEdge {
  id: string;
  source: string;
  target: string;
  type: "arch";
  data: EdgeData;
}

export type EdgeData = {
  relationship: ArchitectureRelationship;
  verification_status: VerificationStatus;
  quote: string | null;
  page: number | null;
};

export const NODE_WIDTH = 208;
export const NODE_GAP_Y = 92;
export const LANE_GAP_X = 288;
const MAX_COLUMNS = 3;

export const RELATIONSHIP_LABELS: Record<ArchitectureRelationship, string> = {
  data_flow: "feeds",
  contains: "contains",
  residual: "residual",
  stacked: "stacked",
  parallel: "parallel",
  attends: "attends",
  other: "",
};

/**
 * Whether an edge is drawn solid.
 *
 * A solid arrow is a visual claim that the connection is established. An edge
 * the paper does not state must not look the same as one it does, so unverified
 * edges are dashed — and `inferred`/`unknown` edges are additionally marked in
 * the legend, because dashed alone reads as styling rather than as doubt.
 */
export function edgeIsDashed(status: VerificationStatus): boolean {
  return status !== "text_supported";
}

export function isVerified(status: VerificationStatus): boolean {
  return status === "text_supported" || status === "component_verified";
}

/** The lane a node belongs in. Ungrouped nodes share a trailing lane. */
function laneOf(node: ArchitectureNode, groups: string[]): string {
  if (node.group && groups.includes(node.group)) return node.group;
  if (node.group) return node.group;
  return "";
}

export function layoutGraph(graph: ArchitectureGraph): {
  nodes: LaidOutNode[];
  edges: LaidOutEdge[];
  laneCount: number;
} {
  const groups = graph.groups.length > 0 ? graph.groups : [];
  const lanes = new Map<string, ArchitectureNode[]>();
  for (const node of graph.nodes) {
    const lane = laneOf(node, groups);
    const bucket = lanes.get(lane);
    if (bucket) bucket.push(node);
    else lanes.set(lane, [node]);
  }

  // Lanes in the order the paper names them, then anything the extractor
  // attached to a node but did not list, then the ungrouped remainder last.
  const declared = groups.filter((g) => lanes.has(g));
  const undeclared = [...lanes.keys()].filter(
    (k) => k && !groups.includes(k),
  );
  const laneOrder = [...declared, ...undeclared, ...(lanes.has("") ? [""] : [])];
  const visibleLanes = laneOrder.slice(0, MAX_COLUMNS);
  const overflowLane = laneOrder.slice(MAX_COLUMNS);

  const positions = new Map<string, { x: number; y: number }>();
  visibleLanes.forEach((lane, column) => {
    // Centre each lane vertically so a short lane sits beside, not above, a
    // long one; a column of one node at the top of the canvas reads as a
    // separate diagram.
    const bucket = lanes.get(lane) ?? [];
    const laneHeight = bucket.length * NODE_GAP_Y - (NODE_GAP_Y - 60);
    const offset = Math.max(0, (MAX_LANE_HEIGHT - laneHeight) / 2);
    bucket.forEach((node, row) => {
      positions.set(node.id, {
        x: column * LANE_GAP_X,
        y: offset + row * NODE_GAP_Y,
      });
    });
  });

  // Nodes from lanes past the cap are stacked under the last visible lane
  // rather than dropped: hiding them would silently lose a component the
  // paper did establish.
  let overflowRow = Math.max(
    0,
    ...visibleLanes.map((lane) => (lanes.get(lane) ?? []).length),
  );
  for (const lane of overflowLane) {
    for (const node of lanes.get(lane) ?? []) {
      positions.set(node.id, {
        x: (visibleLanes.length - 1) * LANE_GAP_X,
        y: overflowRow * NODE_GAP_Y + 60,
      });
      overflowRow += 1;
    }
  }

  const nodes: LaidOutNode[] = graph.nodes.map((node) => ({
    id: node.id,
    type: "arch",
    position: positions.get(node.id) ?? { x: 0, y: 0 },
    data: { node, width: NODE_WIDTH },
  }));

  // An edge whose endpoint was not laid out cannot be drawn honestly, so it is
  // dropped rather than pointed at a node that does not exist.
  const placed = new Set(nodes.map((n) => n.id));
  const edges: LaidOutEdge[] = [];
  for (const edge of graph.edges) {
    if (!placed.has(edge.source) || !placed.has(edge.target)) continue;
    if (edge.source === edge.target) continue;
    edges.push({
      id: edge.id || `${edge.source}->${edge.target}`,
      source: edge.source,
      target: edge.target,
      type: "arch",
      data: {
        relationship: edge.relationship,
        verification_status: edge.verification_status,
        quote: edge.quote,
        page: edge.page,
      },
    });
  }

  return { nodes, edges, laneCount: visibleLanes.length };
}

const MAX_LANE_HEIGHT = 520;

/**
 * Nodes with no verified edges at all, and the set of figure ids the graph
 * actually leans on. Used by the panel to explain what the diagram rests on.
 */
export function graphSummary(graph: ArchitectureGraph): {
  verifiedNodes: number;
  verifiedEdges: number;
  figureIds: string[];
  unverifiedEdges: number;
} {
  const verifiedNodes = graph.nodes.filter((n) =>
    isVerified(n.verification_status),
  ).length;
  const verifiedEdges = graph.edges.filter((e) =>
    isVerified(e.verification_status),
  ).length;
  const figureIds = [
    ...new Set(
      graph.nodes
        .map((n) => n.figure_id)
        .filter((id): id is string => Boolean(id)),
    ),
  ];
  return {
    verifiedNodes,
    verifiedEdges,
    figureIds,
    unverifiedEdges: graph.edges.length - verifiedEdges,
  };
}

export function edgeTooltip(edge: ArchitectureEdge): string {
  const label = RELATIONSHIP_LABELS[edge.relationship] || edge.relationship;
  return edge.quote
    ? `${label} — “${edge.quote}”`
    : `${label} — no supporting quote in the paper`;
}

export function sourceLabel(source: EvidenceSourceType): string {
  switch (source) {
    case "figure_ocr":
      return "figure";
    case "caption":
      return "caption";
    case "full_text":
      return "text";
    default:
      return "unverified";
  }
}
