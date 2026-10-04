"use client";

import "@xyflow/react/dist/style.css";
import {
  Background,
  BackgroundVariant,
  BaseEdge,
  Controls,
  EdgeLabelRenderer,
  getSmoothStepPath,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  useEdgesState,
  useNodesState,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { ArchitectureGraph, PaperFigure, VerificationStatus } from "@/lib/api";
import {
  RELATIONSHIP_LABELS,
  edgeIsDashed,
  graphSummary,
  isVerified,
  layoutGraph,
  sourceLabel,
  type EdgeData,
  type NodeData,
} from "@/lib/architectureLayout";

/**
 * Evidence styling. A node or edge carries its own verification, so the
 * diagram must never present an unverified claim with the same weight as a
 * quoted one.
 */
const VERIFICATION_STYLES: Record<VerificationStatus, { ring: string; dot: string; label: string }> = {
  text_supported: {
    ring: "border-app-accent/70",
    dot: "bg-app-accent",
    label: "stated in text",
  },
  component_verified: {
    ring: "border-app-success",
    dot: "bg-app-success",
    label: "seen in figure",
  },
  inferred: {
    ring: "border-app-warn border-dashed",
    dot: "bg-app-warn",
    label: "inferred",
  },
  unknown: {
    ring: "border-app-border border-dashed",
    dot: "bg-app-muted",
    label: "unverified",
  },
};

const TYPOLOGY_TINT: Record<string, string> = {
  encoder: "bg-app-accent-soft",
  decoder: "bg-app-surface-2",
  attention: "bg-app-accent-soft/60",
  feedforward: "bg-app-surface-2",
  embedding: "bg-app-surface-2",
};

function ArchNode({ data }: NodeProps<Node<NodeData>>) {
  const { node, width } = data;
  const style = VERIFICATION_STYLES[node.verification_status] ?? VERIFICATION_STYLES.unknown;
  const tint = TYPOLOGY_TINT[node.typology] ?? "bg-app-surface";
  return (
    <div
      style={{ width }}
      className={`rounded-sm border ${style.ring} ${tint} px-3 py-2`}
      title={node.quote ? `“${node.quote}”` : "No supporting quote"}
    >
      <Handle type="target" position={Position.Left} className="!h-1.5 !w-1.5 !border-0 !bg-app-muted" />
      <div className="flex items-start gap-1.5">
        <span className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${style.dot}`} aria-hidden />
        <div className="min-w-0">
          <p className="truncate text-small font-medium leading-tight text-app-heading">
            {node.name || node.id}
          </p>
          <p className="mt-0.5 truncate text-micro text-app-muted">
            {node.repeat_count != null ? `×${node.repeat_count} · ` : ""}
            {sourceLabel(node.source_type)}
            {node.figure_id ? ` ${node.figure_id}` : ""}
          </p>
        </div>
      </div>
      <Handle type="source" position={Position.Right} className="!h-1.5 !w-1.5 !border-0 !bg-app-muted" />
    </div>
  );
}

function ArchEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  data,
  markerEnd,
}: EdgeProps<Edge<EdgeData>>) {
  const edge = data;
  const [path, labelX, labelY] = getSmoothStepPath({
    sourceX,
    sourceY,
    targetX,
    targetY,
    sourcePosition,
    targetPosition,
  });
  const label = RELATIONSHIP_LABELS[edge?.relationship ?? "other"];
  const verified = isVerified(edge?.verification_status ?? "unknown");
  return (
    <>
      <BaseEdge
        id={id}
        path={path}
        markerEnd={markerEnd}
        style={{
          strokeWidth: verified ? 1.8 : 1.2,
          stroke: verified ? "var(--app-accent)" : "var(--app-muted)",
          strokeDasharray: edgeIsDashed(edge?.verification_status ?? "unknown")
            ? "5 4"
            : undefined,
          opacity: verified ? 0.95 : 0.5,
        }}
      />
      {label && (
        <EdgeLabelRenderer>
          <div
            className="pointer-events-none absolute rounded-xs bg-app-surface px-1 text-micro text-app-muted"
            style={{ transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)` }}
          >
            {label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
}

const nodeTypes = { arch: ArchNode };
const edgeTypes = { arch: ArchEdge };

function FigurePanel({ figures, ids }: { figures: PaperFigure[]; ids: string[] }) {
  const relevant = figures.filter((f) => ids.includes(f.figure_key));
  if (relevant.length === 0) return null;
  return (
    <div className="border-t border-app-border px-3 py-2">
      <p className="text-micro text-app-faint">Read from figures</p>
      <ul className="mt-1.5 space-y-1.5">
        {relevant.map((f) => (
          <li key={f.figure_key} className="text-micro leading-relaxed text-app-ink">
            <span className="text-app-muted">
              {f.figure_number != null ? `Figure ${f.figure_number}` : f.figure_key}
            </span>{" "}
            <span className="tabular text-app-faint">p.{f.page}</span>
            {f.caption && <span className="mt-0.5 block text-app-muted">{f.caption}</span>}
            {f.ocr_error && (
              <span className="block text-app-warn">Labels unavailable: {f.ocr_error}</span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function ArchitectureGraphView({
  graph,
  figures = [],
}: {
  graph: ArchitectureGraph;
  figures?: PaperFigure[];
}) {
  const layout = useMemo(() => layoutGraph(graph), [graph]);
  const summary = useMemo(() => graphSummary(graph), [graph]);
  const [nodes, setNodes, onNodesChange] = useNodesState<Node<NodeData>>(layout.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge<EdgeData>>(layout.edges);
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    setNodes(layout.nodes);
    setEdges(layout.edges);
  }, [layout, setNodes, setEdges]);

  const withMarkers = useMemo(
    () =>
      edges.map((e) => ({
        ...e,
        markerEnd: { type: MarkerType.ArrowClosed, width: 16, height: 16 },
      })),
    [edges],
  );

  const onNodeClick = useCallback((_: unknown, node: Node<NodeData>) => {
    setSelected((cur) => (cur === node.id ? null : node.id));
  }, []);

  const selectedNode = useMemo(
    () => graph.nodes.find((n) => n.id === selected) ?? null,
    [graph.nodes, selected],
  );

  if (graph.nodes.length === 0) return null;

  return (
    <div className="mt-6 overflow-hidden rounded-md border border-app-border">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-app-border bg-app-surface-2 px-3 py-2 text-micro text-app-muted">
        <span className="text-app-ink">{graph.type}</span>
        <span className="tabular">
          {summary.verifiedNodes}/{graph.nodes.length} components sourced
        </span>
        <span className="tabular">
          {summary.verifiedEdges}/{graph.edges.length} connections stated
        </span>
        {graph.partial && (
          <span className="text-app-warn">
            Partial reconstruction{summary.unverifiedEdges > 0 ? " — dashed arrows are not stated in the paper" : ""}
          </span>
        )}
      </div>

      <div className="h-[440px] bg-app-surface">
        <ReactFlow
          nodes={nodes}
          edges={withMarkers}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onNodeClick={onNodeClick}
          onPaneClick={() => setSelected(null)}
          nodesConnectable={false}
          edgesFocusable={false}
          proOptions={{ hideAttribution: true }}
          fitView
          fitViewOptions={{ padding: 0.2, maxZoom: 1.1 }}
          minZoom={0.3}
          maxZoom={1.6}
        >
          <Background variant={BackgroundVariant.Dots} gap={18} size={1} color="var(--app-border)" />
          <Controls showInteractive={false} position="bottom-right" />
        </ReactFlow>
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-app-border px-3 py-2 text-micro text-app-muted">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-4 rounded-xs bg-app-accent" />
          stated in text
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-4 rounded-xs bg-app-success" />
          seen in figure
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-4 rounded-xs border border-dashed border-app-muted" />
          not stated in the paper
        </span>
      </div>

      {(selectedNode || graph.notes.length > 0 || summary.figureIds.length > 0) && (
        <div className="border-t border-app-border px-3 py-3 text-micro leading-relaxed">
          {selectedNode ? (
            <div>
              <p className="text-small text-app-heading">
                {selectedNode.name || selectedNode.id}
              </p>
              {selectedNode.role && (
                <p className="mt-0.5 text-micro text-app-muted">{selectedNode.role}</p>
              )}
              {selectedNode.quote ? (
                <p className="mt-1.5 font-serif text-small italic leading-relaxed text-app-muted">
                  “{selectedNode.quote}”
                </p>
              ) : (
                <p className="mt-1.5 text-micro text-app-warn">
                  No supporting quote in the paper.
                </p>
              )}
              <p className="mt-1 text-micro text-app-faint">
                {VERIFICATION_STYLES[selectedNode.verification_status]?.label}
                {selectedNode.page != null ? ` · p.${selectedNode.page}` : ""}
                {selectedNode.figure_id ? ` · ${selectedNode.figure_id}` : ""}
              </p>
            </div>
          ) : (
            <ul className="space-y-1 text-micro leading-relaxed text-app-muted">
              {graph.notes.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      <FigurePanel figures={figures} ids={summary.figureIds} />
    </div>
  );
}
