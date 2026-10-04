"""Evidence validation harness (deterministic, no LLM calls).

Every stored claim is expected to carry a verbatim quote drawn from its paper.
This harness re-checks those spans against the stored full text (and, when the
citation provides one, against the cited section and page) and emits each item
with a match/mismatch mark. It evaluates the evidence *pipeline* — extraction
prompt/schema, quote grounding, citation fidelity — not the model running it.

Verdicts:
    matched          quote is verbatim in the full text (and, when cited, in
                     the cited section/page whenever that text is available)
    mismatched       quote is not found in the full text word-for-word
    section_mismatch quote is in the text but not inside the cited section
    page_mismatch    quote is in the text but not on the cited page
    figure_matched   the quote is verbatim in a stored figure's OCR text — a
                     raster diagram label is genuinely absent from the text
                     layer, so scoring it "mismatched" would call a true claim
                     fabricated
    figure_mismatch  the claim cites a figure but the span is not in that
                     figure's stored OCR text (a real fabrication)
    no_figure        a figure-sourced claim names no figure, or one that is not
                     stored, so it cannot be checked at all
    no_quote         the item carried no verbatim span (unverifiable by design)
    no_full_text     the paper has no stored full text to verify against

Grade only quote-bearing items in the supported/unverified split: no_quote,
no_full_text and no_figure are reported separately, never conflated with
fabrication. figure_matched counts as supported: it is a verified span, just
from a different stored source than the text layer.

Run:    python -m research_agent.eval.evidence_eval [--paper 1706.03762]
Report: data/eval/evidence_report_<timestamp>.{json,md}
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime

from research_agent.extraction.paper_extractor import _normalize_text, _quote_matches
from research_agent.storage import db as store

_log = logging.getLogger(__name__)

MATCHED = "matched"
MISMATCHED = "mismatched"
SECTION_MISMATCH = "section_mismatch"
PAGE_MISMATCH = "page_mismatch"
FIGURE_MATCHED = "figure_matched"
FIGURE_MISMATCH = "figure_mismatch"
NO_FIGURE = "no_figure"
NO_QUOTE = "no_quote"
NO_FULL_TEXT = "no_full_text"

# A verified span, from either stored source. figure_matched is supported
# because it *is* verified — against the figure's OCR text rather than the
# page text layer, which is the only place a raster diagram label exists.
_GRADED = {MATCHED, MISMATCHED, SECTION_MISMATCH, PAGE_MISMATCH, FIGURE_MATCHED, FIGURE_MISMATCH}
_SUPPORTED = {MATCHED, FIGURE_MATCHED}
_ALL_VERDICTS = tuple(_GRADED) + (NO_FIGURE, NO_QUOTE, NO_FULL_TEXT)


def _page_text(page_texts: list[str], page: int | None) -> str | None:
    if not page_texts or page is None:
        return None
    index = page - 1
    if index < 0 or index >= len(page_texts):
        return None
    return page_texts[index]


def _section_text(sections: list[dict], title: str | None) -> str | None:
    if not sections or not title:
        return None
    wanted = title.strip().casefold()
    for section in sections:
        if not isinstance(section, dict):
            continue
        if (section.get("title") or "").strip().casefold() == wanted:
            return section.get("content") or ""
    return None


def evaluate_span(
    quote: str | None,
    *,
    full_text_norm: str,
    page_texts: list[str] | None = None,
    page: int | None = None,
    sections: list[dict] | None = None,
    section_title: str | None = None,
) -> tuple[str, str]:
    """Verify one claim's verbatim span; returns (verdict, note).

    A hard mismatch on the full text wins. Section/page citations are judged
    only when we actually hold that text; a missing page-texts range or an
    uncited section is reported as a note, never as a fabricated mismatch.
    """
    if not quote or not quote.strip():
        return NO_QUOTE, "item carried no verbatim quote"
    if not full_text_norm:
        return NO_FULL_TEXT, "no stored full text to verify against"
    if not _quote_matches(quote, full_text_norm):
        return MISMATCHED, "quote not found verbatim in the full text"

    page_text = _page_text(page_texts or [], page) if page_texts is not None else None
    if page is not None and page_texts is not None:
        if page_text is None:
            return MATCHED, "quote found; cited page outside the stored pages"
        if not _quote_matches(quote, _normalize_text(page_text)):
            return PAGE_MISMATCH, "quote in the text but not on the cited page"
    section = _section_text(sections or [], section_title) if sections is not None else None
    if section_title and sections is not None:
        if section is None:
            return MATCHED, "quote found; cited section not in the section map"
        if not _quote_matches(quote, _normalize_text(section)):
            return SECTION_MISMATCH, "quote in the text but not inside the cited section"
    return MATCHED, "quote verified verbatim"


def _figure_ocr_index(figures: list[dict] | None) -> dict[str, str]:
    """Searchable text per figure key.

    Mirrors the validator's surface (ocr_text + text_text + caption) rather
    than OCR alone. A caption-sourced or vector-figure claim that the pipeline
    accepts was previously graded ``no_figure`` here, which reported a true
    claim as unsupported and made the harness disagree with production.
    """
    texts: dict[str, str] = {}
    for f in figures or []:
        if not isinstance(f, dict) or not f.get("figure_key"):
            continue
        parts = [str(f.get(k) or "") for k in ("ocr_text", "text_text", "caption")]
        joined = "\n".join(p for p in parts if p)
        if joined:
            texts[str(f["figure_key"])] = joined
    return texts


def evaluate_figure_span(
    quote: str | None,
    figure_id: str | None,
    ocr_index: dict[str, str],
) -> tuple[str, str]:
    """Verify a figure-sourced claim against the stored figure's OCR text.

    The stored rows are the only accepted source. A claim that names a figure we
    do not hold is unverifiable, not verified and not fabricated, so it gets its
    own verdict rather than being reported as a mismatch.
    """
    if not quote or not quote.strip():
        return NO_QUOTE, "item carried no verbatim quote"
    if not figure_id:
        return NO_FIGURE, "figure-sourced claim names no figure"
    if figure_id not in ocr_index:
        return NO_FIGURE, f"no stored OCR text for figure {figure_id}"
    if _quote_matches(quote, _normalize_text(ocr_index[figure_id])):
        return FIGURE_MATCHED, f"quote found verbatim in the OCR text of figure {figure_id}"
    return FIGURE_MISMATCH, f"quote not found in the OCR text of figure {figure_id}"


def _row(kind: str, claim: str, item, verdict: str, note: str, **extra) -> dict:
    """One report row, shaped so the markdown table and the JSON agree."""
    row = {
        "kind": kind,
        "claim": claim or "",
        "name": getattr(item, "name", "") or "",
        "typology": (
            item.typology.value
            if getattr(item, "typology", None) is not None
            else ""
        ),
        "quote": getattr(item, "quote", None),
        "section": getattr(item, "section", None),
        "page": getattr(item, "page", None),
        "verdict": verdict,
        "note": note,
    }
    row.update(extra)
    return row


def evaluate_paper(insight, document: dict | None) -> dict:
    """Mark every evidence, component, and graph claim of one paper."""
    full_text = (document or {}).get("text") or ""
    page_texts = (document or {}).get("page_texts") or []
    sections = (document or {}).get("sections") or []
    ocr_index = _figure_ocr_index((document or {}).get("figures"))
    rows: list[dict] = []

    has_doc = bool(full_text)
    full_text_norm = _normalize_text(full_text) if has_doc else ""

    for item in insight.evidence or []:
        verdict, note = evaluate_span(
            getattr(item, "quote", None),
            full_text_norm=full_text_norm,
            page_texts=page_texts,
            page=getattr(item, "page", None),
            sections=sections,
            section_title=getattr(item, "section", None),
        )
        rows.append(_row("evidence", getattr(item, "claim", ""), item, verdict, note))

    for component in insight.architecture_components or []:
        if getattr(component, "source_type", None) is not None and (
            component.source_type.value == "figure_ocr"
        ):
            verdict, note = evaluate_figure_span(
                getattr(component, "quote", None),
                getattr(component, "figure_id", None),
                ocr_index,
            )
        else:
            verdict, note = evaluate_span(
                getattr(component, "quote", None),
                full_text_norm=full_text_norm,
                page_texts=page_texts,
                page=getattr(component, "page", None),
                sections=sections,
                section_title=getattr(component, "section", None),
            )
        rows.append(
            _row(
                "component",
                getattr(component, "name", ""),
                component,
                verdict,
                note,
                source_type=getattr(component, "source_type", None).value
                if getattr(component, "source_type", None) is not None
                else "",
                figure_id=getattr(component, "figure_id", None),
            )
        )

    rows.extend(_graph_rows(insight, full_text_norm, page_texts, sections, ocr_index))

    counts = {v: 0 for v in _ALL_VERDICTS}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    graded = sum(counts[v] for v in _GRADED)
    supported = sum(counts[v] for v in _SUPPORTED)
    graph = insight.architecture_graph
    node_rows = [r for r in rows if r["kind"] == "graph_node"]
    edge_rows = [r for r in rows if r["kind"] == "graph_edge"]
    return {
        "paper_id": insight.paper_id,
        "source_scope": insight.source_scope,
        "items": rows,
        "counts": counts,
        "supported": supported,
        "graded": graded,
        "supported_pct": round(100 * supported / graded, 1) if graded else None,
        # Counted from this run's verdicts, not from the stored status field: a
        # stored status could have been written by an older validator, and the
        # point of this harness is to re-derive the verdict from source.
        "graph": {
            "present": graph is not None,
            "partial": bool(graph.partial) if graph is not None else None,
            "nodes": len(graph.nodes) if graph is not None else 0,
            "edges": len(graph.edges) if graph is not None else 0,
            "ocr_verified_nodes": sum(
                1 for r in node_rows if r["verdict"] == FIGURE_MATCHED
            ),
            "text_verified_nodes": sum(1 for r in node_rows if r["verdict"] == MATCHED),
            "text_supported_edges": sum(
                1 for r in edge_rows if r["verdict"] == MATCHED
            ),
            "unverified_edges": sum(1 for r in edge_rows if r["verdict"] == MISMATCHED),
        },
    }


def _graph_rows(
    insight, full_text_norm: str, page_texts, sections, ocr_index: dict[str, str]
) -> list[dict]:
    """Grade every node and edge of the architecture graph.

    Nodes may be verified by either source. Edges are graded only against the
    paper text, because that is the only source that states a connection: a
    figure showing two blocks side by side is not evidence that one feeds the
    other, so an edge whose span is nowhere in the text is a mismatch even when
    both of its endpoints are OCR-verified.
    """
    graph = getattr(insight, "architecture_graph", None)
    if graph is None:
        return []
    rows: list[dict] = []
    for node in graph.nodes:
        figure_sourced = node.source_type.value == "figure_ocr"
        if figure_sourced:
            verdict, note = evaluate_figure_span(node.quote, node.figure_id, ocr_index)
        else:
            verdict, note = evaluate_span(
                node.quote,
                full_text_norm=full_text_norm,
                page_texts=page_texts,
                page=node.page,
                sections=sections,
                section_title=node.section,
            )
        rows.append(
            _row(
                "graph_node",
                node.name,
                node,
                verdict,
                note,
                node_id=node.id,
                group=node.group,
                repeat_count=node.repeat_count,
                source_type=node.source_type.value,
                verification_status=node.verification_status.value,
                figure_id=node.figure_id,
            )
        )
    node_ids = {n.id for n in graph.nodes}
    for edge in graph.edges:
        if edge.source not in node_ids or edge.target not in node_ids:
            verdict, note = MISMATCHED, "edge references a node that is not in the graph"
        else:
            verdict, note = evaluate_span(
                edge.quote,
                full_text_norm=full_text_norm,
                page_texts=page_texts,
                page=edge.page,
                sections=sections,
                section_title=edge.section,
            )
        rows.append(
            _row(
                "graph_edge",
                f"{edge.source} -> {edge.target}",
                edge,
                verdict,
                note,
                relationship=edge.relationship.value,
                source_type=edge.source_type.value,
                verification_status=edge.verification_status.value,
            )
        )
    return rows


def _iter_papers(session, paper_ids: list[str] | None, limit: int | None):
    query = session.query(store.PaperInsightModel)
    if paper_ids:
        query = query.filter(store.PaperInsightModel.paper_id.in_(paper_ids))
    query = query.order_by(store.PaperInsightModel.paper_id)
    rows = query.all()
    if limit and not paper_ids:
        rows = rows[:limit]
    for row in rows:
        paper_row = (
            session.query(store.PaperModel).filter_by(paper_id=row.paper_id).one_or_none()
        )
        document = None
        if paper_row is not None and paper_row.extractor_version:
            document = store.load_extraction(
                session, row.paper_id, paper_row.extractor_version
            )
        yield row.paper_id, document


def harvest(paper_ids: list[str] | None = None, limit: int | None = None) -> dict:
    """Evaluate every stored analysis (or a named subset) and aggregate."""
    with store.session_scope() as session:
        papers: list[dict] = []
        for paper_id, document in _iter_papers(session, paper_ids, limit):
            insight = store.load_analysis(session, paper_id)
            if insight is None:
                continue
            paper = evaluate_paper(insight, document)
            paper["title"] = insight.title
            papers.append(paper)
    total_counts = {v: 0 for v in _ALL_VERDICTS}
    for paper in papers:
        for verdict, count in paper["counts"].items():
            total_counts[verdict] = total_counts.get(verdict, 0) + count
    graded = sum(total_counts[v] for v in _GRADED)
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "papers": papers,
        "counts": total_counts,
        "graded": graded,
        "supported": sum(total_counts[v] for v in _SUPPORTED),
        "supported_pct": round(
            100 * sum(total_counts[v] for v in _SUPPORTED) / graded, 1
        )
        if graded
        else None,
    }


def report_markdown(report: dict) -> str:
    lines = [
        "# Evidence validation report",
        "",
        f"Generated: {report['generated_at']}",
        f"Papers evaluated: {len(report['papers'])}",
        "",
        "## Aggregate",
        "",
    ]
    counts = report["counts"]
    for verdict in _ALL_VERDICTS:
        lines.append(f"- {verdict}: {counts[verdict]}")
    lines.append(
        f"- supported (matched / graded): {report['supported']}/{report['graded']} "
        f"({report['supported_pct']}%)"
    )
    lines.append("")
    for paper in report["papers"]:
        lines.append(f"## {paper['paper_id']} ({paper['supported_pct']}% supported)")
        lines.append(f"- scope: {paper['source_scope']}")
        graph = paper.get("graph") or {}
        if graph.get("present"):
            lines.append(
                f"- graph: {graph['nodes']} node(s), {graph['edges']} edge(s), "
                f"partial={graph['partial']}, "
                f"{graph['ocr_verified_nodes']} OCR-verified node(s), "
                f"{graph['text_verified_nodes']} text-verified node(s), "
                f"{graph['text_supported_edges']}/{graph['edges']} text-supported edge(s)"
            )
        for verdict, count in paper["counts"].items():
            lines.append(f"  - {verdict}: {count}")
        lines.append("")
        lines.append("| mark | kind | claim | quote | cite | note |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for row in paper["items"]:
            cite = " ".join(
                part
                for part in (
                    row.get("section") or "",
                    f"p.{row['page']}" if row.get("page") is not None else "",
                )
                if part
            )
            quote = (row.get("quote") or "").replace("|", "\\|").replace("\n", " ")
            claim = row.get("claim") or ""
            lines.append(
                f"| {row['verdict']} | {row['kind']} | {claim} | {quote} | {cite} | "
                f"{row['note']} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate stored analysis evidence spans.")
    parser.add_argument("--paper", action="append", default=[], help="arXiv ID to grade")
    parser.add_argument("--limit", type=int, default=None, help="max papers (when --paper absent)")
    parser.add_argument("--out", default="data/eval", help="report output directory")
    args = parser.parse_args(argv)

    paper_ids = args.paper or None
    report = harvest(paper_ids=paper_ids, limit=args.limit)

    md = report_markdown(report)
    print(md)
    if report["supported_pct"] is not None:
        print(f"\nSUMMARY: {report['supported']}/{report['graded']} spans supported "
              f"({report['supported_pct']}%)")
    else:
        print("\nSUMMARY: nothing graded (no quote-bearing items with a full text)")

    try:
        import pathlib

        out_dir = pathlib.Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        json_path = out_dir / f"evidence_report_{timestamp}.json"
        md_path = out_dir / f"evidence_report_{timestamp}.md"
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        md_path.write_text(md, encoding="utf-8")
        _log.info("wrote %s and %s", json_path, md_path)
    except Exception as exc:  # noqa: BLE001
        _log.warning("report files not written: %s", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())