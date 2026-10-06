"""Architecture-graph extraction as its own focused LLM call.

Why this is separate from :mod:`research_agent.extraction.paper_extractor`:
the field-extraction call has to fill roughly twenty fields *and* a graph, and
gpt-oss-120b handles that badly. Measured on "Attention Is All You Need", the
single-call prompt returned 5 nodes where the figure's own OCR labels named 9,
never once citing the figure as a source, and the 413 that a 15-page paper
provokes had to be resolved by discarding 40% of the paper text. A small,
single-purpose schema lets the model spend its whole budget on topology, and its
prompt is small enough that the same request carries a *larger* digest.

The evidence rules are unchanged and still enforced by the caller: nodes may be
verified by a label in a figure's OCR text, but a connection is only kept when
the paper's prose states it. This module therefore never decides what is true —
it only asks, parses the answer, and returns the raw payload.
"""

from __future__ import annotations

import json
import logging

from research_agent.config.settings import settings
from research_agent.extraction.figure_context import build_figure_context
from research_agent.llm.router import get_router
from research_agent.models.schemas import ArchitectureGraph, PaperMetadata
from research_agent.utils import timing

_log = logging.getLogger(__name__)

# Bump when the prompt/schema changes so a stale payload is never reused.
GRAPH_PROMPT_VERSION = "2"
GRAPH_SCHEMA_VERSION = "1"

# Character overhead held back from the request budget, mirroring the
# extraction path: the paper title, the JSON envelope, and tokenizer drift.
_GRAPH_OVERHEAD_SLACK_CHARS = 400
_MIN_GRAPH_DIGEST_CHARS = 4000

MAX_GRAPH_GROUPS = 12
MAX_GRAPH_NOTES = 4

_GRAPH_SCOPE_LABEL = "the supplied full text of an academic paper"
_ABSTRACT_SCOPE_LABEL = (
    "ONLY ITS ABSTRACT (full text is unavailable — the graph must describe only "
    "what the abstract states, and evidence must not invent page numbers: use "
    "page 1 with the section Abstract)"
)

_GRAPH_PROMPT = """You are an academic research analyst. Map the ARCHITECTURE of the paper below as a node/edge graph, and nothing else. Do not summarize the paper.

You are analyzing {scope}.

Paper title: {title}

Drawn figure labels (OCR of this paper's own diagrams, when present):
{figure_block}
How quotes are checked — read this before writing any node:
Every quote is verified character-for-character against the paper text below
(and, for figure_ocr, against the drawn labels above). A node or edge whose
quote is not a literal copy is DELETED, not downgraded, and the graph is
reported as incomplete. Paraphrasing is the most common way to lose everything
here, so copy the span; do not rewrite it in your own words.
  BAD  name "Encoder self-attention", quote "The encoder contains self-attention
       layers"        <- invented; the paper never writes this sentence
  GOOD name "Encoder self-attention", quote "self-attention layers in our encoder"
       <- a literal run of words copied from the text
Prefer the SHORTEST span that names the component (roughly 4-15 words). A long
quote is more likely to drift by a word and get deleted.

Graph rules:
- Create one node per COMPONENT of the architecture: every layer, block, stage,
  embedding, head, normalization, pooling, or sub-layer the paper names. A paper
  drawing nine blocks should have about nine nodes. Omitting a component you can
  name is the most common error here; an edge you cannot support is the second.
- For each node set "typology" to the closest of: {typologies}.
- "id" is a short stable slug ("emb", "posenc", "enc", "enc_self_attn", "enc_ffn",
  "addnorm", "dec", "dec_mha", "dec_enc_attn", "dec_ffn", "out_fc", "softmax").
- "group" names the stage a node belongs to (e.g. "Encoder", "Decoder", "Output"),
  and "" when it belongs to none.
- "repeat_count" is the repetition count the paper STATES (6 for "stacks of N=6
  identical layers"), and null when it states none. Do not infer it from a figure.
- Prefer "source_type": "figure_ocr" when a block is drawn in the figure above but
  barely discussed in the prose, and set "quote" to the drawn label copied
  exactly, character for character. Use "full_text" when the prose names the
  block, with a literal span from the text. Never give a figure_ocr node an
  invented text quote: use the label itself or the node will be dropped.
- Every node MUST have a "name" (the human-readable block name) as well as an
  "id" and a "typology". A node with no "name" is displayed from its id.
- "role" is one short sentence on what the component does.
- Edges: "source" and "target" must be ids of nodes you returned.
  "relationship" is one of data_flow, contains, residual, stacked, parallel,
  attends, other.
- An edge's "quote" MUST be a verbatim span of the paper TEXT that states the
  connection. The figure labels above prove a block is drawn; they do not show
  order, direction, or wiring, so they can never license an edge. If the text
  does not state a connection, do not draw the edge. Fewer correct edges beat
  more edges.
- When the paper does not report the whole topology, return what you can support
  and set "partial": true with a short "notes" entry saying what is missing. Never
  invent a connection to make the graph look complete.
- "type" is the architecture family the paper itself names (e.g. "Transformer"),
  or "" when it names none.
- Keep every string to one short sentence and every list at most 8 items.

Return a JSON object with "type", "groups", "partial", "notes", "nodes", "edges"."""

_GRAPH_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "type": {"type": "string"},
        "groups": {"type": "array", "items": {"type": "string"}},
        "partial": {"type": "boolean"},
        "notes": {"type": "array", "items": {"type": "string"}},
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "typology": {
                        "type": "string",
                        "enum": [
                            "encoder",
                            "decoder",
                            "attention",
                            "feedforward",
                            "embedding",
                            "normalization",
                            "pooling",
                            "positional_encoding",
                            "convolution",
                            "recurrent",
                            "mixture_of_experts",
                            "other",
                        ],
                    },
                    "group": {"type": "string"},
                    "role": {"type": "string"},
                    "repeat_count": {"type": ["integer", "null"]},
                    "source_type": {
                        "type": "string",
                        "enum": ["full_text", "figure_ocr", "caption", "inferred"],
                    },
                    "quote": {"type": "string"},
                    "section": {"type": "string"},
                    "page": {"type": ["integer", "null"]},
                    "chunk_id": {"type": "string"},
                    "figure_id": {"type": "string"},
                },
                "required": ["id", "name", "typology", "quote"],
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "relationship": {
                        "type": "string",
                        "enum": [
                            "data_flow",
                            "contains",
                            "residual",
                            "stacked",
                            "parallel",
                            "attends",
                            "other",
                        ],
                    },
                    "source_type": {
                        "type": "string",
                        "enum": ["full_text", "figure_ocr", "caption", "inferred"],
                    },
                    "quote": {"type": "string"},
                    "section": {"type": "string"},
                    "page": {"type": ["integer", "null"]},
                    "chunk_id": {"type": "string"},
                },
                "required": ["source", "target", "relationship", "quote"],
            },
        },
    },
    "required": ["type", "groups", "partial", "notes", "nodes", "edges"],
}


def _typology_list() -> str:
    """The node typologies, named in the prompt so the model does not have to
    guess an enum it can only see in the schema."""
    from research_agent.models.schemas import ArchitectureTypology

    return ", ".join(t.value for t in ArchitectureTypology)


def _graph_messages(
    title: str, paper_text: str, scope: str, figures: list[dict] | None
) -> list[dict]:
    figure_block = build_figure_context(figures)
    prompt = _GRAPH_PROMPT.format(
        scope=_ABSTRACT_SCOPE_LABEL if scope == "abstract_only" else _GRAPH_SCOPE_LABEL,
        title=title or "(untitled)",
        figure_block=f"\n{figure_block}\n" if figure_block else "\n(none detected)\n",
        typologies=_typology_list(),
    )
    return [
        {
            "role": "user",
            "content": f"{prompt}\n\n---\n\n{paper_text}",
        }
    ]


def graph_request_overhead_chars(figures: list[dict] | None = None) -> int:
    """Input characters the graph request spends on anything but paper text."""
    prompt_chars = len(json.dumps(_graph_messages("", "", "full_text", figures)))
    schema_chars = len(json.dumps(_GRAPH_SCHEMA))
    return prompt_chars + schema_chars + _GRAPH_OVERHEAD_SLACK_CHARS


def graph_digest_budget(figures: list[dict] | None = None) -> int:
    """Char budget for the paper text sent to the graph call.

    Sized against the same per-request cap as the extraction call, minus this
    request's own measured overhead. The graph prompt and schema are a fraction
    of the extraction ones, so the paper text gets a proportionally larger share —
    which is the point of splitting the call.
    """
    usable = settings.LLM_EXTRACTION_REQUEST_CHAR_BUDGET - graph_request_overhead_chars(
        figures
    )
    return max(_MIN_GRAPH_DIGEST_CHARS, usable)


def _shrink_for_request(
    text: str, paper_title: str, scope: str, figures: list[dict] | None
) -> list[dict]:
    """Trim paper text to the request budget after a context-length rejection."""
    return _graph_messages(paper_title, text[: graph_digest_budget(figures)], scope, figures)


async def extract_architecture_graph(
    paper: PaperMetadata,
    document_text: str,
    scope: str = "full_text",
    figures: list[dict] | None = None,
    router=None,
) -> tuple[dict | None, dict]:
    """Ask for the architecture graph alone. Returns ``(raw_payload, provenance)``.

    Never raises. A graph is an enrichment, so a failed or oversized call must
    not take down the paper's other twenty-odd fields; the caller keeps whatever
    graph the main extraction call produced, or none. Returning the raw payload
    rather than an ``ArchitectureGraph`` keeps the evidence rules in one place:
    the caller parses and grades it with the same code the main call uses.

    ``router`` is injected by the caller so both per-paper calls share one
    chain, quota and circuit state — and so tests can drive both with a single
    stub instead of the graph call escaping to a real provider.
    """
    if router is None:
        router = get_router()
    text = (document_text or "")[: graph_digest_budget(figures)]
    messages = _graph_messages(paper.title, text, scope, figures)

    def _shrink(msgs: list[dict]) -> list[dict]:
        return _shrink_for_request(text, paper.title, scope, figures)

    try:
        # Tracked separately from insight extraction: the graph call sends the
        # untruncated digest and is the single largest request in the run, so
        # it is usually the request that eats the provider's minute budget.
        with timing.stage("graph_call"):
            result, provenance = await router.complete_json(
                messages,
                _GRAPH_SCHEMA,
                max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
                temperature=0.3,
                stage="graph",
                paper_id=paper.paper_id,
                on_context_length=_shrink,
            )
    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "graph %s: standalone graph call failed (%s: %s); keeping the "
            "in-call graph or none",
            paper.paper_id,
            type(exc).__name__,
            exc,
        )
        return None, {}

    raw = result if isinstance(result, dict) else None
    if raw is None:
        _log.warning("graph %s: payload was %s, not an object", paper.paper_id, type(result).__name__)
        return None, {}
    return raw, provenance


def apply_graph(
    insight,
    graph: ArchitectureGraph | None,
    source_text: str,
    figures: list[dict] | None,
) -> object:
    """Grade and prune a parsed graph against the paper, in place on the insight.

    Thin wrapper kept here so the caller does not import the validation
    internals. Problems are logged rather than raised: the rest of the insight
    has already passed validation, and a graph problem must not fail a paper.
    """
    from research_agent.extraction.figure_context import figure_by_key
    from research_agent.extraction.paper_extractor import (
        _figure_ocr_texts,
        _figure_source_texts,
        _prune_unverified_graph,
        _validate_graph,
    )

    figure_index = figure_by_key(figures)
    ocr_texts = _figure_ocr_texts(figures)
    problems = _validate_graph(
        graph, source_text, figure_index, ocr_texts, _figure_source_texts(figures)
    )
    pruned = _prune_unverified_graph(graph, source_text, figure_index, ocr_texts)
    if pruned is None:
        _log.info("graph: nothing survived evidence checking; keeping no graph")
        return insight
    if problems:
        _log.info(
            "graph: %d issue(s) resolved by pruning (%s)",
            len(problems),
            "; ".join(problems[:2]),
        )
    insight.architecture_graph = pruned
    return insight
