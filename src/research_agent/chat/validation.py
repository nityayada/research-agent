"""Parsing and validation of a chat model answer.

Parsing is deliberately tolerant: the model is asked for a single JSON object
with ``answer`` and ``citations``, but real models wrap it in fences or prose.
We locate the JSON object anywhere in the reply and, if there is none, fall
back to the raw text as a citation-less answer with a recorded warning — never
to a fabricated citation.

Validation is strict in the other direction (the pipeline's grounding invariant
applies to chat too): a citation only survives if its chunk id is among the
ones actually offered to the model AND any quoted span occurs verbatim in that
chunk, exactly as ``paper_extractor`` checks evidence spans. Anything else is
dropped and the reason recorded.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from research_agent.chat.prompts import REFUSAL
from research_agent.models.schemas import ChatCitation

# A reference record handed to validation for one retrieved unit: the text plus
# the attribution chat needs to render a citation.
ReferenceRecord = dict

_JSON_OPENERS = ("{", "[")


def _extract_json_object(text: str) -> dict | None:
    """Locate a JSON object anywhere in ``text`` (fenced or buried in prose).

    Fast path: the text is (or fence-wraps) a single JSON object. Slow path: a
    depth-counted scan for the first balanced ``{}`` region. Returns None when
    no object can be parsed.
    """
    candidate = text.strip()
    candidate = re.sub(r"^```(?:json|jsonl)?\s*", "", candidate)
    candidate = re.sub(r"\s*```$", "", candidate)
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    for opener in _JSON_OPENERS:
        closer = "}" if opener == "{" else "]"
        start_idx = candidate.find(opener)
        if start_idx == -1:
            continue
        depth = 0
        start = None
        for i in range(start_idx, len(candidate)):
            ch = candidate[i]
            if ch == opener:
                if depth == 0:
                    start = i
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        parsed = json.loads(candidate[start : i + 1])
                    except ValueError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    return None
    return None


@dataclass
class ValidationResult:
    """Outcome of parsing + validating one model answer.

    ``usable`` False means the answer is structurally unusable (empty, no
    ``answer`` field inside the JSON) and the service must surface
    ``unavailable`` with ``INVALID_ANSWER`` rather than render anything.
    """

    usable: bool
    answer: str
    citations: list[ChatCitation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _validate_citations(
    raw: object,
    references: dict[str, ReferenceRecord],
    retrieved_ids: list[str],
) -> tuple[list[ChatCitation], list[str]]:
    retrieved = set(retrieved_ids)
    out: list[ChatCitation] = []
    warnings: list[str] = []
    seen: set[str] = set()
    if not isinstance(raw, list):
        raw = []
    for i, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            warnings.append(f"citation {i} dropped: not an object")
            continue
        chunk_id = item.get("chunk_id")
        if not isinstance(chunk_id, str) or chunk_id not in retrieved:
            warnings.append(f"citation {i} dropped: chunk id not in the retrieved set")
            continue
        if chunk_id in seen:
            warnings.append(f"citation {i} dropped: duplicate chunk id")
            continue
        reference = references.get(chunk_id)
        if reference is None:
            warnings.append(f"citation {i} dropped: no reference record for chunk id")
            continue
        quote = item.get("quote")
        if quote is not None and (
            not isinstance(quote, str) or quote not in reference.get("text", "")
        ):
            warnings.append(f"citation {i} dropped: quoted span not verbatim in the chunk")
            continue
        seen.add(chunk_id)
        out.append(
            ChatCitation(
                index=i,
                chunk_id=chunk_id,
                paper_id=reference.get("paper_id", ""),
                title=reference.get("title", ""),
                section=reference.get("section"),
                page=reference.get("page"),
                quote=quote if isinstance(quote, str) and quote != "" else None,
            )
        )
    return out, warnings


_MARKER_RE = re.compile(r"\[(\d+)\]")


def parse_and_validate_answer(
    content: str,
    references: dict[str, ReferenceRecord],
    retrieved_ids: list[str],
    *,
    model: str | None = None,
) -> ValidationResult:
    """Turn raw model output into a validated answer + citations.

    A structured payload with a bad citation loses only that citation, and the
    reason is recorded. A reply with no parseable structure is kept as-is with
    an empty citation list and a warning — an honest degradation, never a
    fabricated anchor.
    """
    payload = _extract_json_object(content)
    if payload is None:
        text = (content or "").strip()
        if not text:
            return ValidationResult(False, "", warnings=["model answer was empty"])
        return ValidationResult(
            True,
            text,
            warnings=["model answer arrived without structured citations; citations were dropped"],
        )
    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return ValidationResult(
            False, "", warnings=["model answer is missing a non-empty 'answer' field"]
        )
    answer = answer.strip()
    citations, warnings = _validate_citations(payload.get("citations"), references, retrieved_ids)

    # An in-text marker pointing past the citation list is a rendering bug, not
    # a leak; flag it so the UI/operator notices a model that cannot count.
    for marker in _MARKER_RE.findall(answer):
        n = int(marker)
        if n < 1 or n > len(citations):
            warnings.append(f"answer cites [{n}] but only {len(citations)} citations were validated")
    return ValidationResult(True, answer, citations, warnings)


def is_refusal(text: str) -> bool:
    """True when the model (or a gate) produced the fixed refusal."""
    stripped = (text or "").strip()
    return stripped == REFUSAL or stripped.startswith("REFUSED:")