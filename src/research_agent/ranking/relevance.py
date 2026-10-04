from __future__ import annotations

import logging
import math

_log = logging.getLogger(__name__)

# The rerank prompt asks for "relevance": float 0.0-1.0 and the response schema
# declares {"type": "number"}, but providers do not always honour it: a cached
# classification for one topic carried the string "0.72" while its 24 siblings
# were real floats. A single string value then raised
# `TypeError: '>' not supported between instances of 'str' and 'float'` inside
# apply_relevance_floor, which rank_node swallowed into an empty pool — the run
# reported "no relevant papers found" for 25 papers it had already retrieved and
# scored. Coercion happens at the boundary where the value enters the pipeline so
# that no downstream comparison can be handed a non-numeric.

_MIN_RELEVANCE = 0.0
_MAX_RELEVANCE = 1.0

# Verdicts outside this range are treated as a model error rather than a score:
# accepting them would silently distort a floor computed from them.
_MAX_PLAUSIBLE_RELEVANCE = 100.0


def normalize_relevance(value: object) -> float | None:
    """Coerce an LLM relevance verdict to a float in [0, 1], or None.

    Accepts real numbers, numeric strings ("0.72", " 0.72 ", ".5", "7e-1"),
    and booleans are rejected. Anything else — None, a word, a list, NaN, a
    value far outside 0-1 — returns None so the caller can treat the paper as
    unjudged rather than as scored zero. Clamping a value that is merely out of
    range is intentional: a 1.2 is a model that overshot, not a broken value,
    and dropping the paper entirely would be a harsher and less accurate
    reading than treating it as maximally relevant.

    Returning None is what keeps a bad verdict from silently becoming a 0.0:
    a 0.0 is a real judgement that participates in the relevance floor, while
    None means "no verdict", which apply_relevance_floor already passes through
    untouched.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            _log.debug("relevance verdict is not numeric: %r", value)
            return None
    else:
        _log.debug("relevance verdict has unexpected type %s", type(value).__name__)
        return None

    if not math.isfinite(number):
        _log.debug("relevance verdict is not finite: %r", value)
        return None
    if abs(number) > _MAX_PLAUSIBLE_RELEVANCE:
        _log.debug("relevance verdict is implausibly out of range: %r", value)
        return None
    if number < _MIN_RELEVANCE or number > _MAX_RELEVANCE:
        _log.debug("relevance verdict %.3f out of [0, 1]; clamping", number)
    return min(_MAX_RELEVANCE, max(_MIN_RELEVANCE, number))
