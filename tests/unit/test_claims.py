"""Unit tests for structured overview claims (Phase 5).

The overview used to be one free-text LLM call with a "ground every claim in the
dossier" instruction and no check on the output. These tests pin the replacement:
a claim is only rendered if its anchors resolve, each category is held to its own
bar, and the prose is assembled by ``render_overview`` rather than returned by the
model.
"""

import pytest

from research_agent.models.schemas import (
    ClaimCategory,
    CorpusContext,
    CorpusPaper,
    CorpusTier,
    LandscapeMode,
    PaperInsight,
)
from research_agent.synthesis.claims import (
    ANCHORABLE_FIELDS,
    DEFAULT_INCLUDED,
    audit_overview,
    overview_lead,
    render_overview,
    validate_claims,
)

CORPUS_IDS = {"a", "b", "c"}


def make_insight(
    pid: str,
    *,
    year: int | None = 2020,
    title: str | None = None,
    key_idea: str = "a reranker reorders retrieved passages",
    method: str = "cross-encoder scoring",
    limitations: str = "needs a large index",
    results: str = "improves recall at equal latency",
) -> PaperInsight:
    return PaperInsight(
        paper_id=pid,
        title=title or f"Paper {pid}",
        year=year,
        problem="retrieval is slow",
        research_question="can ranking be cheaper",
        key_idea=key_idea,
        method=method,
        architecture="two stage",
        # list-valued in the schema; _field_text has to flatten them
        main_contribution=["a cheap reranker"],
        results=[results],
        limitations=[limitations],
    )


def _corpus(n: int = 3) -> CorpusContext:
    """A context with the same tier the real builder would assign this size."""
    if n <= 1:
        tier = CorpusTier.SOLE_SOURCE
    elif n <= 3:
        tier = CorpusTier.THIN
    else:
        tier = CorpusTier.SYNTHESIZABLE
    return CorpusContext(
        mode=LandscapeMode.TOPIC,
        tier=tier,
        corpus_size=n,
        papers=[CorpusPaper(paper_id=p, title=f"Paper {p}") for p in sorted(CORPUS_IDS)[:n]],
    )


def _claim(**kw):
    row = {
        "claim": "Reranking reorders retrieved passages.",
        "category": "direct_evidence",
        "aspect": "method",
        "anchors": [{"paper_id": "a", "field": "key_idea", "quote": "reranker"}],
    }
    row.update(kw)
    return row


# --------------------------------------------------------------------------
# Anchor resolution: the core of the whole change
# --------------------------------------------------------------------------


def test_a_well_anchored_claim_survives():
    kept, suppressed, audit = validate_claims([_claim()], [make_insight("a")], _corpus())
    assert len(kept) == 1
    assert kept[0].category is ClaimCategory.DIRECT_EVIDENCE
    assert kept[0].paper_ids() == ["a"]
    assert audit.rejected == 0
    assert suppressed == []


def test_claim_with_no_anchor_is_rejected():
    """Nothing to check means nothing gets rendered. This is the case the old
    free-text path could not express at all."""
    kept, _suppressed, audit = validate_claims(
        [_claim(anchors=[])], [make_insight("a")], _corpus()
    )
    assert kept == []
    assert audit.rejected == 1


def test_claim_anchored_to_a_paper_outside_the_corpus_is_rejected():
    """'a' is a plausible id, but the only paper analyzed here is 'z', so the
    anchor resolves to nothing and the claim cannot be rendered."""
    kept, suppressed, audit = validate_claims([_claim()], [make_insight("z")], _corpus())
    assert kept == []
    assert audit.rejected == 1
    assert len(suppressed) == 1
    assert "not in the corpus" in suppressed[0].dropped_reason


def test_anchor_to_a_field_that_is_not_extracted_is_rejected():
    """A claim cannot cite a part of the paper nobody read."""
    kept, _s, audit = validate_claims(
        [_claim(anchors=[{"paper_id": "a", "field": "references", "quote": "x"}])],
        [make_insight("a")],
        _corpus(),
    )
    assert kept == []
    assert audit.rejected == 1


def test_anchor_to_an_empty_field_is_rejected():
    kept, _s, _audit = validate_claims(
        [_claim(anchors=[{"paper_id": "a", "field": "future_work"}])],
        [make_insight("a")],
        _corpus(),
    )
    assert kept == []


def test_anchor_to_a_populated_field_outside_the_curated_list_is_rejected():
    """`year` and `paper_role` are real, populated attributes of PaperInsight, so
    only the curated allowlist stops a claim anchoring to them. Catching this
    needs a field that is non-empty: an unknown name already fails the
    empty-field check, which would mask the allowlist entirely."""
    assert "year" not in ANCHORABLE_FIELDS
    kept, _s, audit = validate_claims(
        [_claim(anchors=[{"paper_id": "a", "field": "year"}])],
        [make_insight("a", year=2020)],
        _corpus(),
    )
    assert kept == []
    assert audit.rejected == 1


def test_anchor_quote_absent_from_the_paper_is_rejected():
    kept, _s, audit = validate_claims(
        [_claim(anchors=[{"paper_id": "a", "field": "key_idea", "quote": "a phrase from nowhere"}])],
        [make_insight("a")],
        _corpus(),
    )
    assert kept == []
    assert audit.rejected == 1


def test_anchor_without_a_quote_still_resolves():
    """The field must be populated and real; a quote is stronger but not
    required, or every claim from a list-valued field would be lost."""
    kept, _s, _a = validate_claims(
        [_claim(anchors=[{"paper_id": "a", "field": "key_idea"}])],
        [make_insight("a")],
        _corpus(),
    )
    assert len(kept) == 1
    assert kept[0].anchors[0].quote is None


def test_all_anchorable_fields_are_real_insight_fields():
    """A field name in the schema list that is not an attribute of PaperInsight
    could never resolve, so every anchor to it would be silently dropped."""
    for field in ANCHORABLE_FIELDS:
        assert field in PaperInsight.model_fields, f"{field} is not a PaperInsight field"


# --------------------------------------------------------------------------
# Category rules
# --------------------------------------------------------------------------


def test_synthesis_claim_needs_two_distinct_papers():
    """One source is not a synthesis, whatever the model labelled it."""
    insights = [make_insight("a"), make_insight("b")]
    two = _claim(
        category="synthesis",
        anchors=[
            {"paper_id": "a", "field": "key_idea"},
            {"paper_id": "b", "field": "key_idea"},
        ],
    )
    kept, _s, _audit = validate_claims([two], insights, _corpus())
    assert len(kept) == 1

    one = _claim(category="synthesis", anchors=[{"paper_id": "a", "field": "key_idea"}])
    kept2, _s2, audit2 = validate_claims([one], insights, _corpus())
    assert kept2 == []
    assert audit2.rejected == 1


def test_two_anchors_on_one_paper_is_not_a_synthesis():
    insights = [make_insight("a"), make_insight("b")]
    row = _claim(
        category="synthesis",
        anchors=[
            {"paper_id": "a", "field": "key_idea"},
            {"paper_id": "a", "field": "method"},
        ],
    )
    kept, _s, _a = validate_claims([row], insights, _corpus())
    assert kept == []


def test_synthesis_is_refused_entirely_for_a_single_paper_corpus():
    """With one source nothing can be corroborated. Refused rather than quietly
    relabelled as direct evidence, because the label is what the model claimed."""
    sole = CorpusContext(
        mode=LandscapeMode.SINGLE_PAPER, tier=CorpusTier.SOLE_SOURCE, corpus_size=1
    )
    row = _claim(
        category="synthesis",
        anchors=[{"paper_id": "a", "field": "key_idea"}],
    )
    kept, suppressed, audit = validate_claims([row], [make_insight("a")], sole)
    assert kept == []
    assert len(suppressed) == 1
    assert "single source" in suppressed[0].dropped_reason
    assert audit.suppressed == 1


def test_background_and_speculation_are_suppressed_by_default():
    assert ClaimCategory.BACKGROUND not in DEFAULT_INCLUDED
    assert ClaimCategory.SPECULATION not in DEFAULT_INCLUDED
    insights = [make_insight("a")]
    kept, suppressed, audit = validate_claims(
        [_claim(category="background"), _claim(category="speculation")], insights, _corpus()
    )
    assert kept == []
    assert len(suppressed) == 2
    assert audit.suppressed == 2
    # suppressed, not rejected: they were well-formed, just not wanted
    assert audit.rejected == 0


def test_background_can_be_opted_into():
    kept, _s, _a = validate_claims(
        [_claim(category="background")],
        [make_insight("a")],
        _corpus(),
        included=(ClaimCategory.BACKGROUND,),
    )
    assert len(kept) == 1


def test_unknown_category_is_rejected():
    kept, _s, audit = validate_claims(
        [_claim(category="vibes")], [make_insight("a")], _corpus()
    )
    assert kept == []
    assert audit.rejected == 1


def test_empty_claim_text_is_rejected():
    kept, _s, audit = validate_claims(
        [_claim(claim="   ")], [make_insight("a")], _corpus()
    )
    assert kept == []
    assert audit.rejected == 1


def test_response_missing_the_claims_list_is_a_contract_violation():
    """A model that ignores the schema and returns the old {"overview": str}
    shape loses every claim. Reading that as "no claims" would render a bare
    scope line and still call the overview complete, so it is reported instead."""
    kept, dropped, audit = validate_claims({"overview": "A confident sentence."}, [make_insight("a")], _corpus())
    assert kept == []
    assert audit.rejected == 1
    assert len(dropped) == 1
    assert "missing a 'claims' list" in dropped[0].dropped_reason
    # the keys it did send are named, so the failure is diagnosable
    assert "overview" in dropped[0].dropped_reason


def test_response_with_an_empty_claims_list_is_not_a_contract_violation():
    """An empty list is a legitimate "I have nothing to add", distinct from
    ignoring the schema."""
    kept, dropped, audit = validate_claims({"claims": []}, [make_insight("a")], _corpus())
    assert kept == [] and dropped == []
    assert audit.rejected == 0 and audit.suppressed == 0


def test_the_claims_envelope_is_unwrapped():
    """The real LLM response is {"claims": [...]}. If the envelope is not
    unwrapped, every claim is silently dropped and the overview always comes
    back empty — so this asserts on a kept claim, not on an empty result."""
    payload = {"claims": [_claim(anchors=[{"paper_id": "a", "field": "key_idea"}])]}
    kept, dropped, _audit = validate_claims(payload, [make_insight("a")], _corpus())
    assert dropped == []
    assert len(kept) == 1
    assert kept[0].claim == "Reranking reorders retrieved passages."
    # a bare list is still accepted
    kept2, _d2, _a2 = validate_claims(payload["claims"], [make_insight("a")], _corpus())
    assert len(kept2) == 1


def test_non_dict_and_non_list_input_is_survivable():
    kept, _s, _audit = validate_claims("nope", [make_insight("a")], _corpus())
    assert kept == []
    assert validate_claims([1, "x", None], [make_insight("a")], _corpus())[2].rejected == 3


# --------------------------------------------------------------------------
# Rendering: deterministic, and built from validated claims only
# --------------------------------------------------------------------------


def test_render_is_deterministic():
    """Same claims in, same text out -- no model in the loop, so the prose
    cannot vary between reads of the same run."""
    claims, _s, _a = validate_claims([_claim()], [make_insight("a")], _corpus())
    insights = [make_insight("a")]
    assert render_overview(claims, insights, _corpus()) == render_overview(
        claims, insights, _corpus()
    )


def test_render_attaches_a_citation_built_from_the_anchor():
    claims, _s, _a = validate_claims([_claim()], [make_insight("a", year=2019)], _corpus())
    text = render_overview(claims, [make_insight("a", year=2019)], _corpus())
    # the attribution comes from the anchor, so it cannot contradict the evidence
    assert "[Paper a (2019)]" in text


def test_render_leads_with_the_corpus_scope_statement():
    claims, _s, _a = validate_claims([_claim()], [make_insight("a")], _corpus(3))
    text = render_overview(claims, [make_insight("a")], _corpus(3))
    assert text.startswith("Based on 3 retrieved papers")
    assert "not an exhaustive survey" in text


def test_render_groups_by_aspect():
    claims, _s, _a = validate_claims(
        [
            _claim(claim="Ranking is the bottleneck", aspect="problem"),
            _claim(claim="A cross encoder reranks", aspect="method"),
        ],
        [make_insight("a")],
        _corpus(),
    )
    text = render_overview(claims, [make_insight("a")], _corpus())
    assert "The problem." in text
    assert "Methods." in text
    # problem before method, per the declared order
    assert text.index("The problem.") < text.index("Methods.")


def test_render_never_doubles_a_sentence_terminator():
    """A model that ends its claim with a period must not produce '..' in the
    output, which would read as a typo on every line."""
    claims, _s, _a = validate_claims([_claim(claim="Already ended.")], [make_insight("a")], _corpus())
    text = render_overview(claims, [make_insight("a")], _corpus())
    assert ".." not in text
    assert "Already ended." in text


def test_render_cites_each_paper_once():
    claims, _s, _a = validate_claims(
        [
            _claim(
                claim="Two anchors on one paper",
                anchors=[
                    {"paper_id": "a", "field": "key_idea"},
                    {"paper_id": "a", "field": "method"},
                ],
            )
        ],
        [make_insight("a")],
        _corpus(),
    )
    text = render_overview(claims, [make_insight("a")], _corpus())
    assert text.count("Paper a (2020)") == 1


def test_render_of_nothing_is_empty():
    assert render_overview([], [make_insight("a")], _corpus()) == ""


def test_render_omits_the_confidence_of_its_own_output():
    """Determinism means no LLM call happens here at all; the signature is the
    guarantee, and this documents that nothing was added to it."""
    import inspect

    params = list(inspect.signature(render_overview).parameters)
    assert params == ["claims", "insights", "corpus"]


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "This is a comprehensive review of the field.",
        "All papers in this area propose rerankers.",
        "The state of the art is cross-encoder reranking.",
        "No work has ever addressed latency.",
        "The field has been fully mapped.",
    ],
)
def test_audit_flags_completeness_claims(text):
    """A retrieved sample is never exhaustive, so prose asserting it is is a
    defect regardless of how it got there."""
    result = audit_overview(text)
    assert result.ok is False
    assert any("completeness" in v for v in result.violations)


def test_audit_flags_a_leaked_paper_id():
    result = audit_overview("Paper 1706.03762 introduced attention.")
    assert result.ok is False
    assert any("leaked" in v for v in result.violations)


def test_the_vetted_scope_lead_is_not_mistaken_for_an_overclaim():
    """The lead says "not an exhaustive survey" on purpose. Matched literally that
    reads exactly like the overclaim the audit exists to catch, so vetting it out
    of the scan is what keeps a correct overview from being rejected."""
    lead = overview_lead(_corpus(3))
    assert "exhaustive survey" in lead
    text = f"{lead}\n\nMethod. Reranking reorders retrieved passages. [Paper A (2020)]"
    # unvetted, the lead's own hedge trips the completeness rule
    assert audit_overview(text).violations
    # vetted, the same text passes
    ok = audit_overview(text, vetted=lead)
    assert ok.ok, ok.violations
    assert ok.violations == []


def test_an_overclaim_in_the_body_is_still_caught_when_a_lead_is_vetted():
    lead = overview_lead(_corpus(3))
    text = f"{lead}\n\nThe field is fully mapped. [Paper A (2020)]"
    audit = audit_overview(text, vetted=lead)
    assert not audit.ok
    assert any("completeness" in v for v in audit.violations)


def test_the_vetted_lead_does_not_hide_an_empty_overview():
    """Emptiness is judged on the whole text, so vetting a lead cannot make a
    missing overview look fine."""
    lead = overview_lead(_corpus(3))
    audit = audit_overview(lead, vetted=lead)
    assert not audit.ok
    assert "rendered overview is empty" in audit.violations


def test_audit_flags_empty_output():
    assert audit_overview("   ").ok is False


def test_audit_passes_honest_prose():
    result = audit_overview(
        "Based on 3 retrieved papers covering NLP. "
        "A cross-encoder reranker reorders retrieved passages. [Paper a (2020)]"
    )
    assert result.ok is True
    assert result.violations == []


def test_audit_preserves_the_incoming_counts():
    """The audit annotates the validation result rather than replacing it, so
    rejected/suppressed counts survive into the report."""
    from research_agent.models.schemas import OverviewAudit

    incoming = OverviewAudit(rejected=3, suppressed=2)
    result = audit_overview("Honest prose.", incoming)
    assert result.rejected == 3
    assert result.suppressed == 2
    # and it did not mutate the original
    assert incoming.ok is True


def test_end_to_end_unanchored_claims_produce_no_prose():
    """The property the whole change exists for: a model that returns only
    unanchored or out-of-corpus claims yields no overview at all."""
    rows = [
        {"claim": "Reranking dominates.", "category": "direct_evidence"},  # no anchors
        _claim(anchors=[{"paper_id": "ghost", "field": "key_idea"}]),  # not in corpus
        _claim(claim="Everything is solved", category="synthesis",
               anchors=[{"paper_id": "a", "field": "key_idea"}]),  # one source
        _claim(claim="Soon solved", category="speculation",
               anchors=[{"paper_id": "a", "field": "key_idea"}]),  # withheld
    ]
    insights = [make_insight("a")]
    kept, dropped, audit = validate_claims(rows, insights, _corpus(1))
    text = render_overview(kept, insights, _corpus(1))
    assert kept == []
    assert text == ""
    # rejected = failed a check (no anchors; anchor not in corpus)
    assert audit.rejected == 2
    # suppressed = well-formed but not part of the narrative (one-source
    # synthesis; speculation withheld by policy)
    assert audit.suppressed == 2
    assert audit.rejected + audit.suppressed == len(dropped)
    # every loss is attributable to a named claim and a reason
    assert len(dropped) == 4
    assert all(c.dropped_reason for c in dropped)
    reasons = " ".join(c.dropped_reason for c in dropped)
    assert "no anchors" in reasons
    assert "not in the corpus" in reasons
    assert "single source" in reasons
    assert "not included" in reasons
