"""Unit tests for paper extraction."""

from unittest.mock import AsyncMock, patch

import pytest

import research_agent.config.settings as settings_mod
import research_agent.extraction.paper_extractor as pe
from research_agent.extraction.paper_extractor import (
    ExtractionInvalidError,
    _extract_year,
    _metadata_insight,
    _parse_graph,
    _sentences,
    build_analysis_digest,
    build_failed_insight,
    extraction_digest_budget,
    extraction_request_overhead_chars,
    validate_insights,
)
from research_agent.models.schemas import (
    Evidence,
    PaperAnalysisStatus,
    PaperInsight,
    PaperMetadata,
    PaperRole,
)


def test_extract_year():
    assert _extract_year("2024-01-15") == 2024
    assert _extract_year("2023-06-01") == 2023
    assert _extract_year(None) is None
    assert _extract_year("") is None
    assert _extract_year("short") is None


@pytest.mark.asyncio
async def test_extract_insights():
    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author A"],
        abstract="Test abstract.",
        published_date="2024-01-15",
    )

    mock_result = {
        "problem": "The problem of retrieval in NLP.",
        "research_question": "Can retrieval augment generation?",
        "key_idea": "Augmenting LLMs with external knowledge.",
        "method": "Retrieval-augmented generation",
        "architecture": "Encoder-decoder with retriever",
        "datasets": ["WikiQA", "NQ"],
        "baselines": ["Seq2Seq", "BERT"],
        "metrics": ["F1", "EM"],
        "results": ["F1 improved by 5%"],
        "main_contribution": ["RAG framework"],
        "limitations": ["Limited to open-domain"],
        "assumptions": ["Knowledge is static"],
        "evaluation_summary": "Measured F1 on WikiQA and NQ; RAG wins.",
        "research_area": ["NLP", "Information Retrieval"],
        "related_concepts": ["retrieval", "generation"],
        "paper_role": "core_method",
        "evidence": [
            {
                "claim": "RAG improves performance.",
                "field": "results",
                "section": "Experiments",
                "page": 7,
                "chunk_id": "1:p7:0",
                "quote": "RAG improves performance",
            },
        ],
    }
    provenance = {"provider": "groq", "model": "openai/gpt-oss-120b", "attempts": 1}

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(return_value=(mock_result, provenance))

    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        from research_agent.extraction.paper_extractor import extract_insights

        source = "Full paper text here where RAG improves performance substantially."
        insight = await extract_insights(paper, source)

    assert insight.paper_id == "1"
    assert insight.title == "Test Paper"
    assert insight.year == 2024
    assert insight.problem == "The problem of retrieval in NLP."
    assert insight.key_idea == "Augmenting LLMs with external knowledge."
    assert insight.paper_role == PaperRole.CORE_METHOD
    assert insight.status == PaperAnalysisStatus.ANALYSIS_COMPLETE
    assert insight.source_scope == "full_text"
    assert insight.model == "openai/gpt-oss-120b"
    assert insight.provider == "groq"
    assert insight.evaluation_summary.startswith("Measured F1")
    assert len(insight.evidence) == 1
    assert insight.evidence[0].claim == "RAG improves performance."
    assert insight.evidence[0].section == "Experiments"
    assert insight.evidence[0].chunk_id == "1:p7:0"
    assert insight.field_evidence["results"][0] is insight.evidence[0]


@pytest.mark.asyncio
async def test_extract_insights_raises_instead_of_faking():
    """All-models failure must raise (nodes convert it to a failed-status
    record) — the extractor never substitutes a fake insight itself."""
    from research_agent.extraction.paper_extractor import extract_insights
    from research_agent.llm.router import LLMAllModelsFailed

    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author A"],
        abstract="Test abstract.",
        published_date="2024-01-15",
    )

    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(
        side_effect=LLMAllModelsFailed([{"provider": "groq", "model": "m", "category": "x"}])
    )

    with (
        patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router),
        pytest.raises(LLMAllModelsFailed),
    ):
        await extract_insights(paper, "Full paper text here.")


def _rich_abstract_paper() -> PaperMetadata:
    return PaperMetadata(
        paper_id="1",
        title="Test Paper",
        authors=["Author A"],
        abstract=(
            "Open-domain QA requires retrieving knowledge from a large corpus. "
            "We propose a retrieval-augmented generator that conditions on "
            "retrieved passages. The approach substantially improves answer "
            "accuracy and reduces hallucination."
        ),
        published_date="2024-01-15",
    )


def test_metadata_insight_derives_problem_and_key_idea():
    paper = _rich_abstract_paper()
    insight = _metadata_insight(paper)
    assert insight.is_metadata_only is True
    assert insight.paper_role is None
    assert insight.method == ""
    assert insight.architecture == ""
    # problem = opening sentences; key_idea = final sentence (never overlaps).
    assert insight.problem == (
        "Open-domain QA requires retrieving knowledge from a large corpus. "
        "We propose a retrieval-augmented generator that conditions on retrieved passages."
    )
    assert insight.key_idea == (
        "The approach substantially improves answer accuracy and reduces hallucination."
    )
    assert insight.year == 2024


def test_metadata_insight_four_plus_sentences_uses_last_two_as_key_idea():
    paper = _rich_abstract_paper()
    paper.abstract = (
        "Sentence one. Sentence two. Sentence three. Sentence four. "
        "Sentence five concludes the study with a measurable contribution."
    )
    insight = _metadata_insight(paper)
    assert insight.problem == "Sentence one. Sentence two."
    assert (
        insight.key_idea
        == "Sentence four. Sentence five concludes the study with a measurable contribution."
    )


def test_metadata_insight_short_abstract_has_no_key_idea():
    paper = _rich_abstract_paper()
    paper.abstract = "Only a single opening sentence exists."
    insight = _metadata_insight(paper)
    assert insight.problem == "Only a single opening sentence exists."
    assert insight.key_idea == ""


def test_metadata_insight_missing_abstract_falls_back_to_title():
    paper = _rich_abstract_paper()
    paper.abstract = ""
    insight = _metadata_insight(paper)
    assert insight.problem == "Test Paper"
    assert insight.key_idea == ""


def test_sentences_splitter_respects_abbreviations():
    assert _sentences("e.g. retrieval and et al. resolve it. Next one.") == [
        "e.g. retrieval and et al. resolve it.",
        "Next one.",
    ]


def test_validate_insights_pass():
    insight = PaperInsight(
        paper_id="1",
        title="Test",
        problem="The problem.",
        research_question="The question?",
        key_idea="The idea.",
        method="The method.",
        architecture="The arch.",
        evidence=[Evidence(claim="c", section="S", page=1)],
    )
    errors = validate_insights(insight)
    assert errors == []


def test_validate_insights_fail():
    insight = PaperInsight(
        paper_id="1",
        title="Test",
    )
    errors = validate_insights(insight)
    assert len(errors) >= 1


def test_insight_from_paper_metadata():
    paper = PaperMetadata(
        paper_id="1",
        title="Test Paper",
        published_date="2024-01-15",
    )
    insight = PaperInsight(
        paper_id=paper.paper_id,
        title=paper.title,
        year=2024,
    )
    assert insight.paper_id == "1"
    assert insight.year == 2024


def _digest_chunk(paper_id, section, page, order, text):
    return {
        "chunk_id": f"{paper_id}:p{page}:{order}",
        "paper_id": paper_id,
        "text": text,
        "page": page,
        "section": section,
        "order": order,
        "char_start": 0,
        "char_end": len(text),
    }


def test_build_analysis_digest_covers_whole_paper_not_just_start():
    """The digest must reach results/conclusion (the old [:3000] truncation
    never got past the introduction)."""
    chunks = [
        _digest_chunk("p", "Abstract", 1, 0, "abstract words " * 40),
        _digest_chunk("p", "Introduction", 1, 1, "intro words " * 40),
        _digest_chunk("p", "Background", 2, 2, "background words " * 40),
        _digest_chunk("p", "Model Architecture", 3, 3, "architecture words " * 40),
        _digest_chunk("p", "Experiments", 5, 4, "experiment words " * 40),
        _digest_chunk("p", "Results", 6, 5, "result words " * 40),
        _digest_chunk("p", "Conclusion", 7, 6, "conclusion words " * 40),
        _digest_chunk("p", "References", 8, 7, "reference words " * 40),
    ]
    digest = build_analysis_digest(chunks, budget_chars=4000)
    text = digest["digest"]
    assert "architecture words" in text
    assert "result words" in text
    assert "conclusion words" in text
    assert "reference words" not in text  # bibliography excluded
    assert len(text) <= 4000 + 500  # budget + one chunk of slack
    assert digest["coverage"]["Results"] == [1, 1]
    assert "References" not in digest["coverage"]


def test_build_analysis_digest_headers_cite_page_section_chunk():
    chunks = [_digest_chunk("1706.03762", "Results", 6, 4, "BLEU improved. " * 20)]
    digest = build_analysis_digest(chunks)
    assert "[p.6 | Results | 1706.03762:p6:4]" in digest["digest"]
    assert digest["chunk_ids"] == ["1706.03762:p6:4"]


def test_build_analysis_digest_empty_is_safe():
    assert build_analysis_digest([]) == {"digest": "", "chunk_ids": [], "coverage": {}}
    assert build_analysis_digest([{"no": "text"}])["digest"] == ""


def test_extraction_digest_budget_fits_prompt_and_schema_in_one_request():
    """The digest budget must leave room for the fixed prompt + schema cost.

    A 15-page paper's digest was 14.8k chars and the request measured 9,256
    tokens against an 8,000-token cap, which rejected the call and then shrank
    the paper text by 40% — losing the method section the graph needs.
    """
    budget = extraction_digest_budget([])
    assert budget >= 4000
    assert budget < settings_mod.settings.LLM_ANALYSIS_CHAR_BUDGET
    # digest + measured overhead lands inside the one-request budget
    total = budget + extraction_request_overhead_chars([])
    assert total <= settings_mod.settings.LLM_EXTRACTION_REQUEST_CHAR_BUDGET


def test_extraction_overhead_grows_with_figure_labels():
    """Figure labels are request overhead too, so they must shrink the digest."""
    figure = {
        "figure_id": "f1",
        "page": 3,
        "ocr_text": "Multi-Head Attention; Add & Norm; Feed Forward; Residual",
    }
    without = extraction_request_overhead_chars(None)
    assert extraction_request_overhead_chars([figure]) > without
    assert extraction_digest_budget([figure]) < extraction_digest_budget(None)


def test_shrink_trims_only_the_excess_not_a_fixed_fraction():
    """After a context-length rejection, keep as much paper as still fits."""
    budget = extraction_digest_budget([])
    # Overshoot by a fraction of the budget rather than a fixed char count, so
    # the property under test survives prompt growth: the request is close to
    # fitting, so a flat percentage cut would discard paper that would have fit.
    text = "PAPERWORD" * ((budget + budget // 6) // len("PAPERWORD"))
    shrunk = pe._shrink_for_request(text, "T", "full_text", None)
    body = shrunk[0]["content"]
    # the paper text is embedded in the prompt, so count the marker itself
    assert body.count("PAPERWORD") == budget // len("PAPERWORD")
    # targeted shrink keeps nearly the whole request, not a fixed 60% of it
    assert budget > int(len(text) * 0.8)


@pytest.mark.asyncio
async def test_node_without_a_name_is_named_from_its_id_not_discarded():
    """gpt-oss satisfies the schema's `required` list loosely: on 1706.03762 the
    dedicated graph call returned eleven nodes, every one of them with a quote
    and a role but no `name`, and every one of them silently dropped. A
    quote-verified block must not be lost to a missing label — the id is the
    model's own word for it, and evidence checking is unchanged."""
    payload = {
        "type": "Transformer",
        "groups": ["Encoder"],
        "partial": False,
        "notes": [],
        "nodes": [
            {
                "id": "enc_self_attn",
                "typology": "attention",
                "group": "Encoder",
                "role": "attends over the previous layer",
                "quote": "The encoder contains self-attention layers",
            }
        ],
        "edges": [],
    }
    graph = _parse_graph(payload)
    assert graph is not None
    node = graph.nodes[0]
    assert node.id == "enc_self_attn"
    assert node.name.startswith("Enc Self Attn")
    assert "attends over the previous layer" in node.name
    # the quote is untouched, so evidence checking still governs it
    assert node.quote == "The encoder contains self-attention layers"


def test_a_node_with_neither_name_nor_id_is_still_dropped():
    payload = {
        "type": "T",
        "groups": [],
        "partial": False,
        "notes": [],
        "nodes": [{"typology": "other", "quote": "the encoder is a stack"}],
        "edges": [],
    }
    assert _parse_graph(payload) is None


@pytest.mark.asyncio
async def test_extract_insights_sends_budgeted_text_not_3000_chars():
    """The prompt must carry far more than the old 3000-char truncation."""
    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    long_text = "content words " * 1500  # ~21000 chars
    seen: list[tuple[str, str]] = []

    async def fake_complete_json(*args, **kwargs):
        seen.append((kwargs.get("stage", "?"), args[0][0]["content"]))
        return (
            {
                "problem": "p",
                "research_question": "q",
                "key_idea": "k",
                "method": "m",
                "architecture": "a",
                "datasets": [],
                "baselines": [],
                "metrics": [],
                "results": [],
                "main_contribution": [],
                "limitations": [],
                "assumptions": [],
                "evaluation_summary": "",
                "research_area": [],
                "related_concepts": [],
                "paper_role": "application",
                "evidence": [
                    {
                        "claim": "c",
                        "field": "method",
                        "section": "Introduction",
                        "page": 1,
                        "chunk_id": "1:p1:0",
                        "quote": "content words",
                    }
                ],
            },
            {"provider": "groq", "model": "m", "attempts": 1},
        )

    mock_router = AsyncMock()
    mock_router.complete_json = fake_complete_json
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        from research_agent.extraction.paper_extractor import extract_insights

        await extract_insights(paper, long_text)
    # the field call and the graph call both carry real paper, neither a
    # 3000-char stub; the field call is the one this test is about
    stages = [stage for stage, _ in seen]
    assert stages == ["extract", "graph"]
    field_prompt = dict(seen)["extract"]
    assert len(field_prompt) > 10000


def _valid_insight() -> PaperInsight:
    return PaperInsight(
        paper_id="1",
        title="T",
        problem="p",
        research_question="q",
        key_idea="k",
        method="m",
        architecture="a",
        evidence=[
            Evidence(
                claim="c",
                section="Results",
                page=3,
                chunk_id="1:p3:0",
                quote="real span",
                source_paper_id="1",
            )
        ],
    )


def test_validate_insights_accepts_not_reported():
    from research_agent.models.schemas import NOT_REPORTED

    insight = _valid_insight()
    insight.limitations = [NOT_REPORTED]
    insight.method = NOT_REPORTED
    assert validate_insights(insight) == []


def test_validate_insights_rejects_fabricated_quote():
    insight = _valid_insight()
    assert validate_insights(insight, source_text="text with real span inside") == []
    assert validate_insights(insight, source_text="unrelated text entirely") != []


def test_validate_insights_requires_evidence_for_full_text():
    insight = _valid_insight()
    insight.evidence = []
    assert any("evidence" in e for e in validate_insights(insight))
    insight.source_scope = "abstract_only"
    assert validate_insights(insight) == []


def test_build_failed_insight_labels_scope_and_reason():
    paper = _rich_abstract_paper()
    failed = build_failed_insight(paper, "quota exhausted", "quota_exhausted")
    assert failed.status == PaperAnalysisStatus.ANALYSIS_FAILED
    assert failed.source_scope == "abstract_only"
    assert failed.is_metadata_only is True
    assert failed.analysis_fail_category == "quota_exhausted"
    assert "quota exhausted" in failed.analysis_error
    assert "from abstract" in failed.abstract_only_summary


@pytest.mark.asyncio
async def test_extract_insights_repairs_invalid_output_once():
    """A fabricated quote triggers exactly one repair call; a fixed answer is
    accepted, a still-broken one raises."""
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    good = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "k",
        "method": "m",
        "architecture": "a",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": ["r"],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [
            {
                "claim": "c",
                "field": "results",
                "section": "Results",
                "page": 2,
                "chunk_id": "1:p2:0",
                "quote": "actually present",
            }
        ],
    }
    bad = dict(good, evidence=[dict(good["evidence"][0], quote="invented numbers 99.9%")])
    prov = {"provider": "groq", "model": "m1", "attempts": 1}
    calls: list[dict] = []

    async def fake_complete_json(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return bad, prov
        return good, prov

    mock_router = AsyncMock()
    mock_router.complete_json = fake_complete_json
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        insight = await extract_insights(paper, "source with actually present span")

    # initial + one repair, then the separate graph call
    assert [c.get("stage") for c in calls] == ["extract", "extract_repair", "graph"]
    # The repair is deliberately *not* pinned to the model that just produced an
    # unusable answer: gpt-oss-120b returns a schema-valid object that omits most
    # required fields, and re-asking it identically only burns a call.
    assert calls[1].get("pinned") is None
    assert insight.evidence[0].quote == "actually present"


@pytest.mark.asyncio
async def test_extract_insights_raises_when_repair_fails():
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    bad_result = {
        "problem": "",
        "research_question": "",
        "key_idea": "",
        "method": "",
        "architecture": "",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": [],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [],
    }
    prov = {"provider": "groq", "model": "m1", "attempts": 1}
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(return_value=(bad_result, prov))
    with (
        patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router),
        pytest.raises(ExtractionInvalidError),
    ):
        await extract_insights(paper, "some source text")


@pytest.mark.asyncio
async def test_extract_insights_deep_pass_overwrites_weak_fields():
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    base = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "k",
        "method": "Not explicitly reported in the paper.",
        "architecture": "a",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": [],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [
            {
                "claim": "c",
                "field": "method",
                "section": "Method",
                "page": 3,
                "chunk_id": "1:p3:0",
                "quote": "base span",
            }
        ],
    }
    deep = {
        "method": "Deep method from section",
        "architecture": "a",
        "results": ["deep result"],
        "limitations": [],
        "evidence": [
            {
                "claim": "dc",
                "field": "method",
                "section": "Method",
                "page": 3,
                "chunk_id": "1:p3:1",
                "quote": "deep span",
            }
        ],
    }
    prov = {"provider": "groq", "model": "m1", "attempts": 1}
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(side_effect=[(base, prov), (deep, prov)])
    section_texts = {"Method": "section with base span and deep span inside"}
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        insight = await extract_insights(
            paper,
            "source with base span inside",
            section_texts=section_texts,
            deep_pass_sections=["Method"],
        )
    assert insight.method == "Deep method from section"
    assert "deep result" in insight.results
    assert {e.chunk_id for e in insight.evidence} == {"1:p3:0", "1:p3:1"}


def test_drop_unverified_evidence_keeps_verified_items():
    from research_agent.extraction.paper_extractor import _drop_unverified_evidence

    insight = _valid_insight()
    insight.evidence.append(
        Evidence(claim="invented", section="S", page=1, quote="numbers 99.9% nowhere")
    )
    insight.field_evidence = {"results": list(insight.evidence)}
    pruned = _drop_unverified_evidence(insight, "text with real span inside")
    assert [e.claim for e in pruned.evidence] == ["c"]
    assert [e.claim for e in pruned.field_evidence["results"]] == ["c"]


def test_quote_matching_tolerates_dash_variants_and_trailing_period():
    from research_agent.extraction.paper_extractor import _quote_matches

    source = "state of the art English-to-German translation task, the big model wins"
    assert _quote_matches("English\u2011to\u2013German translation task.", source) is True
    assert _quote_matches("paraphrased claim here", source) is False
    assert _quote_matches("", source) is False


def test_quote_matching_joins_pdf_line_break_hyphens():
    from research_agent.extraction.paper_extractor import _quote_matches

    # "representa- tion" (a PDF line-break artifact, whitespace collapsed but
    # the trailing hyphen still present) must match the model's clean "representation";
    # a model-side hyphen ("pre-train") must also match the source's "pre- train".
    source = (
        "we introduce a new language representa- tion model, designed to "
        "pre- train deep bidirectional representations from unlabeled text"
    )
    assert _quote_matches("language representation model", source) is True
    assert _quote_matches("pre-train deep bidirectional representations", source) is True


def test_quote_matching_still_rejects_word_substitution():
    from research_agent.extraction.paper_extractor import _quote_matches

    # Hyphen tolerance must never excuse a true paraphrase ("BERT" -> "It").
    source = "BERT obtains new state-of-the-art results on eleven tasks"
    assert _quote_matches("It obtains new state-of-the-art results on eleven", source) is False


@pytest.mark.asyncio
async def test_extract_insights_prunes_bad_quotes_without_repair_call():
    """Mixed output (some verbatim, some paraphrased quotes) is accepted with
    the bad items dropped — no repair call is spent on quote-only problems."""
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    result = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "k",
        "method": "m",
        "architecture": "a",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": ["r"],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [
            {
                "claim": "good",
                "field": "results",
                "section": "Results",
                "page": 2,
                "chunk_id": "1:p2:0",
                "quote": "actually present",
            },
            {
                "claim": "paraphrased",
                "field": "method",
                "section": "Method",
                "page": 3,
                "chunk_id": "1:p3:0",
                "quote": "loosely reworded idea",
            },
        ],
    }
    prov = {"provider": "groq", "model": "m1", "attempts": 1}
    mock_router = AsyncMock()
    mock_router.complete_json = AsyncMock(return_value=(result, prov))
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        insight = await extract_insights(paper, "source with actually present span")
    stages = [c.kwargs.get("stage") for c in mock_router.complete_json.call_args_list]
    assert stages == ["extract", "graph"]  # no repair spent
    assert [e.claim for e in insight.evidence] == ["good"]


# --------------------------------------------------------------------------
# Figure context in the extraction call, and the graph it produces
# --------------------------------------------------------------------------

ATTENTION_FIGURE = {
    "figure_key": "figure_1",
    "figure_number": 1,
    "page": 3,
    "caption": "Figure 1: The Transformer - model architecture.",
    "source_kind": "raster",
    "text_text": "",
    "ocr_text": "Output\nAdd & Norm\nFeed Forward\nMulti-Head Attention\nEmbedding",
    "ocr_status": "ok",
}
ATTENTION_SOURCE = (
    "The encoder is composed of a stack of N = 6 identical layers. "
    "Each layer has two sub-layers. "
    "Layer normalization is applied to the output of each sub-layer. "
    "RAG improves performance."
)


def _graph_result() -> dict:
    return {
        "problem": "p",
        "research_question": "q",
        "key_idea": "i",
        "method": "m",
        "architecture": "a",
        "paper_role": "core_method",
        "evidence": [{"claim": "c", "field": "results", "quote": "RAG improves performance"}],
        "architecture_components": [
            {
                "name": "Feed Forward",
                "typology": "feedforward",
                "role": "transforms each position",
                "quote": "Feed Forward",
                "source_type": "figure_ocr",
                "figure_id": "figure_1",
            }
        ],
        "architecture_graph": {
            "type": "encoder-decoder transformer",
            "groups": ["Encoder"],
            "partial": True,
            "nodes": [
                {
                    "id": "enc",
                    "name": "Encoder",
                    "typology": "encoder",
                    "group": "Encoder",
                    "repeat_count": 6,
                    "quote": "The encoder is composed of a stack of N = 6 identical layers.",
                },
                {
                    "id": "ffn",
                    "name": "Feed Forward",
                    "typology": "feedforward",
                    "source_type": "figure_ocr",
                    "figure_id": "figure_1",
                    "quote": "Feed Forward",
                },
            ],
            "edges": [
                {
                    "source": "enc",
                    "target": "ffn",
                    "relationship": "contains",
                    "quote": "Each layer has two sub-layers.",
                }
            ],
        },
    }


@pytest.mark.asyncio
async def test_figures_reach_both_calls_without_a_figure_specific_call():
    """Figures ride in the two standard per-paper calls. Detecting or reading a
    diagram must never cost a call of its own.

    A paper is analysed with exactly two requests: one for the ~20 analysis
    fields, one for the architecture graph (see test_graph_extractor.py). The
    figure block must appear in both, or the graph call would be reasoning blind
    to the labels OCR already read off the diagram."""
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(
        paper_id="1706.03762",
        title="Attention Is All You Need",
        authors=["A"],
        abstract="abs",
        published_date="2017-06-12",
    )
    router = AsyncMock()
    router.complete_json = AsyncMock(
        return_value=(_graph_result(), {"provider": "groq", "model": "m", "attempts": 1})
    )
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=router):
        insight = await extract_insights(paper, ATTENTION_SOURCE, figures=[ATTENTION_FIGURE])

    # one field call + one graph call, and no third call to "handle" figures
    assert router.complete_json.call_count == 2
    stages = [c.kwargs.get("stage") for c in router.complete_json.call_args_list]
    assert stages == ["extract", "graph"]

    field_prompt = router.complete_json.call_args_list[0].args[0][0]["content"]
    graph_prompt = router.complete_json.call_args_list[1].args[0][0]["content"]
    for prompt in (field_prompt, graph_prompt):
        assert "figure_1" in prompt
        assert "Feed Forward" in prompt
    # The field prompt must state the rule that keeps a label from becoming an
    # edge; the graph prompt states the same rule in its own words.
    assert "Never derive an edge" in field_prompt
    assert "never license an edge" in graph_prompt

    assert insight.architecture_graph is not None
    assert len(insight.architecture_graph.nodes) == 2
    assert insight.architecture_graph.edges[0].verification_status.value == "text_supported"
    ffn = next(n for n in insight.architecture_graph.nodes if n.id == "ffn")
    assert ffn.verification_status.value == "component_verified"
    assert ffn.source_type.value == "figure_ocr"


@pytest.mark.asyncio
async def test_no_figure_block_for_a_text_only_paper():
    """A paper with no figures must see the same prompt as before, not an empty
    section that invites the model to speculate about figures."""
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(
        paper_id="p", title="T", authors=["A"], abstract="abs", published_date="2024-01-01"
    )
    router = AsyncMock()
    router.complete_json = AsyncMock(
        return_value=(_graph_result(), {"provider": "groq", "model": "m", "attempts": 1})
    )
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=router):
        await extract_insights(paper, ATTENTION_SOURCE)
    prompt = router.complete_json.call_args[0][0][0]["content"]
    assert "Figure labels below" not in prompt


@pytest.mark.asyncio
async def test_unsupported_edge_is_pruned_without_a_repair_call():
    """An edge no source states is dropped, and the analysis still succeeds.
    Spending a repair LLM call on it would invite the model to invent the quote
    that is missing — the exact failure this pipeline exists to prevent."""
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(
        paper_id="1706.03762",
        title="T",
        authors=["A"],
        abstract="abs",
        published_date="2017-06-12",
    )
    result = _graph_result()
    result["architecture_graph"]["edges"][0]["quote"] = "nowhere in this paper"
    router = AsyncMock()
    router.complete_json = AsyncMock(
        return_value=(result, {"provider": "groq", "model": "m", "attempts": 1})
    )
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=router):
        insight = await extract_insights(paper, ATTENTION_SOURCE, figures=[ATTENTION_FIGURE])

    assert router.complete_json.call_count == 2, (
        "an unsupported claim must not trigger a repair call: the two calls are "
        "the field extraction and the graph, nothing more"
    )
    assert insight.status == PaperAnalysisStatus.ANALYSIS_COMPLETE
    graph = insight.architecture_graph
    assert graph is not None
    assert graph.edges == []
    assert graph.partial is True
    assert any("connection" in note for note in graph.notes)
    # The nodes are untouched: only the unsupported edge was dropped.
    assert len(graph.nodes) == 2


@pytest.mark.asyncio
async def test_fabricated_figure_label_is_dropped_and_paper_still_analyzed():
    """A component whose name is in neither the text nor the stored OCR is a
    fabrication. It is removed, and the rest of the analysis is kept."""
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(
        paper_id="1706.03762",
        title="T",
        authors=["A"],
        abstract="abs",
        published_date="2017-06-12",
    )
    result = _graph_result()
    result["architecture_graph"]["nodes"].append(
        {
            "id": "moe",
            "name": "Sparse Gated MoE",
            "source_type": "figure_ocr",
            "figure_id": "figure_1",
            "quote": "Sparse Gated MoE",
        }
    )
    result["architecture_components"].append(
        {
            "name": "Quantum Kernel",
            "typology": "other",
            "role": "encodes",
            "quote": "Quantum Kernel",
            "source_type": "figure_ocr",
            "figure_id": "figure_1",
        }
    )
    router = AsyncMock()
    router.complete_json = AsyncMock(
        return_value=(result, {"provider": "groq", "model": "m", "attempts": 1})
    )
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=router):
        insight = await extract_insights(paper, ATTENTION_SOURCE, figures=[ATTENTION_FIGURE])

    stages = [c.kwargs.get("stage") for c in router.complete_json.call_args_list]
    assert stages == ["extract", "graph"]  # no repair call
    assert insight.status == PaperAnalysisStatus.ANALYSIS_COMPLETE
    graph = insight.architecture_graph
    assert graph is not None
    assert "moe" not in {n.id for n in graph.nodes}
    assert "Quantum Kernel" not in {c.name for c in insight.architecture_components}


@pytest.mark.asyncio
async def test_extraction_prompt_schema_advertises_the_graph():
    """The JSON schema offered to the provider must carry the graph, or a
    strict-mode model cannot return one at all."""
    from research_agent.extraction.paper_extractor import _EXTRACTION_SCHEMA

    props = _EXTRACTION_SCHEMA["properties"]
    assert "architecture_graph" in props
    graph = props["architecture_graph"]["properties"]
    assert {"nodes", "edges", "partial", "notes", "groups"} <= set(graph)
    node_props = graph["nodes"]["items"]["properties"]
    assert "source_type" in node_props
    assert "figure_id" in node_props
    edge_props = graph["edges"]["items"]["properties"]
    assert "relationship" in edge_props
    component_props = props["architecture_components"]["items"]["properties"]
    assert "chunk_id" in component_props
    assert "figure_id" in component_props


@pytest.mark.asyncio
async def test_repair_walks_the_chain_instead_of_asking_the_bad_model_again():
    """The leader model can return a schema-valid object missing most required
    fields. Re-asking the same model repeats the failure, so the repair must go
    to the router unpinned and let a fallback model serve the paper."""
    from research_agent.extraction.paper_extractor import extract_insights

    paper = PaperMetadata(paper_id="1", title="T", published_date="2024-01-15")
    incomplete = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "k",
        "method": "m",
        "architecture": "a",
        # No datasets/metrics/results/evidence: parses fine, fails validation.
    }
    complete = dict(
        incomplete,
        datasets=["NQ"],
        baselines=[],
        metrics=["EM"],
        results=["r"],
        main_contribution=[],
        limitations=[],
        assumptions=[],
        evaluation_summary="e",
        research_area=["IR"],
        related_concepts=[],
        paper_role="application",
        evidence=[{"claim": "c", "field": "results", "quote": "actually present"}],
    )
    calls: list[dict] = []

    async def fake_complete_json(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return incomplete, {"provider": "groq", "model": "leader", "attempts": 1}
        return complete, {"provider": "groq", "model": "fallback", "attempts": 1}

    mock_router = AsyncMock()
    mock_router.complete_json = fake_complete_json
    with patch("research_agent.extraction.paper_extractor.get_router", return_value=mock_router):
        insight = await extract_insights(paper, "source with actually present span")

    assert [c.get("stage") for c in calls] == ["extract", "extract_repair", "graph"]
    assert "pinned" not in calls[1] or calls[1]["pinned"] is None
    assert insight.model == "fallback"
    assert insight.evidence[0].quote == "actually present"


# --------------------------------------------------------------------------
# Author-stated future work (synthesis/claims.py prefers this over prediction)
# --------------------------------------------------------------------------


def test_deep_pass_sections_fall_back_to_the_conclusion():
    """The conclusion is tier 4, so it loses every slot to method/results — but
    it is the one section where a paper states its own future work, and tier 4
    otherwise excludes it from the focused pass entirely."""
    sections = [
        {"title": "Introduction", "content": "a"},
        {"title": "Method", "content": "b"},
        {"title": "Results", "content": "c"},
        {"title": "Conclusion and Future Work", "content": "d"},
    ]
    # 3 high-tier sections fill the limit, so the conclusion is not taken
    assert pe.select_deep_pass_sections(sections, limit=3) == [
        "Introduction",
        "Method",
        "Results",
    ]
    # with room left, the conclusion is picked up as the fallback
    assert pe.select_deep_pass_sections(sections, limit=4) == [
        "Introduction",
        "Method",
        "Results",
        "Conclusion and Future Work",
    ]


def test_deep_pass_sections_ignores_empty_and_duplicate_titles():
    sections = [
        {"title": "Method", "content": "b"},
        {"title": "Method", "content": "b"},
        {"title": "Conclusion", "content": "   "},
    ]
    assert pe.select_deep_pass_sections(sections, limit=3) == ["Method"]


def test_extraction_schema_does_not_require_future_work():
    """A paper that states no future work must be able to return []. Requiring
    the key would only pressure the model to invent one, which is precisely the
    prediction §15 tells the pipeline not to make."""
    from research_agent.extraction.paper_extractor import _EXTRACTION_SCHEMA

    assert "future_work" in _EXTRACTION_SCHEMA["properties"]
    assert "future_work" not in _EXTRACTION_SCHEMA["required"]
    assert _EXTRACTION_SCHEMA["properties"]["future_work"] == {
        "type": "array",
        "items": {"type": "string"},
    }


def test_extraction_prompt_tells_the_model_to_leave_future_work_empty():
    """The instruction must forbid supplying its own guess, or the field becomes
    a prediction channel wearing the authors' name."""
    from research_agent.extraction.paper_extractor import _EXTRACTION_PROMPT

    assert "future_work" in _EXTRACTION_PROMPT
    lowered = _EXTRACTION_PROMPT.lower()
    assert "leave the list empty" in lowered
    assert "never supply your own guess" in lowered


@pytest.mark.asyncio
async def test_build_insight_reads_future_work_from_the_payload():
    payload = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "k",
        "method": "m",
        "architecture": "a",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": [],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "future_work": ["extend the model to longer documents"],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [
            {
                "claim": "c",
                "field": "future_work",
                "section": "Conclusion",
                "page": 9,
                "chunk_id": "1:p9:0",
                "quote": "we leave longer documents to future work",
            }
        ],
    }
    paper = PaperMetadata(
        paper_id="1", title="T", authors=["A"], abstract="a", published_date="2024-01-01"
    )
    from research_agent.extraction.paper_extractor import _build_insight

    insight = _build_insight(paper, payload, {"model": "m"}, "full_text")
    assert insight.future_work == ["extend the model to longer documents"]


@pytest.mark.asyncio
async def test_build_insight_leaves_future_work_empty_when_absent():
    """Older payloads (and papers that state none) must not gain a key error."""
    payload = {
        "problem": "p",
        "research_question": "q",
        "key_idea": "k",
        "method": "m",
        "architecture": "a",
        "datasets": [],
        "baselines": [],
        "metrics": [],
        "results": [],
        "main_contribution": [],
        "limitations": [],
        "assumptions": [],
        "evaluation_summary": "",
        "research_area": [],
        "related_concepts": [],
        "paper_role": "application",
        "evidence": [
            {
                "claim": "c",
                "field": "method",
                "section": "S",
                "page": 1,
                "chunk_id": "1:p1:0",
                "quote": "some present span",
            }
        ],
    }
    paper = PaperMetadata(
        paper_id="1", title="T", authors=["A"], abstract="a", published_date="2024-01-01"
    )
    from research_agent.extraction.paper_extractor import _build_insight

    insight = _build_insight(paper, payload, {"model": "m"}, "full_text")
    assert insight.future_work == []
