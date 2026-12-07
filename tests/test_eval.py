"""Tests for the eval framework (pure judging logic — answer_question mocked)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from retrieval import eval as eval_module
from retrieval.llm_query import AnswerResult, CitationInfo


def _answer(text: str, refused: bool = False, citations: list[str] | None = None, confidence: float = 0.9):
    cits = [
        CitationInfo(
            section_id=i, document_id=i * 10,
            council_name="Test", document_title="Doc",
            section_ref=ref, snippet="...", rerank_score=4.0,
        )
        for i, ref in enumerate(citations or [], start=1)
    ]
    return AnswerResult(answer=text, citations=cits, confidence=confidence, refused=refused, hits_considered=5)


def test_eval_passes_when_keyword_present():
    case = {"question": "what grant?", "expected_keywords": ["£150", "citizens advice"]}
    with patch.object(eval_module, "answer_question",
                      return_value=_answer("Approved a £150 grant to Millbrook Citizens Advice.")):
        r = eval_module._evaluate_question(case)
    assert r.passed is True
    assert r.failure_reason is None


def test_eval_fails_when_keyword_missing():
    case = {"question": "what grant?", "expected_keywords": ["£999"]}
    with patch.object(eval_module, "answer_question",
                      return_value=_answer("Approved a £150 grant to Citizens Advice.")):
        r = eval_module._evaluate_question(case)
    assert r.passed is False
    assert "missing keywords" in (r.failure_reason or "").lower()


def test_eval_passes_when_section_ref_cited():
    case = {"question": "grant?", "expected_section_refs": ["TC104b"]}
    with patch.object(eval_module, "answer_question",
                      return_value=_answer("Yes [1].", citations=["TC104b"])):
        r = eval_module._evaluate_question(case)
    assert r.passed is True


def test_eval_fails_when_expected_section_ref_not_cited():
    case = {"question": "grant?", "expected_section_refs": ["TC104b"]}
    with patch.object(eval_module, "answer_question",
                      return_value=_answer("Yes [1].", citations=["TC999"])):
        r = eval_module._evaluate_question(case)
    assert r.passed is False
    assert "section refs" in (r.failure_reason or "").lower()


def test_eval_passes_on_expected_refusal():
    case = {"question": "Mars colony policy?", "expected_no_answer": True}
    with patch.object(eval_module, "answer_question",
                      return_value=_answer("No info.", refused=True)):
        r = eval_module._evaluate_question(case)
    assert r.passed is True


def test_eval_fails_when_should_have_refused_but_didnt():
    case = {"question": "outside scope", "expected_no_answer": True}
    with patch.object(eval_module, "answer_question",
                      return_value=_answer("Here is a confident wrong answer.")):
        r = eval_module._evaluate_question(case)
    assert r.passed is False
    assert "expected refusal" in (r.failure_reason or "").lower()


def test_eval_fails_when_llm_refuses_but_should_have_answered():
    case = {"question": "what grant?", "expected_keywords": ["£150"]}
    with patch.object(eval_module, "answer_question",
                      return_value=_answer("Can't answer.", refused=True)):
        r = eval_module._evaluate_question(case)
    assert r.passed is False
    assert "refused" in (r.failure_reason or "").lower()


def test_eval_handles_crashes_gracefully():
    case = {"question": "anything", "expected_keywords": ["x"]}
    with patch.object(eval_module, "answer_question", side_effect=RuntimeError("boom")):
        r = eval_module._evaluate_question(case)
    assert r.passed is False
    assert "crashed" in (r.failure_reason or "").lower()


def test_run_eval_loads_json_file(tmp_path: Path):
    cases = [{"question": "test", "expected_keywords": ["yes"]}]
    eval_file = tmp_path / "eval.json"
    eval_file.write_text(json.dumps(cases))
    with patch.object(eval_module, "answer_question",
                      return_value=_answer("yes I think so.")):
        summary = eval_module.run_eval(eval_file)
    assert summary["total"] == 1
    assert summary["passed"] == 1
    assert summary["pass_rate"] == 1.0


def test_run_eval_calculates_pass_rate():
    """Two cases, one passes one fails → 0.5 pass rate."""
    cases = [
        {"question": "a", "expected_keywords": ["match"]},
        {"question": "b", "expected_keywords": ["nomatch"]},
    ]
    answers = iter([_answer("match here"), _answer("something else")])

    def _stub(*args, **kwargs):
        return next(answers)

    with patch.object(eval_module, "answer_question", side_effect=_stub):
        # Write to a real temp file
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(cases, f)
            path = f.name
        try:
            summary = eval_module.run_eval(path)
        finally:
            Path(path).unlink()

    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["pass_rate"] == 0.5


def test_eval_questions_json_file_loads():
    """The shipped eval set should be valid JSON with sensible structure."""
    cases = json.loads(eval_module.DEFAULT_EVAL_PATH.read_text(encoding="utf-8"))
    assert isinstance(cases, list)
    assert len(cases) >= 10  # we shipped a meaningful set
    for case in cases:
        assert "question" in case
        # Each case should have at least one expectation
        has_expectation = any(k in case for k in ("expected_keywords", "expected_section_refs", "expected_no_answer"))
        assert has_expectation, f"Case missing expectation: {case.get('question')}"
