"""
Evaluation framework for the retrieval + Q&A pipeline.

Loads a JSON eval set (questions + expectations), runs each through
answer_question(), and reports pass rate plus per-question diagnostics.

Designed to catch regressions when we tune chunking, swap models, or adjust
prompts. The eval set is written together with domain experts.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from retrieval.llm_query import AnswerResult, answer_question

logger = logging.getLogger(__name__)


DEFAULT_EVAL_PATH = Path(__file__).resolve().parent.parent / "tests" / "eval_questions.json"


@dataclass
class EvalResult:
    question: str
    expected_keywords: list[str]
    expected_section_refs: list[str]
    expected_no_answer: bool
    answer: str
    refused: bool
    confidence: float
    cited_section_refs: list[str] = field(default_factory=list)
    keywords_found: list[str] = field(default_factory=list)
    section_refs_cited: list[str] = field(default_factory=list)
    passed: bool = False
    failure_reason: str | None = None


def _evaluate_question(case: dict) -> EvalResult:
    """Run one eval case and judge pass/fail."""
    question = case["question"]
    expected_keywords = [k.lower() for k in case.get("expected_keywords", [])]
    expected_section_refs = case.get("expected_section_refs", [])
    expected_no_answer = bool(case.get("expected_no_answer", False))
    council_code = case.get("council")
    document_type = case.get("document_type")

    try:
        result: AnswerResult = answer_question(
            question, council_code=council_code, document_type=document_type,
        )
    except Exception as exc:
        return EvalResult(
            question=question,
            expected_keywords=expected_keywords,
            expected_section_refs=expected_section_refs,
            expected_no_answer=expected_no_answer,
            answer="",
            refused=True,
            confidence=0.0,
            passed=False,
            failure_reason=f"crashed: {exc}",
        )

    cited_section_refs = [
        c.section_ref for c in result.citations if c.section_ref
    ]
    keywords_found = [
        kw for kw in expected_keywords if kw in result.answer.lower()
    ]
    refs_matched = [
        ref for ref in expected_section_refs if ref in cited_section_refs
    ]

    eval_result = EvalResult(
        question=question,
        expected_keywords=expected_keywords,
        expected_section_refs=expected_section_refs,
        expected_no_answer=expected_no_answer,
        answer=result.answer,
        refused=result.refused,
        confidence=result.confidence,
        cited_section_refs=cited_section_refs,
        keywords_found=keywords_found,
        section_refs_cited=refs_matched,
    )

    # Pass criteria
    if expected_no_answer:
        eval_result.passed = result.refused
        if not eval_result.passed:
            eval_result.failure_reason = "Expected refusal but LLM answered."
        return eval_result

    if result.refused:
        eval_result.passed = False
        eval_result.failure_reason = f"LLM refused: {result.refusal_reason}"
        return eval_result

    keyword_pass = bool(keywords_found) if expected_keywords else True
    ref_pass = bool(refs_matched) if expected_section_refs else True
    eval_result.passed = keyword_pass and ref_pass

    if not keyword_pass:
        missing = [kw for kw in expected_keywords if kw not in keywords_found]
        eval_result.failure_reason = f"Missing keywords: {missing}"
    elif not ref_pass:
        missing = [r for r in expected_section_refs if r not in refs_matched]
        eval_result.failure_reason = f"Expected section refs not cited: {missing}"

    return eval_result


def run_eval(eval_path: Path | str | None = None) -> dict:
    path = Path(eval_path) if eval_path else DEFAULT_EVAL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Eval file not found: {path}")

    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError("Eval file must contain a JSON array of cases")

    results: list[EvalResult] = []
    for case in cases:
        logger.info("Eval: %s", case.get("question", "(no question)"))
        results.append(_evaluate_question(case))

    passed = sum(1 for r in results if r.passed)
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": (passed / len(results)) if results else 0.0,
        "results": results,
    }
