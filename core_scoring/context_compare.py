"""
context_compare.py — NEW module (Stage 3 of the pipeline).

Compares evaluation results when using only the top-1 source versus all sources.
If the tag flips, it means more context would have resolved the uncertainty —
evidence of a retrieval-solvable knowledge gap, not inherent ambiguity.
"""

from core_scoring.reused.evaluation import evaluate_single
from core_scoring.reused.similarity import top_k_by_simple_similarity


def compare_context_windows(
    question: str, answer: str, sources: list[dict]
) -> dict:
    """
    Compare evaluation at k=1 source vs k=all sources.

    Args:
        question: The input question.
        answer: The answer to evaluate.
        sources: Full list of source dicts with "text" keys.

    Returns:
        Dict with k1 evaluation, k_all evaluation, and whether the
        effective tag would have flipped between them.
    """
    if not sources:
        return {
            "k1": None,
            "k_all": None,
            "tag_flipped": False,
            "note": "No sources provided — context comparison not applicable.",
        }

    if len(sources) == 1:
        # Only one source — k1 and k_all are the same
        result = evaluate_single(question, answer, sources)
        tag = _derive_tag(result)
        return {
            "k1": {**_summarize(result), "effective_tag": tag},
            "k_all": {**_summarize(result), "effective_tag": tag},
            "tag_flipped": False,
            "note": "Only one source provided.",
        }

    # Get top-1 source by similarity to the question + answer combined
    query = f"{question} {answer}"
    top_1_sources = top_k_by_simple_similarity(sources, query, k=1)

    result_k1 = evaluate_single(question, answer, top_1_sources)
    result_kall = evaluate_single(question, answer, sources)

    # Determine effective tags based on thresholds (mirrors rule engine logic)
    tag_k1 = _derive_tag(result_k1)
    tag_kall = _derive_tag(result_kall)

    return {
        "k1": {**_summarize(result_k1), "effective_tag": tag_k1},
        "k_all": {**_summarize(result_kall), "effective_tag": tag_kall},
        "tag_flipped": tag_k1 != tag_kall,
        "note": _build_note(tag_k1, tag_kall) if tag_k1 != tag_kall else None,
    }


def _summarize(eval_result: dict) -> dict:
    """Extract the key scores from a full evaluation result."""
    return {
        "relevance": eval_result.get("relevance", 0.0),
        "hallucination_score": eval_result.get("hallucination_score", 0.0),
        "completeness_score": eval_result.get("completeness_score", 0.0),
    }


def _derive_tag(eval_result: dict) -> str:
    """
    Derive a rough tag from evaluation scores.
    Uses simplified thresholds consistent with the rule engine.
    """
    hallucination = eval_result.get("hallucination_score", 0.5)
    relevance = eval_result.get("relevance", 0.0)

    # Convert hallucination_score to evidence_match (inverse relationship)
    evidence_match = 1.0 - hallucination

    if evidence_match >= 0.6 and relevance >= 0.4:
        return "Certain"
    elif evidence_match < 0.2:
        return "Needs Verification"
    else:
        return "Uncertain"


def _build_note(tag_k1: str, tag_kall: str) -> str:
    """Build a human-readable note when tags flip."""
    return (
        f"With only 1 source, this would have been tagged '{tag_k1}' — "
        f"full context resolved it to '{tag_kall}'."
    )
