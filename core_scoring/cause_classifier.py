"""
cause_classifier.py — NEW module (Stage 2 of the pipeline).

Classifies the *cause* of uncertainty:
  - "ambiguous_question": the question itself is subjective or sources conflict
  - "knowledge_gap": the model lacks evidence (real hallucination risk)
  - "none": answer is well-supported (set downstream by rule engine)

This is the key differentiator: splitting "the question had no single right
answer" from "the model genuinely lacked evidence."
"""

from core_scoring.reused.similarity import pairwise_similarity


# Subjective / opinion markers that indicate an inherently ambiguous question
SUBJECTIVE_MARKERS = [
    "best", "should", "most", "recommend", "favorite", "opinion",
    "prefer", "better", "worst", "ideal", "suggest", "top",
    "which one", "what do you think",
]


def _has_subjective_markers(question: str) -> bool:
    """Check if the question contains subjective/opinion markers."""
    q_lower = question.lower()
    return any(marker in q_lower for marker in SUBJECTIVE_MARKERS)


def has_conflicting_facts(sources: list[dict]) -> bool:
    """
    Check if sources contain conflicting information.

    Uses pairwise similarity: if sources talk about the same topic
    (moderate similarity) but don't agree closely (not high similarity),
    they may conflict.

    Returns True if potential conflicts detected.
    """
    if len(sources) < 2:
        return False

    similarities = pairwise_similarity(sources)
    if not similarities:
        return False

    # Sources that share topic words (sim > 0.2) but disagree on details
    # (sim < 0.6) suggest conflicting information
    for sim in similarities:
        if 0.15 < sim < 0.55:
            return True

    return False


def classify_cause(question: str, sources: list[dict]) -> str:
    """
    Classify the cause of potential uncertainty.

    Args:
        question: The input question.
        sources: List of source dicts with "text" keys.

    Returns:
        "ambiguous_question" | "knowledge_gap"
        (Note: "none" is set downstream by the rule engine when evidence
         confirms the answer is fully supported.)
    """
    # Check 1: Is the question inherently subjective/ambiguous?
    if _has_subjective_markers(question):
        return "ambiguous_question"

    # Check 2: Do the provided sources conflict with each other?
    if sources and has_conflicting_facts(sources):
        return "ambiguous_question"

    # Default: assume knowledge gap (refined by evidence stage + rule engine)
    return "knowledge_gap"
