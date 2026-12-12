"""
completeness.py — Reused from llm-evaluation-pipeline (fallback mode).

Scores how completely an answer covers the key information from sources.
No ML dependencies required.
"""

from core_scoring.reused.claims import extract_claims
from core_scoring.reused.nli_engine import check_entailment


def extract_key_points(sources: list[dict]) -> list[str]:
    """
    Extract key information points from source texts.

    Each sentence in each source is treated as a potential key point.

    Args:
        sources: List of dicts with a "text" key.

    Returns:
        List of key point strings.
    """
    key_points = []
    for source in sources:
        text = source.get("text", "")
        # Reuse claim extraction to split source into key points
        points = extract_claims(text)
        key_points.extend(points)
    return key_points


def completeness_score(answer: str, sources: list[dict]) -> float:
    """
    Score how well the answer covers the key points from the sources.

    For each key point in the sources, check if the answer addresses it.
    The score is the fraction of key points that are at least partially
    covered by the answer.

    Args:
        answer: The answer text.
        sources: List of source dicts with "text" keys.

    Returns:
        Float 0.0–1.0 indicating completeness.
    """
    if not sources or not answer:
        return 0.0

    key_points = extract_key_points(sources)
    if not key_points:
        return 0.0

    covered_count = 0
    for point in key_points:
        # Check if the answer covers this key point
        entailment = check_entailment(point, answer)
        if entailment >= 0.3:  # Threshold for "covered"
            covered_count += 1

    return round(covered_count / len(key_points), 4)
