"""
similarity.py — Reused from llm-evaluation-pipeline (fallback mode).

Provides simple text similarity using SequenceMatcher.
No sentence-transformers or spaCy required.
"""

from difflib import SequenceMatcher


def simple_similarity(text_a: str, text_b: str) -> float:
    """
    Compute similarity between two text strings using SequenceMatcher.
    Returns a float between 0.0 and 1.0.
    """
    if not text_a or not text_b:
        return 0.0
    return SequenceMatcher(None, text_a.lower(), text_b.lower()).ratio()


def top_k_by_simple_similarity(
    sources: list[dict], query: str, k: int = 3
) -> list[dict]:
    """
    Rank sources by similarity to the query and return the top-k.

    Args:
        sources: List of dicts with at least a "text" key.
        query: The query string to compare against.
        k: Number of top sources to return.

    Returns:
        Top-k sources sorted by descending similarity.
    """
    if not sources:
        return []

    scored = []
    for source in sources:
        text = source.get("text", "")
        sim = simple_similarity(text, query)
        scored.append((sim, source))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [s[1] for s in scored[:k]]


def pairwise_similarity(sources: list[dict]) -> list[float]:
    """
    Compute pairwise similarity scores between all source texts.
    Used to detect conflicting sources.

    Returns:
        List of similarity scores for each pair.
    """
    if len(sources) < 2:
        return []

    scores = []
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            text_a = sources[i].get("text", "")
            text_b = sources[j].get("text", "")
            scores.append(simple_similarity(text_a, text_b))
    return scores
