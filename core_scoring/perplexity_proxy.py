"""
perplexity_proxy.py — NEW module (Stage 6 of the pipeline).

Estimates model confidence using a hedging-word heuristic.
If the LLM exposes logprobs, those can be used instead (stretch goal).

More hedging words → lower confidence → more likely hallucination.
"""


# Hedging / uncertainty markers
HEDGING_WORDS = [
    "might", "could", "possibly", "i think", "not sure", "probably",
    "perhaps", "maybe", "likely", "unlikely", "it seems", "appears to",
    "may be", "not certain", "i believe", "roughly", "approximately",
    "around", "about", "estimated", "uncertain",
]

# Strong confidence markers (inverse signal)
CONFIDENCE_WORDS = [
    "definitely", "certainly", "absolutely", "without a doubt",
    "clearly", "obviously", "undoubtedly", "always", "never",
    "confirmed", "established", "proven", "known",
]


def perplexity_proxy(answer: str) -> float:
    """
    Estimate confidence from hedging words in the answer.

    More hedging → lower confidence score.
    Strong confidence markers provide a slight boost.

    Args:
        answer: The answer text to analyze.

    Returns:
        Float 0.0–1.0 where 1.0 = very confident, 0.2 = very hedged.
    """
    if not answer or not answer.strip():
        return 0.5  # Empty answer — neutral

    answer_lower = answer.lower()

    # Count hedging word hits
    hedge_hits = sum(1 for h in HEDGING_WORDS if h in answer_lower)

    # Count confidence word hits
    confidence_hits = sum(1 for c in CONFIDENCE_WORDS if c in answer_lower)

    # Base score: each hedge reduces confidence by 0.2
    score = 1.0 - (0.2 * hedge_hits)

    # Confidence words provide a small boost (0.1 each, up to 0.2)
    confidence_boost = min(0.2, 0.1 * confidence_hits)
    score += confidence_boost

    # Clamp to [0.2, 1.0]
    return round(max(0.2, min(1.0, score)), 4)


def perplexity_from_logprobs(logprobs: list[float]) -> float:
    """
    Compute actual perplexity from token logprobs (stretch goal).

    If your LLM API exposes logprobs, this gives a more accurate signal.

    Args:
        logprobs: List of per-token log probabilities.

    Returns:
        Normalized confidence score 0.0–1.0.
    """
    if not logprobs:
        return 0.5

    import math

    avg_logprob = sum(logprobs) / len(logprobs)
    perplexity = math.exp(-avg_logprob)

    # Normalize: perplexity of 1 = perfect confidence,
    # perplexity > 20 = very uncertain
    normalized = max(0.0, min(1.0, 1.0 - (perplexity - 1) / 19))
    return round(normalized, 4)
