"""
signal_aggregator.py — Stage 7 of the pipeline.

Combines three independent confidence signals into one weighted score.
All raw values are preserved for the UI to display independently.
"""


# Default weights (tunable)
WEIGHT_EVIDENCE = 0.5
WEIGHT_SELF_EVAL = 0.3
WEIGHT_PERPLEXITY = 0.2


def aggregate_signals(
    evidence_match: float | None,
    self_eval: float | None,
    perplexity: float | None,
) -> dict:
    """
    Combine three confidence signals into a weighted aggregate score.

    Handles None values gracefully by redistributing their weight
    among available signals.

    Args:
        evidence_match: Evidence/NLI match score (0–1). None if unavailable.
        self_eval: Self-evaluation confidence (0–1). None if unavailable.
        perplexity: Perplexity proxy confidence (0–1). None if unavailable.

    Returns:
        Dict with:
        - "confidence": Weighted aggregate score (0–1).
        - "signals": Dict of individual signal values (None if unavailable).
        - "available_signals": Count of non-None signals.
        - "signals_disagree": True if signals disagree strongly.
    """
    signals = {
        "evidence_match": evidence_match,
        "self_eval_confidence": self_eval,
        "perplexity_confidence": perplexity,
    }

    # Collect available signals with their weights
    available = []
    weights_map = {
        "evidence_match": WEIGHT_EVIDENCE,
        "self_eval_confidence": WEIGHT_SELF_EVAL,
        "perplexity_confidence": WEIGHT_PERPLEXITY,
    }

    for key, value in signals.items():
        if value is not None:
            available.append((key, value, weights_map[key]))

    if not available:
        # No signals at all — return neutral
        return {
            "confidence": 0.5,
            "signals": signals,
            "available_signals": 0,
            "signals_disagree": False,
        }

    # Redistribute weights proportionally among available signals
    total_weight = sum(w for _, _, w in available)
    confidence = sum(
        (value * weight / total_weight) for _, value, weight in available
    )

    # Check for strong disagreement between signals
    values = [v for _, v, _ in available]
    signals_disagree = False
    if len(values) >= 2:
        spread = max(values) - min(values)
        signals_disagree = spread > 0.5  # >0.5 gap = strong disagreement

    return {
        "confidence": round(confidence, 4),
        "signals": signals,
        "available_signals": len(available),
        "signals_disagree": signals_disagree,
    }
