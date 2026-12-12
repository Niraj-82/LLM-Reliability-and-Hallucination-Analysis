"""
rule_engine.py — Stage 8 of the pipeline.

Maps confidence signals + cause classification to a reliability tag:
  - Certain (green)
  - Uncertain (amber)
  - Needs Verification (red)

Plus a human-readable reason and optional warning.
"""


def decide_tag(
    cause: str,
    confidence: float,
    evidence_match: float | None,
    sources: list[dict],
    signals_disagree: bool = False,
) -> dict:
    """
    Apply rule-based logic to determine the reliability tag.

    Decision table (evaluated in order):
    1. cause == "ambiguous_question"    → Needs Verification
    2. sources is empty                 → Needs Verification + warning
    3. confidence >= 0.75 and evidence >= 0.6  → Certain
    4. confidence < 0.4 or evidence < 0.2      → Needs Verification + warning
    5. signals disagree strongly        → Uncertain + note
    6. everything else                  → Uncertain

    Args:
        cause: Output of cause_classifier ("ambiguous_question" | "knowledge_gap").
        confidence: Aggregate confidence score from signal_aggregator.
        evidence_match: Evidence match score (can be None if no sources).
        sources: List of source dicts (checked for emptiness).
        signals_disagree: Whether the three signals disagree strongly.

    Returns:
        Dict with "reliability_tag", "cause" (refined), "reason", "warning".
    """
    tag = "Uncertain"
    reason = ""
    warning = None
    refined_cause = cause

    # Evidence match: default to 0 if None (no sources case)
    ev = evidence_match if evidence_match is not None else 0.0

    # Rule 1: Ambiguous question → Needs Verification
    if cause == "ambiguous_question":
        tag = "Needs Verification"
        reason = (
            "The question is subjective or has multiple valid answers — "
            "this is not a model knowledge gap."
        )
        return _result(tag, refined_cause, reason, warning)

    # Rule 2: No sources provided → Needs Verification
    if not sources:
        tag = "Needs Verification"
        warning = "No source evidence provided."
        reason = (
            "No reference sources were provided to verify the answer against."
        )
        return _result(tag, refined_cause, reason, warning)

    # Rule 3: High confidence + good evidence → Certain
    if confidence >= 0.75 and ev >= 0.6:
        tag = "Certain"
        refined_cause = "none"
        reason = "Answer is directly supported by the provided source."
        return _result(tag, refined_cause, reason, warning)

    # Rule 4: Low confidence or very low evidence → Needs Verification
    if confidence < 0.4 or ev < 0.2:
        tag = "Needs Verification"
        warning = "Evidence is missing or weak."
        reason = (
            "The answer could not be adequately verified against the "
            "provided sources."
        )
        return _result(tag, refined_cause, reason, warning)

    # Rule 5: Signals disagree → Uncertain with note
    if signals_disagree:
        tag = "Uncertain"
        reason = (
            "Confidence signals disagree — the evidence check and "
            "self-evaluation gave different assessments."
        )
        warning = "Signals disagree — flagging for manual review."
        return _result(tag, refined_cause, reason, warning)

    # Rule 6: Default → Uncertain
    tag = "Uncertain"
    reason = (
        "The answer is partially supported but some claims could not "
        "be fully verified."
    )
    return _result(tag, refined_cause, reason, warning)


def _result(tag: str, cause: str, reason: str, warning: str | None) -> dict:
    """Build the standard result dict."""
    return {
        "reliability_tag": tag,
        "cause": cause,
        "reason": reason,
        "warning": warning,
    }
