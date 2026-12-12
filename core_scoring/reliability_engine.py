"""
reliability_engine.py — The main entry point (Stages 2–8 combined).

Exposes: score(question, answer, sources) -> output_json

This is the ONLY function that Person B and Person C need to call.
Output matches the §7 JSON schema exactly.
"""

import logging

from core_scoring.cause_classifier import classify_cause
from core_scoring.reused.evaluation import evaluate_single
from core_scoring.context_compare import compare_context_windows
from core_scoring.self_eval import self_eval_confidence
from core_scoring.perplexity_proxy import perplexity_proxy
from core_scoring.signal_aggregator import aggregate_signals
from core_scoring.rule_engine import decide_tag

logger = logging.getLogger(__name__)


def score(question: str, answer: str, sources: list[dict]) -> dict:
    """
    End-to-end scoring pipeline: question in → answer + tag + reason + warning out.

    Orchestration order:
        1. Cause Classifier (Stage 2)
        2. Evidence Match via evaluate_single (Stage 4)
        3. Context Window Comparison (Stage 3)
        4. Self-Eval Signal (Stage 5)
        5. Perplexity Proxy (Stage 6)
        6. Signal Aggregator (Stage 7)
        7. Rule Engine → tag + reason + warning (Stage 8)
        8. Assemble output JSON (Stage 9)

    Args:
        question: The input question string.
        answer: The answer string to evaluate.
        sources: List of source dicts, each with at least a "text" key.
                 An empty list is valid (triggers "no evidence" path).

    Returns:
        Dict matching the §7 output specification:
        {
            "question": str,
            "answer": str,
            "reliability_tag": "Certain" | "Uncertain" | "Needs Verification",
            "cause": "none" | "ambiguous_question" | "knowledge_gap",
            "reason": str,
            "warning": str | null,
            "signals": {
                "evidence_match": float,
                "self_eval_confidence": float,
                "perplexity_confidence": float
            },
            "context_window_comparison": {
                "tag_with_1_source": str | null,
                "tag_with_all_sources": str | null,
                "tag_flipped": bool
            }
        }
    """
    # --- Stage 2: Cause Classifier ---
    cause = classify_cause(question, sources)
    logger.info(f"[cause_classifier] cause = {cause}")

    # --- Stage 4: Evidence Match ---
    if sources:
        eval_result = evaluate_single(question, answer, sources)
        evidence_match_score = 1.0 - eval_result.get("hallucination_score", 0.5)
    else:
        eval_result = None
        evidence_match_score = None
    logger.info(f"[evidence_match] score = {evidence_match_score}")

    # --- Stage 3: Context Window Comparison ---
    ctx_compare = compare_context_windows(question, answer, sources)
    logger.info(f"[context_compare] tag_flipped = {ctx_compare.get('tag_flipped')}")

    # --- Stage 5: Self-Eval Signal ---
    try:
        self_eval_score = self_eval_confidence(question, answer)
    except Exception as e:
        logger.warning(f"[self_eval] Failed: {e}")
        self_eval_score = 0.5  # Neutral fallback
    logger.info(f"[self_eval] score = {self_eval_score}")

    # --- Stage 6: Perplexity Proxy ---
    perplexity_score = perplexity_proxy(answer)
    logger.info(f"[perplexity_proxy] score = {perplexity_score}")

    # --- Stage 7: Signal Aggregation ---
    aggregation = aggregate_signals(
        evidence_match=evidence_match_score,
        self_eval=self_eval_score,
        perplexity=perplexity_score,
    )
    confidence = aggregation["confidence"]
    signals_disagree = aggregation["signals_disagree"]
    logger.info(
        f"[aggregator] confidence = {confidence}, "
        f"disagree = {signals_disagree}"
    )

    # --- Stage 8: Rule Engine ---
    tag_result = decide_tag(
        cause=cause,
        confidence=confidence,
        evidence_match=evidence_match_score,
        sources=sources,
        signals_disagree=signals_disagree,
    )
    logger.info(f"[rule_engine] tag = {tag_result['reliability_tag']}")

    # --- Stage 9: Assemble Output JSON (§7 schema) ---
    # Context window comparison — extract for §7 format
    tag_with_1 = None
    tag_with_all = None
    if ctx_compare.get("k1") and isinstance(ctx_compare["k1"], dict):
        tag_with_1 = ctx_compare["k1"].get("effective_tag")
    if ctx_compare.get("k_all") and isinstance(ctx_compare["k_all"], dict):
        tag_with_all = ctx_compare["k_all"].get("effective_tag")

    output = {
        "question": question,
        "answer": answer,
        "reliability_tag": tag_result["reliability_tag"],
        "cause": tag_result["cause"],
        "reason": tag_result["reason"],
        "warning": tag_result["warning"],
        "signals": {
            "evidence_match": (
                round(evidence_match_score, 2)
                if evidence_match_score is not None
                else None
            ),
            "self_eval_confidence": round(self_eval_score, 2),
            "perplexity_confidence": round(perplexity_score, 2),
        },
        "context_window_comparison": {
            "tag_with_1_source": tag_with_1,
            "tag_with_all_sources": tag_with_all,
            "tag_flipped": ctx_compare.get("tag_flipped", False),
        },
    }

    return output
