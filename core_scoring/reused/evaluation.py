"""
evaluation.py — Reused from llm-evaluation-pipeline (fallback mode).

Main evaluator orchestrator: combines claims extraction, NLI entailment,
and completeness into a single evaluation result.
"""

from core_scoring.reused.claims import extract_claims
from core_scoring.reused.nli_engine import check_entailment, check_contradiction
from core_scoring.reused.similarity import simple_similarity
from core_scoring.reused.completeness import completeness_score


def evaluate_single(
    question: str, answer: str, sources: list[dict]
) -> dict:
    """
    Evaluate a single answer against its question and sources.

    Produces three scores:
    - relevance: How relevant the answer is to the question + sources.
    - hallucination_score: How much of the answer is unsupported (0 = no
      hallucination, 1 = fully hallucinated).
    - completeness_score: How well the answer covers the source information.

    Args:
        question: The input question.
        answer: The answer to evaluate.
        sources: List of source dicts with "text" keys.

    Returns:
        Dict with relevance, hallucination_score, completeness_score, and
        detailed claim-level breakdown.
    """
    # --- Relevance ---
    # Similarity of answer to question (is the answer on-topic?)
    question_sim = simple_similarity(answer, question)

    # Similarity of answer to best source
    source_sims = []
    for source in sources:
        text = source.get("text", "")
        source_sims.append(simple_similarity(answer, text))

    avg_source_sim = (
        sum(source_sims) / len(source_sims) if source_sims else 0.0
    )
    best_source_sim = max(source_sims) if source_sims else 0.0

    # Relevance = combination of question alignment and source alignment
    if sources:
        relevance = 0.3 * question_sim + 0.7 * best_source_sim
    else:
        # No sources — can only check question relevance
        relevance = question_sim * 0.5  # Penalize: no evidence to confirm

    # --- Hallucination Detection ---
    claims = extract_claims(answer)
    claim_results = []
    supported_count = 0
    contradicted_count = 0

    for claim in claims:
        best_entailment = 0.0
        best_contradiction = 0.0
        best_source_text = ""

        for source in sources:
            text = source.get("text", "")
            ent = check_entailment(claim, text)
            con = check_contradiction(claim, text)

            if ent > best_entailment:
                best_entailment = ent
                best_source_text = text
            if con > best_contradiction:
                best_contradiction = con

        if best_entailment >= 0.4:
            verdict = "supported"
            supported_count += 1
        elif best_contradiction >= 0.5:
            verdict = "contradicted"
            contradicted_count += 1
        else:
            verdict = "unsupported"

        claim_results.append({
            "claim": claim,
            "verdict": verdict,
            "entailment_score": round(best_entailment, 4),
            "contradiction_score": round(best_contradiction, 4),
            "best_source": best_source_text[:100] if best_source_text else None,
        })

    # Hallucination score: fraction of claims that are NOT supported
    if claims:
        hallucination_score = 1.0 - (supported_count / len(claims))
    else:
        hallucination_score = 0.5  # No claims extracted — uncertain

    # Boost hallucination score if contradictions found
    if contradicted_count > 0 and claims:
        contradiction_boost = 0.2 * (contradicted_count / len(claims))
        hallucination_score = min(1.0, hallucination_score + contradiction_boost)

    # --- Completeness ---
    comp_score = completeness_score(answer, sources)

    return {
        "relevance": round(relevance, 4),
        "hallucination_score": round(hallucination_score, 4),
        "completeness_score": round(comp_score, 4),
        "claims": claim_results,
        "stats": {
            "total_claims": len(claims),
            "supported": supported_count,
            "contradicted": contradicted_count,
            "unsupported": len(claims) - supported_count - contradicted_count,
        },
    }
