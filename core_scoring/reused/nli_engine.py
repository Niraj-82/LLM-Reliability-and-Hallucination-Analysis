"""
nli_engine.py — Reused from llm-evaluation-pipeline (fallback mode).

Heuristic Natural Language Inference using keyword overlap and SequenceMatcher.
No transformers or NLI models required.
"""

from difflib import SequenceMatcher
import re


def _normalize(text: str) -> str:
    """Lowercase and strip punctuation for comparison."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()


def _keyword_overlap(claim: str, source: str) -> float:
    """
    Compute keyword overlap ratio between a claim and a source text.
    Ignores common stop words.
    """
    stop_words = {
        'the', 'a', 'an', 'is', 'was', 'were', 'are', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'shall', 'can', 'need', 'dare', 'ought',
        'used', 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
        'as', 'into', 'through', 'during', 'before', 'after', 'above',
        'below', 'between', 'out', 'off', 'over', 'under', 'again',
        'further', 'then', 'once', 'and', 'but', 'or', 'nor', 'not', 'so',
        'yet', 'both', 'either', 'neither', 'each', 'every', 'all', 'any',
        'few', 'more', 'most', 'other', 'some', 'such', 'no', 'only', 'own',
        'same', 'than', 'too', 'very', 'just', 'because', 'if', 'when',
        'where', 'how', 'what', 'which', 'who', 'whom', 'this', 'that',
        'these', 'those', 'it', 'its', 'i', 'me', 'my', 'myself', 'we',
        'our', 'ours', 'you', 'your', 'he', 'him', 'his', 'she', 'her',
        'they', 'them', 'their',
    }

    claim_words = set(_normalize(claim).split()) - stop_words
    source_words = set(_normalize(source).split()) - stop_words

    if not claim_words:
        return 0.0

    overlap = claim_words & source_words
    return len(overlap) / len(claim_words)


def _extract_numbers(text: str) -> list[str]:
    """Extract all numbers (including years, decimals) from text."""
    return re.findall(r'\b\d+(?:\.\d+)?\b', text)


def _number_mismatch_penalty(claim: str, source: str) -> float:
    """
    Detect factual contradiction via mismatched numbers.

    If claim and source share the same topic words but contain different
    numbers (e.g., "1989" vs "1991"), that's a strong contradiction signal.

    Returns a penalty between 0.0 (no mismatch) and 0.5 (clear mismatch).
    """
    claim_numbers = set(_extract_numbers(claim))
    source_numbers = set(_extract_numbers(source))

    if not claim_numbers or not source_numbers:
        return 0.0

    # Numbers that appear in claim but NOT in source
    mismatched = claim_numbers - source_numbers

    if not mismatched:
        return 0.0

    # Only penalize if there's topic overlap (same subject, different facts)
    topic_overlap = _keyword_overlap(claim, source)
    if topic_overlap < 0.3:
        return 0.0  # Different topics — not a contradiction

    # Penalty proportional to fraction of claim numbers that mismatch
    mismatch_ratio = len(mismatched) / len(claim_numbers)
    return round(0.5 * mismatch_ratio, 4)


def check_entailment(claim: str, source_text: str) -> float:
    """
    Heuristic entailment check: does the source text support the claim?

    Combines SequenceMatcher similarity with keyword overlap.
    Penalizes when key numbers/dates in the claim don't match the source.
    Returns a score between 0.0 (not supported) and 1.0 (fully supported).

    Args:
        claim: A single claim string.
        source_text: The source text to check against.

    Returns:
        Float 0.0–1.0 indicating entailment confidence.
    """
    if not claim or not source_text:
        return 0.0

    # SequenceMatcher similarity (captures phrase-level matching)
    seq_sim = SequenceMatcher(
        None, _normalize(claim), _normalize(source_text)
    ).ratio()

    # Keyword overlap (captures content-word matching)
    kw_overlap = _keyword_overlap(claim, source_text)

    # Weighted combination: keyword overlap matters more for factual claims
    score = 0.4 * seq_sim + 0.6 * kw_overlap

    # Apply number mismatch penalty — catches "1989 vs 1991" type errors
    penalty = _number_mismatch_penalty(claim, source_text)
    score = score - penalty

    return round(max(0.0, min(1.0, score)), 4)


def check_contradiction(claim: str, source_text: str) -> float:
    """
    Heuristic contradiction check.

    Low entailment + presence of negation words or different key entities
    suggests contradiction rather than just lack of support.

    Returns:
        Float 0.0–1.0 indicating contradiction likelihood.
    """
    entailment = check_entailment(claim, source_text)

    # If entailment is high, contradiction is unlikely
    if entailment > 0.5:
        return 0.0

    # Check for negation markers in claim vs source
    negation_words = {'not', 'never', 'no', 'none', "n't", 'neither', 'nor',
                      'cannot', "can't", "won't", "wouldn't", "shouldn't",
                      "couldn't", "didn't", "doesn't", "isn't", "aren't",
                      "wasn't", "weren't"}

    claim_has_neg = bool(set(_normalize(claim).split()) & negation_words)
    source_has_neg = bool(set(_normalize(source_text).split()) & negation_words)

    # Different negation states suggest contradiction
    negation_mismatch = 1.0 if claim_has_neg != source_has_neg else 0.0

    # Low entailment + topic overlap suggests contradiction rather than
    # just being about different things
    topic_overlap = _keyword_overlap(claim, source_text)

    if topic_overlap > 0.3 and entailment < 0.3:
        contradiction_signal = 0.6 + 0.4 * negation_mismatch
    else:
        contradiction_signal = 0.2 * negation_mismatch

    return round(min(1.0, contradiction_signal), 4)
