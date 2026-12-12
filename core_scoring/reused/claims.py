"""
claims.py — Reused from llm-evaluation-pipeline (fallback mode).

Extracts individual claims from an answer string using regex-based
sentence splitting. No spaCy required.
"""

import re


def extract_claims(answer: str) -> list[str]:
    """
    Split an answer into individual claim sentences.

    Uses regex-based sentence splitting (period, exclamation, question mark
    followed by whitespace or end-of-string). Filters out very short fragments.

    Args:
        answer: The answer text to extract claims from.

    Returns:
        List of claim strings.
    """
    if not answer or not answer.strip():
        return []

    # Split on sentence-ending punctuation followed by space or end of string
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())

    claims = []
    for s in sentences:
        s = s.strip()
        # Filter out very short fragments (less than 5 words)
        if s and len(s.split()) >= 3:
            claims.append(s)

    # If no claims were extracted (e.g., answer is one fragment without
    # punctuation), treat the whole answer as a single claim
    if not claims and answer.strip():
        claims = [answer.strip()]

    return claims
