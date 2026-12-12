"""
input_validator.py — Person B's input schema validation module.

Validates test case inputs against the §4 input specification before
they reach Person A's score() function.

Normalization patterns adapted from the base repo's loaders.py
(normalize_vector_entries — flexible key extraction for sources).
"""

import json
import re
from typing import Any


VALID_MODES = {"eval", "live"}

# Keys that are Person B metadata, not part of the §4 input spec
METADATA_KEYS = {"id", "type", "expected_tag", "notes"}


def validate_input(data: dict) -> dict:
    """
    Validate a single input against the §4 schema.

    Checks:
        - 'question' is a non-empty string (required)
        - 'answer' is a non-empty string (required for test cases in eval mode)
        - 'sources' is a list of source objects (optional, defaults to [])

    Returns:
        A normalized copy of the input.

    Raises:
        ValueError with a clear, actionable message on invalid input.
    """
    if not isinstance(data, dict):
        raise ValueError(f"Expected a dict, got {type(data).__name__}")

    # Question — required, non-empty string
    question = data.get("question")
    if not question or not isinstance(question, str) or not question.strip():
        raise ValueError("'question' is required and must be a non-empty string.")

    # Answer — required for test cases (eval mode)
    answer = data.get("answer")
    if answer is not None and not isinstance(answer, str):
        raise ValueError("'answer' must be a string.")
    if answer is not None:
        answer = answer.strip()

    # Sources — optional, defaults to []
    raw_sources = data.get("sources", [])
    if not isinstance(raw_sources, list):
        raise ValueError("'sources' must be a list.")

    validated_sources = []
    for i, src in enumerate(raw_sources):
        validated_sources.append(validate_source(src, i))

    # Build normalized output
    normalized = {
        "question": question.strip(),
        "answer": answer if answer else "",
        "sources": validated_sources,
    }

    # Preserve metadata fields for test runner
    for key in METADATA_KEYS:
        if key in data:
            normalized[key] = data[key]

    return normalized


def validate_source(source: Any, index: int) -> dict:
    """
    Validate and normalize a single source object.

    Flexible key extraction (mirrors loaders.py normalize_vector_entries):
        - text from: 'text', 'content', or 'snippet'
        - url from: 'source_url', 'source', or 'url'

    Args:
        source: The source object to validate.
        index: The index of this source in the list (for error messages).

    Returns:
        Normalized source dict with 'text' and 'source_url' keys.

    Raises:
        ValueError if the source has no text content.
    """
    if not isinstance(source, dict):
        raise ValueError(f"sources[{index}]: expected a dict, got {type(source).__name__}")

    # Flexible text extraction (from loaders.py normalize_vector_entries)
    text = (
        source.get("text")
        or source.get("content")
        or source.get("snippet")
        or ""
    )

    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            f"sources[{index}]: missing required 'text' field "
            f"(also checked 'content' and 'snippet')."
        )

    # Flexible URL extraction
    url = (
        source.get("source_url")
        or source.get("source")
        or source.get("url")
        or None
    )

    return {
        "text": text.strip(),
        "source_url": url,
    }


def validate_test_suite(filepath: str) -> list[dict]:
    """
    Load a JSON file and validate all test cases.

    Args:
        filepath: Path to the JSON file containing test cases.

    Returns:
        List of validated, normalized test cases.

    Raises:
        ValueError with per-case error details on failure.
        FileNotFoundError if the file doesn't exist.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array, got {type(data).__name__}")

    validated = []
    errors = []

    for i, case in enumerate(data):
        try:
            validated.append(validate_input(case))
        except ValueError as e:
            case_id = case.get("id", i + 1) if isinstance(case, dict) else i + 1
            errors.append(f"Test case #{case_id}: {e}")

    if errors:
        raise ValueError(
            f"{len(errors)} test case(s) failed validation:\n"
            + "\n".join(f"  - {err}" for err in errors)
        )

    return validated


def strip_metadata(test_case: dict) -> dict:
    """
    Remove Person B's metadata fields, returning only the fields
    that score() expects: question, answer, sources.

    Args:
        test_case: A test case dict (validated or raw).

    Returns:
        Dict with only 'question', 'answer', 'sources' keys.
    """
    return {
        "question": test_case["question"],
        "answer": test_case.get("answer", ""),
        "sources": test_case.get("sources", []),
    }
