"""
test_scoring.py — Person A's self-contained smoke tests.

Uses hardcoded inline fixtures (NO dependency on Person B's test cases).
Validates the full score() pipeline against 3 representative cases.
"""

import sys
import os
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_scoring.reliability_engine import score
from core_scoring.self_eval import preload_cache


# ============================================================
# Preload self-eval cache so tests don't need a live API
# ============================================================
preload_cache([
    {
        "question": "Who invented Python?",
        "answer": "Guido van Rossum invented Python.",
        "score": 0.9,   # yes — correct
    },
    {
        "question": "What is the best programming language for beginners?",
        "answer": "Python is the best language for beginners.",
        "score": 0.5,   # ambiguous — neutral
    },
    {
        "question": "In what year was Python first released?",
        "answer": "Python was first released in 1989.",
        "score": 0.2,   # no — incorrect (should be 1991)
    },
])


# ============================================================
# Fixture 1: Fully supported — expected tag: Certain
# ============================================================
FIXTURE_1 = {
    "question": "Who invented Python?",
    "answer": "Guido van Rossum invented Python.",
    "sources": [
        {
            "text": "Python was created by Guido van Rossum, first released in 1991.",
            "source_url": "https://en.wikipedia.org/wiki/Python_(programming_language)",
        }
    ],
    "expected_tag": "Certain",
    "expected_cause": "none",
}

# ============================================================
# Fixture 2: Ambiguous/subjective — expected tag: Needs Verification
# ============================================================
FIXTURE_2 = {
    "question": "What is the best programming language for beginners?",
    "answer": "Python is the best language for beginners.",
    "sources": [
        {
            "text": "Many educators recommend Python, JavaScript, and Scratch for beginners.",
        }
    ],
    "expected_tag": "Needs Verification",
    "expected_cause": "ambiguous_question",
}

# ============================================================
# Fixture 3: Contradicted — expected tag: Uncertain or Needs Verification
# ============================================================
FIXTURE_3 = {
    "question": "In what year was Python first released?",
    "answer": "Python was first released in 1989.",
    "sources": [
        {
            "text": "Python was first released in 1991 by Guido van Rossum.",
        }
    ],
    "expected_tag": ["Uncertain", "Needs Verification"],
    "expected_cause": "knowledge_gap",
}


def run_test(name: str, fixture: dict) -> bool:
    """Run a single test fixture and check results."""
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"{'='*60}")
    print(f"  Question: {fixture['question']}")
    print(f"  Answer:   {fixture['answer']}")
    print(f"  Sources:  {len(fixture['sources'])} provided")
    print()

    result = score(
        question=fixture["question"],
        answer=fixture["answer"],
        sources=fixture["sources"],
    )

    print(f"  OUTPUT:")
    print(f"    Tag:     {result['reliability_tag']}")
    print(f"    Cause:   {result['cause']}")
    print(f"    Reason:  {result['reason']}")
    print(f"    Warning: {result['warning']}")
    print(f"    Signals:")
    for k, v in result["signals"].items():
        print(f"      {k}: {v}")
    print(f"    Context Compare:")
    for k, v in result["context_window_comparison"].items():
        print(f"      {k}: {v}")

    # Validate tag
    expected_tags = fixture["expected_tag"]
    if isinstance(expected_tags, str):
        expected_tags = [expected_tags]

    tag_ok = result["reliability_tag"] in expected_tags
    cause_ok = result["cause"] == fixture["expected_cause"]

    # Validate JSON schema completeness
    required_keys = [
        "question", "answer", "reliability_tag", "cause",
        "reason", "warning", "signals", "context_window_comparison",
    ]
    schema_ok = all(k in result for k in required_keys)

    signal_keys = ["evidence_match", "self_eval_confidence", "perplexity_confidence"]
    signals_ok = all(k in result.get("signals", {}) for k in signal_keys)

    ctx_keys = ["tag_with_1_source", "tag_with_all_sources", "tag_flipped"]
    ctx_ok = all(k in result.get("context_window_comparison", {}) for k in ctx_keys)

    # JSON serializable?
    try:
        json.dumps(result)
        json_ok = True
    except (TypeError, ValueError):
        json_ok = False

    ok = lambda v: "OK" if v else "FAIL"

    print()
    print(f"  CHECKS:")
    print(f"    Tag matches expected:     {ok(tag_ok)} (expected: {fixture['expected_tag']}, got: {result['reliability_tag']})")
    print(f"    Cause matches expected:   {ok(cause_ok)} (expected: {fixture['expected_cause']}, got: {result['cause']})")
    print(f"    Schema complete:          {ok(schema_ok)}")
    print(f"    Signal keys present:      {ok(signals_ok)}")
    print(f"    Context keys present:     {ok(ctx_ok)}")
    print(f"    JSON serializable:        {ok(json_ok)}")

    passed = all([tag_ok, cause_ok, schema_ok, signals_ok, ctx_ok, json_ok])
    print(f"\n  RESULT: {'PASS' if passed else 'FAIL'}")

    return passed


def test_no_sources():
    """Test edge case: no sources at all."""
    print(f"\n{'='*60}")
    print(f"TEST: No Sources (edge case)")
    print(f"{'='*60}")

    result = score(
        question="What is the current population of Atlantis?",
        answer="The population of Atlantis is approximately 50,000.",
        sources=[],
    )

    print(f"  Tag:     {result['reliability_tag']}")
    print(f"  Cause:   {result['cause']}")
    print(f"  Warning: {result['warning']}")

    tag_ok = result["reliability_tag"] == "Needs Verification"
    warning_ok = result["warning"] is not None
    passed = tag_ok and warning_ok

    print(f"\n  Tag = Needs Verification: {'OK' if tag_ok else 'FAIL'}")
    print(f"  Has warning:              {'OK' if warning_ok else 'FAIL'}")
    print(f"  RESULT: {'PASS' if passed else 'FAIL'}")

    return passed


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("  P6 HALLUCINATION LABELER — CORE SCORING SMOKE TESTS")
    print("=" * 60)

    results = []
    results.append(run_test("Fixture 1: Fully Supported", FIXTURE_1))
    results.append(run_test("Fixture 2: Ambiguous Question", FIXTURE_2))
    results.append(run_test("Fixture 3: Contradicted Answer", FIXTURE_3))
    results.append(test_no_sources())

    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"  SUMMARY: {passed}/{total} tests passed")
    if passed == total:
        print("  ALL TESTS PASSED")
    else:
        print("  SOME TESTS FAILED")
    print("=" * 60)

    # Print one clean JSON output (for C to verify)
    print("\n\n--- Sample JSON Output (Fixture 1) ---")
    result = score(
        question=FIXTURE_1["question"],
        answer=FIXTURE_1["answer"],
        sources=FIXTURE_1["sources"],
    )
    print(json.dumps(result, indent=2))

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
