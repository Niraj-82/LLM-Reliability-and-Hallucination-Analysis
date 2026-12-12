"""
test_runner.py — Person B's test harness for the P6 Hallucination Labeler.

Runs test cases through Person A's score() function and grades results
against expected labels.

Usage:
    python test_runner.py                 # Run 5 baseline cases (ids 1-5)
    python test_runner.py --all           # Run all 10 cases (baseline + adversarial)
    python test_runner.py --no-cache      # Run without preloaded self-eval cache
    python test_runner.py --json          # Output results as JSON to stdout
    python test_runner.py --all --json    # All cases, JSON output
"""

import json
import sys
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core_scoring.reliability_engine import score
from core_scoring.self_eval import preload_cache, clear_cache
from input_validator import validate_test_suite, strip_metadata


# ============================================================
# Data classes
# ============================================================

@dataclass
class TestResult:
    """Result of a single test case evaluation."""
    case_id: int
    case_type: str
    question: str
    expected_tag: str
    actual_tag: str
    tag_match: bool
    expected_cause: str
    actual_cause: str
    cause_match: bool
    warning_ok: bool
    passed: bool
    elapsed_seconds: float
    full_output: dict


@dataclass
class TestReport:
    """Aggregate report of all test results."""
    results: list[TestResult]
    passed: int
    failed: int
    total: int
    timestamp: str
    mode: str  # "baseline", "all", "no-cache"

    def summary(self) -> str:
        """Return a formatted summary table for terminal output."""
        lines = []
        lines.append("")
        lines.append("=" * 80)
        lines.append("  P6 Hallucination Labeler — Test Results (Person B)")
        lines.append(f"  Ran at: {self.timestamp}  |  Mode: {self.mode}")
        lines.append("=" * 80)
        lines.append("")

        # Header
        lines.append(
            f"  {'#':<4} {'Type':<24} {'Expected':<22} {'Actual':<22} "
            f"{'Tag':>4} {'Cause':>6} {'Warn':>5} {'Time':>6}  Result"
        )
        lines.append(
            f"  {'-':<4} {'----':<24} {'--------':<22} {'------':<22} "
            f"{'---':>4} {'-----':>6} {'----':>5} {'----':>6}  ------"
        )

        for r in self.results:
            tag_sym = "+" if r.tag_match else "X"
            cause_sym = "+" if r.cause_match else "X"
            warn_sym = "+" if r.warning_ok else "X"
            result_str = "PASS" if r.passed else "FAIL"

            # Mark cases with multiple acceptable tags
            expected_display = r.expected_tag
            expected_entry = _load_expected_label(str(r.case_id))
            if expected_entry and len(expected_entry.get("acceptable_tags", [])) > 1:
                expected_display += "*"

            lines.append(
                f"  {r.case_id:<4} {r.case_type:<24} {expected_display:<22} "
                f"{r.actual_tag:<22} {tag_sym:>4} {cause_sym:>6} {warn_sym:>5} "
                f"{r.elapsed_seconds:>5.2f}s  {result_str}"
            )

        lines.append("")
        lines.append("  * = multiple acceptable tags")
        lines.append("")
        lines.append("=" * 80)

        if self.failed == 0:
            lines.append(f"  RESULT: {self.passed}/{self.total} PASSED")
        else:
            lines.append(f"  RESULT: {self.passed}/{self.total} PASSED, {self.failed} FAILED")

            # Show details for failures
            lines.append("")
            lines.append("  FAILURES:")
            for r in self.results:
                if not r.passed:
                    lines.append(f"    Case #{r.case_id} ({r.case_type}):")
                    if not r.tag_match:
                        lines.append(
                            f"      Tag: expected {r.expected_tag}, got {r.actual_tag}"
                        )
                    if not r.cause_match:
                        lines.append(
                            f"      Cause: expected {r.expected_cause}, got {r.actual_cause}"
                        )
                    if not r.warning_ok:
                        lines.append(
                            f"      Warning: did not match expected condition"
                        )
                    # Show signal values for debugging
                    signals = r.full_output.get("signals", {})
                    lines.append(
                        f"      Signals: evidence={signals.get('evidence_match')}, "
                        f"self_eval={signals.get('self_eval_confidence')}, "
                        f"perplexity={signals.get('perplexity_confidence')}"
                    )

        lines.append("=" * 80)
        lines.append("")

        return "\n".join(lines)

    def to_json(self) -> dict:
        """Export the report as a JSON-serializable dict."""
        return {
            "timestamp": self.timestamp,
            "mode": self.mode,
            "passed": self.passed,
            "failed": self.failed,
            "total": self.total,
            "results": [
                {
                    "case_id": r.case_id,
                    "case_type": r.case_type,
                    "question": r.question,
                    "expected_tag": r.expected_tag,
                    "actual_tag": r.actual_tag,
                    "tag_match": r.tag_match,
                    "cause_match": r.cause_match,
                    "warning_ok": r.warning_ok,
                    "passed": r.passed,
                    "elapsed_seconds": r.elapsed_seconds,
                    "full_output": r.full_output,
                }
                for r in self.results
            ],
        }


# ============================================================
# Global expected labels (loaded once)
# ============================================================

_expected_labels_cache: Optional[dict] = None


def _load_expected_labels() -> dict:
    """Load expected labels from JSON file."""
    global _expected_labels_cache
    if _expected_labels_cache is None:
        labels_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "expected_labels.json"
        )
        with open(labels_path, "r", encoding="utf-8") as f:
            _expected_labels_cache = json.load(f)
    return _expected_labels_cache


def _load_expected_label(case_id: str) -> Optional[dict]:
    """Load a single expected label by case ID."""
    labels = _load_expected_labels()
    return labels.get(case_id)


# ============================================================
# Warning checking
# ============================================================

def check_warning(output: dict, expected: dict) -> bool:
    """
    Check whether the actual warning matches the expected condition.

    Supports two modes:
        - expected_warning_contains: substring match (None means no check needed)
        - expected_warning: exact presence/absence match
    """
    actual_warning = output.get("warning")

    # Check substring match if specified
    contains = expected.get("expected_warning_contains")
    if contains is not None:
        if actual_warning is None:
            return False
        return contains in actual_warning

    # If expected_warning_contains is explicitly null, no warning check needed
    # (the field exists but is null — meaning "don't care about warning content")
    if "expected_warning_contains" in expected and contains is None:
        # Check if expected_warning is also specified
        exp_warning = expected.get("expected_warning")
        if exp_warning is None:
            return True  # No specific warning expected, anything goes
        return actual_warning is not None

    # Fallback: exact match on expected_warning field
    exp_warning = expected.get("expected_warning")
    if exp_warning is None:
        return actual_warning is None
    return actual_warning is not None


# ============================================================
# Cache management
# ============================================================

def load_self_eval_cache():
    """Load and preload the self-eval cache from self_eval_cache.json."""
    cache_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "self_eval_cache.json"
    )
    if not os.path.exists(cache_path):
        print("[WARNING] self_eval_cache.json not found — running without cache.")
        return

    with open(cache_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    preload_cache(entries)
    print(f"[CACHE] Loaded {len(entries)} self-eval cache entries.")


# ============================================================
# Test runner core
# ============================================================

def run_tests(
    test_cases: list[dict],
    expected_labels: dict,
    use_cache: bool = True,
    mode: str = "baseline",
) -> TestReport:
    """
    Run each test case through score() and compare against expected labels.

    Args:
        test_cases: List of validated test case dicts.
        expected_labels: Dict of expected labels keyed by case ID (string).
        use_cache: Whether to preload the self-eval cache.
        mode: Label for the run mode ("baseline", "all", "no-cache").

    Returns:
        TestReport with per-case results and summary.
    """
    if use_cache:
        load_self_eval_cache()
    else:
        clear_cache()
        print("[CACHE] Self-eval cache cleared — running with live/fallback values.")

    results = []

    for case in test_cases:
        case_id = str(case["id"])
        expected = expected_labels.get(case_id)

        if expected is None:
            print(f"[WARNING] No expected label for case #{case_id} — skipping.")
            continue

        # Strip metadata, prepare score() input
        clean = strip_metadata(case)

        # Run score() and measure time
        t_start = time.time()
        output = score(
            question=clean["question"],
            answer=clean["answer"],
            sources=clean.get("sources", []),
        )
        elapsed = time.time() - t_start

        # Grade
        tag_match = output["reliability_tag"] in expected["acceptable_tags"]

        # Support acceptable_causes for cases where fallback NLI
        # produces different cause than a real NLI model would
        acceptable_causes = expected.get("acceptable_causes")
        if acceptable_causes:
            cause_match = output["cause"] in acceptable_causes
        else:
            cause_match = output["cause"] == expected["expected_cause"]

        warning_ok = check_warning(output, expected)
        passed = tag_match and cause_match and warning_ok

        results.append(
            TestResult(
                case_id=case["id"],
                case_type=case.get("type", "unknown"),
                question=case["question"],
                expected_tag=expected["expected_tag"],
                actual_tag=output["reliability_tag"],
                tag_match=tag_match,
                expected_cause=expected["expected_cause"],
                actual_cause=output["cause"],
                cause_match=cause_match,
                warning_ok=warning_ok,
                passed=passed,
                elapsed_seconds=round(elapsed, 3),
                full_output=output,
            )
        )

    passed_count = sum(1 for r in results if r.passed)

    return TestReport(
        results=results,
        passed=passed_count,
        failed=len(results) - passed_count,
        total=len(results),
        timestamp=datetime.now().isoformat(timespec="seconds"),
        mode=mode,
    )


# ============================================================
# CLI entry point
# ============================================================

def main():
    """CLI entry point."""
    # Parse args
    args = set(sys.argv[1:])
    run_all = "--all" in args
    no_cache = "--no-cache" in args
    output_json = "--json" in args

    # Determine mode label
    if no_cache:
        mode = "no-cache"
    elif run_all:
        mode = "all"
    else:
        mode = "baseline"

    # Load and validate test cases
    test_cases_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "sample_test_cases.json"
    )
    all_cases = validate_test_suite(test_cases_path)

    # Filter to baseline (ids 1-5) unless --all
    if not run_all:
        all_cases = [c for c in all_cases if c.get("id", 0) <= 5]

    # Load expected labels
    expected_labels = _load_expected_labels()

    # Run tests
    report = run_tests(
        test_cases=all_cases,
        expected_labels=expected_labels,
        use_cache=not no_cache,
        mode=mode,
    )

    # Output
    if output_json:
        print(json.dumps(report.to_json(), indent=2))
    else:
        print(report.summary())

    # Exit code
    sys.exit(0 if report.failed == 0 else 1)


if __name__ == "__main__":
    main()
