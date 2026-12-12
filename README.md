# LLM Reliability and Hallucination Analysis

**LLM Reliability and Hallucination Analysis** is an extension of an earlier LLM Evaluation Pipeline, built to go beyond scoring an AI response and explain how reliable that response is — and why.

AI-generated answers can sound convincing even when they are incomplete, unsupported, or contradicted by the available evidence. The system evaluates an answer against its sources, combines multiple confidence signals, and assigns a human-readable reliability label.

> **Project relationship:** This project builds on the earlier **LLM Evaluation Pipeline**. The original pipeline focused on relevance, completeness, claim extraction, and hallucination/evidence checking. The project reuses and extends that evaluation foundation with cause classification, context-window comparison, self-evaluation, confidence-signal aggregation, and a rule-based labeler. The project plan describes approximately 70% of the core evaluation logic as reused.

## Contents

- [What it does](#what-it-does)
- [Key features](#key-features)
- [How it works](#how-it-works)
- [Reliability labels](#reliability-labels)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Using the scoring engine](#using-the-scoring-engine)
- [Running the tests](#running-the-tests)
- [Web interface](#web-interface)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)

## What it does

KingMakers takes a question, an answer, and optional reference sources. It checks whether the answer is supported by the supplied evidence and returns:

- A reliability label: **Certain**, **Uncertain**, or **Needs Verification**
- A cause label indicating whether uncertainty may come from an ambiguous question or a knowledge gap
- A short explanation and warning, where applicable
- Individual confidence signals
- A comparison of the result using the top source versus all supplied sources

The project is intended as an explainable prototype for evaluating LLM responses. It is not a guarantee that an answer is factually correct.

## Key features

- **Evidence-based evaluation:** Reuses the original pipeline's claim extraction, similarity, completeness, and NLI/evidence-checking components.
- **Cause classification:** Distinguishes potentially ambiguous or subjective questions from questions where the answer lacks supporting evidence.
- **Context-window comparison:** Evaluates with the top-matching source and with all available sources to show whether additional context changes the result.
- **LLM self-evaluation:** Requests a separate confidence judgement from Gemini when an API key is configured.
- **Confidence-signal aggregation:** Combines evidence matching, self-evaluation, and a language-based uncertainty proxy.
- **Rule-based decisions:** Converts the signals and evidence conditions into a consistent reliability label.
- **Graceful fallback:** Uses a neutral score when the self-evaluation service is unavailable, rather than stopping the scoring pipeline.
- **Test harness:** Runs baseline and adversarial examples against expected labels and checks output fields and warnings.
- **Next.js interface:** Includes a separate web interface for presenting the project's concepts and pipeline.

## How it works

```text
Question + Answer + Reference Sources
                 |
                 v
       Input validation
                 |
                 v
       Cause classification
  (ambiguous question / knowledge gap)
                 |
                 v
       Evidence evaluation
 (claims, support, contradiction, completeness)
                 |
                 v
       Context-window comparison
    (top source vs. all sources)
                 |
                 v
       Confidence signals
   +-----------------------------+
   | Evidence match              |
   | LLM self-evaluation         |
   | Perplexity-style heuristic  |
   +-----------------------------+
                 |
                 v
       Signal aggregation
                 |
                 v
       Rule-based label decision
                 |
                 v
       Label + reason + warning
       + scores + context comparison
```

### Main evaluation signals

| Signal | Purpose |
|---|---|
| Evidence match | Estimates how well the answer's claims are supported by the supplied sources. |
| Self-evaluation confidence | Asks Gemini whether the answer is correct and well-supported. |
| Perplexity confidence proxy | Uses hedging-language heuristics as an uncertainty signal. It is not true token-level perplexity in the current fallback implementation. |

The signals are aggregated with weights in `core_scoring/signal_aggregator.py`. The rule engine in `core_scoring/rule_engine.py` then applies evidence and confidence conditions to produce the final label.

## Reliability labels

| Label | Meaning |
|---|---|
| **Certain** | The answer meets the project's confidence and evidence-support thresholds. |
| **Uncertain** | The answer is only partially supported, or the available signals do not provide enough confidence. |
| **Needs Verification** | Evidence is missing or weak, the question is ambiguous, or the system cannot adequately verify the answer. |

The separate `cause` field can identify:
- `ambiguous_question` — the question may have multiple valid answers or the sources may conflict.
- `knowledge_gap` — the available evidence does not adequately support the answer.
- `none` — the answer passed the rule engine's supported-answer condition.

These are project-level heuristic labels, not calibrated probabilities.

## Project structure

```text
KingMakers/
├── core_scoring/
│   ├── cause_classifier.py       # Classifies the source of uncertainty
│   ├── context_compare.py        # Compares top-source and full-context results
│   ├── perplexity_proxy.py       # Language-based uncertainty proxy
│   ├── reliability_engine.py     # Main scoring orchestration
│   ├── rule_engine.py            # Maps scores to reliability labels
│   ├── self_eval.py              # Optional Gemini self-evaluation + fallback
│   ├── signal_aggregator.py      # Combines available confidence signals
│   └── reused/
│       ├── claims.py             # Claim extraction
│       ├── completeness.py       # Completeness evaluation
│       ├── evaluation.py         # Evidence evaluation orchestration
│       ├── nli_engine.py         # Entailment/contradiction checks and fallbacks
│       └── similarity.py         # Source similarity and retrieval helpers
├── kingmaker/                    # Next.js web interface
├── tests/
│   └── test_scoring.py           # Core scoring smoke tests
├── sample_test_cases.json        # Baseline and adversarial test cases
├── expected_labels.json          # Expected reliability labels
├── self_eval_cache.json          # Cached self-evaluation values for repeatable tests
├── test_runner.py                # Evaluation test harness
├── input_validator.py            # Test input validation and normalization
└── README.md
```

## Getting started

### Prerequisites

- Python 3.10 or newer
- Node.js and npm (only if you want to run the web interface)
- A Gemini API key (optional; only needed for live self-evaluation)

### 1. Clone the repository

```bash
git clone https://github.com/krishpinto/KingMakers.git
cd KingMakers
```

### 2. Run the Python evaluation tests

The core scoring and test-runner code uses Python's standard library and includes fallback behaviour, so the basic test suite can run without installing heavyweight ML packages.

```bash
python test_runner.py
```

To run the baseline and adversarial cases:

```bash
python test_runner.py --all
```

### 3. Optional: enable Gemini self-evaluation

Create a `.env` file in the repository root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

The self-evaluation module reads this key and calls the configured Gemini REST endpoint. If the key is missing or the request fails, the self-evaluation signal falls back to a neutral value.

**Do not commit your `.env` file or expose your API key.**

## Using the scoring engine

You can call the scoring function directly from Python:

```python
from core_scoring.reliability_engine import score

question = "When was Python first released?"
answer = "Python was first released in 1991."

sources = [
    {
        "text": "Python was created by Guido van Rossum and first released in 1991."
    }
]

result = score(
    question=question,
    answer=answer,
    sources=sources
)

print(result)
```

The returned dictionary contains the question, answer, reliability tag, cause, reason, warning, confidence signals, and context-window comparison.

An empty `sources` list is accepted and should lead to a **Needs Verification** result with a warning that no source evidence was provided.

## Running the tests

Run the core scoring tests:

```bash
python -m unittest discover -s tests -v
```

Run the project test harness:

```bash
# Baseline cases
python test_runner.py

# Baseline + adversarial cases
python test_runner.py --all

# Run without the self-evaluation cache
python test_runner.py --no-cache

# Emit JSON output
python test_runner.py --all --json
```

The test harness checks expected labels and causes, warning conditions, required output fields, and JSON serializability. In the checked project snapshot, `python test_runner.py --all` completed with **10/10 test cases passing**. This is a result from the included test set, not a claim of 100% real-world hallucination-detection accuracy.

## Web interface

The Next.js interface is located in `kingmaker/` and is separate from the Python scoring engine in this repository.

```bash
cd kingmaker
npm install
npm run dev
```

Then open [http://localhost:3000](http://localhost:3000).

To create a production build of the interface:

```bash
npm run build
npm run start
```

The repository snapshot contains the frontend and Python evaluation modules, but does not include a configured API server connecting the web interface to the Python scoring engine. Treat them as separate components unless you add that integration.

## Limitations

- The labels are heuristic decisions based on the supplied sources and configured thresholds; they are not guaranteed truth labels.
- The cause classifier uses question markers and source-similarity heuristics. It can misclassify subtle ambiguity or disagreement.
- The current perplexity component is a hedging-language proxy, not a calculation from model token log-probabilities.
- LLM self-evaluation is an additional model judgement and can itself be wrong. It is cached for repeatability and falls back to a neutral score when unavailable.
- The included tests are a small project test suite, not a large independent benchmark.
- The scoring engine evaluates answers against the sources it receives. Poor retrieval or incomplete sources can affect the result.

## Future improvements

- Replace heuristic uncertainty detection with calibrated token-level or semantic uncertainty methods.
- Evaluate against larger, human-labelled hallucination datasets.
- Measure precision, recall, F1, and calibration across different models and domains.
- Improve source-conflict detection and claim-level explanations.
- Connect the Next.js interface to a documented backend API.
- Add regression tests for new failure modes and model/provider changes.

---

**Project type:** Collaborative prototype  
**Focus:** LLM evaluation, hallucination detection, evidence verification, and confidence labelling  
**Base project:** LLM Evaluation Pipeline
