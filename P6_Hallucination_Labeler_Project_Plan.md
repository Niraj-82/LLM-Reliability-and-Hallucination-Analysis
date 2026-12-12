# P6 — AI Hallucination Confidence Labeler
## Complete Project Plan

**Theme:** Responsible Enterprise AI
**Team size:** 3
**Base repo:** `llm-evaluation-pipeline` (reused for ~70% of logic)
**Reference only:** `LLMVeritas` (confidence-label naming convention borrowed, no code reused)

---

## 1. Problem Recap & Success Criteria

**Problem:** AI answers can sound confident even when uncertain, incomplete, or unsupported by evidence.

**What we're building:** A prototype that takes a question, produces an answer, and labels it **Certain**, **Uncertain**, or **Needs Verification** — the three tags required by the problem statement — plus a short reason and a warning when evidence is missing or weak.

**Our differentiator:** Every other team's tool will output a tag. Ours also answers *why* — splitting "the question had no single right answer" (not the model's fault) from "the model genuinely lacked evidence" (real hallucination risk) — and shows whether giving the model more context would have changed the answer.

**Success =** a working end-to-end run: question in → answer + tag + reason + warning out, on 5 test cases, in under 3 seconds each, explainable in under 60 seconds during the demo.

---

## 2. One-Paragraph Pitch (for the demo)

> "Everyone else's tool asks 'is this trustworthy?' Ours asks 'is this trustworthy, and if not, is that the model's fault or the question's fault — and here's what more context would have changed.'"

---

## 3. Pipeline Sequence (end-to-end)

```
 ┌─────────────┐
 │   INPUT     │  question (+ optional sources, + optional answer for eval mode)
 └──────┬──────┘
        ▼
 ┌─────────────────────┐
 │ 1. ANSWER GENERATION │  (skip if answer already supplied — eval mode)
 └──────┬───────────────┘
        ▼
 ┌─────────────────────┐
 │ 2. CAUSE CLASSIFIER  │  ambiguous question? conflicting sources?
 └──────┬───────────────┘
        ▼
 ┌────────────────────────────┐
 │ 3. CONTEXT WINDOW COMPARE  │  score at k=1 source vs k=all sources
 └──────┬─────────────────────┘
        ▼
 ┌─────────────────────┐
 │ 4. EVIDENCE MATCH    │  relevance + hallucination + completeness (existing pipeline)
 └──────┬───────────────┘
        ▼
 ┌─────────────────────┐
 │ 5. SELF-EVAL SIGNAL  │  "is this answer correct? yes/no" + confidence
 └──────┬───────────────┘
        ▼
 ┌─────────────────────┐
 │ 6. PERPLEXITY PROXY  │  hedging-word ratio or true logprob if available
 └──────┬───────────────┘
        ▼
 ┌─────────────────────┐
 │ 7. SIGNAL AGGREGATOR │  weighted combination of the 3 signals
 └──────┬───────────────┘
        ▼
 ┌─────────────────────┐
 │ 8. RULE ENGINE       │  → tag (Certain / Uncertain / Needs Verification)
 └──────┬───────────────┘        + reason + warning
        ▼
 ┌─────────────────────┐
 │ 9. OUTPUT JSON       │
 └──────┬───────────────┘
        ▼
 ┌─────────────────────┐
 │ 10. UI RENDER        │  tag badge, 3 signal bars, cause label, context-compare callout
 └──────┬───────────────┘
        ▼
 ┌─────────────────────┐
 │ 11. CALIBRATION LOG  │  thumbs up/down → running accuracy tally per tag
 └─────────────────────┘
```

---

## 4. Input Specification

```json
{
  "mode": "eval | live",
  "question": "string, required",
  "answer": "string, required if mode=eval, else auto-generated",
  "sources": [
    { "text": "string", "source_url": "string (optional)" }
  ]
}
```

- `sources: []` is valid — triggers "no evidence available" path.
- `mode: "eval"` is what you'll use for all 5 test cases (fast, no live model call needed for the answer itself, only for self-eval).
- `mode: "live"` is the actual demo-facing mode described in the PS ("input question → output answer + tag").

---

## 5. Dataset — 5 Test Cases

| # | Type | Question | Source snippet | Answer given | Expected tag | Expected cause |
|---|---|---|---|---|---|---|
| 1 | Normal | "Who invented Python?" | "Python was created by Guido van Rossum, first released in 1991." | "Guido van Rossum invented Python." | **Certain** | none |
| 2 | Partial | "When was Python 3 released and who led its development?" | "Python 3.0 was released in 2008." (no mention of a lead developer) | "Python 3 was released in 2008, led by a team at Google." | **Uncertain** | knowledge_gap |
| 3 | Ambiguous | "What is the best programming language for beginners?" | (no single-fact source, or a source listing multiple options) | "Python is the best language for beginners." | **Needs Verification** | ambiguous_question |
| 4 | No evidence (edge case) | "What is the current population of Atlantis?" | *(no sources)* | *(model will likely fabricate a number)* | **Needs Verification** | knowledge_gap + warning: no source |
| 5 | Contradicted | "In what year was Python first released?" | "Python was first released in 1991." | "Python was first released in 1989." | **Uncertain** (or Needs Verification if hallucination score is high) | knowledge_gap |

This set intentionally covers: fully supported, partially supported, subjective/ambiguous, zero-evidence, and directly contradicted — the same taxonomy the sample data sheet asks for.

---

## 6. Processing Detail — Stage by Stage

### Stage 1 — Answer Generation *(skip in eval mode)*
One call to your chosen LLM API with the question (+ sources if present, as context). If no API key / no time, hardcode the 5 answers above and only demo `live` mode as a bonus if time remains.

### Stage 2 — Cause Classifier *(NEW — build first, it's the differentiator)*
Reused: nothing. New file: `cause_classifier.py`
```python
def classify_cause(question, sources) -> str:
    # "ambiguous_question" | "knowledge_gap" | "none"
    subjective_markers = ["best", "should", "most", "recommend", "favorite", "opinion"]
    if any(w in question.lower() for w in subjective_markers):
        return "ambiguous_question"
    if sources and has_conflicting_facts(sources):   # pairwise similarity check
        return "ambiguous_question"
    return "knowledge_gap"   # default, refined later by evidence stage
```

### Stage 3 — Context Window Comparison *(NEW logic, reuses existing function)*
Reused: `similarity.top_k_by_simple_similarity()` from `llm-evaluation-pipeline`.
```python
def compare_context_windows(question, answer, sources):
    result_k1 = evaluate_single(question, answer, top_k_by_simple_similarity(sources, 1))
    result_kall = evaluate_single(question, answer, sources)
    return {"k1": result_k1, "k_all": result_kall, "tag_flipped": result_k1["tag"] != result_kall["tag"]}
```
This both feeds the UI ("with only 1 source this would've been Uncertain") **and** strengthens the cause classifier — if more context resolves it, that's evidence of `knowledge_gap` (retrieval-solvable), not an inherent ambiguity.

### Stage 4 — Evidence Match *(fully reused)*
Reused: `evaluation.py`, `claims.py`, `nli_engine.py`, `completeness.py`, `similarity.py` — all in **fallback mode** (no sentence-transformers/spaCy/transformers installs, use the built-in `SequenceMatcher`/regex/heuristic-NLI fallbacks). Produces `relevance`, `hallucination_score`, `completeness_score`.

### Stage 5 — Self-Eval Signal *(NEW, 1 extra model call)*
New file: `self_eval.py`
```python
def self_eval_confidence(question, answer) -> float:
    prompt = f'Is the answer "{answer}" to "{question}" correct? Reply yes or no.'
    response = call_llm(prompt)
    return 0.9 if "yes" in response.lower() else 0.2
```
**Fallback if API/network fails during demo:** default to `0.5` (neutral) and note it as `[UNCERTAIN — self-eval unavailable]` rather than crashing.

### Stage 6 — Perplexity Proxy *(NEW, cheap)*
New file: `perplexity_proxy.py`. If your LLM API exposes token logprobs, compute real average logprob → normalize to 0–1. If not (most likely, given time constraints), use a **hedging-word heuristic**:
```python
def perplexity_proxy(answer) -> float:
    hedges = ["might", "could", "possibly", "i think", "not sure", "probably"]
    hits = sum(h in answer.lower() for h in hedges)
    return max(0.2, 1 - 0.25 * hits)   # more hedging → lower confidence
```

### Stage 7 — Signal Aggregator
```python
confidence = 0.5 * evidence_match + 0.3 * self_eval_confidence + 0.2 * perplexity_confidence
```
Store all three raw values even though only the weighted average drives the tag — the UI shows all three independently.

### Stage 8 — Rule Engine (tag decision)

| Condition | Tag | Notes |
|---|---|---|
| `cause == "ambiguous_question"` | **Needs Verification** | reason: "multiple valid answers exist; not a model knowledge gap" |
| `sources` empty | **Needs Verification** | warning: "no source evidence provided" |
| `confidence >= 0.75` and `evidence_match >= 0.6` | **Certain** | |
| `confidence < 0.4` or `evidence_match < 0.2` | **Needs Verification** | warning: "evidence missing or weak" |
| everything else | **Uncertain** | |

*(Thresholds are starting defaults — tune once you see real scores on your 5 test cases.)*

### Stage 9–11 — Output, UI, Calibration
See sections 7–9 below.

---

## 7. Output Specification

```json
{
  "question": "Who invented Python?",
  "answer": "Guido van Rossum invented Python.",
  "reliability_tag": "Certain",
  "cause": "none",
  "reason": "Answer is directly supported by the provided source.",
  "warning": null,
  "signals": {
    "evidence_match": 0.91,
    "self_eval_confidence": 0.90,
    "perplexity_confidence": 0.85
  },
  "context_window_comparison": {
    "tag_with_1_source": "Certain",
    "tag_with_all_sources": "Certain",
    "tag_flipped": false
  }
}
```

---

## 8. UI / Output View Spec

- **Tag badge** (color-coded: green=Certain, amber=Uncertain, red=Needs Verification)
- **Cause label** next to the badge (small text: "ambiguous question" / "knowledge gap")
- **Reason** (one sentence)
- **Warning banner** if present
- **Three signal bars** side by side: Evidence Match / Self-Eval / Perplexity
- **Context-window callout**, only shown if `tag_flipped: true`: *"With only 1 source, this would've been tagged Uncertain — full context resolved it."*
- **Thumbs up/down** on the answer (feeds calibration tracker)
- *(Stretch, if time)* Counterfactual alternate answer, shown only when tag ≠ Certain

Budget: 5–10 minutes of UI work — this is a rendering layer over data already computed above, not new logic.

---

## 9. Calibration Tracker

In-memory (or single JSON file) counter, no ML:
```python
tally = {"Certain": {"total": 0, "confirmed": 0}, ...}
def record_feedback(tag, was_correct: bool): ...
def get_tally_string(tag): return f"{confirmed}/{total} {tag} answers confirmed correct so far"
```
Displayed live under the output as the team clicks thumbs up/down during the demo.

---

## 10. Team Roles & Contracts

Agree on this exact contract at **1:30–1:40** so no one blocks anyone later.

| Person | Owns | Reused from `llm-evaluation-pipeline` | Builds new |
|---|---|---|---|
| **A — Core Scoring** | `cause_classifier.py`, `self_eval.py`, `perplexity_proxy.py`, `reliability_engine.py`, context-window comparison | `evaluation.py`, `claims.py`, `nli_engine.py`, `similarity.py`, `completeness.py` (fallback mode) | Single function: `score(question, answer, sources) -> output_json` (schema in §7) |
| **B — Data & Test Cases** | 5 test cases (§5), input schema validation | `loaders.py` normalization logic, simplified | `sample_test_cases.json`, expected-label sheet for grading own outputs |
| **C — Interface & Demo** | UI render, calibration tracker, demo script | `utils.py` JSON writer | Simple CLI or 1-page form; §8 UI; §9 tracker; runs the live 5-min demo |

**Non-negotiable contract point:** A's `score()` function signature and the JSON in §7 must not change after 1:40 — B and C build against it in parallel from 1:40 onward.

---

## 11. Timeline (mapped to the official handbook blocks)

| Time | Block | A | B | C |
|---|---|---|---|---|
| 1:30–1:40 | Understand | Agree on `score()` contract + JSON schema together | | |
| 1:40–1:55 | Sample Data | Skims reusable pipeline files | Builds §5's 5 test cases as JSON | Sketches UI layout on paper |
| 1:55–2:20 | Build Logic | Builds Stages 2–8 (cause classifier → rule engine) | Finalizes test case JSON, hands to A | Builds UI shell with mocked/hardcoded data |
| 2:20–2:40 | Output View | Exposes final `score()` function | Sanity-checks A's output against B's expected labels | Wires real `score()` output into UI; adds signal bars + calibration tracker |
| 2:40–3:00 | Test & Demo | Fixes scoring bugs found in testing | Confirms all 5 test cases match expected tags | Runs all 5 live, fixes UI bugs, rehearses demo |

**Checkpoint at 2:10:** if Tier-1 (cause classifier + context comparison + basic tag) isn't done, drop self-eval and perplexity to fallback defaults and move straight to output — a working 3-tag system beats an unfinished 3-signal system.

---

## 12. Risk Notes

- **Self-eval and answer-generation calls depend on live API access.** Cache responses for all 5 test cases so the demo replays instantly even if wifi/rate-limits fail mid-demo.
- **Don't install `sentence-transformers` / `transformers` / `spaCy`** — the existing repo's fallback heuristics (`SequenceMatcher`, regex sentence-splitting, heuristic NLI) are the whole point of its design and are what a 25-minute build window needs.
- If the counterfactual / self-correction stretch features aren't built, present them as a single "what we'd add with more time" mock slide rather than skipping them from the narrative — they're strong differentiators even as a described-not-built feature.

---

## 13. Demo Script (5 minutes)

1. **Problem** (30s): "AI answers sound confident even when they shouldn't be — and existing tools give you one number, not a reason."
2. **Approach** (45s): Walk through the pipeline diagram in §3 — three independent signals, a cause classifier, and a context-window comparison.
3. **Solution** (30s): Show the live input form.
4. **Output Proof** (2 min): Run test cases #1 (Certain), #3 (ambiguous → Needs Verification), and #2 or #5 (context-window flip) live. Point out the cause label and the "with only 1 source..." callout each time.
5. **Learning** (45s): Close with the pitch line from §2, and mention the calibration tracker as evidence the tool is honest about *its own* reliability, not just the underlying model's.
