# P6 – AI Hallucination Confidence Labeler
### Research & Implementation Brief

---

## 1. Problem statement (from the hackathon brief)

| Theme | AI feature expected | Prototype scope |
|---|---|---|
| Responsible Enterprise AI | Confidence labeling + uncertainty explanation | Input question; output answer + reliability tag |

Build a prototype that answers a question and labels the answer as **Certain**, **Uncertain**, or **Needs Verification**, helping users know when to trust an answer and when to verify it. Focus is reliability awareness, not perfect accuracy.

Required output: Answer, Reliability tag, Short reason, Warning if evidence is missing/weak, Perplexity metric.

---

## 2. User / Input / Output / Success

- **User:** someone asking an AI a factual question who has no way to tell if the answer is solid or made up.
- **Input:** a question, plus (optionally) a short source snippet to check the answer against.
- **Output:** the answer, a reliability tag, a one-line reason, a warning if evidence is thin, and a perplexity number.
- **Success:** for the sample test cases, the tag matches the expected label and the reason is understandable to a non-technical judge.

---

## 3. Baseline architecture

```
question + source snippet
        │
        ▼
   answer generator            (LLM call → answer + logprobs)
        │
        ▼
   confidence engine           (evidence match + perplexity signal)
        │
        ▼
   rule engine                 (maps signals → reliability tag)
        │
        ▼
   output view                 (answer, tag, reason, warning)
```

This reuses the shape of the earlier LLM evaluation pipeline discussed (loaders → embedder/similarity → claims → NLI engine → completeness → evaluation orchestrator): the evidence-checking half of that pipeline is the same job as the confidence engine here.

---

## 4. Sample test data (build this before writing code)

| Case | Question | Answer | Source given? | Expected tag |
|---|---|---|---|---|
| Normal (supported) | "Who invented Python?" | "Guido van Rossum" | Yes, matches | Certain |
| Alternate (partial) | "When was Python 3 released?" | "Around 2008" | Yes, but vague | Uncertain |
| Unsupported | "What is Python named after?" | "The snake" | No source / contradicts | Needs Verification |
| Edge (no source) | "What's the capital of a fictional country?" | model invents an answer | None provided | Needs Verification |
| Edge (empty answer) | ambiguous question | model refuses/hedges | — | Uncertain |

### Adversarial tests (added to close implementation gaps)

| Test | Setup | Expected behavior |
|---|---|---|
| Pure opinion question | "What is the best database for a hackathon?", no source | Classified "ambiguous" (opinion markers present) |
| Factual question, contradicting source | "Who invented Python?" with a source giving a different name | "knowledge_gap" / contradiction, NOT "ambiguous" |
| Vague answer vs. precise source | "When was Python 3 released?" → "around 2008" vs. exact date in source | Partial/moderate evidence score, not a clean 0 or 1 |
| One signal fails | Kill the self-eval call deliberately | Output still renders with remaining signals; shows "unavailable," never crashes |
| Obvious case | "What's the capital of a fictional country?", no source | All three signals should agree (low confidence) — disagreement here signals a bug |

---

## 5. Research: detection methods

- **SelfCheckGPT** — zero-resource, black-box method: samples multiple responses to the same prompt and checks their consistency; if the model truly knows a fact, sampled responses stay similar, while hallucinated facts tend to diverge. Its NLI variant offers a strong balance of accuracy and cost. (arXiv:2303.08896)
- **Semantic entropy (Farquhar et al., Nature 2024)** — clusters multiple sampled completions by meaning, then computes entropy over the clusters, detecting "confabulations" without needing ground-truth labels. More accurate but 5-10x more expensive than lighter methods; a single-pass approximation exists (Semantic Entropy Probes). (arXiv:2406.15927, OATML blog)
- **Perplexity / logprobs** — exponentiate the negative average of token logprobs; higher perplexity = more uncertain, lower = more confident. Cheapest signal if your model exposes logprobs. (OpenAI Cookbook: Using logprobs)
- **Kadavath et al. — "Language Models (Mostly) Know What They Know"** — models can self-evaluate the probability that their own answer is correct (P(True)) via a simple follow-up prompt; larger models show encouraging calibration on this self-judgment. (arXiv:2207.05221, Anthropic)
- **Chain-of-Verification (CoVe)** — self-critique technique: draft an answer, generate independent verification questions, answer them separately, then produce a revised response; found to reduce hallucination without any fine-tuning. (arXiv:2309.11495)
- **Aleatoric vs. epistemic uncertainty** — epistemic uncertainty (the model's own knowledge gap) is the component most tightly linked to hallucination; aleatoric uncertainty reflects ambiguity inherent to the question itself, not a model failure. Very few practical tools currently expose this split to end users. (arXiv:2603.24967, arXiv:2505.07309)

### UX / trust calibration research

- Miscalibrated AI confidence impairs users' appropriate reliance and is difficult for users to detect on their own — the reason string matters as much as the tag. (arXiv:2402.07632)
- Confidence-aware AI assistance has been shown to improve decision accuracy compared to no confidence signal at all in high-stakes domains. (arXiv:2605.28255)
- A "Confidence UI" pattern — showing uncertainty via clear labels plus a path forward, rather than a bare number — builds more user trust than an unexplained percentage. (Modexa, Medium)

---

## 6. Datasets

| Dataset | Access | What it gives you |
|---|---|---|
| FEVER | `huggingface.co/datasets/fever` | Claim + evidence pairs labeled SUPPORTS / REFUTES / NOT ENOUGH INFO — maps directly onto a 3-way tag schema |
| TruthfulQA | `truthfulqa/truthful_qa` (HF) | 817 questions designed to provoke confident-sounding wrong answers — good for edge cases |
| HaluEval | `pminervini/HaluEval` (HF) | QA / dialogue / summarization samples, each with the supporting knowledge passage included |
| RAGTruth | referenced in multiple papers | Word-level annotations distinguishing supported vs. unsupported spans |
| FaithDial | `McGill-NLP/FaithDial` (HF) | Dialogue responses labeled for faithfulness to source knowledge |
| Cleanlab FinQA hallucination detection | `Cleanlab/FinQA-hallucination-detection` (HF) | LLM-generated financial QA responses labeled correct/incorrect — good enterprise-flavored data matching the track theme |

For the 90-minute build, hand-crafting 3-5 cases in this same shape is faster than downloading a dataset.

---

## 7. Ready-made models and reference systems

- **Vectara HHEM (`vectara/hallucination_evaluation_model`, HF)** — takes a (source, answer) pair and returns a 0-1 factual consistency score (below 0.5 = likely hallucination). Under 600MB, ~1.5s per query on CPU. Can replace a custom NLI evidence-checker almost entirely.
  ```python
  from transformers import AutoModelForSequenceClassification
  model = AutoModelForSequenceClassification.from_pretrained(
      'vectara/hallucination_evaluation_model', trust_remote_code=True)
  score = model.predict([(source_snippet, answer)])[0]
  ```
- **Cleanlab TLM (`pip install cleanlab-tlm`)** — commercial product doing almost exactly what P6 asks: one call returns a trustworthiness score plus a plain-English explanation.
  ```python
  from cleanlab_tlm import TLM
  tlm = TLM(options={"log": ["explanation"]})
  tlm.get_trustworthiness_score(prompt=question, response=answer)
  ```
- **LettuceDetect (`KRLabsOrg/lettucedect-base-modernbert-en-v1`)** — span-level hallucination detection, pip-installable.
- **Tonic1/hallucination-test (HF Space)** — working Gradio app: two textboxes (assertion + citation) → HHEM score → red/green verdict + explanation. Forkable starting point for the output view.
- **potsawee/selfcheckgpt (GitHub)** — official SelfCheckGPT implementation.
- **badr42/HallucinationChecker (GitHub)** — closest hackathon-scale analog to P6: generates a response, then a second model veracity-checks it and returns a score.
- **EdinburghNLP/awesome-hallucination-detection (GitHub)** — curated, maintained list of papers/code, useful for the "future work" slide.

---

## 8. Unique differentiators (what makes this stand out)

Every tool found above collapses uncertainty into one opaque score and none of them act on that uncertainty. The differentiators below close that gap, in priority order:

1. **Cause classifier — "Ambiguous question" vs. "Knowledge gap"** (build first). Instead of a flat "Uncertain" tag, determine *why*: does the question have multiple valid answers (not the model's fault), or does the model genuinely lack the knowledge (real hallucination risk)? Cheap heuristic: flag opinion/subjective markers ("best," "should," "most") or conflicting facts in the source as "ambiguous"; otherwise route to the evidence/perplexity pipeline for "knowledge gap."
2. **Three visible signals instead of one hidden score.** Evidence match (HHEM-style), self-eval P(True) (Kadavath-style — ask the model to judge its own answer), and perplexity, shown as separate bars. Disagreement between signals is itself a meaningful, demoable finding.
3. **Counterfactual alternate answer** (stretch). When flagged uncertain, generate and show what a plausible alternate answer would be — mirrors Cleanlab TLM's explanation feature.
4. **Live calibration tracker** (cheap, high demo payoff). Thumbs up/down per answer plus a running tally of how often "Certain" tags were actually confirmed correct — turns the miscalibration research into a literal feature and is on-theme for "Responsible Enterprise AI."
5. **Self-correction loop** (biggest build cost, stretch only). When flagged "Needs Verification," run one round of Chain-of-Verification — generate 1-2 verification questions, answer them independently, produce a revised answer shown next to the original.

**Demo pitch line:** everyone else's tool asks "is this trustworthy?" — this one asks "is this trustworthy, and if not, is that the model's fault or the question's fault, and here's what we'd say instead."

---

## 9. Implementation contracts (lock these before coding)

| Signal | Input | Success output | Failure output (never throw) |
|---|---|---|---|
| Evidence match | `(source, answer)` | float 0-1 | `None` + `"no source provided"` |
| Self-eval P(true) | `(question, answer)` | float 0-1 | `None` + `"self-eval call failed"` |
| Perplexity | `(answer, logprobs)` | float ≥ 0 | `None` + `"logprobs unavailable"` |
| Cause classifier | `(question, source, evidence_score)` | `"ambiguous"` \| `"knowledge_gap"` \| `"supported"` | defaults to `"knowledge_gap"`, never blank |

**Rule:** every function returns `None` on failure, never crashes. The rule engine treats `None` as "signal unavailable" and still produces a tag from whichever signals succeeded — one failed API call should never blank the whole result card.

### Fallback UX

- Missing signal → show remaining signals, label the missing one "unavailable" (never show a 0, which looks like a real low score).
- Classifier can't tell → default to "Knowledge gap," state that in the reason.
- All signals disagree strongly → show as "signals disagree — flagging for manual review" rather than forcing a falsely confident tag.

### Scope-cutting rule (decide now, not mid-build)

- Cause classifier not passing adversarial tests by 2:20 → simplify to a two-way split (has-source vs. no-source), don't delete it.
- Self-eval or perplexity unreliable → drop to two signals, say so honestly in the demo.
- Self-correction loop and counterfactual are first cuts if behind schedule — additive, not load-bearing.

---

## 10. Tech stack

- **Answer generation / signals:** any LLM API with logprobs support (OpenAI, etc.) or a local model via `transformers`.
- **Evidence checking:** Vectara HHEM (`transformers`, `trust_remote_code=True`) or a lightweight NLI/embedding fallback.
- **UI:** Gradio or Streamlit for fastest build; a plain HTML+JS page also works.
- **Storage:** none required — in-memory Python objects/React state are sufficient for a single-demo prototype. If persistence across a restart is wanted, use **SQLite** (`import sqlite3`, single file, no server, no network dependency):
  ```python
  import sqlite3
  conn = sqlite3.connect("confidence_labeler.db")
  conn.execute("""
  CREATE TABLE IF NOT EXISTS evaluations (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      question TEXT, answer TEXT, source TEXT,
      evidence_score REAL, self_eval_score REAL, perplexity REAL,
      cause TEXT, tag TEXT, reason TEXT,
      feedback INTEGER,
      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
  )""")
  conn.commit()
  ```
  Avoid server databases (Postgres/MySQL), vector databases, and Firebase/Supabase for this scope — the setup and network dependency cost more time than they save for a single-demo prototype.

---

## 11. Timeline mapping

| Time | Activity | What to do |
|---|---|---|
| 1:30–1:40 | Understand | Define user/input/output/success (Section 2) |
| 1:40–1:55 | Sample data | Build the table in Section 4, including the edge case |
| 1:55–2:20 | Build logic | Contract → answer + confidence signal → evidence check → rule engine → reason string (Sections 5-9) |
| 2:20–2:40 | Output view | One screen: input box, result card with tag, three signal bars, reason, warning, perplexity |
| 2:40–3:00 | Test & demo | Run all sample + adversarial cases end to end once without touching code; prepare 5-minute demo: Problem → Approach → Solution → Output → Proof → Learning |

---

## 12. Pre-demo checklist

- [ ] All 5 baseline test cases produce the expected tag
- [ ] All 5 adversarial test cases behave as specified in Section 4
- [ ] Killing one signal (e.g. self-eval) does not crash the output — confirmed
- [ ] Fallback UX (missing signal, classifier uncertain, signals disagree) all visually distinct from a normal result
- [ ] One full end-to-end dry run completed within 10 minutes of demo slot
- [ ] Limitations you'll state out loud are decided in advance (e.g. "perplexity here is a proxy" if logprobs weren't available)

---

## 13. Reference list

- SelfCheckGPT — https://arxiv.org/pdf/2303.08896
- Semantic entropy (Nature) — https://oatml.cs.ox.ac.uk/blog/2024/06/19/detecting_hallucinations_2024.html
- Semantic Entropy Probes — https://arxiv.org/pdf/2406.15927
- OpenAI Cookbook, logprobs/perplexity — https://github.com/openai/openai-cookbook/blob/main/examples/Using_logprobs.ipynb
- Kadavath et al., "Language Models (Mostly) Know What They Know" — https://arxiv.org/abs/2207.05221
- Chain-of-Verification (CoVe) — https://arxiv.org/pdf/2309.11495
- Anatomy of Uncertainty (aleatoric/epistemic decomposition) — https://arxiv.org/html/2603.24967v1
- Uncertainty Profiles for LLMs — https://arxiv.org/html/2505.07309
- Miscalibrated AI confidence and user trust — https://www.arxiv.org/pdf/2402.07632
- Trust calibration and exposing model limitations — https://arxiv.org/pdf/2605.28255
- "Confidence UI" pattern — https://medium.com/@Modexa/the-confidence-ui-pattern-that-users-actually-trust-ff27e1a8a956
- Vectara HHEM model card — https://huggingface.co/vectara/hallucination_evaluation_model
- Vectara Hallucination Leaderboard (HF Space) — https://huggingface.co/spaces/vectara/leaderboard
- Cleanlab TLM — https://github.com/cleanlab/cleanlab-tlm
- LettuceDetect — https://huggingface.co/blog/adaamko/lettucedetect
- Tonic1/hallucination-test (HF Space) — https://huggingface.co/spaces/Tonic1/hallucination-test/blob/main/app.py
- potsawee/selfcheckgpt (GitHub) — https://github.com/potsawee/selfcheckgpt
- badr42/HallucinationChecker (GitHub) — https://github.com/badr42/HallucinationChecker
- EdinburghNLP/awesome-hallucination-detection — https://github.com/EdinburghNLP/awesome-hallucination-detection
- FEVER dataset — https://huggingface.co/datasets/fever
- TruthfulQA — https://huggingface.co/datasets/truthfulqa/truthful_qa
- HaluEval (mirror) — https://huggingface.co/datasets/pminervini/HaluEval
- FaithDial — https://huggingface.co/datasets/McGill-NLP/FaithDial
- Cleanlab FinQA hallucination detection — https://huggingface.co/datasets/Cleanlab/FinQA-hallucination-detection

---

*Compiled from the full project research session — everything above maps directly onto the P6 hackathon timeline and the 5 non-negotiables: understand the user, create sample data, agree responsibilities & contracts, build end-to-end, test before demo.*
