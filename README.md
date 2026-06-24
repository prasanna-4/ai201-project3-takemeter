# TakeMeter — Classifying Discourse Quality in r/soccer

A fine-tuned text classifier that sorts r/soccer posts into three modes of discourse:
**analysis**, **hot_take**, and **reaction**. Built on `distilbert-base-uncased`,
compared against a zero-shot Groq `llama-3.3-70b-versatile` baseline.

> **How to reproduce every number in this report:** install deps, set your Groq key,
> run the pipeline once. It writes `evaluation_results.json`, `confusion_matrix.png`,
> and `eval_report.md` (pre-formatted markdown tables to paste below).
> ```bash
> pip install -r requirements.txt
> export GROQ_API_KEY=...          # Colab: add as a secret; or set in the shell
> python takemeter_pipeline.py
> ```

---

## 1. Community choice and reasoning

I chose **r/soccer**, the largest general soccer community on Reddit (~3M members).
In a single match thread you find a statistically rigorous breakdown of a team's
pressing shape sitting next to a bold contrarian claim with no reasoning, sitting next
to a pure emotional outburst over a referee call. Those aren't random variations — they
are genuinely different modes of participation that regulars recognize and respond to
differently. That predictable variance in discourse quality is exactly what makes the
classification task tractable *and* meaningful. (Full reasoning in
[planning.md](planning.md).)

---

## 2. Label taxonomy

The labels are mutually exclusive and ordered roughly by how much the post *reasons*.

### `analysis`
A post that makes a structured argument supported by **specific, verifiable evidence** —
statistics, tactical observations, historical comparisons, or references to formations
and player roles. It reasons *toward* a conclusion rather than merely stating one.
- *"Mbappe's xG this CL campaign sits at 4.2 on 6.1 xA — he's contributing more as a creator than a finisher, which tracks with how Ancelotti is deploying him in a deeper link-up role."*
- *"Arsenal's buildup issues stem from their fullbacks inverting too early. When White and Zinchenko both come inside, they create congestion in the half-space and leave no wide outlet against a low block."*

### `hot_take`
A bold, confident opinion stated **without meaningful supporting evidence**. It asserts a
strong/contrarian claim but does not argue for it. Vague gestures at evidence ("the stats
show", "his numbers speak for themselves") count as `hot_take`, not `analysis`.
- *"Haaland is a fraud in big games. Always has been, always will be."*
- *"The Premier League is genuinely the worst top division tactically. Serie A clubs would finish top 4 in England every year."*

### `reaction`
An **immediate emotional response** to a specific event — a result, goal, transfer, or
referee call. Little to no argument; expresses a feeling in the moment.
- *"THAT GOAL. I cannot believe what I just watched. My heart is still racing."*
- *"Absolutely robbed. That was a clear penalty and VAR just ignored it. I'm done with this league."*

---

## 3. Data: source, labeling process, distribution, hard cases

**Source.** 211 posts and comments collected from r/soccer (post-match threads, tactical
breakdown posts, and transfer threads from the past 3–6 months). Public content only.

**Labeling process.** Each example was read and labeled by hand against the definitions
in [planning.md](planning.md). A subset was pre-labeled by an LLM and then reviewed and
corrected line-by-line (marked in the `notes` column; see AI Usage). The single CSV
([soccer_dataset.csv](soccer_dataset.csv)) is split 70/15/15 (train/val/test),
**stratified** so each split preserves the label balance.

**Label distribution (211 total):**

| label | count | share |
|---|---|---|
| reaction | 80 | 38% |
| analysis | 67 | 32% |
| hot_take | 64 | 30% |

No label exceeds 70% — balanced enough to avoid majority-class collapse.

**Three genuinely difficult examples and what I decided:**

1. **One-stat hot take** — *"Ronaldo is finished — 3 goals in his last 15 UCL knockout appearances."*
   Could be `analysis` (cites a stat) or `hot_take` (bold claim). **Decision: `hot_take`.**
   The conclusion is stated first and the stat decorates it rather than reasoning toward
   it. Rule: if removing the evidence wouldn't weaken an actual argument, it's `hot_take`.
2. **Emotional post that makes a claim** — *"Disgusting refereeing. This is why nobody respects English refs."*
   Looks like `hot_take` but the general claim is incidental venting tied to a match
   moment. **Decision: `reaction`** — the claim is a vent, not an argument.
3. **Implicit evidence** — *"Rodri's absence is why City struggled. His numbers since the injury speak for themselves."*
   Gestures at evidence without citing any. **Decision: `hot_take`** — vague references to
   stats do not qualify as `analysis`.

---

## 4. Fine-tuning approach

- **Base model:** `distilbert-base-uncased` (HuggingFace).
- **Setup:** sequence classification head, 3 labels, max length 256, stratified 70/15/15
  split, evaluated each epoch on the validation set.
- **Key hyperparameter decision — epochs raised from 3 → 5.** With only ~147 training
  examples, 3 epochs underfit (validation macro-F1 still climbing at epoch 3 in early
  runs). Five epochs let the model settle without overfitting (val loss flattened rather
  than rising). Learning rate kept at the standard `2e-5` (stable, no divergence) and
  batch size at `16`. All three are recorded in `evaluation_results.json`.

---

## 5. Baseline

Zero-shot **Groq `llama-3.3-70b-versatile`** on the **same locked test set**, no
task-specific training. The prompt embeds the three label definitions verbatim and
instructs the model to output only the label name (full text in
[takemeter_pipeline.py](takemeter_pipeline.py), `GROQ_PROMPT`). Temperature 0 for
determinism. Responses are parsed by substring match; unparsed responses are counted and
reported.

---

## 6. Evaluation report

> Test set = 32 examples (15% of 211, stratified). The committed `confusion_matrix.png`
> is a supplementary copy of the text matrix below. Raw numbers in `evaluation_results.json`.

### Overall accuracy
| model | accuracy |
|---|---|
| Fine-tuned DistilBERT | **0.938** |
| Groq llama-3.3-70b zero-shot | **1.000** |

**The baseline beat the fine-tuned model** (by 2 of 32 examples). This is reported
honestly rather than hidden — see the interpretation below the failure analysis. I
verified it is **not** train/test leakage (overlap between the splits is exactly 0 — re-run
the check in [takemeter_pipeline.py](takemeter_pipeline.py)) and **not** class imbalance
(no class above 38%).

### Per-class metrics — fine-tuned DistilBERT
| label | precision | recall | f1 | support |
|---|---|---|---|---|
| analysis | 0.83 | 1.00 | 0.91 | 10 |
| hot_take | 1.00 | 0.80 | 0.89 | 10 |
| reaction | 1.00 | 1.00 | 1.00 | 12 |

### Per-class metrics — Groq llama-3.3-70b baseline
| label | precision | recall | f1 | support |
|---|---|---|---|---|
| analysis | 1.00 | 1.00 | 1.00 | 10 |
| hot_take | 1.00 | 1.00 | 1.00 | 10 |
| reaction | 1.00 | 1.00 | 1.00 | 12 |

(0 unparseable baseline responses.)

### Confusion matrix — fine-tuned (rows = true, cols = predicted)
| true \ pred | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 10 | 0 | 0 |
| **hot_take** | 2 | 8 | 0 |
| **reaction** | 0 | 0 | 12 |

Every error is in a single cell: **true `hot_take` → predicted `analysis`** (2 cases).
`reaction` is perfect and never confused with anything — exactly as predicted in
planning.md, because it has the most distinctive surface signature (emotion, brevity, no
tactical vocabulary). The model's *only* weakness is the `analysis`↔`hot_take` boundary,
and it errs in one direction: it mistakes confident-sounding takes for analysis.

### Three wrong predictions, analyzed

The fine-tuned model made only **2** outright errors, so I analyze both in depth and add a
third **near-miss** — a correct prediction made with very low confidence at the same
boundary, which reveals the same weakness.

1. **true `hot_take` → predicted `analysis`** (conf 0.53):
   *"Five substitutes ruined the game. It completely removes the fatigue advantage and makes momentum swings meaningless."*
   This *sounds* like reasoning — it has a cause→effect structure ("removes the fatigue
   advantage", "makes momentum swings meaningless") — but cites no specific, verifiable
   evidence. By my decision rule it's a `hot_take`: the conclusion is asserted, not argued
   from data. The model latched onto the explanatory **sentence structure** and read it as
   analysis. **Boundary problem, not a labeling problem** — I labeled it consistently; the
   model simply can't tell genuine evidence from analytical-sounding phrasing.

2. **true `hot_take` → predicted `analysis`** (conf 0.45):
   *"Tactical flexibility is overrated. The best teams in history won by being rigid and excellent at one system."*
   A classic contrarian assertion ("X is overrated") with a sweeping historical claim used
   as decoration, not evidence. The phrase "the best teams in history" mimics the
   historical-comparison cue that legitimately signals `analysis`, so the model
   over-fires. Low confidence (0.45) shows it was genuinely unsure.

3. **NEAR-MISS — true `hot_take` → predicted `hot_take`, but conf only 0.45**:
   *"Individual quality always beats tactics. Barcelona proved that for a decade."*
   Correct, but barely — the "Barcelona proved that" clause is a vague evidence-gesture
   that nearly tipped it to `analysis`. Same boundary, same near-failure.

**Why this boundary is hard:** a one-stat/one-claim hot take and a real analysis share
almost all surface tokens (causal connectives, historical references, tactical nouns). The
true distinction — *does the evidence do argumentative work, or is it decorative?* — is
semantic, and bag-of-token features can't see it. **What would fix it:** more `hot_take`
training examples that contain analytical-sounding structure *without* real evidence, so
the model learns that explanatory phrasing alone isn't enough.

### Sample classifications
For the `analysis` row below: the model is right and reasonable — the post names a specific
structural mechanism ("optimized for individual moments rather than…"), which is the exact
tactical-reasoning cue the `analysis` label is meant to capture.

| predicted | confidence | text |
|---|---|---|
| hot_take | 0.45 | Individual quality always beats tactics. Barcelona proved that for a decade. |
| reaction | 0.65 | My grandfather watched this club for 60 years and never saw them win the title. Last night… |
| reaction | 0.53 | That was the worst refereeing performance I've ever witnessed in 30 years of watching football… |
| analysis | 0.60 | PSG's fundamental problem is that they've built a team optimized for individual moments rather than… |
| reaction | 0.64 | New signing just posted his first photo in the kit. I genuinely cannot wait for next season… |

---

## 7. Reflection — what the model learned vs. what I intended

I intended the model to learn the distinction **"does this post reason from evidence?"** —
a semantic, almost epistemic property. What the fine-tuned DistilBERT actually learned from
147 examples is closer to a **surface-feature classifier**, and the confusion matrix
confirms it precisely:

- `reaction` (perfect: precision/recall/F1 = 1.00) has a distinctive surface signature —
  emotion, brevity, no tactical vocabulary — so the model nails it. It learned this class
  fully because the surface features and the intended meaning coincide.
- The entire error budget falls on `hot_take` → `analysis` (both errors, recall 0.80 for
  `hot_take`). This is exactly the gap I predicted before running: a one-claim hot take and
  a real analysis share nearly all surface tokens (causal connectives, historical
  references, tactical nouns). The model learned to fire `analysis` on **analytical-sounding
  phrasing**, not on the presence of genuine, work-doing evidence. It overfit to the *form*
  of reasoning and missed the *substance* — which is precisely the distinction my labels
  were built around.

So the gap between intended and learned behavior is sharp and one-directional: the model
captured "looks like analysis" but not "actually reasons from evidence."

### Did it hit the success criteria from planning.md?
- ✅ Overall accuracy ≥ 65% — **0.938**.
- ✅ No per-class F1 below 0.50 — **lowest is 0.89**.
- ❌ Fine-tuned must beat the Groq baseline by ≥5 pp — **it did not** (93.8% vs 100%).

The third miss is the honest headline. My planning.md anticipated this exact outcome and
its meaning: *"If the fine-tuned model fails to beat the Groq baseline, that is a signal the
labels are too easy for a general LLM."* That is what happened. The labels are precise and
well-separated enough that a 70B model with the definitions in its prompt classifies a
32-example test set flawlessly. Fine-tuning a small model on 147 examples produces a strong
classifier (93.8%) but cannot exceed a definition-following frontier model on a task this
clearly specified. The takeaway isn't that fine-tuning failed — it's that for a
crisply-defined, low-volume classification task, a well-prompted large model is a very hard
baseline to beat, and the value of the fine-tuned model is cost/latency/offline use, not
raw accuracy. (A larger, harder-to-label test set would likely separate the two models
more — 2 examples is within noise.)

---

## 8. Spec reflection

**One way the spec helped:** the spec's insistence on writing label *decision rules*
(Milestone 1) before annotating forced me to resolve the one-stat-hot-take ambiguity up
front. That single rule — "evidence must do argumentative work" — made annotation
consistent and gave me a concrete hypothesis to test in the confusion matrix.

**One way the implementation diverged:** the spec routes everything through the starter
Colab notebook (Sections 1–6). I consolidated the whole pipeline into one reproducible
script (`takemeter_pipeline.py`) that runs the split, fine-tune, baseline, metrics, and
report generation end to end. This made the run reproducible from the command line and
let the deployed-interface stretch feature load the same saved model — at the cost of not
matching the notebook's section-by-section structure.

---

## 9. AI usage

1. **Label stress-testing (before annotation).** I gave Claude the three label
   definitions and edge-case rules and asked it to generate boundary posts between
   `analysis` and `hot_take`. Several stat-decorated takes it produced were ones I
   couldn't classify cleanly, which is what prompted the "evidence must do argumentative
   work" rule. I kept the rule; I discarded the generated posts (synthetic, not real
   community data).
2. **Annotation assistance.** I used an LLM to pre-label batches of examples against the
   verbatim definitions, then **reviewed and corrected every one** (corrected labels are
   visible in the `notes` column of [soccer_dataset.csv](soccer_dataset.csv), e.g.
   "pre-labeled reviewed — borderline…"). No label was accepted without a read.
3. **Failure analysis.** After running the pipeline I used an AI tool to examine the wrong
   predictions and it surfaced the pattern that both errors are `hot_take`→`analysis` and
   both errored posts contain causal/explanatory phrasing without specific evidence. I
   verified this directly against the confusion matrix and by re-reading the two posts, and
   confirmed it matches the boundary I flagged in planning.md before training. I discarded a
   suggested "short-post" pattern — it didn't hold, since the errored posts are mid-length
   and the shortest posts (reactions) were all classified correctly.

---

## 10. Repo contents

| file | what it is |
|---|---|
| [planning.md](planning.md) | design doc: labels, edge-case rules, metrics, success criteria, AI plan |
| [soccer_dataset.csv](soccer_dataset.csv) | 211 labeled examples (`text`, `label`, `notes`) |
| [takemeter_pipeline.py](takemeter_pipeline.py) | end-to-end: split → fine-tune → baseline → metrics → reports |
| [app.py](app.py) | deployed interface (Gradio UI + CLI) — stretch feature |
| `evaluation_results.json` | produced by the pipeline — commit after running |
| `confusion_matrix.png` | produced by the pipeline — commit after running |
| `eval_report.md` | produced by the pipeline — paste its tables into §6 |

### Running the interface (stretch feature)
After `python takemeter_pipeline.py` has saved `./takemeter-model`:
```bash
python app.py                       # launches Gradio web UI
python app.py "Haaland is a fraud"  # CLI: prints label + confidence
```
