# TakeMeter — Planning Document
**Community:** r/soccer  
**Task:** Classify posts on a 3-label tactical/emotional spectrum  
**Author:** LaxmiPrasanna Ravikanti

---

## 1. Community

I chose **r/soccer**, the largest general-purpose soccer community on Reddit (~3M members). The community covers all leagues, tournaments, and national teams, and generates a high volume of text-based discussion — match threads, transfer speculation, tactical debates, and hot takes after big results.

r/soccer is a strong fit for a classification task because discourse quality varies enormously and predictably. In a single thread you might find a statistically rigorous breakdown of a team's pressing shape, a bold contrarian opinion with no supporting reasoning, and a pure emotional outburst after a controversial call — all sitting next to each other. These aren't random variations; they reflect genuinely different modes of participation that regulars in the community recognize and respond to differently. That variance, and the community's shared implicit norms around what constitutes a "proper" take, makes the classification problem both tractable and meaningful.

---

## 2. Labels

### `analysis`
**Definition:** A post that makes a structured argument supported by specific, verifiable evidence — statistics, tactical observations, historical comparisons, or references to formations and player roles. The post reasons *toward* a conclusion rather than merely stating one.

**Example 1:**  
> "City's high line has been exposed twice this season when opponents play a quick ball in behind to a runner from deep. Against mid-table sides it's fine, but against Madrid or Bayern it becomes a liability — both sides averaged 4.3 runs in behind per 90 in their last CL campaigns."

**Example 2:**  
> "Mbappe's xG this CL campaign sits at 4.2 on 6.1 xA — he's contributing more as a creator than a finisher right now, which tracks with how Ancelotti is deploying him in a deeper, link-up role rather than as a pure striker."

---

### `hot_take`
**Definition:** A bold, confident opinion stated without meaningful supporting evidence. The post asserts a strong or provocative claim — often contrarian — but relies on conviction rather than reasoning. The claim may or may not be true; the distinguishing feature is that the post does not argue for it.

**Example 1:**  
> "Haaland is a fraud in big games. Always has been, always will be."

**Example 2:**  
> "The Premier League is genuinely the worst top division tactically. Serie A clubs would finish top 4 in England every year if you swapped them."

---

### `reaction`
**Definition:** An immediate emotional response to a specific event — a match result, a goal, a transfer announcement, a referee decision. Little to no argument is present. The post expresses a feeling in the moment rather than making a broader claim about soccer.

**Example 1:**  
> "THAT GOAL. I cannot believe what I just watched. My heart is still racing."

**Example 2:**  
> "Absolutely robbed. That was a clear penalty and VAR just ignored it. I'm done with this league."

---

## 3. Hard Edge Cases

### The one-stat hot take
**Problem post:**  
> "Ronaldo is finished at the top level — he's scored 3 goals in his last 15 UCL knockout appearances."

This could be `hot_take` (bold, accusatory claim about a player) or `analysis` (cites a specific stat with a round number).

**Decision rule:** If the evidence *supports the reasoning* — if removing it would weaken the argument — label it `analysis`. If the stat is ornamental, cherry-picked to decorate a conclusion already reached, label it `hot_take`. The Ronaldo example above is `hot_take`: the conclusion is stated first, the stat exists to sound credible rather than to reason toward anything. A genuine analysis post would then compare that rate to his overall record, contextualize it against field size reduction in knockouts, or explore why the decline happened.

### The emotional post that happens to make a claim
**Problem post:**  
> "Disgusting refereeing. This is why nobody respects English refs — they never call fouls in the box."

This looks like `hot_take` (makes a general claim about English refs) but the framing is entirely emotional and tied to a match moment, with no reasoning.

**Decision rule:** If the general claim is clearly incidental — a venting mechanism, not an argument being made — label it `reaction`. If the post leads with the general claim and uses the match as supporting evidence, label it `hot_take`.

### Short posts with implicit evidence
**Problem post:**  
> "Rodri's absence is why City has struggled. His numbers since the injury speak for themselves."

The phrase "his numbers speak for themselves" gestures at evidence without providing it.

**Decision rule:** Vague references to evidence ("the stats show," "look at the numbers") without citing specific figures do **not** qualify as `analysis`. Label these `hot_take`.

---

## 4. Data Collection Plan

**Source:** r/soccer — top posts and comment threads from the past 3–6 months, pulled manually from the subreddit. Focus on: post-match discussion threads (high reaction/hot_take density), tactical breakdown posts (high analysis density), and transfer news threads (mixed).

**Target distribution:**  
- `analysis`: ~70 examples  
- `hot_take`: ~80 examples  
- `reaction`: ~70 examples  

Total: ~220 examples (buffer for any that get discarded as too ambiguous).

**If a label is underrepresented after 150 examples:** Seek out posts from that category specifically. For `analysis`, look in weekly tactical breakdown threads or posts with high upvote-to-comment ratios. For `reaction`, look in match threads posted within 2 hours of final whistle.

**Format:** Single CSV file with columns: `text`, `label`, `notes`. The notebook handles the 70/15/15 train/validation/test split automatically.

---

## 5. Evaluation Metrics

**Primary metric:** Per-class F1 score for all three labels.

Accuracy alone is insufficient here because the task is 3-class and the classes may not be perfectly balanced. A model that learns to predict `hot_take` 90% of the time could achieve decent accuracy while being useless. F1 is the right metric because it penalizes both precision failures (predicting the wrong label confidently) and recall failures (missing examples of a class).

**Secondary metrics:**  
- Confusion matrix: to identify which label pairs the model confuses most, and in which direction  
- Per-class precision and recall separately: to diagnose whether the model is over-predicting or under-predicting each class  
- Overall accuracy: for the baseline comparison (Groq zero-shot vs. fine-tuned DistilBERT)

**Why these for this task specifically:**  
The `analysis` vs. `hot_take` boundary is the hardest in the taxonomy. I expect the model to confuse these two most often, and I need the confusion matrix to confirm this directionally — is it calling analyses hot_takes, or vice versa? That distinction matters for how you'd fix the model.

---

## 6. Definition of Success

**Minimum bar for "useful":**  
- Overall accuracy ≥ 65% on the test set  
- No per-class F1 below 0.50 (the model must be doing something meaningful for every label, not just majority-class prediction)  
- Fine-tuned model must outperform zero-shot Groq baseline by at least 5 percentage points on overall accuracy

**"Good enough for deployment" bar:**  
- Overall accuracy ≥ 75%  
- All per-class F1 ≥ 0.65  
- The confusion matrix shows no single off-diagonal cell dominating (no pair of labels confused more than 30% of the time)

If the fine-tuned model fails to beat the Groq baseline, that is a signal the labels are too easy for a general LLM, the training data is too noisy, or the fine-tuning setup has a bug — not a passing result.

---

## 7. AI Tool Plan

### Label stress-testing
Before annotating 200 examples, I will give Claude my three label definitions and the edge case rules above and ask it to generate 10–15 posts that sit at the boundary between `analysis` and `hot_take` (the hardest pair). If it produces posts I can't cleanly classify using my decision rules, I'll tighten the rules before committing to annotation. This is the highest-value use of AI assistance in this project.

### Annotation assistance
I will use an LLM (Claude or Groq) to pre-label batches of 30–40 examples at a time, providing the label definitions verbatim. I will review and correct every pre-assigned label — no skimming. All pre-labeled examples will be marked in the `notes` column of the CSV (value: `"pre-labeled, reviewed"`). This will be disclosed in the README AI usage section.

### Failure analysis
After fine-tuning, I will paste the list of wrong predictions into Claude and ask it to identify common themes: shared post length, sarcasm, a specific confused label pair, missing context. I'll verify every pattern it identifies by re-reading the examples myself before including it in the evaluation report. Patterns I can't verify will be discarded.

---

## Stretch Features (Planned)

- [x] **Deployed interface** — built as `app.py` (Gradio web UI + CLI fallback). Loads the fine-tuned model from `./takemeter-model` and returns label + per-class confidence. Run instructions in the README.
- [x] **Error pattern analysis** — done in README §6: all errors are a single directional confusion (`hot_take`→`analysis`); the systematic pattern is that the model fires `analysis` on analytical-sounding phrasing rather than on genuine evidence.

---

*Last updated: After fine-tuning and evaluation. Fine-tuned accuracy 93.8%; Groq baseline 100% on the 32-example test set — see README §6–7 for the interpretation.*
