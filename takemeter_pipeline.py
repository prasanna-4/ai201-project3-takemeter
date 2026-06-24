"""
TakeMeter — full pipeline in one script.

Runs everything Milestones 4–5 need and produces every artifact the README/eval
report requires:
  - fine-tunes distilbert-base-uncased on soccer_dataset.csv (stratified 70/15/15)
  - evaluates the fine-tuned model on the locked test set
  - runs the Groq llama-3.3-70b-versatile zero-shot baseline on the SAME test set
  - writes:  evaluation_results.json, confusion_matrix.png, eval_report.md
  - saves the model to ./takemeter-model  (used by app.py for the interface)

Run on Colab (T4 GPU) or locally:
    pip install -r requirements.txt
    export GROQ_API_KEY=...        # or set as Colab secret
    python takemeter_pipeline.py

eval_report.md contains pre-formatted markdown tables (per-class metrics for both
models + the confusion matrix) — paste them straight into README.md.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

CSV_PATH = "soccer_dataset.csv"
LABELS = ["analysis", "hot_take", "reaction"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
MODEL_NAME = "distilbert-base-uncased"
OUT_DIR = "takemeter-model"
SEED = 42

# --- Hyperparameters (documented in README) -------------------------------
EPOCHS = 5            # bumped from default 3: 200 examples is small, more passes help
LEARNING_RATE = 2e-5  # standard DistilBERT fine-tuning LR; stable, no divergence
BATCH_SIZE = 16


# ---------------------------------------------------------------------------
# 1. Load + split (stratified so every split keeps the label balance)
# ---------------------------------------------------------------------------
def load_split():
    df = pd.read_csv(CSV_PATH)
    df = df[df["label"].isin(LABELS)].dropna(subset=["text", "label"]).reset_index(drop=True)
    train, temp = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=SEED
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp["label"], random_state=SEED
    )
    print(f"Splits  train={len(train)}  val={len(val)}  test={len(test)}")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"  {name}: {part['label'].value_counts().to_dict()}")
    return train, val, test


# ---------------------------------------------------------------------------
# 2. Fine-tune DistilBERT
# ---------------------------------------------------------------------------
def fine_tune(train_df, val_df):
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def to_ds(df):
        ds = Dataset.from_dict(
            {"text": df["text"].tolist(), "label": [LABEL2ID[l] for l in df["label"]]}
        )
        return ds.map(
            lambda b: tok(b["text"], truncation=True, padding="max_length", max_length=256),
            batched=True,
        )

    train_ds, val_ds = to_ds(train_df), to_ds(val_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, preds),
                "f1_macro": f1_score(labels, preds, average="macro")}

    args = TrainingArguments(
        output_dir="./_trainer_out",
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=10,
        report_to="none",
        seed=SEED,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=val_ds, compute_metrics=metrics)
    trainer.train()

    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print(f"Saved fine-tuned model to ./{OUT_DIR}")
    return model, tok


def predict_finetuned(model, tok, texts):
    import torch

    model.eval()
    preds, confs = [], []
    with torch.no_grad():
        for t in texts:
            enc = tok(t, truncation=True, padding=True, max_length=256, return_tensors="pt")
            enc = {k: v.to(model.device) for k, v in enc.items()}
            probs = torch.softmax(model(**enc).logits, dim=-1)[0].cpu().numpy()
            idx = int(np.argmax(probs))
            preds.append(ID2LABEL[idx])
            confs.append(float(probs[idx]))
    return preds, confs


# ---------------------------------------------------------------------------
# 3. Groq zero-shot baseline (same test set)
# ---------------------------------------------------------------------------
GROQ_PROMPT = """You are classifying a post from the r/soccer subreddit into exactly one of three labels. Output ONLY the label name, nothing else.

analysis — makes a structured argument backed by specific, verifiable evidence (statistics, tactical observations, historical comparisons, player roles). Reasons toward a conclusion rather than just stating one.
hot_take — a bold, confident opinion stated without meaningful supporting evidence. Asserts a strong/contrarian claim but does not argue for it. Vague gestures at evidence ("the stats show", "his numbers speak for themselves") count as hot_take, not analysis.
reaction — an immediate emotional response to a specific event (result, goal, transfer, referee call). Little to no argument; expresses a feeling in the moment.

Post: {text}

Label:"""


def _get_groq_key():
    """Key from env var GROQ_API_KEY, or from an untracked local file .groq_key.
    Never hardcode the key in this file — it would get committed to GitHub."""
    key = os.environ.get("GROQ_API_KEY")
    if not key and os.path.exists(".groq_key"):
        key = open(".groq_key", encoding="utf-8").read().strip()
    return key


def groq_baseline(texts):
    from groq import Groq

    client = Groq(api_key=_get_groq_key())
    preds = []
    unparsed = 0
    for i, t in enumerate(texts):
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": GROQ_PROMPT.format(text=t)}],
            temperature=0.0,
            max_tokens=8,
        )
        out = resp.choices[0].message.content.strip().lower()
        match = next((l for l in LABELS if l in out), None)
        if match is None:
            unparsed += 1
            match = "hot_take"  # fallback; counted as unparsed for reporting
        preds.append(match)
        if (i + 1) % 10 == 0:
            print(f"  groq {i+1}/{len(texts)}")
    print(f"Groq unparsed responses: {unparsed}/{len(texts)}")
    return preds, unparsed


# ---------------------------------------------------------------------------
# 4. Report
# ---------------------------------------------------------------------------
def per_class_table(y_true, y_pred):
    rep = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    rows = ["| label | precision | recall | f1 | support |", "|---|---|---|---|---|"]
    for l in LABELS:
        m = rep[l]
        rows.append(f"| {l} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1-score']:.2f} | {int(m['support'])} |")
    return "\n".join(rows), rep


def cm_table(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    header = "| true \\ pred | " + " | ".join(LABELS) + " |"
    sep = "|---" * (len(LABELS) + 1) + "|"
    rows = [header, sep]
    for i, l in enumerate(LABELS):
        rows.append(f"| **{l}** | " + " | ".join(str(int(x)) for x in cm[i]) + " |")
    return "\n".join(rows), cm


def save_confusion_png(cm):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Fine-tuned DistilBERT — Confusion Matrix")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=150)
    print("Saved confusion_matrix.png")


def main():
    train_df, val_df, test_df = load_split()
    test_texts = test_df["text"].tolist()
    y_true = test_df["label"].tolist()

    model, tok = fine_tune(train_df, val_df)
    ft_pred, ft_conf = predict_finetuned(model, tok, test_texts)
    ft_acc = accuracy_score(y_true, ft_pred)
    ft_tbl, ft_rep = per_class_table(y_true, ft_pred)
    cm_md, cm = cm_table(y_true, ft_pred)
    save_confusion_png(cm)

    has_groq = bool(_get_groq_key())
    if has_groq:
        bl_pred, unparsed = groq_baseline(test_texts)
        bl_acc = accuracy_score(y_true, bl_pred)
        bl_tbl, bl_rep = per_class_table(y_true, bl_pred)
    else:
        print("\n!! GROQ_API_KEY not set — skipping baseline. Set it and re-run for the comparison.")
        bl_pred, bl_acc, bl_tbl, bl_rep, unparsed = None, None, "(not run)", None, None

    # wrong predictions (for the README error analysis)
    wrong = [
        {"text": t, "true": yt, "pred": yp, "confidence": round(c, 3)}
        for t, yt, yp, c in zip(test_texts, y_true, ft_pred, ft_conf)
        if yt != yp
    ]

    results = {
        "fine_tuned": {"accuracy": ft_acc, "per_class": ft_rep},
        "baseline_groq": {"accuracy": bl_acc, "per_class": bl_rep, "unparsed": unparsed},
        "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
        "wrong_predictions": wrong,
        "hyperparameters": {"epochs": EPOCHS, "learning_rate": LEARNING_RATE,
                            "batch_size": BATCH_SIZE, "base_model": MODEL_NAME},
    }
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved evaluation_results.json")

    # markdown fragment to paste into README
    sample = [
        {"text": t, "pred": p, "conf": round(c, 3)}
        for t, p, c in list(zip(test_texts, ft_pred, ft_conf))[:5]
    ]
    sample_md = "\n".join(
        [f"| {s['pred']} | {s['conf']:.2f} | {s['text'][:90]}… |" for s in sample]
    )
    wrong_md = "\n".join(
        [f"- **true={w['true']} / pred={w['pred']}** (conf {w['confidence']:.2f}): {w['text'][:140]}…"
         for w in wrong[:8]]
    )
    report = f"""# TakeMeter — Auto-generated Eval Report Fragment
(paste the tables you need into README.md)

## Overall accuracy
| model | accuracy |
|---|---|
| Fine-tuned DistilBERT | {ft_acc:.3f} |
| Groq llama-3.3-70b zero-shot | {bl_acc if bl_acc is None else f'{bl_acc:.3f}'} |

## Fine-tuned per-class
{ft_tbl}

## Baseline per-class
{bl_tbl}

## Confusion matrix (fine-tuned, rows=true)
{cm_md}

## Sample classifications (first 5 test posts)
| predicted | confidence | text |
|---|---|---|
{sample_md}

## Wrong predictions (up to 8 — analyze 3+ in README)
{wrong_md}
"""
    with open("eval_report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print("Saved eval_report.md")

    print("\n===== SUMMARY =====")
    print(f"Fine-tuned accuracy: {ft_acc:.3f}")
    if bl_acc is not None:
        print(f"Baseline accuracy:   {bl_acc:.3f}  (delta {ft_acc-bl_acc:+.3f})")
    print(f"Wrong predictions:   {len(wrong)}/{len(y_true)}")


if __name__ == "__main__":
    main()
