"""
TakeMeter interface (stretch feature: deployed interface).

Loads the fine-tuned model saved by takemeter_pipeline.py and classifies a post,
showing the predicted label and confidence. Run after the pipeline has produced
./takemeter-model.

    pip install -r requirements.txt
    python app.py            # launches a local Gradio web UI

CLI fallback (no Gradio):
    python app.py "your post text here"
"""

import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "takemeter-model"

_tok = AutoTokenizer.from_pretrained(MODEL_DIR)
_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
_model.eval()
_id2label = _model.config.id2label


def classify(text):
    enc = _tok(text, truncation=True, padding=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(_model(**enc).logits, dim=-1)[0].numpy()
    idx = int(np.argmax(probs))
    label = _id2label[idx]
    confidences = {_id2label[i]: float(probs[i]) for i in range(len(probs))}
    return label, confidences


def main():
    if len(sys.argv) > 1:  # CLI mode
        label, conf = classify(" ".join(sys.argv[1:]))
        print(f"Label: {label}  (confidence {conf[label]:.2f})")
        print("All:", {k: round(v, 3) for k, v in conf.items()})
        return

    import gradio as gr

    def ui(text):
        label, conf = classify(text)
        return label, conf

    gr.Interface(
        fn=ui,
        inputs=gr.Textbox(lines=4, label="Paste an r/soccer post or comment"),
        outputs=[gr.Label(label="Predicted label"), gr.Label(label="Confidence per class")],
        title="TakeMeter — r/soccer discourse classifier",
        description="analysis · hot_take · reaction",
    ).launch()


if __name__ == "__main__":
    main()
