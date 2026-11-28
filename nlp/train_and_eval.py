"""Optional NLP classifier training & held-out evaluation (behind `nlp` profile).

Generates synthetic training sentences from app/engine/lexicon/ (kept strictly
separate from all test files), fine-tunes a small multilingual classifier,
reads the base model licence from its HuggingFace model card at runtime,
reports model size on disk, and evaluates ONLY on app/tests/heldout.csv.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEXICON_DIR = ROOT / "app" / "engine" / "lexicon"
HELDOUT_CSV = ROOT / "app" / "tests" / "heldout.csv"
MODEL_OUT = Path(os.getenv("NLP_OUT_DIR", "/data/nlp_model"))
BASE_MODEL = os.getenv("NLP_MODEL", "distilbert/distilbert-base-multilingual-cased")


def read_runtime_license(repo_id: str) -> str:
    """Read model licence from HuggingFace model card at runtime (never hard-coded)."""
    try:
        url = f"https://huggingface.co/api/models/{repo_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "udhaar-voice-nlp/0.2"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            lic = (data.get("cardData") or {}).get("license")
            if isinstance(lic, list):
                lic = ", ".join(str(x) for x in lic)
            if lic:
                return f"{lic} (from HuggingFace model card)"
    except Exception as exc:
        return f"unknown (model card fetch failed: {exc})"
    return "unknown (not specified in model card)"


def generate_synthetic_training_data() -> list[tuple[str, str]]:
    """Generate synthetic training samples from lexicon files only."""
    kw = json.loads((LEXICON_DIR / "keywords.json").read_text(encoding="utf-8"))
    nums = json.loads((LEXICON_DIR / "numbers_ta.json").read_text(encoding="utf-8"))
    names = ["Aravind", "Deepa", "Suresh", "Meena", "Raja", "Priya"]
    amounts = ["50", "150", "300", *list(nums["hundreds"].keys())[:4]]

    samples: list[tuple[str, str]] = []
    for intent, phrases in kw["intents"].items():
        for phrase in phrases:
            for name in names[:3]:
                if intent in ("credit", "payment"):
                    for amt in amounts[:3]:
                        samples.append((f"{name} {amt} {phrase}", intent))
                else:
                    samples.append((f"{name} {phrase}", intent))
                    samples.append((f"{phrase}", intent))
    return samples


def main() -> None:
    print(f"[nlp] Base model: {BASE_MODEL}")
    print(f"[nlp] Runtime licence: {read_runtime_license(BASE_MODEL)}")

    if not HELDOUT_CSV.exists():
        print("[nlp] heldout.csv not found — exiting.")
        sys.exit(1)

    with HELDOUT_CSV.open(encoding="utf-8") as f:
        heldout = [r for r in csv.DictReader(f) if (r.get("transcript") or "").strip()]

    if len(heldout) < 20:
        print(
            f"[nlp] heldout.csv has {len(heldout)} filled rows (<20). "
            "Fill >=20 human held-out rows before evaluating NLP vs rules."
        )
        sys.exit(1)

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
    import torch

    train_data = generate_synthetic_training_data()
    labels = sorted({lbl for _, lbl in train_data})
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(labels), id2label=id2label, label2id=label2id
    )

    class _DS(torch.utils.data.Dataset):
        def __init__(self, pairs: list[tuple[str, str]]) -> None:
            self.enc = tokenizer([t for t, _ in pairs], truncation=True, padding=True, max_length=64)
            self.lbls = [label2id[y] for _, y in pairs]

        def __len__(self) -> int:
            return len(self.lbls)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.lbls[idx])
            return item

    args = TrainingArguments(
        output_dir=str(MODEL_OUT / "ckpt"),
        num_train_epochs=2,
        per_device_train_batch_size=16,
        logging_steps=20,
        save_strategy="no",
    )
    trainer = Trainer(model=model, args=args, train_dataset=_DS(train_data))
    trainer.train()

    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_OUT)
    tokenizer.save_pretrained(MODEL_OUT)
    size_mb = sum(p.stat().st_size for p in MODEL_OUT.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[nlp] Saved model size on disk: {size_mb:.1f} MB")

    # Compare against rules on heldout.csv
    sys.path.insert(0, str(ROOT))
    from app.engine.parser import parse_utterance

    rules_ok = 0
    nlp_ok = 0
    for row in heldout:
        exp = row["expected_intent"].strip()
        if parse_utterance(row["transcript"])["intent"] == exp:
            rules_ok += 1
        inputs = tokenizer(row["transcript"], return_tensors="pt", truncation=True, max_length=64)
        with torch.no_grad():
            pred_id = int(model(**inputs).logits.argmax(dim=-1).item())
        if id2label[pred_id] == exp:
            nlp_ok += 1

    rules_acc = rules_ok / len(heldout)
    nlp_acc = nlp_ok / len(heldout)
    print(f"[nlp] Held-out intent_acc: rules={rules_acc:.3f} vs nlp={nlp_acc:.3f}")
    if nlp_acc <= rules_acc:
        print("[nlp] NLP did NOT beat rules on held-out set — keeping rules enabled and NLP disabled.")


if __name__ == "__main__":
    main()
