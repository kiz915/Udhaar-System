"""Fine-tune ai4bharat/IndicBERTv2-MLM-only for 6-intent Udhaar Voice classification.

Designed for:
  - Local NVIDIA RTX 3050A (4 GB VRAM): fp16, max_length=64, batch_size=4, grad_accum=4
  - Google Colab T4 GPU (recommended for faster runs)
  - CPU fallback if CUDA is unavailable

Saves checkpoint, label_map.json, and eval_report.json to --output-dir.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "nlp" / "dataset_udhaar.jsonl"
DEFAULT_OUTPUT = ROOT / "models" / "indicbert-udhaar"
BASE_MODEL = "ai4bharat/IndicBERTv2-MLM-only"
LABELS = ["CREDIT", "PAYMENT", "BALANCE_QUERY", "REMINDER", "CUSTOMER_QUERY", "OTHER"]


def _check_no_leakage(train_texts: set[str]) -> None:
    """Abort if any training text appears in sentences.csv or heldout.csv."""
    for fname in ("app/tests/sentences.csv", "app/tests/heldout.csv"):
        p = ROOT / fname
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                t = (row.get("transcript") or "").strip().lower()
                if t and t in train_texts:
                    raise RuntimeError(f"Data leakage detected: {t!r} appears in {fname}")


def load_jsonl_dataset(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("text") and obj.get("intent") in LABELS:
                row = {"text": str(obj["text"]).strip(), "intent": str(obj["intent"]).strip()}
                for key in ("speaker", "template", "split"):
                    if key in obj:
                        row[key] = str(obj[key] or "").strip()
                rows.append(row)
    return rows


def stratified_split(
    rows: list[dict[str, str]], seed: int = 42
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Deterministic 80/10/10 stratified train/val/test split."""
    if any(any(k in row for k in ("speaker", "template", "split")) for row in rows):
        partitions = {"train": [], "val": [], "test": []}
        membership = {}
        for row in rows:
            split = row.get("split")
            if split not in partitions or not row.get("speaker") or not row.get("template"):
                raise ValueError("Each spoken example requires speaker, template and split (train/val/test)")
            for key in ("speaker", "template"):
                group = (key, row[key].casefold())
                if membership.setdefault(group, split) != split:
                    raise ValueError(f"{key} {row[key]!r} appears in multiple splits")
            partitions[split].append(row)
        if not all(partitions.values()):
            raise ValueError("Provide examples for all three splits")
        return partitions["train"], partitions["val"], partitions["test"]
    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, str]]] = {lbl: [] for lbl in LABELS}
    for r in rows:
        by_label[r["intent"]].append(r)

    train, val, test = [], [], []
    for lbl in LABELS:
        items = by_label[lbl][:]
        rng.shuffle(items)
        n = len(items)
        n_val = max(1, int(0.1 * n)) if n >= 5 else 0
        n_test = max(1, int(0.1 * n)) if n >= 5 else 0
        val.extend(items[:n_val])
        test.extend(items[n_val : n_val + n_test])
        train.extend(items[n_val + n_test :])
    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune IndicBERT v2 for Udhaar Voice.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_jsonl_dataset(args.dataset)
    _check_no_leakage({r["text"].lower() for r in rows})
    train_rows, val_rows, test_rows = stratified_split(rows, seed=args.seed)
    print(f"Dataset={len(rows)} | train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")
    from app.engine.indicbert import read_runtime_license

    print(f"[nlp] Base model: {args.base_model} | Licence: {read_runtime_license(args.base_model)}")

    import torch
    from sklearn.metrics import classification_report
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    label2id = {lbl: i for i, lbl in enumerate(LABELS)}
    id2label = {i: lbl for lbl, i in label2id.items()}

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    class _Dataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, str]]) -> None:
            self.enc = tokenizer(
                [x["text"] for x in items],
                truncation=True,
                padding=True,
                max_length=args.max_length,
            )
            self.labels = [label2id[x["intent"]] for x in items]

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    use_fp16 = torch.cuda.is_available()
    import inspect
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    raw_kwargs = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "fp16": use_fp16,
        "save_strategy": "no",
        "seed": args.seed,
        "logging_steps": 10,
        "report_to": "none",
        "eval_strategy": "epoch" if val_rows else "no",
        "evaluation_strategy": "epoch" if val_rows else "no",
    }
    filtered_kwargs = {k: v for k, v in raw_kwargs.items() if k in ta_sig}
    train_args = TrainingArguments(**filtered_kwargs)

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=_Dataset(train_rows),
        eval_dataset=_Dataset(val_rows) if val_rows else None,
    )
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "label_map.json").write_text(
        json.dumps({"label2id": label2id, "id2label": id2label}, indent=2),
        encoding="utf-8",
    )

    if test_rows:
        preds = trainer.predict(_Dataset(test_rows))
        y_pred = preds.predictions.argmax(axis=-1).tolist()
        y_true = [label2id[x["intent"]] for x in test_rows]
        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(LABELS))),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        )
        (args.output_dir / "eval_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print("Test accuracy:", report.get("accuracy"))


if __name__ == "__main__":
    main()
