"""Four-way benchmark script for Udhaar Voice:
  1) rules
  2) rules+ngram
  3) rules+ngram+indicbert
  4) rules+ngram+indicbert+llm (writes "not run" if LLM_API_KEY is unset)

Writes docs/benchmark.csv with exact columns:
  config, set, n, intent_acc, name_acc, amount_acc, avg_latency_ms
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.engine import indicbert, llm_repair, nlp_classifier  # noqa: E402
from app.engine.aliases import phonetic_norm  # noqa: E402
from app.engine.parser import detect_intents, extract_amount, extract_name, normalize_text, parse_utterance  # noqa: E402


def _parse_rules_only(text: str) -> dict:
    """Run keyword rules only (bypassing NLP classifier and IndicBERT)."""
    norm = normalize_text(text)
    if not norm:
        return {"intent": None, "name": None, "amount": None}
    intents = detect_intents(norm)
    primary = intents[0] if intents else None
    amount, _, num_tokens = extract_amount(norm)
    if "query" in intents and "credit" in intents and amount is not None:
        primary = "credit"
    name = extract_name(norm, num_tokens)
    return {"intent": primary, "name": name, "amount": amount}


def _not_run_row(config_name: str, set_name: str) -> dict[str, object]:
    return {
        "config": config_name,
        "set": set_name,
        "n": "not run",
        "intent_acc": "not run",
        "name_acc": "not run",
        "amount_acc": "not run",
        "avg_latency_ms": "not run",
    }


def _score_config(rows: list[dict[str, str]], config_name: str, set_name: str) -> dict[str, object]:
    if config_name == "rules+ngram+indicbert+llm" and not os.getenv("LLM_API_KEY", "").strip():
        return _not_run_row(config_name, set_name)
    if config_name == "rules+ngram+indicbert" and not indicbert.is_available():
        return _not_run_row(config_name, set_name)

    total = 0
    intent_ok = 0
    name_ok = 0
    name_total = 0
    amount_ok = 0
    amount_total = 0
    latencies_ms: list[float] = []
    errors: Counter[str] = Counter()

    prev_backend = os.environ.get("NLP_BACKEND")
    try:
        if config_name == "rules+ngram":
            os.environ["NLP_BACKEND"] = "ngram"
            nlp_classifier.get_classifier()
        elif config_name in ("rules+ngram+indicbert", "rules+ngram+indicbert+llm"):
            os.environ["NLP_BACKEND"] = "auto"
            nlp_classifier.get_classifier()

        for row in rows:
            transcript = (row.get("transcript") or "").strip()
            if not transcript:
                continue
            t0 = time.perf_counter()
            if config_name == "rules":
                parsed = _parse_rules_only(transcript)
            elif config_name in ("rules+ngram", "rules+ngram+indicbert"):
                parsed = parse_utterance(transcript)
            else:
                parsed = parse_utterance(transcript)
                if parsed["intent"] is None and transcript:
                    repaired = llm_repair.repair_utterance(
                        transcript, ["Murugan S", "Murugan K", "Selvi", "Karthik", "Lakshmi"]
                    )
                    if repaired:
                        parsed["intent"] = repaired["intent"]
                        if repaired.get("name"):
                            parsed["name"] = repaired["name"]
                        if repaired.get("amount") is not None:
                            parsed["amount"] = repaired["amount"]
            dt_ms = (time.perf_counter() - t0) * 1000.0

            total += 1
            latencies_ms.append(dt_ms)

            exp_intent = None if row.get("expected_intent") in ("none", "", None) else row.get("expected_intent")
            exp_name = (row.get("expected_name") or "").strip()
            exp_amt = float(row.get("expected_amount") or 0)

            if parsed["intent"] == exp_intent:
                intent_ok += 1
            else:
                errors[f"intent: exp={exp_intent} got={parsed['intent']} ({transcript[:35]})"] += 1

            if exp_name:
                name_total += 1
                pred_name = parsed["name"] or ""
                if phonetic_norm(pred_name) == phonetic_norm(exp_name) or (
                    phonetic_norm(exp_name).startswith(phonetic_norm(pred_name)) and bool(pred_name)
                ):
                    name_ok += 1
                else:
                    errors[f"name: exp={exp_name} got={pred_name} ({transcript[:35]})"] += 1

            if exp_amt > 0:
                amount_total += 1
                if parsed["amount"] == exp_amt:
                    amount_ok += 1
                else:
                    errors[f"amount: exp={exp_amt} got={parsed['amount']} ({transcript[:35]})"] += 1
    finally:
        if prev_backend is None:
            os.environ.pop("NLP_BACKEND", None)
        else:
            os.environ["NLP_BACKEND"] = prev_backend

    if errors:
        print(f"Top errors for {config_name} [{set_name}]:")
        for err, cnt in errors.most_common(10):
            print(f"  x{cnt}: {err}")
    else:
        print(f"Top errors for {config_name} [{set_name}]: none (0 errors)")

    return {
        "config": config_name,
        "set": set_name,
        "n": total,
        "intent_acc": round(intent_ok / total, 4) if total else 0.0,
        "name_acc": round(name_ok / name_total, 4) if name_total else 0.0,
        "amount_acc": round(amount_ok / amount_total, 4) if amount_total else 0.0,
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
    }


def run_benchmark(sentences_csv: Path, heldout_csv: Path, out_path: Path) -> list[dict[str, object]]:
    """Run four-way benchmark on sentences.csv and (if >=20 rows filled) heldout.csv."""
    with sentences_csv.open(encoding="utf-8") as f:
        s_rows = [r for r in csv.DictReader(f) if (r.get("transcript") or "").strip()]

    configs = ("rules", "rules+ngram", "rules+ngram+indicbert", "rules+ngram+indicbert+llm")
    results: list[dict[str, object]] = []
    for cfg in configs:
        results.append(_score_config(s_rows, cfg, "sentences (written alongside the rules, not an accuracy estimate)"))

    if heldout_csv.exists():
        with heldout_csv.open(encoding="utf-8") as f:
            all_h_rows = list(csv.DictReader(f))
        h_rows = [r for r in all_h_rows if (r.get("transcript") or "").strip()]
        if len(h_rows) >= 20:
            for cfg in configs:
                results.append(_score_config(h_rows, cfg, "heldout"))
        else:
            print(
                f"Held-out set incomplete: {len(h_rows)} of {len(all_h_rows)} filled. "
                "Fill it with sentences written by other people, then rerun."
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["config", "set", "n", "intent_acc", "name_acc", "amount_acc", "avg_latency_ms"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Udhaar Voice four-way benchmark.")
    parser.add_argument("--mode", choices=["transcript", "audio", "all"], default="all")
    args = parser.parse_args()

    tests_dir = Path(__file__).resolve().parent
    summary = run_benchmark(
        tests_dir / "sentences.csv",
        tests_dir / "heldout.csv",
        ROOT_DIR / "docs" / "benchmark.csv",
    )
    for row in summary:
        print("Benchmark:", row)
