"""Benchmark script for Udhaar Voice parser and ASR engines.

Writes docs/benchmark.csv with exact columns:
  engine, set, n_sentences, intent_acc, name_acc, amount_acc, avg_latency_ms
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.engine.aliases import phonetic_norm  # noqa: E402
from app.engine.parser import parse_utterance  # noqa: E402


def _score_rows(rows: list[dict[str, str]], engine_name: str, set_name: str) -> dict[str, object]:
    total = 0
    intent_ok = 0
    name_ok = 0
    name_total = 0
    amount_ok = 0
    amount_total = 0
    latencies_ms: list[float] = []

    for row in rows:
        transcript = row.get("transcript", "")
        t0 = time.perf_counter()
        parsed = parse_utterance(transcript)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        total += 1
        latencies_ms.append(dt_ms)

        exp_intent = None if row.get("expected_intent") in ("none", "", None) else row.get("expected_intent")
        exp_name = (row.get("expected_name") or "").strip()
        exp_amt = float(row.get("expected_amount") or 0)

        if parsed["intent"] == exp_intent:
            intent_ok += 1

        if exp_name:
            name_total += 1
            pred_name = parsed["name"] or ""
            if phonetic_norm(pred_name) == phonetic_norm(exp_name) or (
                phonetic_norm(exp_name).startswith(phonetic_norm(pred_name)) and bool(pred_name)
            ):
                name_ok += 1

        if exp_amt > 0:
            amount_total += 1
            if parsed["amount"] == exp_amt:
                amount_ok += 1

    return {
        "engine": engine_name,
        "set": set_name,
        "n_sentences": total,
        "intent_acc": round(intent_ok / total, 4) if total else 0.0,
        "name_acc": round(name_ok / name_total, 4) if name_total else 0.0,
        "amount_acc": round(amount_ok / amount_total, 4) if amount_total else 0.0,
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
    }


def run_benchmark(sentences_csv: Path, heldout_csv: Path, out_path: Path) -> list[dict[str, object]]:
    """Run benchmark on sentences.csv and (if >=20 rows filled) heldout.csv."""
    with sentences_csv.open(encoding="utf-8") as f:
        s_rows = list(csv.DictReader(f))

    results: list[dict[str, object]] = [_score_rows(s_rows, "rules", "sentences")]

    if heldout_csv.exists():
        with heldout_csv.open(encoding="utf-8") as f:
            h_rows = [r for r in csv.DictReader(f) if (r.get("transcript") or "").strip()]
        if len(h_rows) >= 20:
            results.append(_score_rows(h_rows, "rules", "heldout"))
        else:
            print(f"[benchmark] heldout.csv has {len(h_rows)} filled rows (<20); skipping heldout row.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "engine",
        "set",
        "n_sentences",
        "intent_acc",
        "name_acc",
        "amount_acc",
        "avg_latency_ms",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Udhaar Voice benchmark.")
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
