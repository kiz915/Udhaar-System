"""Benchmark script for Udhaar Voice parser and optional ASR engines.

Reads app/tests/sentences.csv and writes docs/benchmark.csv with:
engine, total, intent_accuracy, name_accuracy, amount_accuracy, avg_latency_ms
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.engine.aliases import phonetic_norm  # noqa: E402
from app.engine.parser import parse_utterance  # noqa: E402


def run_transcript_benchmark(csv_path: Path, out_path: Path) -> dict[str, object]:
    """Evaluate parser accuracy and latency across all sentences in CSV."""
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    total = len(rows)
    intent_ok = 0
    name_ok = 0
    name_total = 0
    amount_ok = 0
    amount_total = 0
    latencies_ms: list[float] = []

    for row in rows:
        transcript = row.get("transcript", "")
        exp_intent = None if row.get("expected_intent") == "none" else row.get("expected_intent")
        exp_name = (row.get("expected_name") or "").strip()
        exp_amt = float(row.get("expected_amount") or 0)

        t0 = time.perf_counter()
        parsed = parse_utterance(transcript)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        if parsed["intent"] == exp_intent:
            intent_ok += 1

        if exp_name:
            name_total += 1
            pred_name = parsed["name"] or ""
            if phonetic_norm(pred_name) == phonetic_norm(exp_name) or (
                phonetic_norm(exp_name).startswith(phonetic_norm(pred_name)) and pred_name
            ):
                name_ok += 1

        if exp_amt > 0:
            amount_total += 1
            if parsed["amount"] == exp_amt:
                amount_ok += 1

    result = {
        "engine": "transcript_rule_parser",
        "total": total,
        "intent_accuracy": round(intent_ok / total, 4) if total else 0.0,
        "name_accuracy": round(name_ok / name_total, 4) if name_total else 0.0,
        "amount_accuracy": round(amount_ok / amount_total, 4) if amount_total else 0.0,
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result.keys()))
        writer.writeheader()
        writer.writerow(result)

    return result


if __name__ == "__main__":
    sentences_csv = Path(__file__).resolve().parent / "sentences.csv"
    benchmark_csv = ROOT_DIR / "docs" / "benchmark.csv"
    summary = run_transcript_benchmark(sentences_csv, benchmark_csv)
    print("Benchmark complete:", summary)
