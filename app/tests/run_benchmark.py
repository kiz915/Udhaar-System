"""Benchmark script for Udhaar Voice parser and ASR engines.

Supports:
  - transcript-only mode (default)
  - audio mode (evaluates rows with audio_path via local ASR / audio pipeline)
Writes docs/benchmark.csv with engine, mode, total, intent_accuracy, name_accuracy, amount_accuracy, avg_latency_ms.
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

from app.engine import asr, audio  # noqa: E402
from app.engine.aliases import phonetic_norm  # noqa: E402
from app.engine.parser import parse_utterance  # noqa: E402


def _score_rows(rows: list[dict[str, str]], engine_name: str, mode: str, use_audio: bool) -> dict[str, object]:
    total = 0
    intent_ok = 0
    name_ok = 0
    name_total = 0
    amount_ok = 0
    amount_total = 0
    latencies_ms: list[float] = []

    for row in rows:
        transcript = row.get("transcript", "")
        audio_path = (row.get("audio_path") or "").strip()
        lang = (row.get("language") or "ta").strip()

        if use_audio:
            if not audio_path or not Path(audio_path).exists():
                continue
            t0 = time.perf_counter()
            raw = Path(audio_path).read_bytes()
            wav = audio.convert_to_wav_16k(raw, suffix=Path(audio_path).suffix or ".wav")
            asr_res = asr.transcribe_audio(wav, lang="ta" if lang in ("ta", "tanglish") else "en")
            if not asr_res["ok"]:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                total += 1
                continue
            parsed = parse_utterance(asr_res["text"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
        else:
            t0 = time.perf_counter()
            parsed = parse_utterance(transcript)
            dt_ms = (time.perf_counter() - t0) * 1000.0

        total += 1
        latencies_ms.append(dt_ms)

        exp_intent = None if row.get("expected_intent") == "none" else row.get("expected_intent")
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
        "mode": mode,
        "total": total,
        "intent_accuracy": round(intent_ok / total, 4) if total else 0.0,
        "name_accuracy": round(name_ok / name_total, 4) if name_total else 0.0,
        "amount_accuracy": round(amount_ok / amount_total, 4) if amount_total else 0.0,
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
    }


def run_benchmark(csv_path: Path, out_path: Path, mode: str = "all") -> list[dict[str, object]]:
    """Run transcript-only and/or audio benchmarks and write docs/benchmark.csv."""
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results: list[dict[str, object]] = []
    if mode in ("transcript", "all"):
        results.append(_score_rows(rows, "transcript_rule_parser", "transcript", use_audio=False))

    if mode in ("audio", "all"):
        audio_rows = [r for r in rows if (r.get("audio_path") or "").strip() and Path(r["audio_path"]).exists()]
        if audio_rows:
            results.append(_score_rows(audio_rows, f"asr_{asr.get_asr_engine()}", "audio", use_audio=True))
        elif mode == "audio":
            results.append(
                {
                    "engine": f"asr_{asr.get_asr_engine()}",
                    "mode": "audio",
                    "total": 0,
                    "intent_accuracy": 0.0,
                    "name_accuracy": 0.0,
                    "amount_accuracy": 0.0,
                    "avg_latency_ms": 0.0,
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "engine",
        "mode",
        "total",
        "intent_accuracy",
        "name_accuracy",
        "amount_accuracy",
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

    sentences_csv = Path(__file__).resolve().parent / "sentences.csv"
    benchmark_csv = ROOT_DIR / "docs" / "benchmark.csv"
    summary = run_benchmark(sentences_csv, benchmark_csv, mode=args.mode)
    for row in summary:
        print("Benchmark:", row)
