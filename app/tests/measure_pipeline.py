"""Pipeline baseline and per-step measurement script.

Measures:
  - heldout.csv (if >= 20 rows filled; otherwise 'not run')
  - audio clips in app/tests/audio/ (if present; otherwise 'not run')
  - scripted confirmation-flow taps, share needing correction, and p95 latency on sentences.csv

Appends a labeled row to docs/pipeline_baseline.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import db  # noqa: E402
from app.engine import gate  # noqa: E402
from app.engine.aliases import phonetic_norm  # noqa: E402

TESTS_DIR = Path(__file__).resolve().parent
HELDOUT_CSV = TESTS_DIR / "heldout.csv"
SENTENCES_CSV = TESTS_DIR / "sentences.csv"
AUDIO_DIR = TESTS_DIR / "audio"
OUT_CSV = ROOT / "docs" / "pipeline_baseline.csv"


def _eval_rows(rows: list[dict[str, str]]) -> dict[str, object]:
    latencies_ms: list[float] = []
    intent_ok = 0
    name_ok = 0
    name_total = 0
    amount_ok = 0
    amount_total = 0
    needs_q_count = 0
    total_taps = 0

    for idx, r in enumerate(rows):
        txt = (r.get("transcript") or "").strip()
        if not txt:
            continue
        t0 = time.perf_counter()
        res = gate.evaluate_utterance(text=txt, lang=r.get("language") or "ta", session_id=f"bench-{idx}")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        exp_intent = None if r.get("expected_intent") in ("none", "", None) else r.get("expected_intent")
        exp_name = (r.get("expected_name") or "").strip()
        exp_amt = float(r.get("expected_amount") or 0)

        if res.get("intent") == exp_intent:
            intent_ok += 1
        if exp_name:
            name_total += 1
            pred_name = res.get("name") or ""
            if phonetic_norm(pred_name) == phonetic_norm(exp_name) or (
                phonetic_norm(exp_name).startswith(phonetic_norm(pred_name)) and bool(pred_name)
            ):
                name_ok += 1
        if exp_amt > 0:
            amount_total += 1
            if res.get("amount") == exp_amt:
                amount_ok += 1

        if res.get("needs_question"):
            needs_q_count += 1
            total_taps += 2  # 1 tap to answer question card + 1 tap to confirm/save
        else:
            total_taps += 1  # 1 tap save (or auto-save)

    n = len(latencies_ms)
    s_lat = sorted(latencies_ms)
    p95 = round(s_lat[min(n - 1, int(0.95 * n))], 3) if n else 0.0
    return {
        "n": n,
        "intent_acc": round(intent_ok / n, 4) if n else 0.0,
        "name_acc": round(name_ok / name_total, 4) if name_total else 0.0,
        "amount_acc": round(amount_ok / amount_total, 4) if amount_total else 0.0,
        "share_needing_correction": round(needs_q_count / n, 4) if n else 0.0,
        "avg_taps_per_entry": round(total_taps / n, 3) if n else 0.0,
        "p95_latency_ms": p95,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure Udhaar Voice pipeline metrics.")
    parser.add_argument("--step", default="baseline", help="Label for this measurement row")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite docs/pipeline_baseline.csv")
    args = parser.parse_args()

    # Initialize isolated temp DB for deterministic scripted measurement
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as td:
        os.environ["DB_PATH"] = str(Path(td) / "measure.db")
        db.init_db()

        with HELDOUT_CSV.open(encoding="utf-8") as f:
            h_rows = [r for r in csv.DictReader(f) if (r.get("transcript") or "").strip()]
        if len(h_rows) >= 20:
            h_stats = _eval_rows(h_rows)
        else:
            h_stats = {
                "n": "not run",
                "intent_acc": "not run",
                "name_acc": "not run",
                "amount_acc": "not run",
            }

        clips = sorted(AUDIO_DIR.glob("*.wav")) if AUDIO_DIR.exists() else []
        a_stats = (
            {"n_clips": len(clips), "intent_acc": "not run", "amount_acc": "not run"}
            if clips
            else {"n_clips": "not run", "intent_acc": "not run", "amount_acc": "not run"}
        )

        with SENTENCES_CSV.open(encoding="utf-8") as f:
            s_rows = [r for r in csv.DictReader(f) if (r.get("transcript") or "").strip()]
        s_stats = _eval_rows(s_rows)

    row = {
        "step": args.step,
        "heldout_n": h_stats["n"],
        "heldout_intent_acc": h_stats["intent_acc"],
        "heldout_name_acc": h_stats["name_acc"],
        "heldout_amount_acc": h_stats["amount_acc"],
        "audio_n_clips": a_stats["n_clips"],
        "audio_intent_acc": a_stats["intent_acc"],
        "audio_amount_acc": a_stats["amount_acc"],
        "scripted_n": s_stats["n"],
        "share_needing_correction": s_stats["share_needing_correction"],
        "avg_taps_per_entry": s_stats["avg_taps_per_entry"],
        "p95_latency_ms": s_stats["p95_latency_ms"],
    }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    existing_rows: list[dict[str, object]] = []
    if OUT_CSV.exists() and not args.overwrite:
        with OUT_CSV.open(encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))
    existing_rows.append(row)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)

    print("MEASURED:", row)


if __name__ == "__main__":
    main()
