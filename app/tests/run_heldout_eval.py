"""Run the held-out evaluation.

Refuses to run if fewer than 20 rows are filled in heldout.csv.
A row is "filled" if its `transcript` column is non-empty.

Usage:
    python app/tests/run_heldout_eval.py

Writes results to docs/heldout_results.csv.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HELDOUT_PATH = Path(__file__).resolve().parent / "heldout.csv"
OUT_PATH = ROOT / "docs" / "heldout_results.csv"
MIN_FILLED = 20


def main() -> None:
    with HELDOUT_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    filled = [r for r in rows if r.get("transcript", "").strip()]
    if len(filled) < MIN_FILLED:
        print(
            f"ERROR: heldout.csv has only {len(filled)} filled rows "
            f"(need >= {MIN_FILLED}). Fill at least {MIN_FILLED} rows before "
            "running the held-out evaluation.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Running held-out evaluation on {len(filled)} filled rows...")

    # Import after path check so the error fires fast with no imports
    sys.path.insert(0, str(ROOT))
    from app.engine.parser import parse_utterance

    intent_correct = 0
    name_correct = 0
    amount_correct = 0
    latencies: list[float] = []
    result_rows: list[dict[str, str]] = []

    for row in filled:
        transcript = row["transcript"].strip()
        expected_intent = None if row["expected_intent"] in ("none", "", None) else row["expected_intent"]
        expected_name = row["expected_name"].strip().lower() if row.get("expected_name", "").strip() else None
        expected_amount = float(row["expected_amount"]) if row.get("expected_amount", "").strip() else 0.0

        t0 = time.perf_counter()
        parsed = parse_utterance(transcript)
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        got_intent = parsed["intent"]
        got_name = (parsed["name"] or "").strip().lower() or None
        got_amount = parsed["amount"] or 0.0

        ic = got_intent == expected_intent
        nc = (expected_name is None) or (got_name is not None and expected_name in got_name)
        ac = (expected_amount == 0.0) or (abs(got_amount - expected_amount) < 0.01)

        intent_correct += int(ic)
        name_correct += int(nc)
        amount_correct += int(ac)

        result_rows.append({
            "id": row["id"],
            "transcript": transcript,
            "expected_intent": expected_intent or "",
            "got_intent": got_intent or "",
            "intent_ok": str(ic),
            "expected_amount": str(expected_amount),
            "got_amount": str(got_amount),
            "amount_ok": str(ac),
            "latency_ms": f"{elapsed * 1000:.2f}",
        })

    n = len(filled)
    intent_acc = intent_correct / n
    name_acc = name_correct / n
    amount_acc = amount_correct / n
    avg_lat_ms = sum(latencies) / n * 1000
    p95_lat_ms = sorted(latencies)[int(0.95 * n)] * 1000

    OUT_PATH.parent.mkdir(exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "transcript", "expected_intent", "got_intent", "intent_ok",
                        "expected_amount", "got_amount", "amount_ok", "latency_ms"],
        )
        writer.writeheader()
        writer.writerows(result_rows)

    print(f"\n=== Held-out Results (n={n}) ===")
    print(f"  intent_acc  : {intent_acc:.3f}")
    print(f"  name_acc    : {name_acc:.3f}")
    print(f"  amount_acc  : {amount_acc:.3f}")
    print(f"  avg_lat_ms  : {avg_lat_ms:.2f}")
    print(f"  p95_lat_ms  : {p95_lat_ms:.2f}")
    print(f"\nFull results -> {OUT_PATH}")

    # Print failures
    failures = [r for r in result_rows if r["intent_ok"] == "False" or r["amount_ok"] == "False"]
    if failures:
        print(f"\n--- {len(failures)} failures ---")
        for r in failures:
            print(f"  [{r['id']}] transcript={r['transcript']!r}")
            if r["intent_ok"] == "False":
                print(f"    intent: expected={r['expected_intent']!r} got={r['got_intent']!r}")
            if r["amount_ok"] == "False":
                print(f"    amount: expected={r['expected_amount']} got={r['got_amount']}")


if __name__ == "__main__":
    main()
