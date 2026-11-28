"""Confidence threshold sweep (0.30 to 0.95, step 0.05) on app/tests/heldout.csv.

Writes docs/threshold_sweep.csv with columns:
  threshold, n, coverage, precision
Records 'not run' if heldout.csv has < 20 filled rows.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.engine import indicbert  # noqa: E402

HELDOUT_CSV = Path(__file__).resolve().parent / "heldout.csv"
OUT_CSV = ROOT / "docs" / "threshold_sweep.csv"


def main() -> None:
    thresholds = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30 .. 0.95
    with HELDOUT_CSV.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("transcript") or "").strip()]

    out_rows: list[dict[str, object]] = []
    if len(rows) < 20:
        print(f"Held-out set incomplete ({len(rows)} of 30 filled < 20); recording 'not run' in {OUT_CSV}.")
        for th in thresholds:
            out_rows.append({"threshold": f"{th:.2f}", "n": "not run", "coverage": "not run", "precision": "not run"})
        selected = 0.95
        print(f"No threshold qualified on heldout.csv; highest threshold = {selected:.2f}")
    else:
        selected = 0.95
        qualified: list[float] = []
        preds = [indicbert.predict_intent(r["transcript"]) for r in rows]
        for th in thresholds:
            decided = 0
            correct = 0
            for r, p in zip(rows, preds):
                if p and float(p["confidence"]) >= th:
                    decided += 1
                    exp = (r.get("expected_intent") or "").strip().upper()
                    if p["intent"] == exp:
                        correct += 1
            cov = round(decided / len(rows), 4)
            prec = round(correct / decided, 4) if decided else 0.0
            out_rows.append({"threshold": f"{th:.2f}", "n": len(rows), "coverage": cov, "precision": prec})
            if decided > 0 and prec >= 0.95:
                qualified.append(th)
        if qualified:
            selected = min(qualified)
        print(f"Selected threshold = {selected:.2f} (qualified={qualified})")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["threshold", "n", "coverage", "precision"])
        writer.writeheader()
        writer.writerows(out_rows)


if __name__ == "__main__":
    main()
