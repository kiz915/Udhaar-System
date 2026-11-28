"""Propose confusions.json entries from local failure_log for human review (never auto-applies)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import db  # noqa: E402


def propose_confusions(rows: list[dict]) -> list[dict[str, object]]:
    """Return proposed {heard, canonical, count} pairs where predicted_name != final_name."""
    pairs: Counter[tuple[str, str]] = Counter()
    for r in rows:
        heard = (r.get("predicted_name") or "").strip().lower()
        final = (r.get("final_name") or "").strip().lower()
        if heard and final and heard != final:
            pairs[(heard, final)] += 1
    return [
        {"heard": h, "canonical": f, "count": cnt}
        for (h, f), cnt in pairs.most_common()
    ]


def main() -> None:
    rows = db.get_failure_log(limit=2000)
    proposals = propose_confusions(rows)
    print(json.dumps({"proposals_for_human_review": proposals}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
