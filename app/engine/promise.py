"""Rule-based promise-to-pay & Asia/Kolkata date resolver for Udhaar Voice."""

from __future__ import annotations

import calendar
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    IST = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:
    IST = timezone(timedelta(hours=5, minutes=30), name="Asia/Kolkata")
PROMISES_PATH = Path(__file__).resolve().parent / "lexicon" / "promises.json"


def _load_promises() -> dict:
    return json.loads(PROMISES_PATH.read_text(encoding="utf-8"))


def ist_today() -> date:
    """Return current date in Asia/Kolkata."""
    return datetime.now(IST).date()


def has_promise_intent(text: str) -> bool:
    """Return True if text contains a promise-to-pay keyword."""
    lowered = (text or "").lower()
    data = _load_promises()
    return any(kw.lower() in lowered for kw in data.get("promise_keywords", []))


def resolve_promise_date(text: str, today: date | None = None) -> tuple[str | None, str | None]:
    """Resolve Tamil/Tanglish/English date phrases in Asia/Kolkata.

    Returns (iso_date, error_code). error_code is 'past_date' if an explicit past date
    is given, 'unclear_date' if no date phrase matches, or None on success.
    """
    ref = today or ist_today()
    lowered = re.sub(r"\s+", " ", (text or "").strip().lower())
    data = _load_promises()

    # Check explicit YYYY-MM-DD
    iso_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", lowered)
    if iso_m:
        try:
            parsed = date.fromisoformat(iso_m.group(1))
            if parsed < ref:
                return None, "past_date"
            return parsed.isoformat(), None
        except ValueError:
            pass

    if any(p in lowered for p in ("yesterday", "nethu", "நேற்று")):
        return None, "past_date"

    if any(p in lowered for p in data.get("today", [])):
        return ref.isoformat(), None

    if any(p in lowered for p in data.get("tomorrow", [])):
        return (ref + timedelta(days=1)).isoformat(), None

    if any(p in lowered for p in data.get("next_week", [])):
        return (ref + timedelta(days=7)).isoformat(), None

    if any(p in lowered for p in data.get("month_end", [])):
        last_day = calendar.monthrange(ref.year, ref.month)[1]
        return date(ref.year, ref.month, last_day).isoformat(), None

    for name, wd in data.get("weekdays", {}).items():
        if name in lowered:
            delta = (int(wd) - ref.weekday()) % 7
            if delta == 0:
                delta = 7
            return (ref + timedelta(days=delta)).isoformat(), None

    return None, "unclear_date"
