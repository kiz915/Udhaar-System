"""Rule-based Tamil, Tanglish, and English parser for Udhaar Voice."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.engine import indicbert, nlp_classifier
from app.engine.aliases import strip_case_suffix

LEXICON_DIR = Path(__file__).resolve().parent / "lexicon"


def _load_json(filename: str) -> dict[str, Any]:
    return json.loads((LEXICON_DIR / filename).read_text(encoding="utf-8"))


def _build_number_lookup() -> tuple[dict[str, int], set[str]]:
    data = NUMBER_DATA
    lookup: dict[str, int] = {}
    for group in ("units", "tens", "hundreds", "thousands", "lakhs", "crores"):
        for word, val in data.get(group, {}).items():
            lookup[word.lower()] = int(val)
    return lookup, set(lookup.keys())


NUMBER_DATA = _load_json("numbers_ta.json")
NUMBER_VALUES, NUMBER_WORDS = _build_number_lookup()
KEYWORDS_DATA = _load_json("keywords.json")
FILLERS = {w.lower() for w in KEYWORDS_DATA["fillers"]}
ALL_INTENT_WORDS = {
    w.lower()
    for words in KEYWORDS_DATA["intents"].values()
    for w in words
}


def normalize_text(text: str) -> str:
    """Normalize punctuation and whitespace while preserving Tamil, Latin, and comma-numbers."""
    cleaned = text.strip()
    # Join thousand-separator commas inside numbers (e.g. "1,250" -> "1250")
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    cleaned = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", cleaned)
    cleaned = re.sub(r"[₹?!,;:\"'()\[\]]+", " ", cleaned)
    # Common ASR mishearing: "under rupees/credit" -> "hundred rupees/credit"
    cleaned = re.sub(
        r"\bunder\b(?=\s+(?:rupees?|rupai|rs|kadan|credit|varavu|paid|payment|baaki|baki|ரூபாய்|கடன்|வரவு)\b)",
        "hundred",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


_QUANTITY_UNITS = {
    "litre", "liter", "litres", "liters", "l", "ml",
    "kg", "kilo", "kilos", "g", "gm", "gram", "grams",
    "packet", "packets", "pkt", "pcs", "pc", "piece", "pieces", "dozen", "box", "boxes",
    "லிட்டர்", "கிலோ", "கிராம்", "பாக்கெட்", "எண்ணம்",
}


@dataclass
class AmountGroup:
    value: float
    start: int
    end: int


def _amount_groups(text: str) -> tuple[list[AmountGroup], list[str], bool]:
    """Extract numeric amount from digits or Tamil/English number words.

    Unifies digit tokens and Tamil/English number words left-to-right so mixed
    phrases like 'ஒரு லட்சத்து 80 ஆயிரம்' (1,80,000) parse as a single amount.
    Ignores numbers immediately followed by quantity units (e.g. '2 litre milk 120' -> 120).
    Tracks half-open token positions to distinguish corrections, balances and item prices.
    """
    num_data = NUMBER_DATA
    units = {k.lower(): v for k, v in num_data["units"].items()}
    tens = {k.lower(): v for k, v in num_data["tens"].items()}
    hundreds = {k.lower(): v for k, v in num_data["hundreds"].items()}
    thousands = {k.lower(): v for k, v in num_data["thousands"].items()}
    lakhs = {k.lower(): v for k, v in num_data.get("lakhs", {}).items()}
    crores = {k.lower(): v for k, v in num_data.get("crores", {}).items()}

    tokens_raw = text.split()

    price_groups: list[AmountGroup] = []
    start = 0
    matched_tokens: list[str] = []
    saw_digit = False

    total = 0.0
    current = 0.0
    in_number = False

    def _flush_group() -> None:
        nonlocal total, current, in_number
        if in_number:
            val = total + current
            if val > 0:
                price_groups.append(AmountGroup(round(val, 2), start, i))
        total = 0.0
        current = 0.0
        in_number = False

    i = 0
    while i < len(tokens_raw):
        raw_tok = tokens_raw[i]
        tok = raw_tok.lower()
        next_tok = tokens_raw[i + 1].lower() if i + 1 < len(tokens_raw) else ""

        if not in_number:
            start = i
        if re.fullmatch(r"\d+(?:\.\d+)?", raw_tok):
            if i and re.fullmatch(r"\d+(?:\.\d+)?", tokens_raw[i - 1]):
                _flush_group()
                start = i
            if next_tok in _QUANTITY_UNITS:
                _flush_group()
                i += 2
                continue
            current += float(raw_tok)
            in_number = True
            saw_digit = True
            matched_tokens.append(raw_tok)
        elif tok in units:
            current += units[tok]
            in_number = True
            matched_tokens.append(tok)
        elif tok in tens:
            if 1 <= current <= 9:
                # e.g. "one fifty" -> 150, "two thirty" -> 230
                current = current * 100 + tens[tok]
            else:
                current += tens[tok]
            in_number = True
            matched_tokens.append(tok)
        elif tok in hundreds:
            val = hundreds[tok]
            if val == 100 and 1 <= current <= 9:
                current = current * 100
            else:
                current += val
            in_number = True
            matched_tokens.append(tok)
        elif tok in thousands:
            current = 1000.0 if current == 0 else current * 1000.0
            total += current
            current = 0.0
            in_number = True
            matched_tokens.append(tok)
        elif tok in lakhs:
            current = 100000.0 if current == 0 else current * 100000.0
            total += current
            current = 0.0
            in_number = True
            matched_tokens.append(tok)
        elif tok in crores:
            current = 10000000.0 if current == 0 else current * 10000000.0
            total += current
            current = 0.0
            in_number = True
            matched_tokens.append(tok)
        elif in_number and tok == "and" and next_tok in NUMBER_WORDS:
            matched_tokens.append(tok)
        else:
            _flush_group()

        i += 1

    _flush_group()

    return price_groups, matched_tokens, saw_digit


def _read_amount(text: str) -> tuple[float | None, float, list[str], str, list[float]]:
    """Return amount, confidence, matched tokens, interpreted text and alternatives."""
    norm = normalize_text(text)
    groups, matched, digit = _amount_groups(norm)
    if not groups:
        return None, 0.0, matched, norm, []
    if len(groups) == 1:
        return groups[0].value, 0.95 if digit else 0.85, matched, norm, []

    words = norm.split()
    balance = {"balance", "baaki", "baki", "பாக்கி"}
    payment = set(KEYWORDS_DATA["intents"]["payment"]) | {"kuduthaanga"}
    currency = {"rs", "rupees", "rupai", "ரூபாய்"}
    first, second = groups[:2]
    between = [w.lower() for w in words[first.end:second.start] if w.lower() not in currency]
    before = words[:first.start]
    after = words[second.end:]
    if len(groups) == 2:
        if between in (["illa"], ["illai"], ["இல்லை"], ["இல்ல"], ["sorry"]):
            corrected = " ".join(before + words[second.start:])
            return second.value, 0.9, matched, corrected, []
        before_balance = before and before[-1].lower() in balance
        payment_first = len(between) == 1 and between[0] in payment
        balance_first = len(between) == 1 and between[0] in balance
        payment_last = after and after[-1].lower() in payment
        if (before_balance and payment_first and not after) or (balance_first and payment_last and len(after) == 1):
            customer = before[:-1] if before_balance else before
            interpreted = " ".join(customer + words[second.start:second.end] + ["paid"])
            return second.value, 0.9, matched, interpreted, []

    # Add explicitly joined amounts and itemized prices. Bare alternatives need a choice.
    item_words = {"milk", "bread", "rice", "sugar", "oil", "tea", "பால்", "ரொட்டி", "அரிசி", "சர்க்கரை", "எண்ணெய்"}
    itemized = all(g.start and words[g.start - 1].lower() in item_words for g in groups)
    explicit_sum = all(
        any(w.lower() in {"plus", "+", "and", "கூட்டி"} for w in words[a.end:b.start])
        for a, b in zip(groups, groups[1:])
    )
    if itemized or explicit_sum:
        return round(sum(g.value for g in groups), 2), 0.8, matched, norm, []
    return None, 0.0, matched, norm, list(dict.fromkeys(g.value for g in groups))


def extract_amount(text: str) -> tuple[float | None, float, list[str]]:
    amount, confidence, matched, _, _ = _read_amount(text)
    return amount, confidence, matched


def detect_intents(text: str) -> list[str]:
    """Detect all matching intents in order of appearance (longest phrase wins at same index)."""
    lowered = normalize_text(text).lower()
    hits: list[tuple[int, int, str]] = []

    for intent, phrases in KEYWORDS_DATA["intents"].items():
        # Sort longest phrase first so multi-word phrases win over single words
        for phrase in sorted(phrases, key=len, reverse=True):
            p_low = phrase.lower()
            # Use substring match for Tamil script or multi-word phrases, word boundary for ASCII single words
            if any(ord(ch) > 127 for ch in p_low) or " " in p_low:
                idx = lowered.find(p_low)
            else:
                m = re.search(rf"\b{re.escape(p_low)}\b", lowered)
                idx = m.start() if m else -1
            if idx != -1:
                hits.append((idx, -len(p_low), intent))
                break

    hits.sort(key=lambda item: (item[0], item[1]))
    ordered: list[str] = []
    for _, _, intent in hits:
        if intent not in ordered:
            ordered.append(intent)
    return ordered


def extract_name(text: str, number_tokens: list[str]) -> str | None:
    """Extract customer name by removing intent keywords, numbers, and fillers."""
    norm = normalize_text(text)
    lowered = norm.lower()

    # Remove multi-word intent phrases first
    for phrase in sorted(ALL_INTENT_WORDS, key=len, reverse=True):
        if " " in phrase:
            lowered = lowered.replace(phrase, " ")

    tokens = lowered.split()
    num_set = {t.lower() for t in number_tokens}
    kept: list[str] = []

    for tok in tokens:
        stripped = strip_case_suffix(tok)
        if not stripped:
            continue
        if tok in num_set or re.fullmatch(r"\d+(?:\.\d+)?", tok):
            continue
        if tok in _QUANTITY_UNITS or stripped in _QUANTITY_UNITS:
            continue
        if tok in NUMBER_WORDS or stripped in NUMBER_WORDS:
            continue
        if tok in FILLERS or stripped in FILLERS:
            continue
        if tok in ALL_INTENT_WORDS or stripped in ALL_INTENT_WORDS:
            continue
        kept.append(stripped)

    if not kept:
        return None
    return " ".join(part.capitalize() if part.isascii() else part for part in kept)


def parse_utterance(text: str) -> dict[str, Any]:
    """Parse a single Tamil, Tanglish, or English utterance into structured fields."""
    norm = normalize_text(text)
    if not norm:
        return {
            "raw_text": text,
            "normalized_text": "",
            "intent": None,
            "intent_6": "OTHER",
            "secondary_intent": None,
            "name": None,
            "amount": None,
            "amount_confidence": 0.0,
            "intent_confidence": 0.0,
            "nlp_used": False,
            "nlp_backend": "none",
            "language": "en",
        }

    amount, amount_conf, num_tokens, norm, amount_choices = _read_amount(norm)
    intents = detect_intents(norm)
    name = extract_name(norm, num_tokens)

    primary_intent: str | None = None
    secondary_intent: str | None = intents[1] if len(intents) > 1 else None
    nlp_used = False
    nlp_backend = "none"
    intent_6 = "OTHER"
    intent_conf = 0.0

    backend_mode = indicbert.get_backend_mode()
    indicbert_is_other = False
    num_set = {nt.lower() for nt in num_tokens}
    content_tokens = [
        t for t in norm.lower().split()
        if t not in num_set
        and not re.fullmatch(r"\d+(?:\.\d+)?", t)
        and strip_case_suffix(t) not in FILLERS
    ]

    _INTENT_TO_6 = {
        "credit": "CREDIT",
        "payment": "PAYMENT",
        "query": "BALANCE_QUERY",
        "remind": "REMINDER",
    }

    # 1. Unambiguous rule match first (in auto/rules/ngram modes) so explicit keywords
    # like "கடன்" / "வரவு" are never overridden by statistical models.
    if backend_mode != "indicbert" and intents:
        if len(intents) == 1:
            primary_intent = intents[0]
            intent_6 = _INTENT_TO_6.get(primary_intent, "OTHER")
            intent_conf = 0.9
            nlp_backend = "rules"
        elif "query" in intents and "credit" in intents and amount is not None:
            primary_intent = "credit"
            secondary_intent = None
            intent_6 = "CREDIT"
            intent_conf = 0.9
            nlp_backend = "rules"

    # 2. Fine-tuned IndicBERT v2 (when rules abstain/conflict, or when backend_mode == "indicbert")
    # Never guess intent from a bare "<Name> <Amount>" utterance with zero intent words.
    _bare_name_amount = bool(name and amount is not None and not intents and len(content_tokens) < 2)
    if not primary_intent and (backend_mode in ("indicbert", "auto")) and len(content_tokens) >= 1 and not _bare_name_amount:
        ib = indicbert.predict_intent(norm)
        if ib is not None:
            if ib["intent"] == "OTHER" and ib["confidence"] >= indicbert.get_conf_threshold() and not intents:
                primary_intent = None
                intent_6 = "OTHER"
                intent_conf = float(ib["confidence"])
                nlp_used = True
                nlp_backend = "indicbert"
                indicbert_is_other = True
            elif ib["gate_intent"] is not None and ib["confidence"] >= indicbert.get_conf_threshold():
                primary_intent = ib["gate_intent"]
                intent_6 = ib["intent"]
                intent_conf = float(ib["confidence"])
                nlp_used = True
                nlp_backend = "indicbert"
            elif backend_mode == "indicbert" and ib["confidence"] < indicbert.get_conf_threshold():
                intent_conf = float(ib["confidence"])
                intent_6 = ib["intent"]
                nlp_backend = "indicbert"

    # 3. CPU N-Gram ML (when rules abstain & IndicBERT did not decide)
    if not primary_intent and not intents and backend_mode in ("auto", "ngram") and not indicbert_is_other:
        if len(content_tokens) >= 2:
            nlp_res = nlp_classifier.predict_intent(norm)
            if nlp_res["intent"] and nlp_res["confidence"] >= 0.65:
                primary_intent = nlp_res["intent"]
                intent_6 = _INTENT_TO_6.get(primary_intent, "OTHER")
                intent_conf = float(nlp_res["confidence"])
                nlp_used = True
                nlp_backend = "ngram"

    # 4. Ambiguous rule fallback (e.g. multiple conflicting keywords when ML also abstained)
    if not primary_intent and not indicbert_is_other and backend_mode != "indicbert":
        if intents:
            primary_intent = intents[0]
            intent_6 = _INTENT_TO_6.get(primary_intent, "OTHER")
            intent_conf = 0.9
            nlp_backend = "rules"

    if not primary_intent and name and amount is not None:
        # Do not guess intent silently; surface low confidence for gate
        intent_conf = 0.3

    note = ""
    if primary_intent in ("credit", "payment") or (name and amount is not None):
        tokens = norm.split()
        first_name_tok = strip_case_suffix((name or "").lower().split()[0]) if name and name.strip() else ""
        num_lower = {nt.lower() for nt in num_tokens}
        note_tokens: list[str] = []
        skipped_name = False
        for tok in tokens:
            low = tok.lower()
            if not skipped_name and first_name_tok and strip_case_suffix(low) == first_name_tok:
                skipped_name = True
                continue
            if low in num_lower or low in FILLERS or low in ALL_INTENT_WORDS:
                continue
            note_tokens.append(tok)
        if note_tokens:
            note = " ".join(note_tokens)

    return {
        "raw_text": text,
        "normalized_text": norm,
        "intent": primary_intent,
        "intent_6": intent_6,
        "secondary_intent": secondary_intent,
        "name": name,
        "amount": amount,
        "amount_choices": amount_choices,
        "note": note,
        "amount_confidence": amount_conf,
        "intent_confidence": intent_conf,
        "nlp_used": nlp_used,
        "nlp_backend": nlp_backend,
        "language": indicbert.detect_language_tag(norm),
    }
