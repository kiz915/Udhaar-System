"""Rule-based Tamil, Tanglish, and English parser for Udhaar Voice."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.engine import indicbert, nlp_classifier
from app.engine.aliases import strip_case_suffix

LEXICON_DIR = Path(__file__).resolve().parent / "lexicon"


def _load_json(filename: str) -> dict[str, Any]:
    return json.loads((LEXICON_DIR / filename).read_text(encoding="utf-8"))


def _build_number_lookup() -> tuple[dict[str, int], set[str]]:
    data = _load_json("numbers_ta.json")
    lookup: dict[str, int] = {}
    for group in ("units", "tens", "hundreds", "thousands", "lakhs", "crores"):
        for word, val in data.get(group, {}).items():
            lookup[word.lower()] = int(val)
    return lookup, set(lookup.keys())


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
    cleaned = re.sub(r"[₹?!.,;:\"'()\[\]]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


_QUANTITY_UNITS = {
    "litre", "liter", "litres", "liters", "l", "ml",
    "kg", "kilo", "kilos", "g", "gm", "gram", "grams",
    "packet", "packets", "pkt", "pcs", "pc", "piece", "pieces", "dozen", "box", "boxes",
    "லிட்டர்", "கிலோ", "கிராம்", "பாக்கெட்", "எண்ணம்",
}


def extract_amount(text: str) -> tuple[float | None, float, list[str]]:
    """Extract numeric amount from digits or Tamil/English number words.

    Ignores numbers immediately followed by quantity units (e.g. '2 litre milk 120' -> 120).
    Sums multiple item prices when several non-quantity prices appear (e.g. 'milk 120 bread 40' -> 160).
    Returns (amount, confidence, matched_tokens).
    """
    num_data = _load_json("numbers_ta.json")
    units = {k.lower(): v for k, v in num_data["units"].items()}
    tens = {k.lower(): v for k, v in num_data["tens"].items()}
    hundreds = {k.lower(): v for k, v in num_data["hundreds"].items()}
    thousands = {k.lower(): v for k, v in num_data["thousands"].items()}
    lakhs = {k.lower(): v for k, v in num_data.get("lakhs", {}).items()}
    crores = {k.lower(): v for k, v in num_data.get("crores", {}).items()}

    def _multiplier_for(word: str) -> int | None:
        if word in crores:
            return 10000000
        if word in lakhs:
            return 100000
        if word in thousands:
            return 1000
        if word in hundreds and hundreds[word] == 100:
            return 100
        return None

    norm = normalize_text(text)
    tokens_raw = norm.split()
    price_values: list[float] = []
    matched_digit_tokens: list[str] = []

    i = 0
    while i < len(tokens_raw):
        tok = tokens_raw[i]
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            next_tok = tokens_raw[i + 1].lower() if i + 1 < len(tokens_raw) else ""
            if next_tok in _QUANTITY_UNITS:
                i += 2
                continue
            mult = _multiplier_for(next_tok)
            if mult is not None:
                price_values.append(float(tok) * mult)
                matched_digit_tokens.extend([tok, next_tok])
                i += 2
                continue
            price_values.append(float(tok))
            matched_digit_tokens.append(tok)
        i += 1

    if price_values:
        if len(price_values) == 1:
            return price_values[0], 0.95, matched_digit_tokens
        total_val = sum(price_values)
        return round(total_val, 2), 0.80, matched_digit_tokens

    tokens = norm.lower().split()
    matched_tokens: list[str] = []
    total = 0
    current = 0
    in_number = False

    for tok in tokens:
        if tok in units:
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
            current = 1000 if current == 0 else current * 1000
            total += current
            current = 0
            in_number = True
            matched_tokens.append(tok)
        elif tok in lakhs:
            current = 100000 if current == 0 else current * 100000
            total += current
            current = 0
            in_number = True
            matched_tokens.append(tok)
        elif tok in crores:
            current = 10000000 if current == 0 else current * 10000000
            total += current
            current = 0
            in_number = True
            matched_tokens.append(tok)
        elif in_number and tok == "and":
            matched_tokens.append(tok)
        elif in_number:
            break

    total += current
    if in_number and total > 0:
        return float(total), 0.85, matched_tokens

    return None, 0.0, []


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

    intents = detect_intents(norm)
    amount, amount_conf, num_tokens = extract_amount(norm)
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

    # 1. Primary ML: Fine-tuned IndicBERT v2 (when weights + torch are present,
    #    >=2 content tokens exist so bare "Selvi 150" asks, and no unambiguous single keyword conflicts)
    if (
        (backend_mode == "indicbert" and len(content_tokens) >= 2)
        or (backend_mode == "auto" and len(content_tokens) >= 2 and len(intents) != 1)
    ):
        ib = indicbert.predict_intent(norm)
        if ib is not None:
            if ib["intent"] == "OTHER" and ib["confidence"] >= indicbert.get_conf_threshold():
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

    # 2. Primary CPU ML (when IndicBERT weights are not loaded & no unambiguous rule match):
    if not primary_intent and not intents and backend_mode in ("auto", "ngram") and not indicbert_is_other:
        if len(content_tokens) >= 2:
            nlp_res = nlp_classifier.predict_intent(norm)
            if nlp_res["intent"] and nlp_res["confidence"] >= 0.65:
                primary_intent = nlp_res["intent"]
                intent_6 = {
                    "credit": "CREDIT",
                    "payment": "PAYMENT",
                    "query": "BALANCE_QUERY",
                    "remind": "REMINDER",
                }.get(primary_intent, "OTHER")
                intent_conf = float(nlp_res["confidence"])
                nlp_used = True
                nlp_backend = "ngram"

    # 3. Rule-based fallback (or when NLP_BACKEND=rules, or single-token commands)
    if not primary_intent and not indicbert_is_other and backend_mode != "indicbert":
        if intents:
            primary_intent = intents[0]
            if "query" in intents and "credit" in intents and amount is not None:
                primary_intent = "credit"
                secondary_intent = None
            intent_6 = {
                "credit": "CREDIT",
                "payment": "PAYMENT",
                "query": "BALANCE_QUERY",
                "remind": "REMINDER",
            }.get(primary_intent, "OTHER")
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
        "note": note,
        "amount_confidence": amount_conf,
        "intent_confidence": intent_conf,
        "nlp_used": nlp_used,
        "nlp_backend": nlp_backend,
        "language": indicbert.detect_language_tag(norm),
    }
