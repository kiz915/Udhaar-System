"""Phonetic normalization, suffix stripping, and fuzzy customer matching."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

CONFUSIONS_PATH = Path(__file__).resolve().parent / "lexicon" / "confusions.json"


def _load_confusions() -> dict[str, str]:
    """Load heard_form -> intended_form ASR confusion pairs from confusions.json."""
    if not CONFUSIONS_PATH.exists():
        return {}
    try:
        data = json.loads(CONFUSIONS_PATH.read_text(encoding="utf-8"))
        raw = data.get("confusions", {})
        return {str(k).strip().lower(): str(v).strip().lower() for k, v in raw.items() if k and v}
    except Exception:
        return {}


CONFUSIONS: dict[str, str] = _load_confusions()


def reload_confusions() -> dict[str, str]:
    """Reload confusions.json (used in tests or after lexicon updates)."""
    global CONFUSIONS
    CONFUSIONS = _load_confusions()
    return CONFUSIONS

# Lightweight Tamil Unicode -> Latin phonetic transliteration for name comparison
_TAMIL_VOWELS = {
    "அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ee", "உ": "u", "ஊ": "oo",
    "எ": "e", "ஏ": "ae", "ஐ": "ai", "ஒ": "o", "ஓ": "oo", "ஔ": "au",
}
_TAMIL_CONSONANTS = {
    "க": "k", "ங": "ng", "ச": "s", "ஞ": "nj", "ட": "t", "ண": "n",
    "த": "th", "ந": "n", "ன": "n", "ப": "p", "ம": "m", "ய": "y",
    "ர": "r", "ற": "r", "ல": "l", "ள": "l", "ழ": "zh", "வ": "v",
    "ஜ": "j", "ஷ": "sh", "ஸ": "s", "ஹ": "h",
}
_TAMIL_MATRAS = {
    "ா": "aa", "ி": "i", "ீ": "ee", "ு": "u", "ூ": "oo",
    "ெ": "e", "ே": "ae", "ை": "ai", "ொ": "o", "ோ": "oo", "ௌ": "au",
    "்": "",
}

_SUFFIX_RE = re.compile(
    r"(?:-|)(ukku|kku|ku|oda|kitta|க்கு|உக்கு|க்கிட்ட|கிட்ட|ஓட)$",
    flags=re.IGNORECASE,
)


def strip_case_suffix(token: str) -> str:
    """Strip common Tamil dative/possessive suffixes including sandhi forms.

    Handles:
      - 'முருகனுக்கு' -> 'முருகன்' (ன் + உக்கு -> னுக்கு)
      - 'செல்விக்கு' -> 'செல்வி'
      - 'கார்த்திக்கிட்ட' -> 'கார்த்திக்'
      - 'Murugan-ukku' -> 'Murugan'
    """
    cleaned = token.strip().strip("-.,!?")
    for suffix, repl in (
        ("னுக்கு", "ன்"),
        ("முக்கு", "ம்"),
        ("ுக்கு", "்"),
        ("க்கிற்கு", ""),
        ("கிட்டே", ""),
        ("கிட்ட", ""),
        ("க்கு", ""),
    ):
        if cleaned.endswith(suffix):
            return cleaned[: -len(suffix)] + repl
    return _SUFFIX_RE.sub("", cleaned).strip("-")


def transliterate_tamil(text: str) -> str:
    """Convert Tamil script characters to rough phonetic Latin equivalents."""
    out: list[str] = []
    chars = list(text)
    i = 0
    while i < len(chars):
        ch = chars[i]
        if ch in _TAMIL_VOWELS:
            out.append(_TAMIL_VOWELS[ch])
        elif ch in _TAMIL_CONSONANTS:
            cons = _TAMIL_CONSONANTS[ch]
            if i + 1 < len(chars) and chars[i + 1] in _TAMIL_MATRAS:
                out.append(cons + _TAMIL_MATRAS[chars[i + 1]])
                i += 1
            else:
                out.append(cons + "a")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def phonetic_norm(name: str) -> str:
    """Normalize Tamil/Tanglish/English names to a comparable phonetic key."""
    raw_lower = name.lower().strip()
    # Apply exact or token-level ASR confusion mappings first
    if raw_lower in CONFUSIONS:
        raw_lower = CONFUSIONS[raw_lower]
    else:
        tokens = [CONFUSIONS.get(tok, tok) for tok in raw_lower.split()]
        raw_lower = " ".join(tokens)

    latin = transliterate_tamil(raw_lower)
    latin = strip_case_suffix(latin)
    latin = re.sub(r"[^a-z0-9\s]", " ", latin)
    # Collapse common Tanglish spelling variations
    replacements = [
        ("zh", "l"),
        ("th", "t"),
        ("dh", "d"),
        ("bh", "b"),
        ("ph", "f"),
        ("sh", "s"),
        ("w", "v"),
        ("g", "k"),
        ("aa", "a"),
        ("ee", "i"),
        ("oo", "u"),
        ("ou", "u"),
        ("ai", "e"),
    ]
    for src, dst in replacements:
        latin = latin.replace(src, dst)
    # Normalize spoken Tamil letter initials (e.g. எஸ் -> s, கே -> k)
    latin = re.sub(r"\bes\b", "s", latin)
    latin = re.sub(r"\bke\b", "k", latin)
    # Collapse repeated adjacent letters (e.g., murugann -> murugan)
    latin = re.sub(r"(.)\1+", r"\1", latin)
    return re.sub(r"\s+", " ", latin).strip()


def match_customer(
    spoken_name: str,
    customers: list[dict[str, Any]],
) -> dict[str, Any]:
    """Match a spoken name against saved customers and aliases.

    Returns:
      {
        "status": "clear" | "ambiguous" | "none",
        "customer": {...} | None,
        "candidates": [...],
        "score": float,
      }
    """
    query = phonetic_norm(spoken_name)
    if not query:
        return {"status": "none", "customer": None, "candidates": [], "score": 0.0}

    scored: list[tuple[float, dict[str, Any]]] = []
    for cust in customers:
        variants = [cust["name"], *cust.get("aliases", [])]
        best = 0.0
        for v in variants:
            vn = phonetic_norm(v)
            if not vn:
                continue
            if query == vn:
                best = max(best, 1.0)
            elif vn.startswith(query + " ") or query.startswith(vn + " "):
                # e.g., spoken "Murugan" matches "Murugan S" and "Murugan K" equally
                best = max(best, 0.92)
            else:
                ratio = SequenceMatcher(None, query, vn).ratio()
                # Also check first-token and any-token similarity (handles natural sentences)
                q_tokens = query.split()
                v_first = vn.split()[0]
                first_ratio = SequenceMatcher(None, q_tokens[0], v_first).ratio()
                any_tok_ratio = max(
                    (SequenceMatcher(None, qt, v_first).ratio() for qt in q_tokens),
                    default=0.0,
                )
                best = max(best, ratio, first_ratio * 0.9, any_tok_ratio * 0.88)
        if best >= 0.62:
            scored.append((round(best, 3), cust))

    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return {"status": "none", "customer": None, "candidates": [], "score": 0.0}

    top_score, top_cust = scored[0]
    # Ambiguous if multiple customers are close to the top score or share the prefix
    close = [
        {**c, "score": s}
        for s, c in scored
        if s >= max(0.75, top_score - 0.08)
    ]
    if len(close) > 1:
        return {
            "status": "ambiguous",
            "customer": None,
            "candidates": close[:5],
            "score": top_score,
        }

    if top_score >= 0.72:
        return {
            "status": "clear",
            "customer": top_cust,
            "candidates": [{**top_cust, "score": top_score}],
            "score": top_score,
        }

    return {
        "status": "none",
        "customer": None,
        "candidates": [{**c, "score": s} for s, c in scored[:3]],
        "score": top_score,
    }
