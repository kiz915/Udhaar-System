"""Tests for the CPU NLP intent classifier and Tamil sandhi morphology."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.engine import aliases, nlp_classifier, parser


def test_tamil_sandhi_suffix_stripping() -> None:
    """Verify fused Tamil Unicode suffixes resolve to canonical names."""
    assert aliases.strip_case_suffix("முருகனுக்கு") == "முருகன்"
    assert aliases.strip_case_suffix("செல்விக்கு") == "செல்வி"
    assert aliases.strip_case_suffix("கார்த்திக்கிட்ட") == "கார்த்திக்"


def test_nlp_classifier_natural_colloquial_without_keywords() -> None:
    """Natural Tamil/Tanglish/English without rigid keywords are classified by NLP."""
    # No "kadan"/"udhaar"/"credit" keyword
    c1 = parser.parse_utterance("Karthik account la 300 add pannu")
    assert c1["intent"] == "credit"
    assert c1["amount"] == 300.0
    assert c1["nlp_used"] is True

    # No "paid"/"kuduthaar" keyword
    p1 = parser.parse_utterance("Selvi settled 200 today")
    assert p1["intent"] == "payment"
    assert p1["amount"] == 200.0
    assert p1["nlp_used"] is True

    # Colloquial Tamil payment
    p_ta = parser.parse_utterance("செல்வி 200 ரூபா தந்துட்டா")
    assert p_ta["intent"] == "payment"
    assert p_ta["amount"] == 200.0

    # Colloquial Tamil query
    q_ta = parser.parse_utterance("லக்ஷ்மி எவ்வளவு தரணும்")
    assert q_ta["intent"] == "query"


def test_nlp_classifier_latency_under_10ms() -> None:
    """Warm NLP prediction must stay under 10 ms on CPU."""
    nlp_classifier.predict_intent("warmup sentence")
    t0 = time.perf_counter()
    for _ in range(50):
        nlp_classifier.predict_intent("Selvi settled 200 today")
    avg_ms = (time.perf_counter() - t0) / 50 * 1000.0
    assert avg_ms < 10.0, f"NLP too slow: {avg_ms:.2f}ms"


def test_natural_utterance_end_to_end_ingest(client: TestClient) -> None:
    """End-to-end /api/ingest resolves colloquial sentence + matches customer."""
    res = client.post(
        "/api/ingest",
        json={"text": "Selvi settled 200 today", "lang": "en"},
    ).json()
    assert res["intent"] == "payment"
    assert res["name"] == "Selvi"
    assert res["amount"] == 200.0
    assert res["needs_question"] is False


def test_unseen_natural_utterances_generalization() -> None:
    """Verify IDF-weighted NLP generalizes to unseen natural Tamil/Tanglish/English."""
    unseen = [
        ("Selvi bought groceries 320 on tab", "credit"),
        ("Karthik gpay pannitaar 450", "payment"),
        ("Lakshmi phonepe pannitaa 200", "payment"),
        ("Selvi-oda kanakku la 180 serthu", "credit"),
        ("who has not paid yet", "query"),
        ("notify Selvi on whatsapp", "remind"),
        ("செல்வி ஜிபே பண்ணிட்டார் 300", "payment"),
        ("கார்த்திக் கடன் அடைச்சிட்டார் 500", "payment"),
    ]
    correct = 0
    misses = []
    for text, exp in unseen:
        pred = parser.parse_utterance(text)["intent"]
        if pred == exp:
            correct += 1
        else:
            misses.append((text, exp, pred))
    assert correct >= 7, f"Expected >=7/8 unseen natural utterances right, got {correct}/8. Misses: {misses}"
