"""Tests for 10x pipeline improvements: mixed Tamil+digit numbers, compound lakhs, payment disambiguation."""

from __future__ import annotations

from app.engine.parser import parse_utterance


def test_mixed_tamil_words_and_digits_amounts() -> None:
    """Mixed Tamil number words + digits resolve accurately."""
    p1 = parse_utterance("கிஷோர் ஒரு லட்சத்து 80 ஆயிரம் கடன்")
    assert p1["name"] == "கிஷோர்"
    assert p1["amount"] == 180000.0
    assert p1["intent"] == "credit"

    p2 = parse_utterance("சர்வேஷ் 10 லட்சம் கடன்")
    assert p2["name"] == "சர்வேஷ்"
    assert p2["amount"] == 1000000.0
    assert p2["intent"] == "credit"

    p3 = parse_utterance("செல்வி 2 ஆயிரத்து 500 வரவு")
    assert p3["name"] == "செல்வி"
    assert p3["amount"] == 2500.0
    assert p3["intent"] == "payment"


def test_kadan_koduthaar_resolves_to_payment() -> None:
    """'கடன் கொடுத்தார்' / 'பாக்கி கொடுத்தான்' resolve to payment, not credit."""
    p1 = parse_utterance("ரமேஷ் 500 கடன் கொடுத்தார்")
    assert p1["intent"] == "payment"
    assert p1["amount"] == 500.0

    p2 = parse_utterance("முருகன் 200 பாக்கி கொடுத்தான்")
    assert p2["intent"] == "payment"
    assert p2["amount"] == 200.0


def test_rules_win_over_indicbert_on_explicit_kadan(monkeypatch) -> None:
    """Explicit keyword 'கடன்' must never be overridden by IndicBERT predicting PAYMENT."""
    from app.engine import indicbert

    monkeypatch.setattr(indicbert, "get_backend_mode", lambda: "auto")
    monkeypatch.setattr(
        indicbert,
        "predict_intent",
        lambda _text: {"intent": "PAYMENT", "gate_intent": "payment", "confidence": 0.99},
    )

    p1 = parse_utterance("கிஷோர் வி 100 ரூபாய் கடன்")
    assert p1["intent"] == "credit"
    assert p1["amount"] == 100.0

    p2 = parse_utterance("Kishore V 100 கடன்")
    assert p2["intent"] == "credit"
    assert p2["amount"] == 100.0


def test_asr_under_rupees_normalizes_to_hundred() -> None:
    """Common ASR mishearing 'Kishore under rupees credit' resolves to 100.0 credit."""
    p = parse_utterance("Kishore under rupees credit")
    assert p["intent"] == "credit"
    assert p["amount"] == 100.0
    assert p["name"] == "Kishore"


def test_nbest_same_customer_noisy_alt_does_not_prompt(client) -> None:
    """Noisy speech alternative for the same customer must not block auto-save."""
    client.post("/api/customers", json={"name": "கிஷோர்"})
    res = client.post(
        "/api/ingest",
        json={
            "text": "கிஷோர் 26 கடன்",
            "lang": "ta",
            "alternatives": ["கிஷோர் 26 கடன்", "கிஷோர் 26 வரவு"],
        },
    ).json()
    assert res["needs_question"] is False
    assert res["intent"] == "credit"
    assert res["amount"] == 26.0
