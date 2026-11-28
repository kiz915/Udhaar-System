"""Tests for Step 5: Question button ordering by priors (never auto-selects)."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_question_order_payment_first_for_positive_balance(client: TestClient) -> None:
    """Customer with positive balance gets Payment first when intent is unclear."""
    cust = client.post("/api/customers", json={"name": "PosBalCust"}).json()
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 500})

    res = client.post("/api/ingest", json={"text": "PosBalCust 150", "lang": "en"}).json()
    assert res["needs_question"] is True
    assert res["intent"] is None
    assert res["question_type"] == "intent"
    assert res["intent_options"] == ["payment", "credit", "query", "remind"]


def test_question_order_credit_first_for_zero_balance(client: TestClient) -> None:
    """Customer with zero balance gets Credit first when intent is unclear."""
    client.post("/api/customers", json={"name": "ZeroBalCust"})

    res = client.post("/api/ingest", json={"text": "ZeroBalCust 150", "lang": "en"}).json()
    assert res["needs_question"] is True
    assert res["intent"] is None
    assert res["question_type"] == "intent"
    assert res["intent_options"] == ["credit", "payment", "query", "remind"]


def test_question_order_remind_first_when_reminder_word_present(client: TestClient, monkeypatch) -> None:
    """Sentence with reminder word + low confidence puts Remind first and never auto-selects."""
    from app.engine import gate

    monkeypatch.setattr(
        gate,
        "parse_utterance",
        lambda _t: {
            "raw_text": _t,
            "normalized_text": _t,
            "intent": None,
            "intent_6": "OTHER",
            "secondary_intent": None,
            "name": "Selvi",
            "amount": None,
            "note": "",
            "amount_confidence": 0.0,
            "intent_confidence": 0.2,
            "nlp_used": False,
            "nlp_backend": "rules",
            "language": "en",
        },
    )
    res = client.post("/api/ingest", json={"text": "Selvi whatsapp message", "lang": "en"}).json()
    assert res["needs_question"] is True
    assert res["intent"] is None
    assert res["intent_options"][0] == "remind"
