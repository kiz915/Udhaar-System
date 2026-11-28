"""Automated tests for IndicBERT v2 integration (mocked inference), idempotency, and /api/nlp/predict."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.engine import indicbert
from app.engine.parser import extract_amount


def test_comma_and_tamil_amount_extraction() -> None:
    """Support 1,250 comma-formatted amounts, currency words, and Tamil number words."""
    assert extract_amount("சுரேஷ் 1,250 ரூபாய் கொடுத்தார்")[0] == 1250.0
    assert extract_amount("Selvi 500 rupees credit")[0] == 500.0
    assert extract_amount("Lakshmi ainooru rs kadan")[0] == 500.0


def test_duplicate_commit_prevented_by_idempotency_key(client: TestClient) -> None:
    """Retrying POST /api/commit with the same idempotency_key must not double-charge."""
    cust = client.post("/api/customers", json={"name": "IdemCust"}).json()
    payload = {
        "customer_id": cust["id"],
        "type": "credit",
        "amount": 250,
        "raw_text": "IdemCust 250 kadan",
        "idempotency_key": "retry-key-123",
    }
    r1 = client.post("/api/commit", json=payload).json()
    assert r1["new_balance"] == 250.0
    assert r1["duplicate_prevented"] is False

    r2 = client.post("/api/commit", json=payload).json()
    assert r2["transaction_id"] == r1["transaction_id"]
    assert r2["new_balance"] == 250.0
    assert r2["duplicate_prevented"] is True


def test_indicbert_mocked_six_intents_and_api(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mock IndicBERT inference across all 6 intents and verify /api/nlp/predict."""
    monkeypatch.setenv("NLP_BACKEND", "indicbert")

    def fake_predict(text: str):
        if "எழுதுங்க" in text or "kadan" in text:
            return {"intent": "CREDIT", "gate_intent": "credit", "confidence": 0.94, "language": "ta", "probs": {}}
        if "கொடுத்துட்டான்" in text:
            return {"intent": "PAYMENT", "gate_intent": "payment", "confidence": 0.92, "language": "ta", "probs": {}}
        if "கணக்கு என்ன" in text:
            return {"intent": "BALANCE_QUERY", "gate_intent": "query", "confidence": 0.91, "language": "ta", "probs": {}}
        if "நினைவூட்டல்" in text:
            return {"intent": "REMINDER", "gate_intent": "remind", "confidence": 0.89, "language": "ta", "probs": {}}
        if "போன் நம்பர்" in text:
            return {"intent": "CUSTOMER_QUERY", "gate_intent": "query", "confidence": 0.88, "language": "ta", "probs": {}}
        return {"intent": "OTHER", "gate_intent": None, "confidence": 0.95, "language": "ta", "probs": {}}

    monkeypatch.setattr(indicbert, "predict_intent", fake_predict)

    # Tamil CREDIT
    r_credit = client.post("/api/nlp/predict", json={"transcript": "செல்விக்கு 500 ரூபாய் கடன் எழுதுங்க"}).json()
    assert r_credit["intent"] == "CREDIT"
    assert r_credit["customer_name"] == "Selvi"
    assert r_credit["amount"] == 500.0
    assert r_credit["currency"] == "INR"
    assert r_credit["requires_confirmation"] is True

    # Tamil PAYMENT
    r_pay = client.post("/api/nlp/predict", json={"transcript": "செல்வி 200 ரூபாய் கொடுத்துட்டான்"}).json()
    assert r_pay["intent"] == "PAYMENT"
    assert r_pay["amount"] == 200.0

    # BALANCE_QUERY
    r_bal = client.post("/api/nlp/predict", json={"transcript": "செல்வி கணக்கு என்ன"}).json()
    assert r_bal["intent"] == "BALANCE_QUERY"

    # REMINDER
    r_rem = client.post("/api/nlp/predict", json={"transcript": "செல்விக்கு நினைவூட்டல் அனுப்பு"}).json()
    assert r_rem["intent"] == "REMINDER"

    # CUSTOMER_QUERY
    r_cq = client.post("/api/nlp/predict", json={"transcript": "செல்வி போன் நம்பர் என்ன"}).json()
    assert r_cq["intent"] == "CUSTOMER_QUERY"

    # OTHER -> asks clarification, never saves
    r_other = client.post("/api/nlp/predict", json={"transcript": "வணக்கம் எப்படி இருக்கீங்க"}).json()
    assert r_other["intent"] == "OTHER"
    assert r_other["requires_confirmation"] is True

    # Tanglish utterance
    r_tan = client.post("/api/nlp/predict", json={"transcript": "Selvi-kku 1,250 kadan"}).json()
    assert r_tan["intent"] == "CREDIT"
    assert r_tan["amount"] == 1250.0


def test_indicbert_low_confidence_and_safety_gates(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Low-confidence IndicBERT output, unknown customer, missing amount, >2000 must trigger gate."""
    monkeypatch.setenv("NLP_BACKEND", "indicbert")
    monkeypatch.setattr(
        indicbert,
        "predict_intent",
        lambda text: {"intent": "CREDIT", "gate_intent": "credit", "confidence": 0.40, "language": "ta", "probs": {}},
    )

    # Low confidence falls back / asks clarification
    low = client.post("/api/ingest", json={"text": "செல்வி 150", "lang": "ta"}).json()
    assert low["needs_question"] is True

    # High confidence, but unknown customer + missing amount + >2000 still gated
    monkeypatch.setattr(
        indicbert,
        "predict_intent",
        lambda text: {"intent": "CREDIT", "gate_intent": "credit", "confidence": 0.95, "language": "ta", "probs": {}},
    )
    unk = client.post("/api/ingest", json={"text": "Vikram 500 kadan", "lang": "en"}).json()
    assert unk["question_type"] == "new_customer"

    no_amt = client.post("/api/ingest", json={"text": "Selvi kadan", "lang": "ta"}).json()
    assert no_amt["question_type"] == "missing_amount"

    amb = client.post("/api/ingest", json={"text": "Murugan 500 kadan", "lang": "ta"}).json()
    assert amb["question_type"] == "ambiguous_name"

    high = client.post("/api/ingest", json={"text": "Selvi 2500 kadan", "lang": "ta"}).json()
    assert high["question_type"] == "high_amount"


def test_nlp_predict_validation_and_missing_checkpoint(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty transcript returns 422; missing checkpoint fails safely without stack trace."""
    assert client.post("/api/nlp/predict", json={"transcript": "   "}).status_code == 422

    indicbert.reset_cache()
    monkeypatch.setenv("INDICBERT_MODEL_DIR", "/nonexistent/model/dir")
    status = indicbert.get_status()
    assert status["loaded"] == "no"
    assert "Traceback" not in status["reason"]


def test_settings_exposes_asr_engine_and_ml_primary_order(client: TestClient) -> None:
    """GET /api/settings exposes asr_engine and parser runs ML before rule fallback."""
    settings = client.get("/api/settings").json()
    assert settings["asr_engine"] in ("browser", "local", "none")

    from app.engine.parser import parse_utterance
    res = parse_utterance("Selvi settled 200 today")
    assert res["intent"] == "payment"
    assert res["nlp_backend"] == "ngram"
