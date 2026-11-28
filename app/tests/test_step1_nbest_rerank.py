"""Tests for Step 1: Customer-aware N-best reranking."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_nbest_picks_saved_customer_and_amount_alternative(client: TestClient) -> None:
    """Reranker picks the alternative matching a saved customer/alias + valid amount."""
    res = client.post(
        "/api/ingest",
        json={
            "text": "chelvi 150",
            "lang": "ta",
            "alternatives": ["unknownperson 150", "Selvi 150 kadan"],
        },
    ).json()
    assert res["name"] == "Selvi"
    assert res["amount"] == 150.0
    assert res["needs_question"] is False


def test_nbest_conflicting_customers_require_a_choice(client: TestClient) -> None:
    """Competing customers must be explicitly disambiguated."""
    client.post("/api/customers", json={"name": "Anand"})
    client.post("/api/customers", json={"name": "Bala"})
    res = client.post(
        "/api/ingest",
        json={
            "text": "Anand 200 kadan",
            "lang": "en",
            "alternatives": ["Anand 200 kadan", "Bala 300 kadan"],
        },
    ).json()
    assert res["question_type"] == "entry_choice"
    assert [c["text"] for c in res["choices"]] == ["Anand 200 kadan", "Bala 300 kadan"]


def test_nbest_no_alternatives_and_all_unclear(client: TestClient) -> None:
    """No alternatives falls back to text; all-unclear alternatives still ask."""
    single = client.post("/api/ingest", json={"text": "Selvi 100 kadan", "lang": "en", "alternatives": []}).json()
    assert single["name"] == "Selvi"
    assert single["needs_question"] is False

    unclear = client.post(
        "/api/ingest",
        json={
            "text": "hello",
            "lang": "en",
            "alternatives": ["hello", "good morning", "murugan 100"],
        },
    ).json()
    assert unclear["needs_question"] is True


def test_spoken_amounts_and_session_isolation(client):
    for text, intent, amount in [
        ("Selvi ₹15 illa ₹50 kadan", "credit", 50),
        ("Selvi balance 500 paid 200", "payment", 200),
        ("Selvi 500 baaki 200 kuduthaanga", "payment", 200),
        ("Selvi 12.50 kadan", "credit", 12.5),
    ]:
        row = client.post("/api/ingest", json={"text": text}).json()
        assert (row["name"], row["intent"], row["amount"]) == ("Selvi", intent, amount)

    texts = ["Selvi 15 kadan", "Selvi 50 kadan"]
    headers = {"X-Session-Id": "spoken-choice"}
    from app.engine import gate
    gate._session_save("spoken-choice", {"spoken_name": "Selvi", "intent": "credit"})
    before = gate._SESSION["spoken-choice"].copy()
    row = client.post("/api/ingest", json={"text": texts[0], "alternatives": texts}, headers=headers).json()
    assert gate._SESSION["spoken-choice"] == before
    assert [c["label"] for c in row["choices"]] == ["₹15", "₹50"]
    confirmed = client.post("/api/ingest", json={"text": row["choices"][1]["text"]}, headers=headers).json()
    assert (confirmed["amount"], confirmed["needs_question"]) == (50, False)
    assert "spoken-choice" not in gate._SESSION
