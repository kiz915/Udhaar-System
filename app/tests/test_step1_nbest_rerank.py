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


def test_nbest_ties_preserve_earlier_alternative(client: TestClient) -> None:
    """When two alternatives have equal score and confidence, top-1 (earlier) wins."""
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
    assert res["name"] == "Anand"
    assert res["amount"] == 200.0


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
