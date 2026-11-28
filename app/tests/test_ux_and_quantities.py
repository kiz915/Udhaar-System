"""Tests for quantity-aware amount extraction, daily summary, and batch dictation."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.engine.parser import extract_amount, parse_utterance


def test_quantity_units_ignored_and_prices_summed() -> None:
    """'2 litre milk 120 kadan' must extract 120 (not 2), and multi-item prices sum."""
    amt1, conf1, _ = extract_amount("Selvi 2 litre milk 120 kadan")
    assert amt1 == 120.0
    assert conf1 == 0.95

    amt2, conf2, _ = extract_amount("Selvi milk 120 bread 40 kadan")
    assert amt2 == 160.0
    assert conf2 == 0.80

    p = parse_utterance("Selvi 2 kg sugar 90 kadan")
    assert p["amount"] == 90.0
    assert p["intent"] == "credit"


def test_ledger_includes_daily_summary(client: TestClient) -> None:
    """GET /api/ledger returns summary with today_credit, today_payment, total_pending, overdue_count."""
    res = client.get("/api/ledger").json()
    assert "summary" in res
    s = res["summary"]
    assert "today_credit" in s
    assert "today_payment" in s
    assert s["total_pending"] > 0


def test_batch_ingest_endpoint(client: TestClient) -> None:
    """POST /api/ingest/batch splits multi-entry Wispr Flow dictation cleanly."""
    res = client.post(
        "/api/ingest/batch",
        json={"text": "Selvi 100 kadan, Karthik 50 varavu", "lang": "ta"},
    )
    assert res.status_code == 200
    items = res.json()["items"]
    assert len(items) == 2
    assert items[0]["name"] == "Selvi"
    assert items[0]["amount"] == 100.0
    assert items[0]["intent"] == "credit"
    assert items[1]["name"] == "Karthik"
    assert items[1]["amount"] == 50.0
    assert items[1]["intent"] == "payment"


def test_nbest_alternatives_reranking(client: TestClient) -> None:
    """When primary transcript is garbled, /api/ingest picks the best matching alternative."""
    res = client.post(
        "/api/ingest",
        json={
            "text": "sell we 150 kadan",
            "alternatives": ["sell we 150 kadan", "Selvi 150 kadan"],
            "lang": "ta",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["name"] == "Selvi"
    assert data["amount"] == 150.0
    assert data["intent"] == "credit"
    assert data["needs_question"] is False
