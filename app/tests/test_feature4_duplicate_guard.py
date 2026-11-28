"""Tests for Feature 4: Duplicate-entry guard (separate from idempotency_key)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient


def test_duplicate_entry_asks_inside_window(client: TestClient) -> None:
    """Same customer, type, and amount within 120s triggers duplicate_entry question."""
    cust = client.post("/api/customers", json={"name": "DupGuardCust"}).json()
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 150})

    res = client.post("/api/ingest", json={"text": "DupGuardCust 150 kadan", "lang": "en"}).json()
    assert res["needs_question"] is True
    assert res["question_type"] == "duplicate_entry"
    assert "Same entry saved just now" in res["question"]


def test_duplicate_entry_allows_outside_window_and_different_amount(client: TestClient) -> None:
    """Outside window or different amount does not trigger duplicate_entry."""
    cust = client.post("/api/customers", json={"name": "DupWinCust"}).json()
    cm = client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 150}).json()

    # Different amount saves cleanly
    diff_amt = client.post("/api/ingest", json={"text": "DupWinCust 200 kadan", "lang": "en"}).json()
    assert diff_amt["needs_question"] is False

    # Move previous transaction timestamp outside 120s window
    from app import db as db_mod
    old_ts = (datetime.now(timezone.utc) - timedelta(seconds=200)).isoformat()
    with db_mod.get_conn() as conn:
        conn.execute("UPDATE transactions SET created_at = ? WHERE id = ?", (old_ts, cm["transaction_id"]))

    outside = client.post("/api/ingest", json={"text": "DupWinCust 150 kadan", "lang": "en"}).json()
    assert outside["needs_question"] is False


def test_idempotency_key_still_deduplicates_retries(client: TestClient) -> None:
    """Network retry with the same idempotency_key still returns duplicate_prevented=True."""
    cust = client.post("/api/customers", json={"name": "IdemCust"}).json()
    payload = {"customer_id": cust["id"], "type": "credit", "amount": 150, "idempotency_key": "retry-key-4"}
    r1 = client.post("/api/commit", json=payload).json()
    r2 = client.post("/api/commit", json=payload).json()
    assert r1["duplicate_prevented"] is False
    assert r2["duplicate_prevented"] is True
    assert r1["transaction_id"] == r2["transaction_id"]



def test_retry_key_conflict_preserves_original_entry(client):
    customer = client.post("/api/customers", json={"name": "Retry Test"}).json()
    payload = {"customer_id": customer["id"], "type": "payment", "amount": 10, "idempotency_key": "same"}
    assert client.post("/api/commit", json=payload).status_code == 200
    assert client.post("/api/commit", json={**payload, "amount": 20}).status_code == 409
    assert client.get(f"/api/customers/{customer['id']}").json()["balance"] == -10
