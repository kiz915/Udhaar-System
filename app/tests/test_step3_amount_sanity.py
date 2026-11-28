"""Tests for Step 3: Amount sanity check (>8x median or 1-digit add/remove, skip <3 entries)."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_amount_sanity_skips_when_fewer_than_three_entries(client: TestClient) -> None:
    """Customers with < 3 entries skip the amount sanity check."""
    cust = client.post("/api/customers", json={"name": "SanitySkip"}).json()
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 50})
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 60})

    # 500 is > 8x 55, but only 2 entries exist -> should NOT trigger amount_sanity
    res = client.post("/api/ingest", json={"text": "SanitySkip 500 kadan", "lang": "en"}).json()
    assert res["question_type"] != "amount_sanity"
    assert res["needs_question"] is False


def test_amount_sanity_triggers_on_8x_median_and_one_digit_edit(client: TestClient) -> None:
    """Triggers 'Rs X, is that right?' on >8x median or 1-digit add/remove when >=3 entries exist."""
    cust = client.post("/api/customers", json={"name": "SanityCheck"}).json()
    for amt in (100, 110, 120):
        client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": amt})

    # > 8x median (median=110, 8x=880 -> 950 triggers)
    outlier = client.post("/api/ingest", json={"text": "SanityCheck 950 kadan", "lang": "en"}).json()
    assert outlier["needs_question"] is True
    assert outlier["question_type"] == "amount_sanity"
    assert "is that right?" in outlier["question"]

    # 1 digit added: 100 -> 1000
    added = client.post("/api/ingest", json={"text": "SanityCheck 1000 kadan", "lang": "en"}).json()
    assert added["needs_question"] is True
    assert added["question_type"] == "amount_sanity"

    # 1 digit removed: 100 -> 10
    removed = client.post("/api/ingest", json={"text": "SanityCheck 10 kadan", "lang": "en"}).json()
    assert removed["needs_question"] is True
    assert removed["question_type"] == "amount_sanity"


def test_amount_sanity_respects_disabled_flag(client: TestClient) -> None:
    """Disabling feature_amount_sanity skips the check even for >8x median."""
    cust = client.post("/api/customers", json={"name": "SanityOff"}).json()
    for amt in (100, 100, 100):
        client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": amt})

    client.patch("/api/settings", json={"feature_amount_sanity": False})
    res = client.post("/api/ingest", json={"text": "SanityOff 1000 kadan", "lang": "en"}).json()
    assert res["question_type"] != "amount_sanity"
    assert res["needs_question"] is False
