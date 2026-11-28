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


def test_credit_limit_guard_eod_csv_and_settle(client: TestClient) -> None:
    """Verify credit limit alert, EOD report, CSV export, and 1-tap settle."""
    cust = client.post("/api/customers", json={"name": "LimitTest", "credit_limit": 1000}).json()
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 800})

    # Adding 400 pushes balance to 1200 > 1000 limit -> triggers credit_limit gate
    gated = client.post("/api/ingest", json={"text": "LimitTest 400 kadan", "lang": "en"}).json()
    assert gated["needs_question"] is True
    assert gated["question_type"] == "credit_limit"

    # 1-tap settle zeroes balance
    settled = client.post(f"/api/customers/{cust['id']}/settle").json()
    assert settled["status"] == "settled"
    assert settled["new_balance"] == 0.0

    # CSV export & EOD report
    csv_res = client.get("/api/export/csv")
    assert csv_res.status_code == 200
    assert "LimitTest" in csv_res.text

    eod_res = client.get("/api/eod-report?lang=en").json()
    assert "Daily Closing Report" in eod_res["text"]


def test_edit_customer_edit_transaction_statement_and_delete(client: TestClient) -> None:
    """Verify full editability (customer + transaction), shareable statement, and delete."""
    cust = client.post("/api/customers", json={"name": "EditMe", "phone": "9999900000"}).json()
    cid = cust["id"]

    upd_cust = client.patch(
        f"/api/customers/{cid}",
        json={"name": "EditMe Updated", "phone": "9888811111", "credit_limit": 8000},
    )
    assert upd_cust.status_code == 200
    assert upd_cust.json()["name"] == "EditMe Updated"
    assert upd_cust.json()["credit_limit"] == 8000.0

    tx = client.post("/api/commit", json={"customer_id": cid, "type": "credit", "amount": 200, "raw_text": "milk"}).json()
    upd_tx = client.patch(f"/api/transactions/{tx['transaction_id']}", json={"amount": 350, "raw_text": "milk + rice"})
    assert upd_tx.status_code == 200
    assert upd_tx.json()["new_balance"] == 350.0

    stmt = client.get(f"/api/customers/{cid}/statement?lang=en").json()
    assert "350" in stmt["message"]
    assert stmt["wa_me_url"].startswith("https://wa.me/919888811111?text=")

    assert client.delete(f"/api/customers/{cid}").status_code == 200
