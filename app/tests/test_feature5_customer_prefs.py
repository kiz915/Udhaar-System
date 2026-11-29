"""Tests for Feature 5: Per-customer reminder preferences."""

from __future__ import annotations

from datetime import timedelta

from fastapi.testclient import TestClient

from app.engine.promise import ist_today


def test_customer_reminder_language_used_by_remind_and_receipt(client: TestClient) -> None:
    """Customer reminder_language overrides default_lang in /api/remind and /api/receipt."""
    cust = client.post("/api/customers", json={"name": "PrefLangCust", "phone": "9876543210"}).json()
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 500})
    client.patch(f"/api/customers/{cust['id']}", json={"reminder_language": "en"})

    rem = client.get(f"/api/remind/{cust['id']}").json()
    assert rem["lang"] == "en"
    assert "balance of Rs 500" in rem["message"]

    client.post("/api/commit", json={"customer_id": cust["id"], "type": "payment", "amount": 200})
    rec = client.get(f"/api/receipt/{cust['id']}?amount=200").json()
    assert rec["lang"] == "en"
    assert "Received Rs 200" in rec["message"]


def test_snooze_and_do_not_remind_hide_from_queue_but_keep_in_ledger(client: TestClient) -> None:
    """Snoozed and do_not_remind customers are excluded from /api/remind-queue but visible in /api/ledger."""
    from app import db as db_mod

    c_snooze = client.post("/api/customers", json={"name": "SnoozeCust"}).json()
    c_dnr = client.post("/api/customers", json={"name": "DnrCust"}).json()
    for c in (c_snooze, c_dnr):
        tx = client.post("/api/commit", json={"customer_id": c["id"], "type": "credit", "amount": 400}).json()
        with db_mod.get_conn() as conn:
            conn.execute("UPDATE transactions SET created_at = '2026-01-01T00:00:00+00:00' WHERE id = ?", (tx["transaction_id"],))

    tomorrow = (ist_today() + timedelta(days=1)).isoformat()
    client.patch(f"/api/customers/{c_snooze['id']}", json={"snooze_until": tomorrow})
    client.patch(f"/api/customers/{c_dnr['id']}", json={"do_not_remind": True})

    ledger = client.get("/api/ledger").json()["customers"]
    snooze_row = next(c for c in ledger if c["id"] == c_snooze["id"])
    dnr_row = next(c for c in ledger if c["id"] == c_dnr["id"])
    assert snooze_row["is_snoozed"] is True
    assert snooze_row["remind_hidden"] is True
    assert dnr_row["do_not_remind"] is True
    assert dnr_row["remind_hidden"] is True

    queue_ids = {c["id"] for c in client.get("/api/remind-queue").json()["customers"]}
    assert c_snooze["id"] not in queue_ids
    assert c_dnr["id"] not in queue_ids


def test_prefs_combined_with_promise_date(client: TestClient) -> None:
    """Future promise date + reminder_language work together without breaking queue exclusion."""
    from app import db as db_mod

    cust = client.post("/api/customers", json={"name": "ComboCust"}).json()
    tx = client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 600}).json()
    with db_mod.get_conn() as conn:
        conn.execute("UPDATE transactions SET created_at = '2026-01-01T00:00:00+00:00' WHERE id = ?", (tx["transaction_id"],))

    future = (ist_today() + timedelta(days=2)).isoformat()
    client.patch(f"/api/customers/{cust['id']}", json={"reminder_language": "en"})
    client.post(f"/api/customers/{cust['id']}/promise", json={"promised_date": future})

    queue_ids = {c["id"] for c in client.get("/api/remind-queue").json()["customers"]}
    assert cust["id"] not in queue_ids

