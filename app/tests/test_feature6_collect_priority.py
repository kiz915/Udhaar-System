"""Tests for Feature 6: Collection priority list."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.engine.promise import ist_today


def test_collect_priority_ordering_and_top_5(client: TestClient) -> None:
    """Collect-first orders by balance * (1 + days_overdue / 30) and caps at 5."""
    from app import db as db_mod

    # Add 6 customers with different balances/ages
    old_20 = (datetime.now(timezone.utc) - timedelta(days=20)).isoformat()
    old_5 = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()

    c_high = client.post("/api/customers", json={"name": "HighScore"}).json()
    tx1 = client.post("/api/commit", json={"customer_id": c_high["id"], "type": "credit", "amount": 1200}).json()
    with db_mod.get_conn() as conn:
        conn.execute("UPDATE transactions SET created_at = ? WHERE id = ?", (old_20, tx1["transaction_id"]))

    c_low = client.post("/api/customers", json={"name": "LowScore"}).json()
    tx2 = client.post("/api/commit", json={"customer_id": c_low["id"], "type": "credit", "amount": 200}).json()
    with db_mod.get_conn() as conn:
        conn.execute("UPDATE transactions SET created_at = ? WHERE id = ?", (old_5, tx2["transaction_id"]))

    res = client.get("/api/collect-priority?limit=5").json()
    assert res["enabled"] is True
    items = res["items"]
    assert len(items) <= 5
    assert items[0]["name"] == "HighScore"
    assert "Rs 1,200" in items[0]["explanation_en"]


def test_collect_priority_exclusions(client: TestClient) -> None:
    """Snoozed, do_not_remind, and future-promised customers are excluded."""
    c_snooze = client.post("/api/customers", json={"name": "ExSnooze"}).json()
    c_dnr = client.post("/api/customers", json={"name": "ExDnr"}).json()
    c_prom = client.post("/api/customers", json={"name": "ExProm"}).json()
    for c in (c_snooze, c_dnr, c_prom):
        client.post("/api/commit", json={"customer_id": c["id"], "type": "credit", "amount": 5000})

    future = (ist_today() + timedelta(days=3)).isoformat()
    client.patch(f"/api/customers/{c_snooze['id']}", json={"snooze_until": future})
    client.patch(f"/api/customers/{c_dnr['id']}", json={"do_not_remind": True})
    client.post(f"/api/customers/{c_prom['id']}/promise", json={"promised_date": future})

    ids = {it["id"] for it in client.get("/api/collect-priority").json()["items"]}
    assert c_snooze["id"] not in ids
    assert c_dnr["id"] not in ids
    assert c_prom["id"] not in ids


def test_collect_priority_tie_broken_by_older_activity(client: TestClient) -> None:
    """Equal scores break ties by older last_activity first."""
    from app import db as db_mod

    c_newer = client.post("/api/customers", json={"name": "TieNewer"}).json()
    tx_n = client.post("/api/commit", json={"customer_id": c_newer["id"], "type": "credit", "amount": 3000}).json()
    c_older = client.post("/api/customers", json={"name": "TieOlder"}).json()
    tx_o = client.post("/api/commit", json={"customer_id": c_older["id"], "type": "credit", "amount": 3000}).json()

    t_new = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    t_old = (datetime.now(timezone.utc) - timedelta(days=2, hours=5)).isoformat()
    with db_mod.get_conn() as conn:
        conn.execute("UPDATE transactions SET created_at = ? WHERE id = ?", (t_new, tx_n["transaction_id"]))
        conn.execute("UPDATE transactions SET created_at = ? WHERE id = ?", (t_old, tx_o["transaction_id"]))

    items = client.get("/api/collect-priority?limit=5").json()["items"]
    names = [it["name"] for it in items]
    assert names.index("TieOlder") < names.index("TieNewer")

