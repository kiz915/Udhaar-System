"""Tests for SQLite ledger, commit, undo, aliases, reminders, and settings."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_file = tmp_path / "test_udhaar.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    from app import db
    from app.main import app

    db.init_db()
    with TestClient(app) as c:
        yield c


def test_healthz(client: TestClient) -> None:
    assert client.get("/healthz").status_code == 200
    assert client.get("/health").status_code == 200


def test_seed_demo_customers_and_overdue_sort(client: TestClient) -> None:
    res = client.get("/api/ledger")
    assert res.status_code == 200
    customers = res.json()["customers"]
    assert len(customers) >= 4
    assert all(c["is_demo"] is True for c in customers)
    # Overdue customers must appear before non-overdue ones
    seen_non_overdue = False
    for c in customers:
        if not c["overdue"]:
            seen_non_overdue = True
        else:
            assert not seen_non_overdue


def test_commit_and_undo_transaction(client: TestClient) -> None:
    created = client.post("/api/customers", json={"name": "Ramesh", "phone": "9876543211"}).json()
    cid = created["id"]

    c_res = client.post(
        "/api/commit",
        json={"customer_id": cid, "type": "credit", "amount": 150, "raw_text": "Ramesh-ukku 150 kadan"},
    )
    assert c_res.status_code == 200
    assert c_res.json()["new_balance"] == 150.0
    tx_id = c_res.json()["transaction_id"]

    p_res = client.post(
        "/api/commit",
        json={"customer_id": cid, "type": "payment", "amount": 50, "raw_text": "Ramesh 50 paid"},
    )
    assert p_res.status_code == 200
    assert p_res.json()["new_balance"] == 100.0

    u_res = client.post("/api/undo", json={"transaction_id": tx_id})
    assert u_res.status_code == 200
    assert u_res.json()["new_balance"] == -50.0


def test_remind_with_and_without_phone(client: TestClient) -> None:
    with_phone = client.post("/api/customers", json={"name": "Arun", "phone": "9876511111"}).json()
    client.post("/api/commit", json={"customer_id": with_phone["id"], "type": "credit", "amount": 200})

    r1 = client.get(f"/api/remind/{with_phone['id']}?lang=ta")
    assert r1.status_code == 200
    data1 = r1.json()
    assert data1["has_phone"] is True
    assert data1["wa_me_url"].startswith("https://wa.me/919876511111?text=")
    assert "200" in data1["message"]

    no_phone = client.post("/api/customers", json={"name": "Bala"}).json()
    client.post("/api/commit", json={"customer_id": no_phone["id"], "type": "credit", "amount": 75})
    r2 = client.get(f"/api/remind/{no_phone['id']}?lang=en")
    assert r2.status_code == 200
    assert r2.json()["has_phone"] is False
    assert r2.json()["wa_me_url"] is None


def test_alias_and_settings(client: TestClient) -> None:
    cust = client.post("/api/customers", json={"name": "Senthil"}).json()
    a_res = client.post("/api/alias", json={"customer_id": cust["id"], "alias": "senthil anna"})
    assert a_res.status_code == 200

    detail = client.get(f"/api/customers/{cust['id']}").json()
    assert "senthil anna" in detail["aliases"]

    s_res = client.post("/api/settings", json={"shop_name": "Balaji Mart", "overdue_days": 5})
    assert s_res.status_code == 200
    assert s_res.json()["shop_name"] == "Balaji Mart"
    assert s_res.json()["overdue_days"] == 5


def test_demo_reset(client: TestClient) -> None:
    ledger = client.get("/api/ledger").json()["customers"]
    demo_cust = next(c for c in ledger if c["is_demo"])
    client.post("/api/commit", json={"customer_id": demo_cust["id"], "type": "credit", "amount": 500})

    reset_res = client.post("/api/demo/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["status"] == "ok"
    restored = reset_res.json()["customers"]
    assert any(c["name"] == "Murugan S" and c["balance"] == 450.0 and c["is_demo"] for c in restored)


def test_shop_reset_clears_all_customers(client: TestClient) -> None:
    """POST /api/shop/reset clears all customers and balances without re-seeding demo data."""
    client.post("/api/customers", json={"name": "Anand", "phone": "9876543211"})
    res = client.post("/api/shop/reset")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert res.json()["customers"] == []
    ledger = client.get("/api/ledger").json()
    assert ledger["customers"] == []
    assert ledger["summary"]["total_pending"] == 0.0
