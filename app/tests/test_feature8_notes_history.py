"""Tests for Feature 8: Item notes and history readback."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient


def test_item_note_extracted_saved_and_in_statement(client: TestClient) -> None:
    """Parser extracts item note ('2 litre milk'), commit saves it, statement includes it."""
    ing = client.post("/api/ingest", json={"text": "Selvi 2 litre milk 120 kadan", "lang": "en"}).json()
    assert ing["amount"] == 120.0
    assert ing["note"] == "2 litre milk"

    cm = client.post(
        "/api/commit",
        json={
            "customer_id": ing["customer_id"],
            "type": "credit",
            "amount": 120.0,
            "note": "2 litre milk (edited)",
        },
    ).json()
    assert cm["transaction_id"] > 0

    detail = client.get(f"/api/customers/{ing['customer_id']}").json()
    assert detail["transactions"][0]["note"] == "2 litre milk (edited)"

    stmt = client.get(f"/api/customers/{ing['customer_id']}/statement?lang=en").json()
    assert "2 litre milk (edited)" in stmt["message"]


def test_history_readback_returns_last_five_order_and_no_writes(client: TestClient) -> None:
    """History readback returns up to 5 entries newest-first and never writes to ledger."""
    cust = client.post("/api/customers", json={"name": "HistCust"}).json()
    for amt in (10, 20, 30, 40, 50, 60):
        client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": amt, "note": f"item{amt}"})

    before = client.get("/api/ledger").json()["summary"]
    res = client.post("/api/ingest", json={"text": "HistCust last five entries", "lang": "en"}).json()
    assert res["intent"] == "history_readback"
    assert res["needs_question"] is False
    assert len(res["entries"]) == 5
    assert [e["amount"] for e in res["entries"]] == [60.0, 50.0, 40.0, 30.0, 20.0]

    ta = client.post("/api/ingest", json={"text": "HistCust கடைசி ஐந்து பதிவு", "lang": "ta"}).json()
    assert ta["intent"] == "history_readback"
    assert len(ta["entries"]) == 5

    after = client.get("/api/ledger").json()["summary"]
    assert after == before


def test_old_database_migration_adds_note_column(tmp_path: Path, monkeypatch) -> None:
    """Older transactions table without note column migrates cleanly."""
    db_file = tmp_path / "old_note.db"
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, phone TEXT, is_demo INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
        CREATE TABLE transactions (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id INTEGER NOT NULL, type TEXT NOT NULL, amount REAL NOT NULL, raw_text TEXT DEFAULT '', is_undone INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
        CREATE TABLE aliases (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id INTEGER NOT NULL, alias TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """
    )
    conn.close()
    monkeypatch.setenv("DB_PATH", str(db_file))
    import importlib
    from app import db as db_mod
    importlib.reload(db_mod)
    db_mod.init_db()
    with db_mod.get_conn() as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(transactions)").fetchall()}
    assert "note" in cols
