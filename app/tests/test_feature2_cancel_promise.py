"""Tests for Feature 2: Voice cancel, promise-to-pay, Asia/Kolkata date resolver, and DB migration."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from app.engine.promise import ist_today, resolve_promise_date


def test_old_database_migration_adds_promised_date(tmp_path: Path, monkeypatch) -> None:
    """An older SQLite DB without promised_date migrates cleanly on init_db()."""
    db_file = tmp_path / "old_udhaar.db"
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            phone TEXT,
            is_demo INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER NOT NULL,
            type TEXT NOT NULL,
            amount REAL NOT NULL,
            raw_text TEXT DEFAULT '',
            is_undone INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE aliases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER NOT NULL,
            alias TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO customers (name, phone, is_demo, created_at) VALUES ('OldCust', '9876543210', 0, '2026-01-01T00:00:00Z');
        """
    )
    conn.close()

    monkeypatch.setenv("DB_PATH", str(db_file))
    import importlib
    from app import db as db_mod
    importlib.reload(db_mod)
    db_mod.init_db()

    with db_mod.get_conn() as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(customers)").fetchall()}
    assert "promised_date" in cols
    assert "credit_limit" in cols


def test_voice_cancel_undo_latest_and_redo(client: TestClient) -> None:
    """Voice cancel phrases map to cancel; undo-latest & redo work within 10 minutes."""
    for phrase in ("cancel", "undo", "cancel that", "last one cancel pannu", "வேண்டாம்"):
        res = client.post("/api/ingest", json={"text": phrase, "lang": "ta"}).json()
        assert res["intent"] == "cancel"

    cust = client.post("/api/customers", json={"name": "CancelCust"}).json()
    cm = client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 250}).json()

    undone = client.post("/api/undo-latest").json()
    assert undone["transaction_id"] == cm["transaction_id"]
    assert undone["is_undone"] is True
    assert undone["new_balance"] == 0.0

    restored = client.post("/api/redo", json={"transaction_id": cm["transaction_id"]}).json()
    assert restored["is_undone"] is False
    assert restored["new_balance"] == 250.0


def test_promise_date_phrases_and_past_date_rejected(client: TestClient) -> None:
    """Date phrases resolve in Asia/Kolkata; past dates are rejected."""
    ref = date(2026, 11, 28)  # Saturday
    assert resolve_promise_date("Murugan today kudupen", today=ref) == ("2026-11-28", None)
    assert resolve_promise_date("Murugan naalaikku tharuven", today=ref) == ("2026-11-29", None)
    assert resolve_promise_date("Murugan Friday kudupen", today=ref) == ("2026-12-04", None)
    assert resolve_promise_date("Murugan next week tharuven", today=ref) == ("2026-12-05", None)
    assert resolve_promise_date("Murugan month end kudupen", today=ref) == ("2026-11-30", None)
    assert resolve_promise_date("Murugan yesterday kudupen", today=ref) == (None, "past_date")

    cust = client.post("/api/customers", json={"name": "PromiseCust"}).json()
    past_iso = (ist_today() - timedelta(days=1)).isoformat()
    bad = client.post(f"/api/customers/{cust['id']}/promise", json={"promised_date": past_iso})
    assert bad.status_code == 422


def test_promise_skips_overdue_and_broken_promise_ranks_first(client: TestClient) -> None:
    """Future promise skips overdue flag; broken promise (past date) ranks first."""
    c_future = client.post("/api/customers", json={"name": "FutureProm"}).json()
    client.post("/api/commit", json={"customer_id": c_future["id"], "type": "credit", "amount": 500})
    future_iso = (ist_today() + timedelta(days=3)).isoformat()
    client.post(f"/api/customers/{c_future['id']}/promise", json={"promised_date": future_iso})

    c_broken = client.post("/api/customers", json={"name": "BrokenProm"}).json()
    client.post("/api/commit", json={"customer_id": c_broken["id"], "type": "credit", "amount": 300})
    past_iso = (ist_today() - timedelta(days=2)).isoformat()
    from app import db as db_mod
    with db_mod.get_conn() as conn:
        conn.execute("UPDATE customers SET promised_date = ? WHERE id = ?", (past_iso, c_broken["id"]))

    ledger = client.get("/api/ledger").json()["customers"]
    future_row = next(c for c in ledger if c["id"] == c_future["id"])
    assert future_row["overdue"] is False
    assert ledger[0]["id"] == c_broken["id"]
    assert ledger[0]["promise_broken"] is True
