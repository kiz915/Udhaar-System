"""Tests for Feature 10: Daily voice summary."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_daily_summary_seeded_day_ta_and_en(client: TestClient) -> None:
    """Daily summary includes today count, credit, payment, overdue count, and top collect-first."""
    c = client.post("/api/customers", json={"name": "TodayCust"}).json()
    client.post("/api/commit", json={"customer_id": c["id"], "type": "credit", "amount": 500})
    client.post("/api/commit", json={"customer_id": c["id"], "type": "payment", "amount": 200})

    en = client.get("/api/daily-summary?lang=en").json()
    assert en["today_count"] == 2
    assert en["today_credit"] == 500.0
    assert en["today_payment"] == 200.0
    assert "2 entries" in en["text_en"]
    assert "Rs 500 credit given" in en["text_en"]
    assert "Rs 200 collected" in en["text_en"]
    assert en["top_collect_first"] is not None

    ta = client.get("/api/daily-summary?lang=ta").json()
    assert "2 பதிவுகள்" in ta["text_ta"]
    assert ta["tamil_needs_review"] is True


def test_daily_summary_empty_day_and_never_mutates(client: TestClient) -> None:
    """Empty day returns clean zero-entry wording and never alters ledger data."""
    before = client.get("/api/ledger").json()
    res = client.get("/api/daily-summary?lang=en").json()
    assert res["today_count"] == 0
    assert "No entries recorded today" in res["text_en"]

    ta = client.get("/api/daily-summary?lang=ta").json()
    assert "இன்று பதிவுகள் இல்லை" in ta["text_ta"]

    after = client.get("/api/ledger").json()
    assert after == before


def test_daily_summary_disabled_flag(client: TestClient) -> None:
    """Disabling feature_daily_summary returns 403."""
    client.patch("/api/settings", json={"feature_daily_summary": False})
    res = client.get("/api/daily-summary?lang=en")
    assert res.status_code == 403


def test_shop_midnight(client, monkeypatch):
    from datetime import date
    from app import db
    from app.engine import promise

    monkeypatch.setattr(promise, "ist_today", lambda: date(2026, 1, 2))
    with db.get_conn() as conn:
        conn.execute("DELETE FROM transactions")
        for stamp, amount in [("2026-01-01T18:29:00Z", 10), ("2026-01-01T18:31:00Z", 20),
                              ("2026-01-02T18:29:00Z", 30), ("2026-01-02T18:30:00Z", 40)]:
            conn.execute("INSERT INTO transactions(customer_id,type,amount,created_at) VALUES (1,'credit',?,?)",
                         (amount, stamp))
    assert client.get("/api/ledger").json()["summary"]["today_credit"] == 50
