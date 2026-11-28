"""Tests for Feature 9: Optional 4-digit PIN lock (PBKDF2-HMAC)."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_pin_disabled_by_default_and_app_works(client: TestClient) -> None:
    """PIN lock defaults to OFF and core ledger works normally."""
    s = client.get("/api/settings").json()
    assert s["feature_pin_lock"] is False
    assert s["has_pin"] is False
    assert s["pin_idle_minutes"] == 5

    res = client.post("/api/ingest", json={"text": "Selvi 150 kadan", "lang": "ta"})
    assert res.status_code == 200


def test_pin_set_verify_and_never_stored_plaintext(client: TestClient) -> None:
    """Setting 4-digit PIN stores salted PBKDF2 hash, never plain text."""
    bad = client.post("/api/pin/set", json={"pin": "12ab"})
    assert bad.status_code == 422

    ok = client.post("/api/pin/set", json={"pin": "4321"})
    assert ok.status_code == 200
    assert ok.json()["enabled"] is True

    from app import db as db_mod
    with db_mod.get_conn() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = 'pin_hash'").fetchone()
    assert row is not None
    assert "4321" not in row["value"]
    assert ":" in row["value"]

    ver = client.post("/api/pin/verify", json={"pin": "4321"}).json()
    assert ver["verified"] is True


def test_wrong_pin_adds_growing_delay_and_forgot_pin_requires_confirm(client: TestClient) -> None:
    """Wrong PIN attempts add growing delay; Forgot PIN reset requires confirm=true."""
    client.post("/api/pin/set", json={"pin": "1234"})

    from app import db as db_mod
    r1 = db_mod.verify_pin("0000", now_ts=1000.0)
    assert r1["verified"] is False
    assert r1["retry_after_sec"] == 1

    # Attempt during cooldown is rejected
    r_cool = db_mod.verify_pin("1234", now_ts=1000.5)
    assert r_cool["verified"] is False
    assert r_cool["locked"] is True

    # After cooldown, second wrong attempt doubles delay to 2s
    r2 = db_mod.verify_pin("0000", now_ts=1002.0)
    assert r2["verified"] is False
    assert r2["retry_after_sec"] == 2

    # Reset requires confirm=true
    no_conf = client.post("/api/pin/reset-app", json={"confirm": False})
    assert no_conf.status_code == 400
    yes_conf = client.post("/api/pin/reset-app", json={"confirm": True})
    assert yes_conf.status_code == 200
