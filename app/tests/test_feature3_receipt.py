"""Tests for Feature 3: Payment receipt message."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_receipt_partial_payment_balance_text(client: TestClient) -> None:
    """Partial payment receipt includes paid amount, remaining balance, and wa.me link."""
    cust = client.post("/api/customers", json={"name": "RecPartial", "phone": "9876543210"}).json()
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 500})
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "payment", "amount": 200})

    res = client.get(f"/api/receipt/{cust['id']}?amount=200&lang=en").json()
    assert res["is_settled"] is False
    assert "200" in res["message"]
    assert "300" in res["message"]
    assert res["has_phone"] is True
    assert res["wa_me_url"].startswith("https://wa.me/919876543210?text=")


def test_receipt_full_settlement_text(client: TestClient) -> None:
    """Full settlement receipt shows all clear wording in Tamil and English."""
    cust = client.post("/api/customers", json={"name": "RecFull", "phone": "9840112233"}).json()
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 400})
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "payment", "amount": 400})

    en = client.get(f"/api/receipt/{cust['id']}?amount=400&lang=en").json()
    assert en["is_settled"] is True
    assert "all clear" in en["message"].lower()

    ta = client.get(f"/api/receipt/{cust['id']}?amount=400&lang=ta").json()
    assert ta["is_settled"] is True
    assert "all clear" in ta["message"].lower()
    assert ta["tamil_needs_review"] is True


def test_receipt_no_phone_fallback_and_disabled_flag(client: TestClient) -> None:
    """No phone returns has_phone=False and wa_me_url=None; disabled flag returns 403."""
    cust = client.post("/api/customers", json={"name": "RecNoPhone"}).json()
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 100})
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "payment", "amount": 50})

    res = client.get(f"/api/receipt/{cust['id']}?amount=50&lang=en").json()
    assert res["has_phone"] is False
    assert res["wa_me_url"] is None

    client.patch("/api/settings", json={"feature_payment_receipt": False})
    off = client.get(f"/api/receipt/{cust['id']}?amount=50&lang=en")
    assert off.status_code == 403

