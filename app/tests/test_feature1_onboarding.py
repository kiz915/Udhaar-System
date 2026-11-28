"""Tests for Feature 1: First-run voice onboarding."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_onboarding_skip_works(client: TestClient) -> None:
    """First launch has onboarding_completed=False; skip sets it True without enabling demo."""
    s0 = client.get("/api/settings").json()
    assert s0["feature_onboarding"] is True
    assert s0["onboarding_completed"] is False
    assert s0["show_demo_data"] is False

    skipped = client.post("/api/onboarding/skip").json()
    assert skipped["onboarding_completed"] is True
    assert skipped["show_demo_data"] is False


def test_onboarding_invalid_upi_rejected(client: TestClient) -> None:
    """Invalid UPI ID formats (missing @handle) must be rejected with 422."""
    bad = client.patch("/api/settings", json={"upi_id": "not-a-upi-id"})
    assert bad.status_code == 422

    bad2 = client.patch("/api/settings", json={"upi_id": "a@b"})
    assert bad2.status_code == 422

    ok = client.patch("/api/settings", json={"upi_id": "kaveri.shop@okicici", "onboarding_completed": True})
    assert ok.status_code == 200
    assert ok.json()["upi_id"] == "kaveri.shop@okicici"


def test_onboarding_phone_normalized_to_plus91(client: TestClient) -> None:
    """10-digit or +91 Indian phone numbers normalize to +91XXXXXXXXXX; invalid rejected."""
    c1 = client.post("/api/customers", json={"name": "Anand", "phone": "9876543210"})
    assert c1.status_code == 201
    assert c1.json()["phone"] == "+919876543210"

    c2 = client.post("/api/customers", json={"name": "Bala", "phone": "+91 98401-12233"})
    assert c2.status_code == 201
    assert c2.json()["phone"] == "+919840112233"

    bad = client.post("/api/customers", json={"name": "Invalid", "phone": "12345"})
    assert bad.status_code == 422


def test_onboarding_try_demo_enables_demo_customers(client: TestClient) -> None:
    """Tapping Try demo data enables show_demo_data and returns demo customers."""
    res = client.post("/api/onboarding/try-demo")
    assert res.status_code == 200
    assert len(res.json()["customers"]) >= 4
    s = client.get("/api/settings").json()
    assert s["show_demo_data"] is True
    assert s["onboarding_completed"] is True
