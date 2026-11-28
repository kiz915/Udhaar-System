"""Tests for live intent-correction learning and 'forget this'."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.engine import nlp_classifier


def test_intent_correction_learns_live_and_forgets(client: TestClient) -> None:
    """New phrasing is wrong before correction, right after, and reverts on forget."""
    nlp_classifier.reload_classifier([])

    # Phrasing predicted as 'credit' initially ("later" appears in credit training)
    novel = "Selvi 150 later"
    before = client.post("/api/ingest", json={"text": novel, "lang": "en"}).json()
    assert before["intent"] == "credit"

    # Owner corrects intent -> payment
    corr_res = client.post(
        "/api/intent-correction",
        json={"utterance": novel, "corrected_intent": "payment"},
    )
    assert corr_res.status_code == 201
    corr_id = corr_res.json()["id"]

    # Immediately right without restart
    after = client.post("/api/ingest", json={"text": novel, "lang": "en"}).json()
    assert after["intent"] == "payment"
    assert after["amount"] == 150.0
    assert after["name"] == "Selvi"

    # Forget this -> reverts to pre-correction prediction
    del_res = client.delete(f"/api/intent-corrections/{corr_id}")
    assert del_res.status_code == 200
    reverted = client.post("/api/ingest", json={"text": novel, "lang": "en"}).json()
    assert reverted["intent"] == "credit"
