"""Safety regression tests for Step 4: OTHER, queries, credit_limit, batch splitting, and RERANK_NBEST."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_other_intent_never_creates_transaction(client: TestClient, monkeypatch) -> None:
    """Intent OTHER (or unrecognised chitchat) must never create a transaction."""
    before = client.get("/api/ledger").json()["summary"]

    # Even if IndicBERT predicts OTHER, gate must not emit credit/payment
    from app.engine import indicbert

    monkeypatch.setattr(
        indicbert,
        "predict_intent",
        lambda _text: {
            "intent": "OTHER",
            "gate_intent": None,
            "confidence": 0.98,
            "language": "ta",
            "probs": {"OTHER": 0.98},
        },
    )
    res = client.post("/api/ingest", json={"text": "வணக்கம் எப்படி இருக்கீங்க", "lang": "ta"}).json()
    assert res["intent"] not in ("credit", "payment")
    assert res["needs_question"] is True

    # /api/commit rejects non-credit/payment types
    bad_commit = client.post("/api/commit", json={"customer_id": 1, "type": "OTHER", "amount": 100})
    assert bad_commit.status_code == 422

    after = client.get("/api/ledger").json()["summary"]
    assert after["today_credit"] == before["today_credit"]
    assert after["today_payment"] == before["today_payment"]
    assert after["total_pending"] == before["total_pending"]


def test_balance_and_customer_queries_never_write_ledger(client: TestClient) -> None:
    """BALANCE_QUERY and CUSTOMER_QUERY must never write to the ledger."""
    before = client.get("/api/ledger").json()

    bal_q = client.post("/api/ingest", json={"text": "Selvi paaki evlo?", "lang": "en"}).json()
    assert bal_q["intent"] == "query"

    cust_q = client.post("/api/ingest", json={"text": "yaar yaar baaki?", "lang": "en"}).json()
    assert cust_q["intent"] == "query"

    after = client.get("/api/ledger").json()
    assert after["summary"] == before["summary"]
    assert [c["balance"] for c in after["customers"]] == [c["balance"] for c in before["customers"]]


def test_credit_limit_off_by_default_and_alerts_when_enabled(client: TestClient) -> None:
    """credit_limit defaults to 0 (off); when enabled (>0) and exceeded, returns credit_limit question."""
    default_cust = client.post("/api/customers", json={"name": "NoLimitCust"}).json()
    assert default_cust["credit_limit"] == 0.0

    # Large credit (<= 2000 high-amount threshold? use 1900 twice) should not trigger credit_limit when limit == 0
    client.post("/api/commit", json={"customer_id": default_cust["id"], "type": "credit", "amount": 6000})
    no_limit_res = client.post("/api/ingest", json={"text": "NoLimitCust 500 kadan", "lang": "en"}).json()
    assert no_limit_res["question_type"] != "credit_limit"
    assert no_limit_res["needs_question"] is False

    # Now enable limit = 1000 and exceed it
    limited_cust = client.post("/api/customers", json={"name": "WithLimitCust", "credit_limit": 1000}).json()
    assert limited_cust["credit_limit"] == 1000.0
    client.post("/api/commit", json={"customer_id": limited_cust["id"], "type": "credit", "amount": 800})
    exceeded = client.post("/api/ingest", json={"text": "WithLimitCust 400 kadan", "lang": "en"}).json()
    assert exceeded["needs_question"] is True
    assert exceeded["question_type"] == "credit_limit"


def test_batch_splitting_multi_entry_and_quantity_price(client: TestClient) -> None:
    """Multi-entry sentences split cleanly; quantity+price stays a single entry."""
    client.post("/api/customers", json={"name": "Kumar"})

    unpunctuated = client.post(
        "/api/ingest/batch",
        json={"text": "Murugan 150 kadan Selvi 80 kadan", "lang": "en"},
    ).json()
    assert len(unpunctuated["items"]) == 2
    assert unpunctuated["items"][0]["amount"] == 150.0
    assert unpunctuated["items"][1]["amount"] == 80.0

    punctuated = client.post(
        "/api/ingest/batch",
        json={"text": "Murugan 100 kuduthaar, Kumar 200 kadan", "lang": "en"},
    ).json()
    assert len(punctuated["items"]) == 2
    assert punctuated["items"][0]["intent"] == "payment"
    assert punctuated["items"][0]["amount"] == 100.0
    assert punctuated["items"][1]["intent"] == "credit"
    assert punctuated["items"][1]["amount"] == 200.0

    qty_price = client.post(
        "/api/ingest/batch",
        json={"text": "Selvi 2 kg sugar 100 kadan", "lang": "en"},
    ).json()
    assert len(qty_price["items"]) == 1
    assert qty_price["items"][0]["intent"] == "credit"


def test_rerank_nbest_flag_controls_alternatives(client: TestClient, monkeypatch) -> None:
    """RERANK_NBEST=1 picks best alternative; RERANK_NBEST=0 uses top-1 transcript only."""
    payload = {
        "text": "muru",
        "lang": "en",
        "alternatives": ["muru", "Selvi 150 kadan"],
    }

    monkeypatch.setenv("RERANK_NBEST", "1")
    reranked = client.post("/api/ingest", json=payload).json()
    assert reranked["name"] == "Selvi"
    assert reranked["amount"] == 150.0
    assert reranked["needs_question"] is False

    monkeypatch.setenv("RERANK_NBEST", "0")
    top1_only = client.post("/api/ingest", json=payload).json()
    assert top1_only["needs_question"] is True
    assert top1_only["amount"] is None


def test_core_flow_works_without_more_tools(client: TestClient) -> None:
    """Extras are quarantined under collapsed More tools; core speak->confirm->save->remind works."""
    html = client.get("/").text
    assert '<details id="moreToolsSection"' in html
    assert "<summary" in html and "More tools</summary>" in html
    assert '<details id="moreToolsSection" open' not in html

    # Core flow: speak -> confirm -> save -> remind
    ing = client.post("/api/ingest", json={"text": "Selvi 150 kadan", "lang": "ta"}).json()
    assert ing["intent"] == "credit"
    assert ing["amount"] == 150.0
    assert ing["needs_question"] is False

    saved = client.post(
        "/api/commit",
        json={"customer_id": ing["customer_id"], "type": "credit", "amount": 150.0},
    ).json()
    assert saved["transaction_id"] > 0

    rem = client.get(f"/api/remind/{ing['customer_id']}?lang=ta").json()
    assert "wa_me_url" in rem and rem["wa_me_url"].startswith("https://wa.me/")
