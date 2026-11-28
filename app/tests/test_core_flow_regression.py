"""Core flow regression test (speak -> confirm -> save -> remind) with all 10 features ON and OFF."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

ALL_FLAGS = [
    "feature_onboarding",
    "feature_voice_cancel_promise",
    "feature_payment_receipt",
    "feature_duplicate_guard",
    "feature_customer_prefs",
    "feature_collect_priority",
    "feature_backup_restore",
    "feature_item_notes_history",
    "feature_pin_lock",
    "feature_daily_summary",
]


@pytest.mark.parametrize("enabled", [True, False])
def test_core_flow_with_all_features_toggled(client: TestClient, enabled: bool) -> None:
    """Core flow (speak -> confirm -> save -> remind) must work identically with all flags ON or OFF."""
    flags = {k: enabled for k in ALL_FLAGS}
    if enabled:
        # PIN lock stays off unless explicitly set by user; test core flow with PIN flag toggled too
        flags["feature_pin_lock"] = True
    upd = client.patch("/api/settings", json=flags)
    assert upd.status_code == 200

    # 1. Speak / ingest
    ing = client.post("/api/ingest", json={"text": "Selvi 150 kadan", "lang": "ta"}).json()
    assert ing["intent"] == "credit"
    assert ing["amount"] == 150.0
    assert ing["needs_question"] is False

    # 2. Confirm / save
    cm = client.post(
        "/api/commit",
        json={"customer_id": ing["customer_id"], "type": "credit", "amount": 150.0},
    ).json()
    assert cm["transaction_id"] > 0

    # 3. Remind
    rem = client.get(f"/api/remind/{ing['customer_id']}?lang=ta").json()
    assert rem["wa_me_url"].startswith("https://wa.me/")
