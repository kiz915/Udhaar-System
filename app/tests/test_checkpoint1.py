"""Additional tests for Checkpoint 1: session dialogue, tiered reminders, auto-alias, number edge cases."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_file = tmp_path / "test_cp1.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    import importlib
    from app import db as db_module
    importlib.reload(db_module)
    from app.main import app
    db_module.init_db()
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Number edge cases (CP1 requirement)
# ---------------------------------------------------------------------------

def test_number_1200_aayiram_irunooru() -> None:
    from app.engine.parser import extract_amount
    assert extract_amount("aayiram irunooru")[0] == 1200.0


def test_number_2500_digit() -> None:
    from app.engine.parser import extract_amount
    assert extract_amount("2500")[0] == 2500.0


def test_number_one_fifty() -> None:
    from app.engine.parser import extract_amount
    assert extract_amount("one fifty")[0] == 150.0


def test_number_nooru_aimbadhu() -> None:
    from app.engine.parser import extract_amount
    assert extract_amount("nooru aimbadhu")[0] == 150.0


def test_number_tamil_script_ainooru() -> None:
    from app.engine.parser import extract_amount
    assert extract_amount("ஐநூறு ரூபாய்")[0] == 500.0


def test_number_tamil_script_aayiram() -> None:
    from app.engine.parser import extract_amount
    assert extract_amount("ஆயிரம்")[0] == 1000.0


def test_number_tamil_script_irunooru() -> None:
    from app.engine.parser import extract_amount
    # irunooru = 200
    assert extract_amount("இருநூறு")[0] == 200.0


def test_number_tamil_lakh_oru_latcha() -> None:
    from app.engine.parser import extract_amount, parse_utterance
    assert extract_amount("ஒரு லட்ச ரூபாய்")[0] == 100000.0
    assert extract_amount("10 லட்சம் கடன்")[0] == 1000000.0
    assert extract_amount("2 lakh")[0] == 200000.0
    assert extract_amount("5 ஆயிரம்")[0] == 5000.0
    parsed = parse_utterance("கிஷோர் ஒரு லட்ச ரூபாய் கடன்")
    assert parsed["intent"] == "credit"
    assert parsed["amount"] == 100000.0
    assert parsed["name"] == "கிஷோர்"


def test_amount_1200_no_confirm_required(client: TestClient) -> None:
    """1200 is below 2000 — must NOT fire high_amount question."""
    res = client.post("/api/ingest", json={"text": "Selvi-kku aayiram irunooru kadan", "lang": "ta"}).json()
    assert res["intent"] == "credit"
    assert res["amount"] == 1200.0
    assert res["needs_question"] is False, f"Unexpected question: {res.get('question_type')}"


def test_amount_2500_requires_confirm(client: TestClient) -> None:
    """2500 > 2000 — must fire high_amount question."""
    res = client.post("/api/ingest", json={"text": "Selvi-kku 2500 kadan", "lang": "ta"}).json()
    assert res["intent"] == "credit"
    assert res["amount"] == 2500.0
    assert res["needs_question"] is True
    assert res["question_type"] == "high_amount"


# ---------------------------------------------------------------------------
# 2-turn dialogue state machine (CP5)
# ---------------------------------------------------------------------------

def test_two_turn_dialogue_resolves_intent(client: TestClient) -> None:
    """Turn 1: 'Selvi-kku 150' fires intent question. Turn 2: 'kadan' resolves to credit."""
    sid = "test-session-001"
    turn1 = client.post(
        "/api/ingest",
        json={"text": "Selvi-kku 150", "lang": "ta"},
        headers={"x-session-id": sid},
    ).json()
    assert turn1["needs_question"] is True
    assert turn1["question_type"] == "intent"
    assert turn1["amount"] == 150.0

    turn2 = client.post(
        "/api/ingest",
        json={"text": "kadan", "lang": "ta"},
        headers={"x-session-id": sid},
    ).json()
    assert turn2["intent"] == "credit"
    assert turn2["amount"] == 150.0
    assert turn2["needs_question"] is False


def test_two_turn_no_re_ask_name_or_amount(client: TestClient) -> None:
    """After ambiguity is resolved by context, name and amount are NOT re-asked."""
    sid = "test-session-002"
    # Provide name + amount, missing intent
    t1 = client.post(
        "/api/ingest",
        json={"text": "Selvi 300", "lang": "ta"},
        headers={"x-session-id": sid},
    ).json()
    assert t1["question_type"] == "intent"
    assert t1["amount"] == 300.0

    t2 = client.post(
        "/api/ingest",
        json={"text": "payment", "lang": "ta"},
        headers={"x-session-id": sid},
    ).json()
    assert t2["intent"] == "payment"
    assert t2["amount"] == 300.0
    assert t2["question_type"] not in ("missing_name", "missing_amount")


def test_two_turn_session_isolation(client: TestClient) -> None:
    """Different session IDs must not share context."""
    sid_a = "session-aaa"
    sid_b = "session-bbb"

    # Session A: Selvi 200 (intent unknown)
    client.post("/api/ingest", json={"text": "Selvi 200", "lang": "ta"}, headers={"x-session-id": sid_a})

    # Session B: different context — only "kadan" with no prior context
    t_b = client.post(
        "/api/ingest",
        json={"text": "kadan", "lang": "ta"},
        headers={"x-session-id": sid_b},
    ).json()
    # Should NOT resolve to Selvi 200 — session B has no context
    # It should ask for missing name/amount
    assert t_b["needs_question"] is True


# ---------------------------------------------------------------------------
# Tiered reminder tone (CP5)
# ---------------------------------------------------------------------------

def test_remind_tier_polite(client: TestClient) -> None:
    """Days overdue <= 7: polite tier."""
    cust = client.post("/api/customers", json={"name": "TierTest"}).json()
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 100})
    res = client.get(f"/api/remind/{cust['id']}?lang=en").json()
    # Recent activity -> polite
    assert res["tier"] == "polite"
    assert "pending" in res["message"].lower() or "convenient" in res["message"].lower()


def test_remind_tier_response_has_days_overdue(client: TestClient) -> None:
    """Remind response must include tier and days_overdue."""
    cust = client.post("/api/customers", json={"name": "TierCheck"}).json()
    client.post("/api/commit", json={"customer_id": cust["id"], "type": "credit", "amount": 50})
    res = client.get(f"/api/remind/{cust['id']}?lang=ta").json()
    assert "tier" in res
    assert "days_overdue" in res
    assert res["tamil_needs_review"] is True


# ---------------------------------------------------------------------------
# Auto-alias on commit (CP5)
# ---------------------------------------------------------------------------

def test_auto_alias_saved_on_commit(client: TestClient) -> None:
    """When heard_name differs from canonical name, it is saved as an alias."""
    cust = client.post("/api/customers", json={"name": "Murugan S"}).json()
    commit_res = client.post(
        "/api/commit",
        json={
            "customer_id": cust["id"],
            "type": "credit",
            "amount": 150,
            "heard_name": "murukan",
        },
    )
    assert commit_res.status_code == 200

    detail = client.get(f"/api/customers/{cust['id']}").json()
    assert "murukan" in detail["aliases"]


def test_auto_alias_not_saved_when_heard_matches_canonical(client: TestClient) -> None:
    """No alias created when heard_name matches canonical (case-insensitive)."""
    cust = client.post("/api/customers", json={"name": "Selvi"}).json()
    client.post(
        "/api/commit",
        json={"customer_id": cust["id"], "type": "credit", "amount": 100, "heard_name": "selvi"},
    )
    detail = client.get(f"/api/customers/{cust['id']}").json()
    # aliases may be empty or contain other things, but NOT "selvi" as a spurious entry
    # (the canonical name itself must not be re-added as alias)
    assert detail["aliases"].count("selvi") == 0


# ---------------------------------------------------------------------------
# Session expiry & tiered reminders (8-14 gentle, >14 direct) & confusions & /bench
# ---------------------------------------------------------------------------

def test_two_turn_session_expiry(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Session context expires after 60s."""
    from app.engine import gate

    now = [1000.0]
    monkeypatch.setattr(gate.time, "time", lambda: now[0])

    sid = "expiring-sess"
    t1 = client.post(
        "/api/ingest",
        json={"text": "Selvi 250", "lang": "ta"},
        headers={"x-session-id": sid},
    ).json()
    assert t1["question_type"] == "intent"

    # Advance 65 seconds -> expired
    now[0] += 65.0
    t2 = client.post(
        "/api/ingest",
        json={"text": "kadan", "lang": "ta"},
        headers={"x-session-id": sid},
    ).json()
    assert t2["needs_question"] is True
    assert t2["question_type"] == "missing_name"


def test_remind_tiers_gentle_and_direct(client: TestClient) -> None:
    """Verify 8-14 days -> gentle and >14 days -> direct tiers."""
    from datetime import datetime, timedelta, timezone
    from app import db

    c_gentle = client.post("/api/customers", json={"name": "GentleCust"}).json()
    c_direct = client.post("/api/customers", json={"name": "DirectCust"}).json()
    client.post("/api/commit", json={"customer_id": c_gentle["id"], "type": "credit", "amount": 100})
    client.post("/api/commit", json={"customer_id": c_direct["id"], "type": "credit", "amount": 200})

    now = datetime.now(timezone.utc)
    with db.get_conn() as conn:
        conn.execute(
            "UPDATE transactions SET created_at = ? WHERE customer_id = ?",
            ((now - timedelta(days=10)).isoformat(), c_gentle["id"]),
        )
        conn.execute(
            "UPDATE transactions SET created_at = ? WHERE customer_id = ?",
            ((now - timedelta(days=20)).isoformat(), c_direct["id"]),
        )

    r_gentle = client.get(f"/api/remind/{c_gentle['id']}?lang=en").json()
    r_direct = client.get(f"/api/remind/{c_direct['id']}?lang=en").json()
    assert r_gentle["tier"] == "gentle"
    assert r_direct["tier"] == "direct"


def test_confusions_json_applied_in_phonetic_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    """confusions.json mappings are applied in phonetic_norm and match_customer."""
    from app.engine import aliases

    monkeypatch.setattr(aliases, "CONFUSIONS", {"celvi": "selvi"})
    assert aliases.phonetic_norm("celvi") == aliases.phonetic_norm("Selvi")
    res = aliases.match_customer("celvi", [{"id": 1, "name": "Selvi", "aliases": []}])
    assert res["status"] == "clear"
    assert res["customer"]["name"] == "Selvi"


def test_bench_endpoints(client: TestClient) -> None:
    """GET /bench and /api/bench/sentences work."""
    assert client.get("/bench").status_code == 200
    s_res = client.get("/api/bench/sentences")
    assert s_res.status_code == 200
    assert len(s_res.json()["sentences"]) >= 30
