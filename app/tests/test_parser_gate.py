"""Unit tests for parser, safety gate, Tamil/Tanglish numbers, and /api/ingest."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.engine.parser import extract_amount, parse_utterance


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_file = tmp_path / "test_ingest.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    from app import db
    from app.main import app

    db.init_db()
    with TestClient(app) as c:
        yield c


def test_tamil_and_english_number_words() -> None:
    assert extract_amount("nooru aimbadhu")[0] == 150.0
    assert extract_amount("ainooru rupai")[0] == 500.0
    assert extract_amount("aayiram")[0] == 1000.0
    assert extract_amount("ஐநூறு ரூபாய்")[0] == 500.0
    assert extract_amount("one hundred fifty")[0] == 150.0
    assert extract_amount("1200")[0] == 1200.0
    assert extract_amount("2500")[0] == 2500.0
    assert extract_amount("one fifty")[0] == 150.0
    assert extract_amount("aayiram irunooru")[0] == 1200.0


def test_amount_over_2000_requires_explicit_confirm(client: TestClient) -> None:
    res = client.post("/api/ingest", json={"text": "Selvi-kku 2500 kadan", "lang": "ta"}).json()
    assert res["intent"] == "credit"
    assert res["amount"] == 2500.0
    assert res["needs_question"] is True
    assert res["question_type"] == "high_amount"

    res_1200 = client.post("/api/ingest", json={"text": "Selvi-kku aayiram irunooru kadan", "lang": "ta"}).json()
    assert res_1200["intent"] == "credit"
    assert res_1200["amount"] == 1200.0
    assert res_1200["needs_question"] is False


def test_four_intents_in_three_scripts(client: TestClient) -> None:
    c1 = parse_utterance("Murugan-ukku 150 rupai kadan")
    assert c1["intent"] == "credit"
    assert c1["amount"] == 150.0
    assert c1["name"].lower() == "murugan"

    c2 = parse_utterance("முருகன் 100 கொடுத்தார்")
    assert c2["intent"] == "payment"
    assert c2["amount"] == 100.0

    q1 = parse_utterance("yaar yaar baaki?")
    assert q1["intent"] == "query"

    r1 = parse_utterance("remind Selvi")
    assert r1["intent"] == "remind"
    assert r1["name"].lower() == "selvi"

    p_ta = client.post("/api/ingest", json={"text": "செல்வி ₹100 வரவு.", "lang": "ta"}).json()
    assert p_ta["intent"] == "payment"
    assert p_ta["name"] == "Selvi"
    assert p_ta["amount"] == 100.0
    assert p_ta["needs_question"] is False


def test_safety_gate_rules(client: TestClient) -> None:
    # Ambiguous name ("Murugan" matches both Murugan S and Murugan K in demo seed)
    amb = client.post("/api/ingest", json={"text": "Murugan-ukku 150 rupai kadan", "lang": "ta"}).json()
    assert amb["needs_question"] is True
    assert amb["question_type"] == "ambiguous_name"
    assert len(amb["candidates"]) >= 2

    # Missing amount
    no_amt = client.post("/api/ingest", json={"text": "Selvi-kku kadan podu", "lang": "ta"}).json()
    assert no_amt["needs_question"] is True
    assert no_amt["question_type"] == "missing_amount"

    # High amount > 2000 requires extra explicit tap
    high = client.post("/api/ingest", json={"text": "Selvi-kku 2500 kadan", "lang": "ta"}).json()
    assert high["needs_question"] is True
    assert high["question_type"] == "high_amount"

    # Silence / empty
    sil = client.post("/api/ingest", json={"text": "   ", "lang": "en"}).json()
    assert sil["needs_question"] is True
    assert sil["question_type"] == "retry"
    assert "Couldn't hear" in sil["question"]

    # Unknown customer
    unk = client.post("/api/ingest", json={"text": "Vikram-ukku 100 kadan", "lang": "ta"}).json()
    assert unk["needs_question"] is True
    assert unk["question_type"] == "new_customer"


def test_sample_sentences_csv() -> None:
    csv_path = Path(__file__).parent / "sentences.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 30

    for row in rows:
        parsed = parse_utterance(row["transcript"])
        expected_intent = None if row["expected_intent"] == "none" else row["expected_intent"]
        assert parsed["intent"] == expected_intent, f"Failed intent on: {row}"
        exp_amt = float(row["expected_amount"])
        if exp_amt > 0:
            assert parsed["amount"] == exp_amt, f"Failed amount on: {row}"
