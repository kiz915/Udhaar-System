"""Tests for the optional provider-agnostic LLM repair layer."""

from __future__ import annotations

import json
import urllib.error

import pytest
from fastapi.testclient import TestClient

from app.engine import llm_repair


def test_llm_no_key_shows_not_set_and_skips_call(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When LLM_API_KEY is unset, /api/settings reports 'LLM not set' and LLM is never called."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    settings = client.get("/api/settings").json()
    assert settings["llm_status"] == "LLM not set"

    called = False

    def fake_caller(*args, **kwargs):
        nonlocal called
        called = True
        return "{}"

    monkeypatch.setattr(llm_repair, "_call_provider", fake_caller)
    res = client.post("/api/ingest", json={"text": "Selvi 150", "lang": "ta"}).json()
    assert called is False
    assert res["needs_question"] is True
    assert res["question_type"] == "intent"


def test_llm_valid_output_goes_through_safety_gate(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid LLM JSON repairs low-confidence utterance and still respects the safety gate."""
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")

    def fake_caller(prompt, cfg, timeout):
        assert "Selvi" in prompt
        assert "CREDIT" in prompt
        assert timeout == 5.0
        return json.dumps({
            "intent": "CREDIT",
            "name": "Selvi",
            "amount": 150,
            "confidence": 0.92,
        })

    monkeypatch.setattr(llm_repair, "_call_provider", fake_caller)
    res = client.post("/api/ingest", json={"text": "Selvi-kku 150", "lang": "ta"}).json()
    assert res["intent"] == "credit"
    assert res["name"] == "Selvi"
    assert res["amount"] == 150.0
    assert res["needs_question"] is False


def test_llm_rejects_invented_amount(monkeypatch: pytest.MonkeyPatch) -> None:
    """If LLM returns an amount that does not literally appear in transcript, reject it."""
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    def fake_caller(prompt, cfg, timeout):
        return json.dumps({
            "intent": "CREDIT",
            "name": "Selvi",
            "amount": 999,
            "confidence": 0.95,
        })

    out = llm_repair.repair_utterance("Selvi 150", ["Selvi"], caller=fake_caller)
    assert out is None


def test_llm_unknown_name_triggers_new_customer_gate(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown name from LLM must NEVER be silently saved — gate must ask 'Add new customer?'."""
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    def fake_caller(prompt, cfg, timeout):
        return json.dumps({
            "intent": "CREDIT",
            "name": "Vikram",
            "amount": 150,
            "confidence": 0.9,
        })

    monkeypatch.setattr(llm_repair, "_call_provider", fake_caller)
    res = client.post("/api/ingest", json={"text": "Vikram 150", "lang": "en"}).json()
    assert res["needs_question"] is True
    assert res["question_type"] == "new_customer"
    assert res["spoken_name"] == "Vikram"


def test_llm_rejects_malformed_json(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed JSON from LLM is rejected cleanly and falls back to rules/gate."""
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(llm_repair, "_call_provider", lambda *a, **kw: "not valid json {{{")

    res = client.post("/api/ingest", json={"text": "Selvi 150", "lang": "ta"}).json()
    assert res["needs_question"] is True
    assert res["question_type"] == "intent"


def test_llm_timeout_falls_back(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5s timeout from LLM falls back cleanly without crashing."""
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    def slow_caller(*args, **kwargs):
        raise TimeoutError("timed out after 5s")

    monkeypatch.setattr(llm_repair, "_call_provider", slow_caller)
    res = client.post("/api/ingest", json={"text": "Selvi 150", "lang": "ta"}).json()
    assert res["needs_question"] is True
    assert res["question_type"] == "intent"
