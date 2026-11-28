"""Tests for Step 2: Local ASR biasing (initial prompt with saved names + Tamil numbers)."""

from __future__ import annotations

from asr.main import _build_initial_prompt, is_asr_biasing_enabled


def test_asr_biasing_includes_saved_names_and_tamil_numbers_capped(monkeypatch) -> None:
    """Prompt includes saved customer names and Tamil number lexicon, capped <= 400 chars."""
    monkeypatch.setenv("ASR_BIASING", "1")
    assert is_asr_biasing_enabled() is True
    prompt = _build_initial_prompt(customer_names=["Murugan S", "Selvi", "Karpagam"])
    assert prompt is not None
    assert len(prompt) <= 400
    assert "Murugan S" in prompt
    assert "Selvi" in prompt
    assert "nooru" in prompt or "onnu" in prompt


def test_asr_biasing_can_be_disabled_via_env(monkeypatch) -> None:
    """ASR_BIASING=0 disables initial_prompt cleanly."""
    monkeypatch.setenv("ASR_BIASING", "0")
    assert is_asr_biasing_enabled() is False
    assert _build_initial_prompt(customer_names=["Murugan S"]) is None
