"""Tests for Tamil/Tanglish name extraction, case-suffix stripping, and customer matching."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.engine.aliases import strip_case_suffix
from app.engine.parser import parse_utterance


def test_tamil_dative_suffix_stripping_preserves_clean_name() -> None:
    """Tamil suffixes like -க்கு / -னுக்கு / -ுக்கு / -கிட்டே strip cleanly."""
    assert strip_case_suffix("சர்வேஷுக்கு") == "சர்வேஷ்"
    assert strip_case_suffix("முருகனுக்கு") == "முருகன்"
    assert strip_case_suffix("செல்விகிட்டே") == "செல்வி"


def test_conversational_fillers_and_asr_words_excluded_from_name() -> None:
    """Pronouns, polite verbs, and ASR truncations ('நான்', 'எழுதுங்க', 'கட') do not leak into name."""
    p1 = parse_utterance("நான் நிகிலேஷ் 200 கடன்")
    assert p1["name"] == "நிகிலேஷ்"
    assert p1["amount"] == 200.0
    assert p1["intent"] == "credit"

    p2 = parse_utterance("கோபி 32 ரூபா கட")
    assert p2["name"] == "கோபி"
    assert p2["amount"] == 32.0
    assert p2["intent"] == "credit"

    p3 = parse_utterance("லோகித் 150 பேமெண்ட்")
    assert p3["name"] == "லோகித்"
    assert p3["amount"] == 150.0
    assert p3["intent"] == "payment"


def test_tamil_script_matches_saved_english_customer(client: TestClient) -> None:
    """Tamil-script spoken name matches saved English customer ('செல்விக்கு' -> 'Selvi')."""
    res = client.post("/api/ingest", json={"text": "செல்விக்கு 150 ரூபாய் கடன் எழுதுங்க", "lang": "ta"}).json()
    assert res["name"] == "Selvi"
    assert res["intent"] == "credit"
    assert res["amount"] == 150.0
    assert res["needs_question"] is False
