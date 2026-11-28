"""Tests for UI reskin (Steps 1-6): i18n parity, local fonts, no ML jargon on main screen."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent.parent
WEB_DIR = ROOT / "web"


def test_i18n_en_and_ta_keys_match_exactly() -> None:
    """Every key in en.json has a Tamil counterpart in ta.json and vice versa."""
    en = json.loads((WEB_DIR / "i18n" / "en.json").read_text(encoding="utf-8"))
    ta = json.loads((WEB_DIR / "i18n" / "ta.json").read_text(encoding="utf-8"))
    en_keys = {k for k in en if not k.startswith("_")}
    ta_keys = {k for k in ta if not k.startswith("_")}
    assert en_keys == ta_keys
    assert "_review_note" in ta


def test_local_fonts_bundled_without_internet_font_urls() -> None:
    """Noto Sans Tamil woff2 and OFL.txt are bundled locally; no external Google Font URLs."""
    assert (WEB_DIR / "fonts" / "OFL.txt").exists()
    woff2s = list((WEB_DIR / "fonts").glob("*.woff2"))
    assert len(woff2s) >= 2
    for fname in ("index.html", "styles.css", "fonts/fonts.css"):
        txt = (WEB_DIR / fname).read_text(encoding="utf-8")
        assert "fonts.googleapis.com" not in txt
        assert "fonts.gstatic.com" not in txt


def test_main_screen_has_no_ml_or_asr_jargon(client: TestClient) -> None:
    """Main screen (outside Settings About section) must not contain IndicBERT, ASR:, or NLP."""
    html = client.get("/").text
    main_part = html.split("<!-- Settings Sheet -->")[0]
    for forbidden in ("IndicBERT", "ASR:", "NLP"):
        assert forbidden not in main_part
