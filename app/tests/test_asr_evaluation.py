"""Synthetic fixtures verify scoring without claiming real speaker measurements."""
from app.tests import bakeoff_asr


def test_heldout_audio_scoring_excludes_unknown_prompts(tmp_path, monkeypatch):
    monkeypatch.setattr(bakeoff_asr, "TESTS_DIR", tmp_path)
    transcripts = tmp_path / "browser.csv"
    monkeypatch.setattr(bakeoff_asr, "BROWSER_CSV", transcripts)
    (tmp_path / "heldout.csv").write_text(
        "id,transcript,expected_intent,expected_name,expected_amount\nh01,Selvi 15 kadan,credit,Selvi,15\n"
    )
    transcripts.write_text("id,speaker,transcript,latency_s\ns01,a,Selvi 15 kadan,1\n")
    assert bakeoff_asr.run_browser_mode("heldout")["n_clips"] == "not run"
    with transcripts.open("a") as f:
        f.write("h01,b,Selvi 50 kadan,1\n")
    score = bakeoff_asr.run_browser_mode("heldout")
    assert (score["n_clips"], score["n_speakers"]) == (1, 1)
    assert score["name_acc"] == "1.000"
    assert score["amount_acc"] == "0.000"
