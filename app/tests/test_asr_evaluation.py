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


def test_paired_preview_scoring_and_speaker_splits(client):
    import pytest
    from app.tests.evaluate_spoken_entries import score
    from nlp.train_indicbert import stratified_split

    row = {"speaker": "test", "customer": "Selvi", "intent": "credit", "amount": "50",
           "asr_text": "Selvi 15 kadan", "corrected_text": "Selvi 50 kadan"}
    results = score(client, [row])
    assert results["asr_text"]["wrong"] == results["corrected_text"]["correct"] == 1
    groups = [{"speaker": s, "template": s, "split": s} for s in ("train", "val", "test")]
    assert all(len(part) == 1 for part in stratified_split(groups))
    for key in ("template", "speaker"):
        with pytest.raises(ValueError, match="multiple splits"):
            stratified_split([*groups, {**groups[0], key: "val"}])
