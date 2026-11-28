"""Tests for Step 4: Local-only failure_log, CSV export, clear, and propose_confusions.py."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_failure_log_records_gate_questions_and_exports_csv(client: TestClient) -> None:
    """Gate questions log to failure_log (no audio) and export as CSV."""
    client.post("/api/ingest", json={"text": "Selvi 150", "lang": "en"})  # unclear intent
    csv_res = client.get("/api/failure-log/export")
    assert csv_res.status_code == 200
    assert "transcript,engine,predicted_intent" in csv_res.text
    assert "Selvi 150" in csv_res.text
    assert "low confidence" in csv_res.text


def test_failure_log_clear(client: TestClient) -> None:
    """POST /api/failure-log/clear deletes all logged rows."""
    client.post("/api/ingest", json={"text": "Selvi 150", "lang": "en"})
    clr = client.post("/api/failure-log/clear").json()
    assert clr["deleted"] >= 1
    csv_after = client.get("/api/failure-log/export").text
    assert "Selvi 150" not in csv_after


def test_propose_confusions_prints_proposals_without_editing_files() -> None:
    """propose_confusions extracts heard -> canonical pairs for human review only."""
    from scripts.propose_confusions import propose_confusions

    proposals = propose_confusions(
        [
            {"predicted_name": "chelvi", "final_name": "selvi"},
            {"predicted_name": "chelvi", "final_name": "selvi"},
            {"predicted_name": "selvi", "final_name": "selvi"},
        ]
    )
    assert proposals == [{"heard": "chelvi", "canonical": "selvi", "count": 2}]
