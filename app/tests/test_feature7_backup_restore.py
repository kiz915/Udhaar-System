"""Tests for Feature 7: Backup and restore."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_backup_restore_round_trip_equality(client: TestClient) -> None:
    """Backup -> modify DB -> dry-run -> confirm restore reproduces exact state."""
    c = client.post("/api/customers", json={"name": "BackupCust", "phone": "9876543210"}).json()
    client.post("/api/commit", json={"customer_id": c["id"], "type": "credit", "amount": 750})

    backup = client.get("/api/backup").json()
    assert backup["schema_version"] == 1
    assert any(row["name"] == "BackupCust" for row in backup["tables"]["customers"])

    # Mutate DB after backup
    client.post("/api/customers", json={"name": "AfterBackupOnly"})
    assert any(x["name"] == "AfterBackupOnly" for x in client.get("/api/ledger").json()["customers"])

    # Dry-run does not modify DB
    dry = client.post("/api/restore", json={"backup": backup, "confirm": False}).json()
    assert dry["dry_run"] is True
    assert dry["counts"]["customers"] == len(backup["tables"]["customers"])
    assert any(x["name"] == "AfterBackupOnly" for x in client.get("/api/ledger").json()["customers"])

    # Confirm replaces DB atomically
    res = client.post("/api/restore", json={"backup": backup, "confirm": True}).json()
    assert res["restored"] is True
    names = {x["name"] for x in client.get("/api/ledger").json()["customers"]}
    assert "BackupCust" in names
    assert "AfterBackupOnly" not in names


def test_corrupted_and_version_mismatch_rejected_db_untouched(client: TestClient) -> None:
    """Corrupted backup or schema_version mismatch is rejected with 422 and DB untouched."""
    before_names = {x["name"] for x in client.get("/api/ledger").json()["customers"]}

    bad_corrupt = client.post("/api/restore", json={"backup": {"schema_version": 1, "tables": "bad"}, "confirm": True})
    assert bad_corrupt.status_code == 422

    bad_ver = client.post(
        "/api/restore",
        json={"backup": {"schema_version": 999, "tables": {"customers": [], "transactions": [], "aliases": [], "settings": []}}, "confirm": True},
    )
    assert bad_ver.status_code == 422

    after_names = {x["name"] for x in client.get("/api/ledger").json()["customers"]}
    assert after_names == before_names


def test_restore_into_empty_database(client: TestClient) -> None:
    """Restoring a valid backup into an empty database succeeds."""
    backup = client.get("/api/backup").json()

    # Empty the database
    from app import db as db_mod
    with db_mod.get_conn() as conn:
        conn.execute("DELETE FROM transactions")
        conn.execute("DELETE FROM aliases")
        conn.execute("DELETE FROM customers")
    assert client.get("/api/ledger").json()["customers"] == []

    res = client.post("/api/restore", json={"backup": backup, "confirm": True})
    assert res.status_code == 200
    assert len(client.get("/api/ledger").json()["customers"]) == len(backup["tables"]["customers"])


def test_invalid_rows_identified_without_changing_ledger(client):
    from copy import deepcopy

    original = client.get("/api/backup").json()
    for table, edit in [
        ("transactions", {"customer_id": 999999}),
        ("transactions", {"amount": 0}),
        ("customers", {"name": ""}),
        ("customers", {"id": original["tables"]["customers"][1]["id"]}),
    ]:
        backup = deepcopy(original)
        backup["tables"][table][0].update(edit)
        for confirmed in (False, True):
            res = client.post("/api/restore", json={"backup": backup, "confirm": confirmed})
            assert res.status_code == 422
            expected_row = 2 if "id" in edit else 1
            assert f"{table} row {expected_row}" in res.json()["detail"]
            assert client.get("/api/backup").json()["tables"] == original["tables"]


def test_saved_corrections_round_trip(client):
    client.post("/api/intent-correction", json={"utterance": "kasu vandhudhu", "corrected_intent": "payment"})
    backup = client.get("/api/backup").json()
    assert backup["tables"]["intent_corrections"]
    assert client.post("/api/restore", json={"backup": backup, "confirm": True}).status_code == 200
    assert client.get("/api/backup").json()["tables"] == backup["tables"]
