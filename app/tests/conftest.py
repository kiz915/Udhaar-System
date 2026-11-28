"""Shared pytest fixtures for Udhaar Voice tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create a TestClient with an isolated in-memory SQLite DB."""
    db_file = tmp_path / "test_udhaar.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    # Re-import so the new env var is picked up
    import importlib
    from app import db as db_module
    importlib.reload(db_module)
    from app.main import app

    db_module.init_db()
    with TestClient(app) as c:
        yield c
