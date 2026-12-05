"""PUBLIC_DEMO=1 must refuse export/overwrite/wipe endpoints but keep the core flow working."""

from __future__ import annotations

import pytest

BLOCKED = [
    ("GET", "/api/backup"),
    ("GET", "/api/export/csv"),
    ("GET", "/api/failure-log/export"),
    ("POST", "/api/failure-log/clear"),
    ("POST", "/api/shop/reset"),
    ("POST", "/api/restore"),
    ("POST", "/api/pin/set"),
    ("POST", "/api/pin/reset-app"),
]


@pytest.mark.parametrize("method,path", BLOCKED)
def test_blocked_in_public_demo(client, monkeypatch, method, path):
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    resp = client.request(method, path, json={})
    assert resp.status_code == 403
    assert "public demo" in resp.json()["detail"].lower()


def test_core_flow_still_works_in_public_demo(client, monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    assert client.get("/healthz").status_code == 200
    assert client.get("/api/ledger").status_code == 200
    assert client.get("/api/settings").status_code == 200
    assert client.post("/api/demo/reset").status_code == 200


def test_not_blocked_when_flag_off(client, monkeypatch):
    monkeypatch.delenv("PUBLIC_DEMO", raising=False)
    assert client.get("/api/backup").status_code == 200
