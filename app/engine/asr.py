"""Pluggable speech-to-text adapter: browser, local ASR service, or none."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

_PROBE_CACHE: dict[tuple[str, ...], tuple[float, dict[str, Any]]] = {}
_PROBE_TTL_SEC = 30.0


def get_asr_engine() -> str:
    """Return active ASR engine mode: 'browser', 'local', or 'none'."""
    env = os.getenv("ASR_ENGINE", "").strip().lower()
    if env:
        return env
    # Auto-detect local ASR service if running and configured
    if probe_local_asr().get("ready"):
        return "local"
    return "browser"


def _candidate_asr_urls() -> list[str]:
    env_url = os.getenv("ASR_URL", "").strip().rstrip("/")
    if env_url:
        return [env_url]
    urls = ["http://127.0.0.1:8001"]
    if os.path.exists("/.dockerenv"):
        urls.append("http://asr:8001")
    return urls


def probe_local_asr() -> dict[str, Any]:
    """Check if the local ASR service is reachable and has a model configured."""
    urls = _candidate_asr_urls()
    cache_key = tuple(urls)
    now = time.monotonic()
    cached = _PROBE_CACHE.get(cache_key)
    if cached and (now - cached[0]) < _PROBE_TTL_SEC:
        return cached[1]

    for asr_url in urls:
        try:
            with httpx.Client(timeout=0.15) as client:
                resp = client.get(f"{asr_url}/healthz")
                resp.raise_for_status()
                data = resp.json()
                model = data.get("model", "not configured")
                res = {
                    "reachable": True,
                    "ready": model != "not configured",
                    "model": model,
                    "url": asr_url,
                }
                _PROBE_CACHE[cache_key] = (now, res)
                return res
        except Exception:
            continue
    res = {"reachable": False, "ready": False, "model": "not configured", "url": ""}
    _PROBE_CACHE[cache_key] = (now, res)
    return res


def transcribe_audio(wav_bytes: bytes, lang: str = "ta") -> dict[str, Any]:
    """Transcribe mono 16 kHz WAV bytes via the configured ASR backend."""
    engine = get_asr_engine()
    if engine in ("browser", "none"):
        return {
            "ok": False,
            "text": "",
            "engine": engine,
            "error": "Local ASR not enabled; use browser speech or text input",
        }

    probe = probe_local_asr()
    asr_url = probe.get("url") or os.getenv("ASR_URL", "http://127.0.0.1:8001").rstrip("/")
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{asr_url}/transcribe",
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                data={"lang": lang},
            )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") == "not configured" or not payload.get("text"):
                return {
                    "ok": False,
                    "text": "",
                    "engine": "local",
                    "error": payload.get("detail", "ASR model not configured"),
                }
            return {
                "ok": True,
                "text": str(payload["text"]).strip(),
                "engine": "local",
                "error": None,
            }
    except Exception as exc:
        return {
            "ok": False,
            "text": "",
            "engine": "local",
            "error": f"ASR service unavailable: {exc}",
        }
