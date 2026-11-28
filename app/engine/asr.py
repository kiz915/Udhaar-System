"""Pluggable speech-to-text adapter: browser, local ASR service, or none."""

from __future__ import annotations

import os
from typing import Any

import httpx


def get_asr_engine() -> str:
    """Return active ASR engine mode: 'browser', 'local', or 'none'."""
    return os.getenv("ASR_ENGINE", "browser").strip().lower()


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

    asr_url = os.getenv("ASR_URL", "http://asr:8001").rstrip("/")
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
