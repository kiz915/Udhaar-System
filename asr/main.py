"""Optional local ASR service wrapper (no hard-coded model; no build-time weights)."""

from __future__ import annotations

import os
from fastapi import FastAPI, File, Form, UploadFile

app = FastAPI(title="Udhaar Voice ASR", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    model = os.getenv("ASR_MODEL", "").strip()
    return {"status": "ok", "model": model or "not configured"}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    lang: str = Form(default="ta"),
) -> dict[str, object]:
    """Transcribe uploaded WAV audio using ASR_MODEL from env, or report not configured."""
    model = os.getenv("ASR_MODEL", "").strip()
    _ = await file.read()
    if not model:
        return {
            "status": "not configured",
            "text": "",
            "lang": lang,
            "detail": "ASR_MODEL is not set. Configure ASR_MODEL in .env to enable local inference.",
        }

    # Stub hook for local open Tamil model inference (e.g., Whisper / IndicConformer)
    return {
        "status": "not configured",
        "text": "",
        "lang": lang,
        "detail": f"Model '{model}' configured; install runtime backend in asr/ to run inference.",
    }
