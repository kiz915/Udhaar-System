"""Optional local ASR service wrapper wired to ASR_MODEL (Tamil + English)."""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("udhaar-asr")

KNOWN_LICENSES = {
    "tiny": "MIT (OpenAI Whisper / faster-whisper)",
    "base": "MIT (OpenAI Whisper / faster-whisper)",
    "small": "MIT (OpenAI Whisper / faster-whisper)",
    "medium": "MIT (OpenAI Whisper / faster-whisper)",
    "large-v3": "MIT (OpenAI Whisper / faster-whisper)",
    "Systran/faster-whisper-small": "MIT",
    "Systran/faster-whisper-base": "MIT",
    "Systran/faster-whisper-tiny": "MIT",
}

_model_instance: Any = None


def get_model_license(model_name: str) -> str:
    """Return verified license string for known models or warn to verify."""
    return KNOWN_LICENSES.get(model_name, "Unknown — verify model card license before production use")


def _load_model_if_configured() -> Any:
    global _model_instance
    model_name = os.getenv("ASR_MODEL", "").strip()
    if not model_name:
        return None
    if _model_instance is None:
        from faster_whisper import WhisperModel

        _model_instance = WhisperModel(model_name, device="cpu", compute_type="int8")
    return _model_instance


@asynccontextmanager
async def lifespan(_: FastAPI):
    model_name = os.getenv("ASR_MODEL", "").strip()
    if model_name:
        logger.info("ASR_MODEL=%s | License: %s", model_name, get_model_license(model_name))
    else:
        logger.info("ASR_MODEL is not set; /transcribe will return 'not configured'.")
    yield


app = FastAPI(title="Udhaar Voice ASR", version="0.2.0", lifespan=lifespan)


@app.get("/health")
@app.get("/healthz")
def health() -> dict[str, str]:
    model_name = os.getenv("ASR_MODEL", "").strip()
    return {
        "status": "ok",
        "model": model_name or "not configured",
        "license": get_model_license(model_name) if model_name else "n/a",
    }


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    lang: str = Form(default="ta"),
) -> dict[str, object]:
    """Transcribe uploaded WAV audio using ASR_MODEL, or return 'not configured'."""
    model_name = os.getenv("ASR_MODEL", "").strip()
    audio_bytes = await file.read()
    if not model_name:
        return {
            "status": "not configured",
            "text": "",
            "lang": lang,
            "detail": "ASR_MODEL is not set. Set ASR_MODEL (e.g. 'small' or 'base') in .env to enable local Tamil/English transcription.",
        }

    model = _load_model_if_configured()
    whisper_lang = "ta" if lang.startswith("ta") else "en"
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        Path(tmp.name).write_bytes(audio_bytes)
        segments, _ = model.transcribe(tmp.name, language=whisper_lang, beam_size=1)
        transcript = " ".join(seg.text.strip() for seg in segments).strip()

    return {
        "status": "ok",
        "text": transcript,
        "lang": whisper_lang,
        "model": model_name,
        "license": get_model_license(model_name),
    }
