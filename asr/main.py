"""Optional local ASR service wrapper wired to ASR_MODEL (Tamil + English)."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("udhaar-asr")

_model_instance: Any = None
_cached_license: dict[str, str] = {}


def _resolve_hf_repo(model_name: str) -> str:
    """Map short faster-whisper size aliases to their Systran HF repo id for metadata lookup."""
    short = {"tiny", "base", "small", "medium", "large-v2", "large-v3"}
    if model_name in short:
        return f"Systran/faster-whisper-{model_name}"
    return model_name


def get_model_license(model_name: str) -> str:
    """Read the real model licence from local model card or HuggingFace model metadata at runtime."""
    if not model_name:
        return "n/a"
    if model_name in _cached_license:
        return _cached_license[model_name]

    repo_id = _resolve_hf_repo(model_name)

    # 1. Try local HuggingFace cache README.md YAML frontmatter
    hf_cache = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    repo_dir_name = "models--" + repo_id.replace("/", "--")
    snapshots_dir = hf_cache / repo_dir_name / "snapshots"
    if snapshots_dir.exists():
        for readme in snapshots_dir.glob("*/README.md"):
            text = readme.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"^license:\s*([^\r\n]+)", text, flags=re.MULTILINE | re.IGNORECASE)
            if m:
                lic = m.group(1).strip().strip("\"'")
                _cached_license[model_name] = f"{lic} (from local model card)"
                return _cached_license[model_name]

    # 2. Try HuggingFace Hub API model card metadata at runtime
    try:
        url = f"https://huggingface.co/api/models/{repo_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "udhaar-voice-asr/0.2"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            card = data.get("cardData") or {}
            lic = card.get("license")
            if isinstance(lic, list):
                lic = ", ".join(str(x) for x in lic)
            if lic:
                _cached_license[model_name] = f"{lic} (from HuggingFace model card)"
                return _cached_license[model_name]
    except Exception as exc:
        logger.warning("Could not fetch model card for %s: %s", repo_id, exc)

    _cached_license[model_name] = "unknown (model card not reachable)"
    return _cached_license[model_name]


def is_asr_biasing_enabled() -> bool:
    """Return True unless ASR_BIASING is explicitly disabled."""
    return os.getenv("ASR_BIASING", "1").strip().lower() not in ("0", "false", "off")


def _build_initial_prompt(customer_names: list[str] | None = None, max_chars: int = 400) -> str | None:
    """Build a capped shop-domain hotword prompt with saved customer names and Tamil number lexicon."""
    if not is_asr_biasing_enabled():
        return None
    lexicon_dir = Path(__file__).resolve().parent.parent / "app" / "engine" / "lexicon"
    names = [n.strip() for n in (customer_names or []) if n and n.strip()]
    if not names:
        try:
            from app import db as _db
            names = [c["name"] for c in _db.get_ledger()[:15]]
        except Exception:
            names = []

    kw_words: list[str] = []
    kw_path = lexicon_dir / "keywords.json"
    if kw_path.exists():
        try:
            kw = json.loads(kw_path.read_text(encoding="utf-8"))
            kw_words = [w for lst in kw.get("intents", {}).values() for w in lst[:4]]
        except Exception:
            pass

    num_words: list[str] = []
    num_path = lexicon_dir / "numbers_ta.json"
    if num_path.exists():
        try:
            nd = json.loads(num_path.read_text(encoding="utf-8"))
            for grp in ("units", "tens", "hundreds", "thousands"):
                num_words.extend(list(nd.get(grp, {}).keys())[:6])
        except Exception:
            pass

    parts = names[:15] + kw_words[:16] + num_words[:20]
    prompt = "Tamil shop credit ledger: " + ", ".join(dict.fromkeys(parts))
    if len(prompt) > max_chars:
        prompt = prompt[: max_chars - 3].rsplit(",", 1)[0] + "..."
    return prompt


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
    prompt = _build_initial_prompt()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        Path(tmp.name).write_bytes(audio_bytes)
        segments, _ = model.transcribe(
            tmp.name,
            language=whisper_lang,
            beam_size=5,
            vad_filter=True,
            initial_prompt=prompt,
        )
        transcript = " ".join(seg.text.strip() for seg in segments).strip()

    return {
        "status": "ok",
        "text": transcript,
        "lang": whisper_lang,
        "model": model_name,
        "license": get_model_license(model_name),
    }
