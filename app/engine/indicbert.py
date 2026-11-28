"""Optional AI4Bharat IndicBERT v2 inference module (ai4bharat/IndicBERTv2-MLM-only).

Loads a fine-tuned local sequence-classification checkpoint lazily once and
caches it in memory. If torch/transformers or the fine-tuned checkpoint is not
available, returns None cleanly so the caller falls back to rules + CPU n-gram.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger("udhaar-indicbert")

BASE_CHECKPOINT = "ai4bharat/IndicBERTv2-MLM-only"
INTENT_LABELS = [
    "CREDIT",
    "PAYMENT",
    "BALANCE_QUERY",
    "REMINDER",
    "CUSTOMER_QUERY",
    "OTHER",
]

# Map 6-class IndicBERT labels to Udhaar Voice ledger/gate intents
TO_GATE_INTENT = {
    "CREDIT": "credit",
    "PAYMENT": "payment",
    "BALANCE_QUERY": "query",
    "CUSTOMER_QUERY": "query",
    "REMINDER": "remind",
    "OTHER": None,
}

_MODEL_BUNDLE: dict[str, Any] | None = None
_LOAD_FAILED_REASON: str | None = None


def read_runtime_license(repo_id: str = BASE_CHECKPOINT) -> str:
    """Read model licence from HuggingFace model card at runtime (never hard-coded)."""
    import urllib.request

    try:
        url = f"https://huggingface.co/api/models/{repo_id}"
        req = urllib.request.Request(url, headers={"User-Agent": "udhaar-voice-nlp/0.2"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            lic = (data.get("cardData") or {}).get("license")
            if isinstance(lic, list):
                lic = ", ".join(str(x) for x in lic)
            if lic:
                return f"{lic} (from HuggingFace model card)"
    except Exception as exc:
        return f"unknown (model card fetch failed: {exc})"
    return "unknown (not specified in model card)"


def get_backend_mode() -> str:
    """Return configured NLP backend: auto | indicbert | ngram | rules."""
    return os.getenv("NLP_BACKEND", "auto").strip().lower() or "auto"


def get_model_dir() -> Path:
    default_dir = Path(__file__).resolve().parent.parent.parent / "models" / "indicbert-udhaar"
    return Path(os.getenv("INDICBERT_MODEL_DIR", str(default_dir)))


def get_conf_threshold() -> float:
    try:
        return float(os.getenv("INDICBERT_CONF_THRESHOLD", "0.65"))
    except ValueError:
        return 0.65


def detect_language_tag(text: str) -> str:
    """Detect Tamil script ('ta'), Tanglish/mixed ('ta-en'), or English ('en')."""
    has_tamil = any("\u0b80" <= ch <= "\u0bff" for ch in text)
    has_latin = any("a" <= ch.lower() <= "z" for ch in text)
    if has_tamil and has_latin:
        return "ta-en"
    if has_tamil:
        return "ta"
    return "en"


def is_available() -> bool:
    """Return True if fine-tuned IndicBERT checkpoint exists and can be loaded."""
    if get_backend_mode() in ("rules", "ngram"):
        return False
    return _load_model() is not None


def _load_model() -> dict[str, Any] | None:
    """Lazy-load fine-tuned IndicBERT checkpoint once and cache it."""
    global _MODEL_BUNDLE, _LOAD_FAILED_REASON
    if _MODEL_BUNDLE is not None:
        return _MODEL_BUNDLE
    if _LOAD_FAILED_REASON is not None:
        return None

    model_dir = get_model_dir()
    if not model_dir.exists() or not (model_dir / "config.json").exists():
        _LOAD_FAILED_REASON = f"Fine-tuned checkpoint not found at {model_dir}"
        return None

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        _LOAD_FAILED_REASON = "torch/transformers not installed (enable nlp profile)"
        return None

    try:
        pref = os.getenv("INDICBERT_DEVICE", "auto").strip().lower()
        if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
            device = "cuda"
        else:
            device = "cpu"

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        model.to(device)
        model.eval()

        label_map_path = model_dir / "label_map.json"
        if label_map_path.exists():
            raw_map = json.loads(label_map_path.read_text(encoding="utf-8"))
            id2label = {int(k): str(v) for k, v in raw_map.get("id2label", {}).items()}
        else:
            id2label = {int(k): str(v) for k, v in getattr(model.config, "id2label", {}).items()}

        _MODEL_BUNDLE = {
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "id2label": id2label,
            "max_length": int(os.getenv("INDICBERT_MAX_LENGTH", "64")),
        }
        runtime_lic = read_runtime_license(BASE_CHECKPOINT)
        print(f"[nlp] Base model: {BASE_CHECKPOINT} | Licence: {runtime_lic}", flush=True)
        logger.info("Loaded fine-tuned IndicBERT v2 from %s on %s (licence: %s)", model_dir, device, runtime_lic)
        return _MODEL_BUNDLE
    except Exception as exc:
        _LOAD_FAILED_REASON = f"Model load error: {type(exc).__name__}"
        logger.warning("Failed to load IndicBERT checkpoint from %s: %s", model_dir, exc)
        return None


def reset_cache() -> None:
    """Clear cached model bundle (for tests or hot reload)."""
    global _MODEL_BUNDLE, _LOAD_FAILED_REASON
    _MODEL_BUNDLE = None
    _LOAD_FAILED_REASON = None


def get_status() -> dict[str, str]:
    """Return safe status metadata without exposing stack traces."""
    mode = get_backend_mode()
    bundle = _load_model() if mode not in ("rules", "ngram") else None
    return {
        "backend": mode,
        "base_checkpoint": BASE_CHECKPOINT,
        "model_dir": str(get_model_dir()),
        "loaded": "yes" if bundle else "no",
        "device": bundle["device"] if bundle else "none",
        "reason": "" if bundle else (_LOAD_FAILED_REASON or f"disabled (NLP_BACKEND={mode})"),
    }


def predict_intent(text: str) -> dict[str, Any] | None:
    """Run sequence classification with fine-tuned IndicBERT v2.

    Returns {intent, gate_intent, confidence, language, probs} or None if unavailable.
    """
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return None

    bundle = _load_model()
    if bundle is None:
        return None

    import torch

    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    device = bundle["device"]
    id2label = bundle["id2label"]

    inputs = tokenizer(
        cleaned,
        return_tensors="pt",
        truncation=True,
        max_length=bundle["max_length"],
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs_tensor = torch.softmax(logits, dim=-1)[0]

    probs = {
        id2label.get(i, f"LABEL_{i}"): round(float(probs_tensor[i].item()), 4)
        for i in range(len(probs_tensor))
    }
    best_label = max(probs, key=probs.get)  # type: ignore[arg-type]
    return {
        "intent": best_label,
        "gate_intent": TO_GATE_INTENT.get(best_label),
        "confidence": probs[best_label],
        "language": detect_language_tag(cleaned),
        "probs": probs,
    }
