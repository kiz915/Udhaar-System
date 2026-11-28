"""Optional provider-agnostic LLM repair layer (behind LLM_API_KEY).

Called ONLY when both keyword rules and the CPU NLP classifier are below the
confidence threshold. Never saves to the DB; all outputs are strictly validated
and passed back through gate.py.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import Any

from app.engine.aliases import phonetic_norm
from app.engine.parser import NUMBER_WORDS, extract_amount, normalize_text

logger = logging.getLogger("udhaar-llm")

ALLOWED_INTENTS = {"CREDIT", "PAYMENT", "QUERY", "REMIND"}
LLM_TIMEOUT_SECONDS = 5.0

_PROVIDER_URLS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}


def get_llm_config() -> dict[str, str]:
    """Read optional LLM settings from environment."""
    return {
        "api_key": os.getenv("LLM_API_KEY", "").strip(),
        "provider": os.getenv("LLM_PROVIDER", "openai").strip().lower() or "openai",
        "model": os.getenv("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        "base_url": os.getenv("LLM_BASE_URL", "").strip(),
    }


def get_llm_status() -> str:
    """Return human-readable LLM status for /api/settings."""
    cfg = get_llm_config()
    if not cfg["api_key"]:
        return "LLM not set"
    return f"Configured ({cfg['provider']}/{cfg['model']})"


def _amount_in_transcript(amount: float, transcript: str) -> bool:
    """Verify the LLM-returned amount literally appears in the transcript as digits or number words."""
    norm = normalize_text(transcript).lower()
    # 1. Literal digit match (e.g., 150 or 150.0)
    int_str = str(int(amount)) if float(amount).is_integer() else str(amount)
    digits = re.findall(r"\b\d+(?:\.\d+)?\b", norm)
    for d in digits:
        try:
            if abs(float(d) - float(amount)) < 0.01:
                return True
        except ValueError:
            pass
    if int_str in norm:
        return True

    # 2. Known number word extraction match
    extracted, _, matched_tokens = extract_amount(transcript)
    if extracted is not None and abs(float(extracted) - float(amount)) < 0.01 and matched_tokens:
        return True

    # 3. Single known number word matching the exact value
    tokens = [t.strip("-.,!?") for t in norm.split()]
    for tok in tokens:
        if tok in NUMBER_WORDS:
            return extracted is not None and abs(float(extracted) - float(amount)) < 0.01
    return False


def _call_provider(prompt: str, cfg: dict[str, str], timeout: float = LLM_TIMEOUT_SECONDS) -> str:
    """Make a raw HTTP request to an OpenAI-compatible or Anthropic/Gemini endpoint."""
    provider = cfg["provider"]
    api_key = cfg["api_key"]
    model = cfg["model"]

    if provider == "anthropic":
        url = cfg["base_url"] or "https://api.anthropic.com/v1/messages"
        payload = {
            "model": model,
            "max_tokens": 200,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["content"][0]["text"]

    # Default: OpenAI-compatible chat completions (openai, groq, openrouter, custom base_url)
    url = cfg["base_url"] or _PROVIDER_URLS.get(provider, _PROVIDER_URLS["openai"])
    payload = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return strict JSON only: {\"intent\": ..., \"name\": ..., \"amount\": ..., \"confidence\": ...}"},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def validate_llm_response(
    raw_json_text: str,
    transcript: str,
    customer_names: list[str],
) -> dict[str, Any] | None:
    """Parse and strictly validate LLM JSON output. Returns None if invalid."""
    try:
        cleaned = raw_json_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        obj = json.loads(cleaned)
        if not isinstance(obj, dict):
            return None
    except Exception:
        return None

    intent_raw = str(obj.get("intent") or "").strip().upper()
    if intent_raw not in ALLOWED_INTENTS:
        return None

    try:
        conf = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        return None
    conf = max(0.0, min(1.0, conf))

    raw_amount = obj.get("amount")
    amount: float | None = None
    if raw_amount is not None and raw_amount != "":
        try:
            amount = float(raw_amount)
        except (TypeError, ValueError):
            return None
        if amount <= 0 or not _amount_in_transcript(amount, transcript):
            # Reject invented amounts that do not literally appear in transcript
            return None

    raw_name = obj.get("name")
    name: str | None = str(raw_name).strip() if raw_name else None
    is_new_name = False
    if name:
        norm_target = phonetic_norm(name)
        matched_saved = any(phonetic_norm(c) == norm_target for c in customer_names if c)
        if not matched_saved:
            is_new_name = True

    return {
        "intent": intent_raw.lower(),
        "name": name,
        "is_new_name": is_new_name,
        "amount": amount,
        "confidence": conf,
    }


def repair_utterance(
    transcript: str,
    customer_names: list[str],
    caller: Any = None,
) -> dict[str, Any] | None:
    """Attempt optional LLM repair when rules and statistical NLP are low-confidence.

    Returns validated dict {intent, name, is_new_name, amount, confidence} or None.
    """
    cfg = get_llm_config()
    if not cfg["api_key"]:
        return None

    prompt = (
        f"Transcript: {transcript!r}\n"
        f"Allowed intents: {sorted(ALLOWED_INTENTS)}\n"
        f"Saved customer names: {customer_names}\n"
        "Extract strict JSON with keys: intent, name (string or null), "
        "amount (number or null, must appear in transcript), confidence (0..1)."
    )

    fn = caller or _call_provider
    try:
        raw_reply = fn(prompt, cfg, LLM_TIMEOUT_SECONDS)
    except Exception as exc:
        logger.warning("LLM repair failed/timed out, falling back: %s", exc)
        return None

    return validate_llm_response(raw_reply, transcript, customer_names)
