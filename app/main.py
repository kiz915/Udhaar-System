"""FastAPI entrypoint serving the Udhaar Voice API and static PWA."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import db
from app.engine import asr, audio, gate

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
TEMPLATES_PATH = Path(__file__).resolve().parent / "engine" / "lexicon" / "templates.json"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite schema and demo seed data on startup."""
    db.init_db()
    yield


app = FastAPI(title="Udhaar Voice", version="0.2.0", lifespan=lifespan)


class CustomerCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    phone: str | None = None


class CommitRequest(BaseModel):
    customer_id: int
    type: Literal["credit", "payment"]
    amount: float = Field(..., gt=0)
    raw_text: str = ""


class UndoRequest(BaseModel):
    transaction_id: int


class AliasRequest(BaseModel):
    customer_id: int
    alias: str = Field(..., min_length=1, max_length=100)


class SettingsUpdate(BaseModel):
    shop_name: str | None = None
    upi_id: str | None = None
    overdue_days: int | None = Field(default=None, ge=1, le=365)
    default_lang: Literal["ta", "en"] | None = None


@app.get("/health")
@app.get("/healthz")
def health() -> dict[str, str]:
    """Health check endpoint for container and local verification."""
    return {"status": "ok", "service": "udhaar-voice"}


@app.post("/api/ingest")
async def api_ingest(
    request: Request,
    file: UploadFile | None = File(default=None),
    lang: str = Form(default="ta"),
) -> dict[str, object]:
    """Parse text or audio into a structured intent without saving to the ledger."""
    content_type = request.headers.get("content-type", "")
    text = ""
    active_lang = lang

    if "application/json" in content_type:
        body = await request.json()
        text = str(body.get("text", "") or "")
        active_lang = str(body.get("lang", "ta") or "ta")
    elif file is not None:
        raw_bytes = await file.read()
        suffix = Path(file.filename or "audio.webm").suffix or ".webm"
        try:
            wav_bytes = audio.convert_to_wav_16k(raw_bytes, suffix=suffix)
            asr_res = asr.transcribe_audio(wav_bytes, lang=active_lang)
            if not asr_res["ok"]:
                return {
                    "intent": None,
                    "customer_id": None,
                    "name": None,
                    "spoken_name": None,
                    "amount": None,
                    "confidence": 0.0,
                    "needs_question": True,
                    "question_type": "asr_unavailable",
                    "question": asr_res["error"],
                    "candidates": [],
                    "secondary_intent": None,
                    "caption_ta": "உள்ளூர் ASR அமைக்கப்படவில்லை; உரை அல்லது உலாவி குரலைப் பயன்படுத்தவும்",
                    "caption_en": str(asr_res["error"]),
                }
            text = asr_res["text"]
        except RuntimeError as exc:
            return {
                "intent": None,
                "customer_id": None,
                "name": None,
                "spoken_name": None,
                "amount": None,
                "confidence": 0.0,
                "needs_question": True,
                "question_type": "audio_error",
                "question": str(exc),
                "candidates": [],
                "secondary_intent": None,
                "caption_ta": "ஒலி மாற்றத்தில் பிழை; மீண்டும் முயற்சிக்கவும்",
                "caption_en": str(exc),
            }

    return gate.evaluate_utterance(text=text, lang=active_lang)


@app.get("/api/ledger")
def api_ledger() -> dict[str, object]:
    """Return customers with balances, overdue flags, and last activity."""
    return {"customers": db.get_ledger()}


@app.get("/api/customers/{customer_id}")
def api_customer_detail(customer_id: int) -> dict[str, object]:
    """Return customer details, balance, aliases, and transaction history."""
    detail = db.get_customer_detail(customer_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Customer not found")
    return detail


@app.post("/api/customers", status_code=201)
def api_create_customer(payload: CustomerCreate) -> dict[str, object]:
    """Add a new customer."""
    return db.add_customer(payload.name, payload.phone, is_demo=False)


@app.post("/api/commit")
def api_commit(payload: CommitRequest) -> dict[str, object]:
    """Save a confirmed credit or payment and return the new balance."""
    result = db.commit_transaction(
        customer_id=payload.customer_id,
        tx_type=payload.type,
        amount=payload.amount,
        raw_text=payload.raw_text,
    )
    if not result:
        raise HTTPException(status_code=404, detail="Customer not found")
    return result


@app.post("/api/undo")
def api_undo(payload: UndoRequest) -> dict[str, object]:
    """Reverse a transaction id."""
    result = db.undo_transaction(payload.transaction_id)
    if not result:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return result


@app.post("/api/alias")
def api_alias(payload: AliasRequest) -> dict[str, object]:
    """Attach a spoken name variant to a customer."""
    result = db.add_alias(payload.customer_id, payload.alias)
    if not result:
        raise HTTPException(status_code=404, detail="Customer not found")
    return result


@app.get("/api/remind/{customer_id}")
def api_remind(
    customer_id: int,
    lang: Literal["ta", "en"] = Query(default="ta"),
) -> dict[str, object]:
    """Build a polite Tamil/English reminder message and prefilled wa.me link."""
    detail = db.get_customer_detail(customer_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Customer not found")

    settings = db.get_settings()
    templates = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))
    template = templates.get(lang, templates["ta"])

    amount_val = max(0, detail["balance"])
    amount_str = str(int(amount_val)) if float(amount_val).is_integer() else f"{amount_val:.2f}"
    message = template.format(
        amount=amount_str,
        shop_name=settings["shop_name"],
        upi_id=settings["upi_id"],
    )

    phone_digits = re.sub(r"\D", "", detail["phone"] or "")
    wa_link = None
    if phone_digits:
        if len(phone_digits) == 10:
            phone_digits = f"91{phone_digits}"
        wa_link = f"https://wa.me/{phone_digits}?text={quote(message)}"

    return {
        "customer_id": detail["id"],
        "customer_name": detail["name"],
        "balance": detail["balance"],
        "lang": lang,
        "message": message,
        "has_phone": bool(phone_digits),
        "wa_me_url": wa_link,
        "tamil_needs_review": lang == "ta",
    }


@app.get("/api/settings")
def api_get_settings() -> dict[str, object]:
    """Return current shop settings."""
    return db.get_settings()


@app.post("/api/settings")
def api_update_settings(payload: SettingsUpdate) -> dict[str, object]:
    """Update shop settings."""
    return db.update_settings(payload.model_dump())


@app.post("/api/demo/reset")
def api_demo_reset() -> dict[str, object]:
    """Restore the clearly labelled demo customers and return updated ledger."""
    return {"status": "ok", "customers": db.reset_demo_data()}


@app.get("/")
def index() -> FileResponse:
    """Serve the main PWA entry page."""
    return FileResponse(WEB_DIR / "index.html")


@app.get("/manifest.json")
def manifest() -> FileResponse:
    """Serve the PWA manifest at root scope."""
    return FileResponse(WEB_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
def service_worker() -> FileResponse:
    """Serve the PWA service worker at root scope."""
    return FileResponse(WEB_DIR / "sw.js", media_type="application/javascript")


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
