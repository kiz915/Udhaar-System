"""FastAPI entrypoint serving the Udhaar Voice API and static PWA."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import db
from app.engine import asr, audio, gate, indicbert, llm_repair, nlp_classifier
from app.engine.parser import parse_utterance

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
TEMPLATES_PATH = Path(__file__).resolve().parent / "engine" / "lexicon" / "templates.json"


def _warmup_engines() -> None:
    """Pre-warm ASR probe and IndicBERT model in background so first UI tap is fast."""
    try:
        asr.get_asr_engine()
    except Exception:
        pass
    try:
        indicbert.get_status()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite schema and demo seed data on startup."""
    db.init_db()
    nlp_classifier.reload_classifier(db.list_intent_corrections())
    threading.Thread(target=_warmup_engines, daemon=True).start()
    yield


app = FastAPI(title="Udhaar Voice", version="0.2.0", lifespan=lifespan)


# Endpoints that export, overwrite, or wipe the ledger (or change its lock).
# With PUBLIC_DEMO=1 (set this on any internet-facing demo deployment) they are
# refused for everyone, so strangers cannot download customer data or reset it.
PUBLIC_DEMO_BLOCKED: frozenset[tuple[str, str]] = frozenset({
    ("GET", "/api/backup"),
    ("POST", "/api/restore"),
    ("GET", "/api/export/csv"),
    ("GET", "/api/failure-log/export"),
    ("POST", "/api/failure-log/clear"),
    ("POST", "/api/shop/reset"),
    ("POST", "/api/pin/set"),
    ("POST", "/api/pin/reset-app"),
})


def public_demo_enabled() -> bool:
    return os.getenv("PUBLIC_DEMO", "0").strip().lower() in {"1", "true", "yes"}


@app.middleware("http")
async def block_public_demo_actions(request: Request, call_next):
    if public_demo_enabled() and (request.method, request.url.path.rstrip("/")) in PUBLIC_DEMO_BLOCKED:
        return JSONResponse(
            {"detail": "Disabled on the public demo. Run the app locally for backup, export, and reset."},
            status_code=403,
        )
    return await call_next(request)


@app.middleware("http")
async def enforce_pin(request: Request, call_next):
    path = request.url.path.rstrip("/")
    if path.startswith("/api/") and path != "/api/pin/verify":
        if await run_in_threadpool(db.pin_session_required, request.cookies.get("udhaar_session", "")):
            return JSONResponse({"detail": "Unlock the ledger with your PIN"}, status_code=401)
    return await call_next(request)


def verify_destructive_action(pin: str | None) -> None:
    settings = db.get_settings()
    if settings["has_pin"] and settings["feature_pin_lock"]:
        if not pin or not db.verify_pin(pin)["verified"]:
            raise HTTPException(status_code=403, detail="Current PIN required")


class CustomerCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    phone: str | None = None
    credit_limit: float = Field(default=0.0, ge=0)


class CustomerUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    phone: str | None = None
    credit_limit: float | None = Field(default=None, ge=0)
    reminder_language: Literal["ta", "en"] | None = None
    snooze_until: str | None = None
    do_not_remind: bool | None = None


class TransactionUpdate(BaseModel):
    type: Literal["credit", "payment"] | None = None
    amount: float | None = Field(default=None, gt=0)
    raw_text: str | None = None


class CommitRequest(BaseModel):
    customer_id: int
    type: Literal["credit", "payment"]
    amount: float = Field(..., gt=0)
    raw_text: str = ""
    note: str = ""
    heard_name: str | None = None  # spoken name the ASR heard; saved as alias automatically
    idempotency_key: str | None = None  # prevents duplicate writes on network/queue retries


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
    onboarding_completed: bool | None = None
    show_demo_data: bool | None = None
    feature_onboarding: bool | None = None
    feature_voice_cancel_promise: bool | None = None
    feature_payment_receipt: bool | None = None
    feature_duplicate_guard: bool | None = None
    duplicate_window_sec: int | None = Field(default=None, ge=10, le=3600)
    feature_customer_prefs: bool | None = None
    feature_collect_priority: bool | None = None
    feature_backup_restore: bool | None = None
    feature_item_notes_history: bool | None = None
    feature_pin_lock: bool | None = None
    pin_idle_minutes: int | None = Field(default=None, ge=1, le=120)
    feature_daily_summary: bool | None = None
    feature_amount_sanity: bool | None = None
    amount_sanity_multiplier: int | None = Field(default=None, ge=2, le=50)


_UPI_RE = re.compile(r"^[a-zA-Z0-9._-]{2,}@[a-zA-Z0-9.-]{2,}$")


def validate_upi_id(upi_id: str) -> str:
    cleaned = (upi_id or "").strip()
    if not _UPI_RE.fullmatch(cleaned):
        raise ValueError("Invalid UPI ID format (expected name@handle)")
    return cleaned


class BenchSaveRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=32)
    speaker: str = Field(default="speaker1", max_length=64)
    transcript: str = Field(default="")
    lang: str = Field(default="ta-IN")
    latency_s: float = Field(default=0.0, ge=0.0)


class IntentCorrectionRequest(BaseModel):
    utterance: str = Field(..., min_length=1, max_length=300)
    corrected_intent: Literal["credit", "payment", "query", "remind"]


class NLPPredictRequest(BaseModel):
    transcript: str = Field(..., min_length=1, max_length=500)


class BatchIngestRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    lang: str = Field(default="ta")


@app.get("/health")
@app.get("/healthz")
def health() -> dict[str, str]:
    """Health check endpoint for container and local verification."""
    return {"status": "ok", "service": "udhaar-voice"}


def rerank_nbest_alternatives(
    alternatives: list[str],
    lang: str = "ta",
    session_id: str | None = None,
) -> dict[str, object] | None:
    """Score N-best speech alternatives by customer/alias fuzzy match, valid amount, and gate cleanliness."""
    from app.engine.aliases import match_customer
    from app.engine.parser import parse_utterance

    customers = db.list_customers_with_aliases()
    best_text = ""
    entries = {}
    best_rank = (-1.0, -1.0, -999)
    for idx, cand_text in enumerate([str(a) for a in alternatives[:5] if str(a).strip()]):
        res = gate.evaluate_utterance(text=cand_text, lang=lang, session_id=session_id, preview=True)
        cust_score = 1.0 if res.get("customer_id") is not None else 0.0
        if cust_score == 0.0:
            parsed_name = parse_utterance(cand_text).get("name")
            if parsed_name:
                m = match_customer(parsed_name, customers)
                if m["status"] == "clear":
                    cust_score = 1.0
                elif m["status"] == "ambiguous":
                    cust_score = 0.6
        amt_score = 1.0 if (res.get("amount") is not None and float(res["amount"]) > 0) else 0.0
        clean_score = 2.0 if not res.get("needs_question") else 0.0
        total_score = clean_score + cust_score + amt_score
        rank = (total_score, float(res.get("confidence") or 0.0), -idx)
        if res.get("customer_id") and res.get("intent") in ("credit", "payment") and amt_score:
            key = (res["customer_id"], res["intent"], res["amount"])
            entries.setdefault(key, (cand_text, res))
        if rank > best_rank:
            best_rank = rank
            best_text = cand_text
    distinct_customers = {key[0] for key in entries}
    distinct_amounts = {(key[0], key[2]) for key in entries}
    if len(distinct_customers) > 1 or len(distinct_amounts) > 1:
        same_party = len({key[:2] for key in entries}) == 1
        name = next(iter(entries.values()))[1]["name"]
        choices = []
        for transcript, entry in entries.values():
            amount = f"₹{entry['amount']:g}"
            if same_party:
                label = amount
            else:
                action = ("கடன்" if entry["intent"] == "credit" else "வரவு") if lang == "ta" else entry["intent"]
                label = f"{entry['name']} · {amount} · {action}"
            choices.append({"label": label, "text": transcript})
        return {
            "intent": None, "customer_id": None, "amount": None, "name": name if same_party else None,
            "needs_question": True, "question_type": "entry_choice", "choices": choices,
            "caption_en": f"Which amount for {name}?" if same_party else "Which entry did you mean?",
            "caption_ta": f"{name} — எந்தத் தொகை?" if same_party else "எந்தப் பதிவு சரியானது?",
        }
    if not best_text:
        return None
    result = gate.evaluate_utterance(text=best_text, lang=lang, session_id=session_id)
    result["transcript"] = best_text
    return result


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
        raw_alts = body.get("alternatives") or []
        rerank_enabled = os.getenv("RERANK_NBEST", "1").strip().lower() not in ("0", "false", "off")
        if rerank_enabled and isinstance(raw_alts, list) and len(raw_alts) > 1:
            sid = request.headers.get("x-session-id")
            best_res = rerank_nbest_alternatives(raw_alts, lang=active_lang, session_id=sid)
            if best_res is not None:
                return best_res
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

    res = gate.evaluate_utterance(text=text, lang=active_lang, session_id=request.headers.get("x-session-id"))
    if res.get("needs_question"):
        qt = str(res.get("question_type") or "unknown")
        reason = "low confidence" if qt in ("intent", "retry") else f"gate question: {qt}"
        db.log_failure(
            transcript=text,
            engine=asr.get_asr_engine(),
            predicted_intent=res.get("intent"),  # type: ignore[arg-type]
            predicted_name=res.get("name"),  # type: ignore[arg-type]
            predicted_amount=res.get("amount"),  # type: ignore[arg-type]
            reason=reason,
        )
    return res


_BATCH_BOUNDARY_RE = re.compile(
    r"(\b(?:kadan|baaki|baki|credit|kuduthaar|koduthaar|kuduthanga|koduthanga|varavu|paid|payment|received|gave|settled|கடன்|பாக்கி|வரவு|கொடுத்தார்|கொடுத்தாங்க))\s+(?=[A-Za-z\u0B80-\u0BFF])",
    re.IGNORECASE,
)


def split_batch_utterances(text: str) -> list[str]:
    """Split multi-entry dictation by punctuation or intent-keyword boundaries."""
    marked = _BATCH_BOUNDARY_RE.sub(r"\1\n", text or "")
    return [p.strip() for p in re.split(r"[\r\n;]+|,(?!\d)", marked) if p.strip()]


@app.post("/api/ingest/batch")
def api_ingest_batch(payload: BatchIngestRequest, request: Request) -> dict[str, object]:
    """Parse multi-line, comma/semicolon-separated, or multi-entry dictation into separate items."""
    parts = split_batch_utterances(payload.text)
    sid = request.headers.get("x-session-id")
    items = []
    for part in parts:
        res = gate.evaluate_utterance(text=part, lang=payload.lang, session_id=sid)
        items.append({"raw_text": part, **res})
    return {"items": items}


@app.get("/api/ledger")
def api_ledger() -> dict[str, object]:
    """Return customers with balances, overdue flags, last activity, and daily summary."""
    return {"customers": db.get_ledger(), "summary": db.get_daily_summary()}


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
    try:
        return db.add_customer(payload.name, payload.phone, is_demo=False, credit_limit=payload.credit_limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.patch("/api/customers/{customer_id}")
def api_update_customer(customer_id: int, payload: CustomerUpdate) -> dict[str, object]:
    """Edit customer name, phone, or credit limit."""
    try:
        clean_phone = db.normalize_indian_phone(payload.phone) if payload.phone is not None else None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    updated = db.update_customer(
        customer_id,
        name=payload.name,
        phone=clean_phone if payload.phone is not None else None,
        credit_limit=payload.credit_limit,
        reminder_language=payload.reminder_language,
        snooze_until=payload.snooze_until,
        do_not_remind=payload.do_not_remind,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Customer not found")
    return updated


@app.delete("/api/customers/{customer_id}")
def api_delete_customer(customer_id: int) -> dict[str, object]:
    """Delete a customer."""
    if not db.delete_customer(customer_id):
        raise HTTPException(status_code=404, detail="Customer not found")
    return {"status": "deleted", "customer_id": customer_id}


@app.patch("/api/transactions/{transaction_id}")
def api_update_transaction(transaction_id: int, payload: TransactionUpdate) -> dict[str, object]:
    """Edit an existing transaction's type, amount, or note."""
    updated = db.update_transaction(
        transaction_id,
        tx_type=payload.type,
        amount=payload.amount,
        raw_text=payload.raw_text,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return updated


@app.get("/api/customers/{customer_id}/statement")
def api_customer_statement(
    customer_id: int,
    lang: Literal["ta", "en"] = Query(default="ta"),
) -> dict[str, object]:
    """Build a shareable mini-passbook statement (last 5 transactions + balance)."""
    detail = db.get_customer_detail(customer_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Customer not found")
    settings = db.get_settings()
    active_txs = [t for t in detail["transactions"] if not t["is_undone"]][:5]
    lines = []
    for t in active_txs:
        sign = "+" if t["type"] == "credit" else "-"
        amt = int(t["amount"]) if float(t["amount"]).is_integer() else t["amount"]
        note_val = t.get("note") or (t.get("raw_text") if t.get("raw_text") and not t["raw_text"].startswith("[") else "")
        note = f" ({note_val})" if note_val else ""
        lines.append(f"• {sign}₹{amt} [{t['type']}]{note}")
    bal = int(detail["balance"]) if float(detail["balance"]).is_integer() else detail["balance"]
    header = (
        f"{settings['shop_name']} — {detail['name']} கணக்கு அறிக்கை"
        if lang == "ta"
        else f"{settings['shop_name']} — Statement for {detail['name']}"
    )
    footer = (
        f"மொத்த பாக்கி: ₹{bal} | UPI: {settings['upi_id']}"
        if lang == "ta"
        else f"Total Balance: Rs {bal} | UPI: {settings['upi_id']}"
    )
    message = "\n".join([header, *(lines or ["(No recent transactions)"]), footer])
    phone_digits = re.sub(r"\D", "", detail["phone"] or "")
    wa_link = None
    if phone_digits:
        if len(phone_digits) == 10:
            phone_digits = f"91{phone_digits}"
        wa_link = f"https://wa.me/{phone_digits}?text={quote(message)}"
    return {"message": message, "has_phone": bool(phone_digits), "wa_me_url": wa_link}


@app.post("/api/customers/{customer_id}/settle")
def api_settle_customer(customer_id: int) -> dict[str, object]:
    """Settle / waive remaining balance to 0 as a round-off settlement payment."""
    detail = db.get_customer_detail(customer_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Customer not found")
    bal = float(detail["balance"])
    if bal <= 0:
        return {"status": "already_settled", "customer_id": customer_id, "new_balance": bal}
    result = db.commit_transaction(
        customer_id=customer_id,
        tx_type="payment",
        amount=bal,
        raw_text="[Round-off / Settlement]",
    )
    return {"status": "settled", **(result or {})}


@app.get("/api/export/csv")
def api_export_csv() -> Response:
    """Download full customer ledger as CSV."""
    rows = db.get_ledger()
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["id", "name", "phone", "balance", "overdue", "credit_limit", "last_activity"],
    )
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in writer.fieldnames})
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="udhaar_ledger.csv"'},
    )


@app.get("/api/eod-report")
def api_eod_report(lang: Literal["ta", "en"] = Query(default="ta")) -> dict[str, object]:
    """Generate a copyable End-of-Day shop closing summary."""
    settings = db.get_settings()
    summary = db.get_daily_summary()
    if lang == "ta":
        text = (
            f"{settings['shop_name']} — இன்றைய கணக்கு\n"
            f"இன்றைய கடன்: ₹{int(summary['today_credit'])}\n"
            f"இன்றைய வரவு: ₹{int(summary['today_payment'])}\n"
            f"மொத்த பாக்கி: ₹{int(summary['total_pending'])}\n"
            f"தாமதம்: {summary['overdue_count']} வாடிக்கையாளர்கள்"
        )
    else:
        text = (
            f"{settings['shop_name']} — Daily Closing Report\n"
            f"Today's Credit: Rs {int(summary['today_credit'])}\n"
            f"Today's Collected: Rs {int(summary['today_payment'])}\n"
            f"Total Pending: Rs {int(summary['total_pending'])}\n"
            f"Overdue Customers: {summary['overdue_count']}"
        )
    return {"summary": summary, "text": text}


@app.post("/api/commit")
def api_commit(payload: CommitRequest) -> dict[str, object]:
    """Save a confirmed credit or payment and return the new balance.

    If `heard_name` is provided and differs from the saved customer name,
    it is automatically saved as an alias (confidence-weighted auto-learning).
    """
    try:
        result = db.commit_transaction(
            customer_id=payload.customer_id,
            tx_type=payload.type,
            amount=payload.amount,
            raw_text=payload.raw_text,
            idempotency_key=payload.idempotency_key,
            note=payload.note,
        )
    except db.CommitConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not result:
        raise HTTPException(status_code=404, detail="Customer not found")

    # Auto-alias: if the spoken name differs from the canonical name, save it
    if payload.heard_name and payload.heard_name.strip():
        heard = payload.heard_name.strip().lower()
        canonical = (result.get("name") or "").strip().lower()
        if heard != canonical:
            db.add_alias(payload.customer_id, heard, source_heard=payload.heard_name)

    return result


@app.post("/api/undo")
def api_undo(payload: UndoRequest) -> dict[str, object]:
    """Reverse a transaction id."""
    result = db.undo_transaction(payload.transaction_id)
    if not result:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return result


@app.post("/api/undo-latest")
def api_undo_latest() -> dict[str, object]:
    """Undo the most recent transaction within the last 10 minutes."""
    result = db.undo_latest_transaction(within_seconds=600)
    if not result:
        raise HTTPException(status_code=404, detail="No recent transaction within 10 minutes to undo")
    return result


@app.post("/api/redo")
def api_redo(payload: UndoRequest) -> dict[str, object]:
    """Restore an undone transaction (Undo-of-undo)."""
    result = db.redo_transaction(payload.transaction_id)
    if not result:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return result


class PromiseRequest(BaseModel):
    promised_date: str | None = None


@app.post("/api/customers/{customer_id}/promise")
def api_set_promise(customer_id: int, payload: PromiseRequest) -> dict[str, object]:
    """Store or clear a promise-to-pay date for a customer."""
    try:
        res = db.set_promised_date(customer_id, payload.promised_date)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not res:
        raise HTTPException(status_code=404, detail="Customer not found")
    return res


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
    lang: Literal["ta", "en"] | None = Query(default=None),
) -> dict[str, object]:
    """Build a tiered Tamil/English reminder message and prefilled wa.me link.

    Tier is chosen by days_overdue:
      1–7  -> polite,  8–14 -> gentle,  >14 -> direct
    """
    detail = db.get_customer_detail(customer_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Customer not found")

    settings = db.get_settings()
    if lang is None:
        if settings.get("feature_customer_prefs", True) and detail.get("reminder_language") in ("ta", "en"):
            lang = detail["reminder_language"]
        else:
            lang = settings.get("default_lang", "ta")
    templates = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))

    # Compute days overdue for tiering
    ledger = db.get_ledger()
    cust_row = next((c for c in ledger if c["id"] == customer_id), None)
    days_overdue = 0
    if cust_row and cust_row.get("last_activity"):
        try:
            last_dt = datetime.fromisoformat(cust_row["last_activity"])
            if last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=timezone.utc)
            days_overdue = (datetime.now(timezone.utc) - last_dt).days
        except ValueError:
            days_overdue = 0

    # Select template tier
    if days_overdue > 14:
        tier = "direct"
    elif days_overdue > 7:
        tier = "gentle"
    else:
        tier = "polite"

    # Pick tiered template, fall back to base template
    tier_key = f"{lang}_{tier}"
    template = templates.get(tier_key) or templates.get(lang) or templates["ta"]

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
        "tier": tier,
        "days_overdue": days_overdue,
        "message": message,
        "has_phone": bool(phone_digits),
        "wa_me_url": wa_link,
        "tamil_needs_review": lang == "ta",
    }


@app.get("/api/remind-queue")
def api_remind_queue() -> dict[str, object]:
    """Return overdue customers eligible for reminders (excludes snoozed, DNR, future promises)."""
    ledger = db.get_ledger()
    queue = [c for c in ledger if c.get("remind_eligible")]
    return {"customers": queue}


@app.get("/api/collect-priority")
def api_collect_priority(limit: int = Query(default=5, ge=1, le=20)) -> dict[str, object]:
    """Return top N customers to collect first by deterministic score."""
    settings = db.get_settings()
    if not settings.get("feature_collect_priority", True):
        return {"enabled": False, "items": []}
    return {"enabled": True, "items": db.get_collect_priority(limit=limit)}


@app.get("/api/backup")
def api_backup() -> Response:
    """Download unencrypted JSON backup of all tables with schema_version."""
    settings = db.get_settings()
    if not settings.get("feature_backup_restore", True):
        raise HTTPException(status_code=403, detail="Backup/restore feature is disabled")
    payload = db.export_backup()
    return Response(
        content=json.dumps(payload, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="udhaar_backup.json"'},
    )


class RestoreRequest(BaseModel):
    pin: str | None = None
    backup: dict[str, object]
    confirm: bool = False


@app.post("/api/restore")
def api_restore(payload: RestoreRequest) -> dict[str, object]:
    """Dry-run validate or atomically replace database from a backup JSON."""
    settings = db.get_settings()
    if not settings.get("feature_backup_restore", True):
        raise HTTPException(status_code=403, detail="Backup/restore feature is disabled")
    try:
        if not payload.confirm:
            counts = db.validate_and_summarize_backup(payload.backup)
            return {"dry_run": True, "counts": counts}
        verify_destructive_action(payload.pin)
        counts = db.restore_backup(payload.backup)
        nlp_classifier.reload_classifier(db.list_intent_corrections())
        return {"dry_run": False, "restored": True, "counts": counts}
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid backup: {exc}") from exc


class PinRequest(BaseModel):
    pin: str


class PinResetRequest(BaseModel):
    pin: str | None = None
    confirm: bool = False


@app.get("/api/daily-summary")
def api_daily_summary(lang: Literal["ta", "en"] | None = Query(default=None)) -> dict[str, object]:
    """Return bilingual daily voice summary built from existing ledger queries."""
    settings = db.get_settings()
    if not settings.get("feature_daily_summary", True):
        raise HTTPException(status_code=403, detail="Daily summary feature is disabled")
    chosen_lang = lang or settings.get("default_lang", "ta")
    summary = db.get_daily_summary()
    top_list = db.get_collect_priority(limit=1)
    top_name = top_list[0]["name"] if top_list else None

    cnt = summary["today_count"]
    cr = int(summary["today_credit"]) if float(summary["today_credit"]).is_integer() else summary["today_credit"]
    pm = int(summary["today_payment"]) if float(summary["today_payment"]).is_integer() else summary["today_payment"]
    ov = summary["overdue_count"]

    if cnt == 0 and cr == 0 and pm == 0:
        text_en = f"No entries recorded today. {ov} overdue." + (f" Collect first: {top_name}." if top_name else "")
        text_ta = f"இன்று பதிவுகள் இல்லை. {ov} பாக்கி நிலுவை." + (f" முதலில் வசூலிக்க: {top_name}." if top_name else "")
    else:
        text_en = (
            f"Today: {cnt} entries, Rs {cr} credit given, Rs {pm} collected, {ov} overdue."
            + (f" Top collect first: {top_name}." if top_name else "")
        )
        text_ta = (
            f"இன்று: {cnt} பதிவுகள், ₹{cr} கடன், ₹{pm} வரவு, {ov} நிலுவை."
            + (f" முதலில் வசூலிக்க: {top_name}." if top_name else "")
        )

    return {
        **summary,
        "top_collect_first": top_name,
        "lang": chosen_lang,
        "text": text_ta if chosen_lang == "ta" else text_en,
        "text_ta": text_ta,
        "text_en": text_en,
        "tamil_needs_review": chosen_lang == "ta",
    }


@app.post("/api/pin/set")
def api_pin_set(payload: PinRequest) -> dict[str, object]:
    """Set a 4-digit casual PIN lock (stored as salted PBKDF2 hash)."""
    try:
        return db.set_pin(payload.pin)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/pin/verify")
def api_pin_verify(payload: PinRequest, request: Request, response: Response) -> dict[str, object]:
    """Verify 4-digit PIN with growing delay on wrong attempts."""
    token = secrets.token_urlsafe(32)
    result = db.verify_pin(payload.pin, session_token=token)
    if result["verified"]:
        response.set_cookie("udhaar_session", token, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https")
    return result


@app.post("/api/pin/reset-app")
def api_pin_reset_app(payload: PinResetRequest) -> dict[str, object]:
    """Forgot PIN: requires explicit confirm to wipe app data and reset PIN."""
    if not payload.confirm:
        raise HTTPException(status_code=400, detail="Explicit confirm=true required to reset app data")
    verify_destructive_action(payload.pin)
    db.reset_app_data_and_pin()
    return {"reset": True}


@app.get("/api/failure-log/export")
def api_export_failure_log() -> Response:
    """Export local failure_log table as CSV (no audio)."""
    rows = db.get_failure_log(limit=2000)
    buf = io.StringIO()
    fieldnames = [
        "id",
        "timestamp",
        "transcript",
        "engine",
        "predicted_intent",
        "predicted_name",
        "predicted_amount",
        "final_intent",
        "final_name",
        "final_amount",
        "reason",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="failure_log.csv"'},
    )


@app.post("/api/failure-log/clear")
def api_clear_failure_log() -> dict[str, int]:
    """Clear local failure_log rows."""
    deleted = db.clear_failure_log()
    return {"deleted": deleted}


@app.get("/api/receipt/{customer_id}")
def api_receipt(
    customer_id: int,
    amount: float = Query(..., gt=0),
    lang: Literal["ta", "en"] | None = Query(default=None),
) -> dict[str, object]:
    """Build a payment thank-you receipt message and optional wa.me link."""
    settings = db.get_settings()
    if not settings.get("feature_payment_receipt", True):
        raise HTTPException(status_code=403, detail="Payment receipt feature is disabled")
    detail = db.get_customer_detail(customer_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Customer not found")

    chosen_lang = lang or detail.get("reminder_language") or settings.get("default_lang", "ta")
    if chosen_lang not in ("ta", "en"):
        chosen_lang = "ta"

    templates = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))
    new_bal = max(0.0, float(detail["balance"]))
    is_settled = new_bal <= 0.0
    tpl_key = f"receipt_{chosen_lang}_{'full' if is_settled else 'partial'}"
    template = templates[tpl_key]

    paid_str = str(int(amount)) if float(amount).is_integer() else f"{amount:.2f}"
    bal_str = str(int(new_bal)) if float(new_bal).is_integer() else f"{new_bal:.2f}"
    message = template.format(
        paid_amount=paid_str,
        balance=bal_str,
        shop_name=settings["shop_name"],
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
        "paid_amount": amount,
        "balance": new_bal,
        "is_settled": is_settled,
        "lang": chosen_lang,
        "message": message,
        "has_phone": bool(phone_digits),
        "wa_me_url": wa_link,
        "tamil_needs_review": chosen_lang == "ta",
    }


@app.post("/api/nlp/predict")
def api_nlp_predict(payload: NLPPredictRequest) -> dict[str, object]:
    """Run Udhaar NLP + entity extraction + safety check without saving to DB."""
    text = payload.transcript.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Transcript must not be empty")

    parsed = parse_utterance(text)
    gated = gate.evaluate_utterance(text=text, lang="ta")
    return {
        "intent": parsed.get("intent_6", "OTHER"),
        "confidence": round(float(parsed.get("intent_confidence") or 0.0), 4),
        "customer_name": gated.get("name") or parsed.get("name"),
        "customer_id": gated.get("customer_id"),
        "amount": gated.get("amount") if gated.get("amount") is not None else parsed.get("amount"),
        "currency": "INR",
        "original_transcript": text,
        "normalized_transcript": parsed.get("normalized_text", ""),
        "language": parsed.get("language", "ta"),
        "backend": parsed.get("nlp_backend", "rules"),
        "requires_confirmation": bool(
            gated.get("needs_question")
            or gated.get("intent") in ("credit", "payment")
        ),
        "question": gated.get("question"),
        "question_type": gated.get("question_type"),
    }


@app.get("/api/settings")
def api_get_settings() -> dict[str, object]:
    """Return current shop settings and optional LLM/NLP/ASR status."""
    settings = db.get_settings()
    settings["asr_engine"] = asr.get_asr_engine()
    settings["llm_status"] = llm_repair.get_llm_status()
    settings["nlp_status"] = indicbert.get_status()
    return settings


@app.post("/api/settings")
@app.patch("/api/settings")
def api_update_settings(payload: SettingsUpdate) -> dict[str, object]:
    """Update shop settings."""
    updates = payload.model_dump(exclude_none=True)
    if "upi_id" in updates:
        try:
            updates["upi_id"] = validate_upi_id(updates["upi_id"])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return db.update_settings(updates)


@app.post("/api/onboarding/skip")
def api_onboarding_skip() -> dict[str, object]:
    """Mark first-run onboarding as skipped/completed without enabling demo customers."""
    return db.update_settings({"onboarding_completed": True})


@app.post("/api/onboarding/try-demo")
def api_onboarding_try_demo() -> dict[str, object]:
    """Enable and show demo customers when the owner taps Try demo data."""
    db.update_settings({"onboarding_completed": True, "show_demo_data": True})
    return {"customers": db.reset_demo_data()}


@app.post("/api/demo/reset")
def api_demo_reset() -> dict[str, object]:
    """Restore the clearly labelled demo customers and return updated ledger."""
    return {"status": "ok", "customers": db.reset_demo_data()}


@app.post("/api/shop/reset")
def api_shop_reset() -> dict[str, object]:
    """Reset the shop by clearing all customers, transactions, aliases, and logs."""
    db.update_settings({"show_demo_data": False})
    return {"status": "ok", "customers": db.reset_shop_data()}


@app.post("/api/intent-correction", status_code=201)
def api_add_intent_correction(payload: IntentCorrectionRequest) -> dict[str, object]:
    """Save an owner intent correction and update the in-memory classifier live."""
    saved = db.add_intent_correction(payload.utterance, payload.corrected_intent)
    nlp_classifier.reload_classifier(db.list_intent_corrections())
    return saved


@app.get("/api/intent-corrections")
def api_list_intent_corrections() -> dict[str, object]:
    """List saved intent corrections."""
    return {"corrections": db.list_intent_corrections()}


@app.delete("/api/intent-corrections/{correction_id}")
def api_delete_intent_correction(correction_id: int) -> dict[str, object]:
    """Forget a saved intent correction and retrain the classifier live."""
    deleted = db.delete_intent_correction(correction_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Correction not found")
    nlp_classifier.reload_classifier(db.list_intent_corrections())
    return {"status": "deleted", "id": correction_id}


@app.get("/")
def index() -> FileResponse:
    """Serve the main PWA entry page."""
    return FileResponse(WEB_DIR / "index.html")


@app.get("/bench")
def bench_page() -> FileResponse:
    """Serve the browser ASR bake-off capture page."""
    return FileResponse(WEB_DIR / "bench.html")


@app.get("/api/bench/sentences")
def api_bench_sentences(prompts: Literal["sentences", "heldout"] = "sentences") -> dict[str, object]:
    """Return sample sentences from app/tests/sentences.csv for /bench."""
    csv_path = Path(__file__).resolve().parent / "tests" / f"{prompts}.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {"sentences": rows}


@app.post("/api/bench/save")
def api_bench_save(payload: BenchSaveRequest) -> dict[str, str]:
    """Append a browser speech transcript to app/tests/browser_transcripts.csv."""
    out_csv = Path(__file__).resolve().parent / "tests" / "browser_transcripts.csv"
    write_header = not out_csv.exists()
    with out_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "speaker", "transcript", "lang", "latency_s"])
        if write_header:
            writer.writeheader()
        writer.writerow(payload.model_dump())
    return {"status": "ok"}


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
