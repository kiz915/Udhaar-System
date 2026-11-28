"""FastAPI entrypoint serving the Udhaar Voice API and static PWA."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import db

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
def health() -> dict[str, str]:
    """Health check endpoint for container and local verification."""
    return {"status": "ok", "service": "udhaar-voice"}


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


@app.get("/")
def index() -> FileResponse:
    """Serve the main PWA entry page."""
    return FileResponse(WEB_DIR / "index.html")


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
