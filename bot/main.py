"""Optional Telegram voice-note bot forwarding audio/text to Udhaar Voice API."""

from __future__ import annotations

import logging
import os
import sys

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ApplicationBuilder, CallbackQueryHandler, ContextTypes, MessageHandler, filters

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("udhaar-bot")

API_URL = os.getenv("API_URL", "http://app:8000").rstrip("/")


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Download Telegram voice note, forward to /api/ingest, and reply with Undo."""
    if not update.message or not update.message.voice:
        return
    tg_file = await context.bot.get_file(update.message.voice.file_id)
    audio_bytes = bytes(await tg_file.download_as_bytearray())

    async with httpx.AsyncClient(timeout=20.0) as client:
        res = await client.post(
            f"{API_URL}/api/ingest",
            files={"file": ("voice.ogg", audio_bytes, "audio/ogg")},
            data={"lang": "ta"},
        )
        data = res.json()

    if data.get("needs_question"):
        await update.message.reply_text(f"{data.get('caption_ta')}\n{data.get('caption_en')}")
        return

    if data.get("intent") in ("credit", "payment") and data.get("customer_id") and data.get("amount"):
        async with httpx.AsyncClient(timeout=10.0) as client:
            commit = (
                await client.post(
                    f"{API_URL}/api/commit",
                    json={
                        "customer_id": data["customer_id"],
                        "type": data["intent"],
                        "amount": data["amount"],
                        "raw_text": "[Telegram voice]",
                    },
                )
            ).json()
        kb = InlineKeyboardMarkup(
            [[InlineKeyboardButton("Undo", callback_data=f"undo:{commit['transaction_id']}")]]
        )
        await update.message.reply_text(
            f"{data.get('caption_ta')}\n{data.get('caption_en')}\nBalance: Rs {commit['new_balance']}",
            reply_markup=kb,
        )


async def handle_undo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle Undo inline button press."""
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()
    tx_id = int(query.data.split(":", 1)[1])
    async with httpx.AsyncClient(timeout=10.0) as client:
        res = (await client.post(f"{API_URL}/api/undo", json={"transaction_id": tx_id})).json()
    await query.edit_message_text(f"Undone. Updated balance: Rs {res.get('new_balance')}")


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        logger.info("token not set")
        sys.exit(0)

    app = ApplicationBuilder().token(token).build()
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(CallbackQueryHandler(handle_undo, pattern=r"^undo:\d+$"))
    app.run_polling()


if __name__ == "__main__":
    main()
