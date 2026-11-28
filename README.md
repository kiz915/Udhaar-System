# Udhaar Voice (உதார் வாய்ஸ்)

A Tamil-first voice ledger for neighbourhood shopkeepers: capture credit, record payments, check balances, and send polite WhatsApp (`wa.me`) reminders.

## Quick Start (Zero Keys Required)

Plain `docker compose up` starts the `app` service (FastAPI + SQLite + PWA) with **no `.env` file** and **no API keys**:

```bash
git clone <your-repo-url>
cd udhaar-voice
docker compose up --build
```

Open `http://localhost:8000` in Chrome/Edge.

## What Needs Keys vs. What Works Offline/Zero-Key

| Feature | Default (`docker compose up`) | Optional Setup |
| :--- | :--- | :--- |
| Web UI, Ledger, Parser, Safety Gate | Works with zero keys | — |
| Voice Input | Browser Web Speech API (`ta-IN` / `en-IN`) + text/Flow dictation box | `docker compose --profile asr up` with `ASR_MODEL` set |
| WhatsApp Reminders | Prefilled `wa.me` link opened by the owner | No paid WhatsApp Business API key needed |
| Telegram Voice Bot | Not started by default | `docker compose --profile bot up` with `TELEGRAM_BOT_TOKEN` |

## Optional Profiles

1. **Local ASR (`asr` profile):**
   ```bash
   cp .env.example .env
   # Set ASR_MODEL in .env
   docker compose --profile asr up --build
   ```
   Without `ASR_MODEL`, the ASR service returns `"not configured"`.

2. **Telegram Bot (`bot` profile):**
   ```bash
   cp .env.example .env
   # Set TELEGRAM_BOT_TOKEN in .env
   docker compose --profile bot up --build
   ```
   Without `TELEGRAM_BOT_TOKEN`, the bot logs `"token not set"` and exits cleanly.

## Running Tests & Benchmark

```bash
pytest app/tests
python app/tests/run_benchmark.py
```
