# Udhaar Voice (உதார் வாய்ஸ்)

A Tamil-first voice ledger for neighbourhood shopkeepers: capture credit, record payments, check balances, and send polite WhatsApp (`wa.me`) reminders.

## Architecture

```mermaid
flowchart LR
    T[PWA Mic / Speak Shortcut / Flow Box / Sample Chips] --> I[POST /api/ingest]
    I -->|Optional audio| AU[audio.py: ffmpeg 16kHz WAV]
    AU -->|Optional ASR profile| ASR[asr: faster-whisper]
    I --> P[parser.py: Tamil / Tanglish / English rules]
    P --> G[gate.py: Zero-guess safety check]
    G -->|Ambiguous / >2000| Q[Tap-to-confirm Question Card]
    G -->|Clear| C[3s Countdown + Undo -> POST /api/commit]
    Q --> AL[aliases.py: Learn corrections]
    C --> DB[(SQLite: udhaar_data volume)]
    DB --> R[GET /api/remind -> wa.me link]
```

## Quick Start (Zero Keys Required)

Plain `docker compose up --build` starts the `app` service (FastAPI + SQLite on named volume `udhaar_data` + `ffmpeg` + PWA) with **no `.env` file** and **no API keys**:

```bash
git clone https://github.com/kiz915/Udhaar-System.git
cd Udhaar-System
docker compose up --build
```

Open `http://localhost:8000` (health check: `GET /healthz` and `GET /health`).

## No-Key Behaviour

| Feature | Default (`docker compose up`) | Optional Setup |
| :--- | :--- | :--- |
| Web UI, Ledger, Parser, Safety Gate | Works with zero keys | — |
| Voice Input | Browser Web Speech API (`ta-IN` / `en-IN`), Wispr Flow/text bar, 1-click sample chips | `docker compose --profile asr up` with `ASR_MODEL` set |
| WhatsApp Reminders | Prefilled `wa.me` link opened by the owner | No paid WhatsApp Business API key needed |
| Telegram Voice Bot | Not started by default | `docker compose --profile bot up` with `TELEGRAM_BOT_TOKEN` |

## Optional Profiles

1. **Local ASR (`asr` profile):**
   ```bash
   cp .env.example .env
   # Set ASR_ENGINE=local and ASR_MODEL=small (or base/tiny) in .env
   docker compose --profile asr up --build
   ```
   - Uses `faster-whisper` (MIT license, printed at startup).
   - Without `ASR_MODEL`, `POST /transcribe` returns `"status": "not configured"`.

2. **Telegram Bot (`bot` profile):**
   ```bash
   cp .env.example .env
   # Set TELEGRAM_BOT_TOKEN in .env
   docker compose --profile bot up --build
   ```
   - Without `TELEGRAM_BOT_TOKEN`, the bot logs `"token not set"` and exits cleanly.

## Tests & Benchmark

```bash
pytest app/tests -v
python app/tests/run_benchmark.py --mode all
```

### Measured Benchmark (`docs/benchmark.csv`)

| Engine | Mode | Sentences | Intent Acc | Name Acc | Amount Acc | Avg Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `transcript_rule_parser` | `transcript` | 35 | 100.0% | 100.0% | 100.0% | 0.209 ms |

To run audio-mode benchmarking against rows with `audio_path` in `app/tests/sentences.csv`, enable `ASR_ENGINE=local` and run `python app/tests/run_benchmark.py --mode audio`.

## Privacy Note

- All customer, transaction, and alias data is stored locally in SQLite (`udhaar_data` Docker volume).
- No cloud LLM is called for parsing; all intent, number, and phonetic matching runs locally in Python.
- WhatsApp reminders are never sent automatically; the owner opens a prefilled `wa.me` link and sends it from their own WhatsApp.

## Known Limits

- Browser Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`) requires Chrome or Edge with internet access; unsupported browsers fall back to the text/Wispr Flow command bar and sample buttons.
- `/?listen=1` PWA shortcut falls back to a large **"Tap to speak"** button if the browser blocks microphone auto-start without a user gesture.
- Contact Picker API (`navigator.contacts`) is only supported on compatible mobile browsers (e.g. Android Chrome); desktop browsers fall back to the manual Add Customer form.
- The Tamil reminder template in `app/engine/lexicon/templates.json` is marked for review by a native Tamil speaker.
