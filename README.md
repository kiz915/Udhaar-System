# Udhaar Voice (உதார் வாய்ஸ்)

A Tamil-first voice ledger for neighbourhood shopkeepers: capture credit, record payments, check balances, and send tiered WhatsApp (`wa.me`) reminders.

## Architecture

```mermaid
flowchart LR
    T[PWA Mic / Speak Shortcut / Flow Box / Sample Chips] --> I[POST /api/ingest]
    I -->|Optional audio| AU[audio.py: ffmpeg 16kHz WAV]
    AU -->|Optional ASR profile| ASR[asr: faster-whisper + runtime licence]
    I --> P[parser.py: Tamil / Tanglish / English rules]
    P --> G[gate.py: Zero-guess safety check + 60s 2-turn dialogue]
    G -->|Ambiguous / >2000| Q[Tap-to-confirm Question Card]
    G -->|Clear| C[3s Countdown + Undo -> POST /api/commit]
    C -->|Network error| RQ[IndexedDB Commit Retry Queue]
    Q --> AL[aliases.py + confusions.json: Learn corrections]
    C --> DB[(SQLite: udhaar_data volume)]
    DB --> R[GET /api/remind -> tiered wa.me link]
```

## Quick Start (Zero Keys Required)

Plain `docker compose up --build` starts the default `app` service (FastAPI + SQLite on named volume `udhaar_data` + `ffmpeg` + PWA) with **no `.env` file**, **no API keys**, and **no heavy ML packages** (`torch`/`transformers` are excluded from the default image):

```bash
git clone https://github.com/kiz915/Udhaar-System.git
cd Udhaar-System
docker compose up --build
```

Open `http://localhost:8000` (health check: `GET /healthz` and `GET /health`).
Browser ASR bake-off capture page: `http://localhost:8000/bench`.

## No-Key Behaviour

| Feature | Default (`docker compose up`) | Optional Setup |
| :--- | :--- | :--- |
| Web UI, Ledger, Parser, Safety Gate | Works with zero keys | — |
| Voice Input | Browser Web Speech API (`ta-IN` / `en-IN`), Wispr Flow/text bar, 1-click sample chips | `docker compose --profile asr up` with `ASR_MODEL` set |
| WhatsApp Reminders | Tiered (1–7 polite, 8–14 gentle, >14 direct) prefilled `wa.me` link opened by the owner | No paid WhatsApp Business API key needed |
| Commit Retry Queue | Queues failed `POST /api/commit` calls in IndexedDB with `N pending` badge and retries on reconnect | Automatic in browser |
| Telegram Voice Bot | Not started by default | `docker compose --profile bot up` with `TELEGRAM_BOT_TOKEN` |
| Optional NLP Classifier | Not started by default; rules remain default | `docker compose --profile nlp up` |

## Optional Profiles

1. **Local ASR (`asr` profile):**
   ```bash
   cp .env.example .env
   # Set ASR_ENGINE=local and ASR_MODEL=small (or base/tiny) in .env
   docker compose --profile asr up --build
   ```
   - Uses `faster-whisper` and reads the model licence from the model card/metadata at runtime (printed at startup).
   - Without `ASR_MODEL`, `POST /transcribe` returns `"status": "not configured"`.

2. **Telegram Bot (`bot` profile):**
   ```bash
   cp .env.example .env
   # Set TELEGRAM_BOT_TOKEN in .env
   docker compose --profile bot up --build
   ```
   - Without `TELEGRAM_BOT_TOKEN`, the bot logs `"token not set"` and exits cleanly.

3. **Optional NLP (`nlp` profile):**
   ```bash
   docker compose --profile nlp up --build
   ```
   - Trains a small multilingual classifier on synthetic lexicon data and evaluates **only** on `app/tests/heldout.csv` (>= 20 human-filled rows required). Disabled by default unless it beats rules on held-out intent accuracy.

## Tests & Benchmarks

```bash
pytest app/tests -v
python app/tests/run_benchmark.py
python app/tests/bakeoff_asr.py --mode all
python app/tests/run_heldout_eval.py
```

### Measured Parser Benchmark (`docs/benchmark.csv`)

| Engine | Set | Sentences | Intent Acc | Name Acc | Amount Acc | Avg Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rules` | `sentences` | 35 | 1.0 | 1.0 | 1.0 | 0.211 ms |

- **Note:** `app/tests/sentences.csv` was written alongside the rules. `app/tests/heldout.csv` currently has 0 filled rows (< 20 required), so held-out evaluation has not run yet.

### Measured ASR Bake-off (`docs/asr_bakeoff.csv`)

| Engine | Model | Clips | Speakers | Intent Acc | Amount Acc | Avg Latency | Licence |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `browser` | `Web Speech API` | not run | not run | not run | not run | not run | `browser built-in` |
| `local_whisper` | `small` | not run | not run | not run | not run | not run | `not run` |
| `local_asr_model` | `ASR_MODEL unset` | not run | not run | not run | not run | not run | `not run` |

## Privacy Note

- All customer, transaction, and alias data is stored locally in SQLite (`udhaar_data` Docker volume).
- No cloud LLM is called for parsing; all intent, number, and phonetic matching runs locally in Python.
- WhatsApp reminders are never sent automatically; the owner opens a prefilled `wa.me` link and sends it from their own WhatsApp.

## Known Limits

- **Browser speech needs internet and a secure context:** Chrome/Edge Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`) requires an internet connection and `https://` or `localhost`. Because speech capture needs a connection, the IndexedDB queue is a **commit retry queue** only — the app is not claimed to work offline end-to-end.
- **Tamil ASR accuracy & speakers tested:** `0` live speakers have been tested so far (`docs/asr_bakeoff.csv` shows `not run`). Tamil/Tanglish ASR accuracy under shop noise is unmeasured until `/bench` or `app/tests/audio/` clips are recorded.
- **Tamil templates awaiting review:** All Tamil reminder templates (polite, gentle, direct) in `app/engine/lexicon/templates.json` are marked as needing review by a native Tamil speaker.
- **`/?listen=1` auto-start:** Falls back to a large **"Tap to speak"** button when the browser blocks microphone auto-start without a user gesture.
- **Contact Picker API:** `navigator.contacts` is only supported on compatible mobile browsers (e.g. Android Chrome); desktop browsers fall back to the manual Add Customer form.
