# Udhaar Voice (உதார் வாய்ஸ்)

A Tamil-first voice ledger for neighbourhood shopkeepers: capture credit, record payments, check balances, and send tiered WhatsApp (`wa.me`) reminders.

## Architecture & Pipeline

```mermaid
flowchart LR
    S[1. ASR: Browser Web Speech / Wispr Flow / Optional faster-whisper] --> N[2. Normalizer: Tamil Sandhi + confusions.json]
    N --> IB[3. Primary ML: Fine-tuned IndicBERT v2 - nlp profile]
    IB -->|Not loaded / fallback| C[3b. CPU N-Gram ML + Live Owner Corrections]
    C -->|Rule match / single-token| R[4. Rule Parser: keywords.json + numbers_ta.json + promises.json]
    IB -->|Low confidence| L[5. Optional LLM Repair: strict JSON + amount check]
    C -->|Low confidence| L
    IB --> G[6. Zero-Guess Safety Gate + 60s 2-Turn Dialogue]
    R --> G
    L --> G
    G -->|Ambiguous / >2000 / Dup| Q[Tap-to-Confirm Question Card]
    G -->|Clear| CM[Explicit Save + Undo -> POST /api/commit]
    CM -->|Network error| RQ[IndexedDB Commit Retry Queue]
    Q --> AL[aliases.py + intent_corrections]
    CM --> DB[(SQLite: udhaar_data volume)]
    DB --> RM[GET /api/remind & /api/receipt -> wa.me link]
```

1. **ASR:** Browser Web Speech API (`ta-IN` / `en-IN`), Wispr Flow dictation bar, sample chips, or optional `asr` profile (`faster-whisper`).
2. **Rules:** Deterministic Tamil/Tanglish/English keyword & number-word parser ([parser.py](app/engine/parser.py)) + Tamil sandhi & `confusions.json` normalization ([aliases.py](app/engine/aliases.py)).
3. **CPU Statistical Classifier + Optional IndicBERT v2 (`ai4bharat/IndicBERTv2-MLM-only`):**
   - By default, a zero-dependency char 3–5 gram + word 1–2 gram classifier ([nlp_classifier.py](app/engine/nlp_classifier.py)) runs on CPU (`< 1 ms`) and updates live when the owner corrects an intent (with `"Forget this"` support).
   - When fine-tuned weights are present at `INDICBERT_MODEL_DIR` (`models/indicbert-udhaar`) and `torch`/`transformers` are installed (`--profile nlp`), [indicbert.py](app/engine/indicbert.py) classifies 6 intents (`CREDIT`, `PAYMENT`, `BALANCE_QUERY`, `REMINDER`, `CUSTOMER_QUERY`, `OTHER`) on CPU or CUDA.
4. **Optional LLM Repair:** Provider-agnostic layer ([llm_repair.py](app/engine/llm_repair.py)) called **only** when rules and the statistical classifier are below `0.65` confidence. Strictly validates `intent`, `name`, and literal `amount` in transcript (`5s` timeout); never saves directly.
5. **Safety Gate & Idempotency:** Always asks before saving on ambiguous names, missing/low-confidence amounts, unclear intent, or amounts `> ₹2000`. `POST /api/commit` enforces `idempotency_key` to prevent duplicate writes on network/queue retries.

## Quick Start (Zero Keys Required)

Plain `docker compose up --build` starts the default `app` service (FastAPI + SQLite on `udhaar_data` + `ffmpeg` + PWA) with **no `.env`**, **no API keys**, and **no `torch`/`transformers`**:

```bash
git clone https://github.com/kiz915/Udhaar-System.git
cd Udhaar-System
docker compose up --build
```

Open `http://localhost:8000` (`GET /healthz`, `GET /bench` for ASR bake-off capture).

## What Needs a Key vs. Keyless

| Component | Keyless Default | Optional Key / Profile |
| :--- | :--- | :--- |
| Web UI, SQLite Ledger, Rules, CPU NLP, Safety Gate | **Works with zero keys** | — |
| Optional LLM Repair (`LLM_API_KEY`) | Shows `"LLM not set"` in Settings; skipped | `LLM_API_KEY`, `LLM_PROVIDER`, `LLM_MODEL`, `LLM_BASE_URL` |
| Local ASR (`asr` profile) | Browser Web Speech + text/Wispr Flow bar | `docker compose --profile asr up` + `ASR_MODEL` |
| Telegram Bot (`bot` profile) | Not started | `docker compose --profile bot up` + `TELEGRAM_BOT_TOKEN` |
| Optional Transformer (`nlp` profile) | Not started; rules + CPU NLP active | `docker compose --profile nlp up` |

## IndicBERT v2 (`ai4bharat/IndicBERTv2-MLM-only`) Setup & Training

- **Base checkpoint:** `ai4bharat/IndicBERTv2-MLM-only` (masked language model; requires fine-tuning with a 6-class sequence classification head: `CREDIT`, `PAYMENT`, `BALANCE_QUERY`, `REMINDER`, `CUSTOMER_QUERY`, `OTHER`).
- **Dataset format:** JSONL in [nlp/dataset_udhaar.jsonl](nlp/dataset_udhaar.jsonl) (`{"text": "...", "intent": "..."}`), strictly separate from `app/tests/sentences.csv` and `app/tests/heldout.csv`.
- **Install NLP dependencies** (separate from default light image):
  ```bash
  pip install -r nlp/requirements.txt
  ```
- **Fine-tune locally (tuned for NVIDIA RTX 3050A 4 GB VRAM: `fp16`, `max_length=64`, `batch_size=4`, `grad_accum=4`) or on Google Colab T4:**
  ```bash
  python nlp/train_indicbert.py --dataset nlp/dataset_udhaar.jsonl --output-dir models/indicbert-udhaar
  ```
- **Load locally for CPU/CUDA inference:** Place the saved `models/indicbert-udhaar/` folder in the project root (or run `bash scripts/download_model.sh`, or set `INDICBERT_MODEL_DIR`), set `NLP_BACKEND=auto` (or `indicbert`), and start the app. If the model folder is absent or the `nlp` profile is not enabled, the IndicBERT step is skipped cleanly. The base model licence is read from its model card at runtime and printed on startup.
- **N-best reranking (`RERANK_NBEST`):** Enabled by default (`RERANK_NBEST=1`) to score Web Speech alternatives; set `RERANK_NBEST=0` to use top-1 only. (N-best vs. top-1 comparison on recorded clips is `not run` — `0` clips recorded so far.)
- **Credit limit guard:** Off by default (`credit_limit = 0`). When enabled (`> 0`) for a customer and exceeded, shows a confirmation card with **Allow** and **Cancel**.
- **Structured inference endpoint (`POST /api/nlp/predict`):**
  ```bash
  curl -X POST http://localhost:8000/api/nlp/predict \
    -H "Content-Type: application/json" \
    -d '{"transcript": "முருகனுக்கு 500 ரூபாய் கடன் எழுதுங்க"}'
  ```

## Tests & Benchmarks

```bash
pytest app/tests -v
python app/tests/run_benchmark.py
python app/tests/bakeoff_asr.py --mode all
python app/tests/run_heldout_eval.py
```

### Measured Four-Way Benchmark (`docs/benchmark.csv`)

| Config | Set | N | Intent Acc | Name Acc | Amount Acc | Avg Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `rules` | `sentences (written alongside the rules, not an accuracy estimate)` | 34 | 1.0 | 1.0 | 1.0 | 0.253 ms |
| `rules+ngram` | `sentences (written alongside the rules, not an accuracy estimate)` | 34 | 1.0 | 1.0 | 1.0 | 0.282 ms |
| `rules+ngram+indicbert` | `sentences (written alongside the rules, not an accuracy estimate)` | 34 | 1.0 | 1.0 | 1.0 | 1.924 ms |
| `rules+ngram+indicbert+llm` | `sentences (written alongside the rules, not an accuracy estimate)` | not run | not run | not run | not run | not run |

- `sentences.csv` was written alongside the rules and is **not an accuracy estimate**.
- `heldout.csv` currently has `0` of `30` filled rows (`>= 20` human-written rows required before held-out evaluation runs).

For an independent speech trial, fill the existing rows in `app/tests/heldout.csv` with speaker-written utterances, fictional customer names, and expected amounts. Record them at `/bench?prompts=heldout`, then run `python app/tests/bakeoff_asr.py --mode browser --prompts heldout`. Results go to `docs/asr_bakeoff_heldout.csv`. Name accuracy compares the parsed name with the reference using phonetic normalization.

### Measured ASR Bake-off (`docs/asr_bakeoff.csv`)

| Engine | Model | Clips | Speakers | Noisy Clips | Intent Acc | Name Acc | Amount Acc | Avg Latency | P95 Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `browser` | `Web Speech API` | not run | not run | not run | not run | not run | not run | not run | not run |
| `local_whisper` | `small` | not run | not run | not run | not run | not run | not run | not run | not run |
| `local_asr_model` | `ASR_MODEL unset` | not run | not run | not run | not run | not run | not run | not run | not run |

## Extra tools (not part of the core flow)

The core demo flow is **speak -> confirm -> save -> remind**. Secondary shop-management tools are collapsed under **More tools** in the UI:
- Today's Hisaab (daily credit/paid/pending summary strip) & **Today** daily voice summary (Feature 10)
- Day-Close report
- CSV Export (`/api/export/csv`)
- Payment receipt / **Send thanks** `wa.me` link & copy fallback (Feature 3)
- Per-customer reminder preferences: `reminder_language`, `snooze_until`, `do_not_remind` (Feature 5)
- JSON Backup & dry-run/atomic Restore (Feature 7) — **Warning:** backup JSON files are **not encrypted** and contain customer names and phone numbers.
- Item notes & `"last five entries"` history readback (Feature 8)
- Optional 4-digit PIN lock (Feature 9, default OFF) — **Honest limit:** this is a casual lock against family/staff using a salted PBKDF2-HMAC hash (`hashlib.pbkdf2_hmac`), **not** database encryption. Enabling the PIN requires an idle-expiring server session for API access. Confirmed restores and resets require the current PIN. Keep backups for recovery on a fresh local installation. The optional Telegram bot cannot access a PIN-locked ledger. Configure the PIN locally before exposing the app through an HTTPS proxy.
- Customer Statement, Repeat Last Entry, UPI QR, Waive / Settle, and Edit / Delete customer details

## Public Demo Mode

On any internet-facing deployment (e.g. Railway), set `PUBLIC_DEMO=1`. This refuses backup, restore, CSV export, failure-log export/clear, shop reset, and PIN set/reset (HTTP 403) so strangers cannot download customer data or wipe the ledger. Speaking, saving, undo, reminders, and `Reset Demo Data` keep working. Leave it unset for local/real-shop use.

## Privacy Note

- By default, all customer, transaction, alias, failure-log, and intent-correction data stays locally in SQLite (`udhaar_data` volume), and no external LLM is called. Note: `failure_log` stays on the device (no audio) and may hold customer names from transcripts.
- **Third-party LLM disclosure:** If you configure `LLM_API_KEY`, low-confidence transcripts and saved customer names are sent to your configured third-party LLM provider (`LLM_PROVIDER` / `LLM_BASE_URL`) for repair.
- WhatsApp reminders are never sent automatically; the owner opens a prefilled `wa.me` link from their own WhatsApp.

## Known Limits

- **Browser speech needs internet and a secure context:** Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`) requires Chrome/Edge with internet access and `https://` or `localhost`. Because speech capture needs a connection, the IndexedDB queue is a **commit retry queue** only — the app is not claimed to work offline end-to-end.
- **Tamil accuracy limits & speakers tested:** `0` live speakers and `0` noisy clips have been tested so far (`docs/asr_bakeoff.csv` shows `not run`). Accuracy on diverse accents, dialects, and noisy Tamil/Tanglish shop audio is unmeasured until `/bench` or `app/tests/audio/` clips are recorded.
- **`sentences.csv` is not an accuracy estimate:** The 34 rows in `app/tests/sentences.csv` were written alongside the rules; real accuracy requires `>= 20` independent human-written rows in `app/tests/heldout.csv`.
- **Tamil templates awaiting native review:** All Tamil reminder templates in `app/engine/lexicon/templates.json` are marked as needing review by a native Tamil speaker.
- **Docker build check:** `docker compose up --build` could not be executed on the local dev machine (`DOCKER_NOT_FOUND`); verified via fresh `git clone` + `pytest` instead.
- **`/?listen=1` & Contact Picker:** Auto-start falls back to a **"Tap to speak"** button when blocked; Contact Picker (`navigator.contacts`) is only supported on compatible mobile browsers.

### Paired spoken-entry trial

Collect ten natural credit or payment commands from each of five Tamil/Tanglish speakers using fictional customer accounts. For each recording, label the intended transaction before looking at the app output. Use a CSV with columns `speaker,customer,intent,amount,asr_text,corrected_text`. Use `credit` or `payment` for intent. Preserve the recognizer's actual text and the speaker's corrected wording separately.

Run `python -m app.tests.evaluate_spoken_entries trial.csv` from the repository root. It uses a temporary ledger, reports correct first previews, wrong previews and clarifications for each transcript source, and leaves the shop ledger alone. For a later IndicBERT experiment on collected data, include `speaker`, `template` and `split` (`train`, `val` or `test`) in each JSONL record. The trainer checks that neither a speaker nor a phrase template crosses partitions. Untagged synthetic data retains its original stratified baseline split.
