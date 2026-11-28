# Udhaar Voice (உதார் வாய்ஸ்) — Hackathon Pitch Deck (Text-Heavy PDF Source)

---

## Slide 1 — Problem & Target Users
- **Who:** Neighbourhood *kirana* / provision shopkeepers in Tamil Nadu managing daily customer credit (*udhaar / kadan*) on paper notebooks or WhatsApp chats.
- **Pain:** At a busy counter, typing names and amounts on a phone is too slow; missed entries mean lost revenue, and awkward follow-ups delay collections.
- **Goal:** Speak naturally in Tamil, Tanglish, or English -> verify in 1 glance -> save safely -> remind politely via WhatsApp.

---

## Slide 2 — Solution & Why Voice
- **Zero-key default:** `docker compose up --build` starts FastAPI + SQLite + PWA with no `.env` and no paid API keys.
- **Voice paths:** Browser Web Speech API (`ta-IN` / `en-IN`), **Wispr Flow** dictation bar, and browser-independent `MediaRecorder` audio upload -> `ffmpeg` -> optional `faster-whisper` (`asr` profile).
- **Bilingual confirmation:** Large Tamil primary card + English caption, 3-second auto-save countdown, instant **Undo**, and `"Saved in X.X s"` timing.

---

## Slide 3 — NLP & Financial Safety Architecture
1. **Morphological Normalizer (`aliases.py`):** Strips fused Tamil sandhi suffixes (`முருகனுக்கு` -> `முருகன்`, `கார்த்திக்கிட்ட` -> `கார்த்திக்`) + `confusions.json`.
2. **ML-First Intent Pipeline (`parser.py`):**
   - Primary (when trained weights exist): Fine-tuned `ai4bharat/IndicBERTv2-MLM-only` (`indicbert.py`, 6 intents: `CREDIT`, `PAYMENT`, `BALANCE_QUERY`, `REMINDER`, `CUSTOMER_QUERY`, `OTHER`).
   - Primary CPU fallback: Zero-dependency char 3–5 gram + word 1–2 gram classifier (`nlp_classifier.py`) with **live owner intent-correction learning** and `"Forget this"` support.
   - Optional LLM repair (`llm_repair.py`): Provider-agnostic, called only below `0.65` confidence; strictly rejects invented amounts.
3. **Zero-Guess Safety Gate (`gate.py`):** Never saves ambiguous names (`"Which Murugan?"`), unknown customers, missing amounts, or entries `> ₹2000`. Supports 2-turn dialogue (`X-Session-Id`, `60s` TTL) and `idempotency_key` duplicate prevention.

---

## Slide 4 — Measured Engineering Evidence
- **Automated Test Suite:** **47/47 pytest tests passing** (unit, API, safety gate, idempotency, mocked IndicBERT, mocked LLM repair, live intent correction).
- **Parser Benchmark (`docs/benchmark.csv`, `sentences.csv`, `n=35`):**
  - `rules`: `intent_acc = 1.0`, `name_acc = 1.0`, `amount_acc = 1.0`, `avg_latency_ms = 0.231 ms`
  - `rules+nlp`: `intent_acc = 1.0`, `name_acc = 1.0`, `amount_acc = 1.0`, `avg_latency_ms = 0.247 ms`
  - `rules+nlp+llm`: `not run` (`LLM_API_KEY` unset)
- **Honest Limits:** `heldout.csv` (`0` rows) and `docs/asr_bakeoff.csv` (`not run`) await live human recordings; `IndicBERTv2` fine-tuning script is ready for Colab T4 / RTX 3050A (`4 GB` VRAM) and not yet run locally.

---

## Slide 5 — Market, Go-To-Market & Roadmap
- **Addressable Market (Assumptions):** ~12M+ kirana/micro-retail stores in India; ~1M+ in Tamil Nadu. Even a ₹99/month Pro tier (automated cloud backup + multi-staff sync) across 1% of TN shops = ~₹1 Cr ARR potential.
- **GTM:** Start with 10 local shops in Chennai/Coimbatore via `/bench` feedback -> collect real Tamil/Tanglish audio -> fine-tune `IndicBERTv2` + `confusions.json`.
- **Built vs. Next:**
  - **Built:** End-to-end PWA + SQLite ledger, ML-first parser, safety gate, 2-turn dialogue, IndexedDB commit retry queue, tiered `wa.me` reminders, optional `asr` / `bot` / `nlp` Docker profiles.
  - **Next:** Complete 20+ human held-out & `/bench` audio recordings, publish Colab-trained `IndicBERTv2` checkpoint, native Tamil speaker review of `templates.json`.
