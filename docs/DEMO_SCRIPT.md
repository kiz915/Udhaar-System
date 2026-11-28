# Udhaar Voice — 2.5-Minute Demo Video Script

**Prep before recording:**
- Server running at `http://127.0.0.1:8000`
- Keep a stopwatch / timer visible on screen for the quick-entry flow
- Open a second tab on `http://127.0.0.1:8000/bench`

---

- **0:00 – 0:25 | The Problem & Tamil Voice Entry**
  - Show the home screen (`Kaveri Stores (Demo)`).
  - Say/tap: `"செல்வி 100 கொடுத்தார்"` (or type/Wispr Flow dictate `"Selvi-kku 150 rupai kadan"`).
  - Point out: large Tamil result card + English caption, 3-second countdown, `"Saved in X.X s"`, and instant **Undo** button.

- **0:25 – 1:10 | Safety Gate & 2-Turn Dialogue (Never Saves a Guess)**
  - Run `"Murugan-ukku 150 rupai kadan"` -> show `"Which Murugan?"` (`Murugan S` vs `Murugan K`) — tap `Murugan S` (auto-learns alias).
  - Run `"Selvi-kku 2500 kadan"` -> show `> ₹2000` confirmation gate.
  - Run `"Selvi 300"` -> gate asks `Credit or Payment?` -> reply `"kadan"` (2-turn dialogue resolves without re-asking name/amount).

- **1:10 – 1:45 | Live Intent Correction + Tiered WhatsApp Reminder**
  - Show `"Switch to Payment/Credit"` + `"Forget this"` on the confirmation card.
  - Open **Selvi** -> tap **Remind (WhatsApp)** -> show the prefilled Tamil/English message and `wa.me` link (no paid WhatsApp API needed).

- **1:45 – 2:15 | Wispr Flow Dictation + Natural NLP**
  - Dictate a natural sentence without keywords in the command bar: `"Selvi settled 200 today"` -> resolves to `PAYMENT` via CPU NLP classifier.
  - Show Settings sheet: `"Optional LLM: LLM not set"` (zero-key default) and **Reset Demo Data**.

- **2:15 – 2:45 | Benchmarks, IndicBERT v2 & Honest Limits**
  - Show `docs/benchmark.csv` (`47/47` tests passing, `0.247 ms` avg latency), `/bench` page, and `nlp/train_indicbert_colab.ipynb` for `ai4bharat/IndicBERTv2-MLM-only`.
  - State honestly: `heldout.csv` and live `/bench` audio bake-off are ready for speaker recordings, and Tamil templates are marked for native speaker review.
