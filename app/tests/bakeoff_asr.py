"""ASR Bake-off: compare browser, faster-whisper small, and ASR_MODEL.

Usage:
    python app/tests/bakeoff_asr.py --mode all

Audio files in app/tests/audio/ must be named <id>_<speaker>_<noise>.wav
Browser transcripts come from app/tests/browser_transcripts.csv (/bench page).

Writes docs/asr_bakeoff.csv with real numbers only, or "not run" when a model
is not installed or no clips exist.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TESTS_DIR = Path(__file__).resolve().parent
AUDIO_DIR = TESTS_DIR / "audio"
BROWSER_CSV = TESTS_DIR / "browser_transcripts.csv"
SENTENCES_CSV = TESTS_DIR / "sentences.csv"
OUT_PATH = ROOT / "docs" / "asr_bakeoff.csv"


def _load_sentences() -> list[dict[str, str]]:
    with SENTENCES_CSV.open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("transcript", "").strip()]


def _run_parser(transcript: str) -> dict:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from app.engine.parser import parse_utterance
    return parse_utterance(transcript)


def _amount_accuracy(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    correct = sum(
        1 for r in rows
        if float(r.get("expected_amount", 0) or 0) == 0.0
        or abs(float(r.get("got_amount") or 0) - float(r["expected_amount"])) < 0.01
    )
    return correct / len(rows)


def _top_mistakes(pairs: list[tuple[str, str]], n: int = 15) -> list[str]:
    counter: Counter = Counter(pairs)
    return [f"{ref!r} -> {got!r} (x{cnt})" for (ref, got), cnt in counter.most_common(n)]


def _not_run_row(engine: str, model: str, licence: str = "not run") -> dict[str, object]:
    return {
        "engine": engine,
        "model": model,
        "n_clips": "not run",
        "n_speakers": "not run",
        "intent_acc": "not run",
        "name_acc": "not run",
        "amount_acc": "not run",
        "avg_latency_s": "not run",
        "p95_latency_s": "not run",
        "licence": licence,
        "wer": "not run",
        "cer": "not run",
    }


def _edit_distance(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def run_browser_mode() -> dict[str, object]:
    if not BROWSER_CSV.exists():
        print(f"[browser] {BROWSER_CSV} not found — recording 'not run'. Use /bench to collect browser transcripts.")
        return _not_run_row("browser", "Web Speech API", "browser built-in")

    with BROWSER_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return _not_run_row("browser", "Web Speech API", "browser built-in")

    sentences = {r.get("id", ""): r for r in _load_sentences()}
    results, latencies, mistakes = [], [], []
    wer_total, wer_count = 0.0, 0
    cer_total, cer_count = 0.0, 0

    for row in rows:
        ref_row = sentences.get(row.get("id", ""), {})
        transcript = row.get("transcript", "").strip()
        if not transcript:
            continue
        lat = float(row.get("latency_s") or 0.0)
        latencies.append(lat)
        parsed = _run_parser(transcript)

        exp_intent = None if ref_row.get("expected_intent", "none") in ("none", "") else ref_row.get("expected_intent")
        got_intent = parsed["intent"]
        if ref_row.get("transcript") and transcript != ref_row.get("transcript"):
            mistakes.append((ref_row["transcript"], transcript))

        ref_text = (ref_row.get("transcript") or "").lower()
        hyp_text = transcript.lower()
        if ref_text:
            wer_total += _edit_distance(ref_text.split(), hyp_text.split()) / max(1, len(ref_text.split()))
            wer_count += 1
            cer_total += _edit_distance(list(ref_text), list(hyp_text)) / max(1, len(ref_text))
            cer_count += 1

        results.append({
            "expected_intent": exp_intent or "",
            "got_intent": got_intent or "",
            "expected_amount": ref_row.get("expected_amount", "0"),
            "got_amount": str(parsed.get("amount") or 0),
        })

    if not results:
        return _not_run_row("browser", "Web Speech API", "browser built-in")

    if mistakes:
        print("\n[browser] Top 15 transcript mistakes:")
        for m in _top_mistakes(mistakes, 15):
            print(f"  {m}")

    n = len(results)
    return {
        "engine": "browser",
        "model": "Web Speech API",
        "n_clips": n,
        "n_speakers": len({r.get("speaker", "speaker1") for r in rows}),
        "intent_acc": f"{sum(1 for r in results if (r['expected_intent'] or None) == (r['got_intent'] or None)) / n:.3f}",
        "name_acc": "not measured",
        "amount_acc": f"{_amount_accuracy(results):.3f}",
        "avg_latency_s": f"{statistics.mean(latencies):.3f}",
        "p95_latency_s": f"{sorted(latencies)[min(n - 1, int(0.95 * n))]:.3f}",
        "licence": "browser built-in",
        "wer": f"{wer_total / wer_count:.3f}" if wer_count else "n/a",
        "cer": f"{cer_total / cer_count:.3f}" if cer_count else "n/a",
    }


def run_local_asr_mode(model_name: str, engine_label: str) -> dict[str, object]:
    if not model_name:
        return _not_run_row(engine_label, "not configured")

    clips = sorted(AUDIO_DIR.glob("*.wav")) if AUDIO_DIR.exists() else []
    if not clips:
        print(f"[{engine_label}/{model_name}] No .wav clips in {AUDIO_DIR} — recording 'not run'.")
        return _not_run_row(engine_label, model_name)

    try:
        from faster_whisper import WhisperModel
        from asr.main import get_model_license, _build_initial_prompt
    except ImportError:
        print(f"[{engine_label}/{model_name}] faster-whisper not installed — recording 'not run'.")
        return _not_run_row(engine_label, model_name)

    licence = get_model_license(model_name)
    prompt = _build_initial_prompt()
    model = WhisperModel(model_name, device="cpu", compute_type="int8")

    sentences_map = {r["id"]: r for r in _load_sentences() if r.get("id")}
    results, latencies, mistakes = [], [], []
    wer_total, wer_count = 0.0, 0
    cer_total, cer_count = 0.0, 0

    for clip in clips:
        row_id = clip.stem.split("_")[0]
        ref_row = sentences_map.get(row_id, {})

        t0 = time.perf_counter()
        segments, _ = model.transcribe(str(clip), initial_prompt=prompt)
        transcript = " ".join(s.text for s in segments).strip()
        lat = time.perf_counter() - t0
        latencies.append(lat)

        parsed = _run_parser(transcript)
        exp_intent = None if ref_row.get("expected_intent", "none") in ("none", "") else ref_row.get("expected_intent")
        ref_text = (ref_row.get("transcript") or "").strip()
        if ref_text and transcript != ref_text:
            mistakes.append((ref_text, transcript))

        if ref_text:
            wer_total += _edit_distance(ref_text.lower().split(), transcript.lower().split()) / max(1, len(ref_text.split()))
            wer_count += 1
            cer_total += _edit_distance(list(ref_text.lower()), list(transcript.lower())) / max(1, len(ref_text))
            cer_count += 1

        results.append({
            "expected_intent": exp_intent or "",
            "got_intent": parsed["intent"] or "",
            "expected_amount": ref_row.get("expected_amount", "0"),
            "got_amount": str(parsed.get("amount") or 0),
        })

    if mistakes:
        print(f"\n[{engine_label}/{model_name}] Top 15 transcript mistakes:")
        for m in _top_mistakes(mistakes, 15):
            print(f"  {m}")

    n = len(results)
    speakers = {c.stem.split("_")[1] if len(c.stem.split("_")) > 1 else "unknown" for c in clips}
    return {
        "engine": engine_label,
        "model": model_name,
        "n_clips": n,
        "n_speakers": len(speakers),
        "intent_acc": f"{sum(1 for r in results if (r['expected_intent'] or None) == (r['got_intent'] or None)) / n:.3f}",
        "name_acc": "not measured",
        "amount_acc": f"{_amount_accuracy(results):.3f}",
        "avg_latency_s": f"{statistics.mean(latencies):.3f}",
        "p95_latency_s": f"{sorted(latencies)[min(n - 1, int(0.95 * n))]:.3f}",
        "licence": licence,
        "wer": f"{wer_total / wer_count:.3f}" if wer_count else "n/a",
        "cer": f"{cer_total / cer_count:.3f}" if cer_count else "n/a",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ASR Bake-off")
    parser.add_argument("--mode", choices=["browser", "audio", "all"], default="all")
    parser.add_argument("--model", default=None, help="Override ASR_MODEL env var")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    if args.mode in ("browser", "all"):
        rows.append(run_browser_mode())
    if args.mode in ("audio", "all"):
        rows.append(run_local_asr_mode("small", "local_whisper"))
        env_model = (args.model or os.getenv("ASR_MODEL", "")).strip()
        if env_model and env_model != "small":
            rows.append(run_local_asr_mode(env_model, "local_asr_model"))
        elif not env_model:
            rows.append(_not_run_row("local_asr_model", "ASR_MODEL unset"))

    OUT_PATH.parent.mkdir(exist_ok=True)
    fieldnames = [
        "engine", "model", "n_clips", "n_speakers",
        "intent_acc", "name_acc", "amount_acc",
        "avg_latency_s", "p95_latency_s", "licence", "wer", "cer",
    ]
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== ASR Bake-off -> {OUT_PATH} ===")
    for r in rows:
        print(f"  {r['engine']} ({r['model']}): clips={r['n_clips']} intent={r['intent_acc']} amt={r['amount_acc']} licence={r['licence']}")


if __name__ == "__main__":
    main()
