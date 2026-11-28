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
OUT_PATH = ROOT / "docs" / "asr_bakeoff.csv"


def _load_sentences(prompts: str = "sentences") -> list[dict[str, str]]:
    with (TESTS_DIR / f"{prompts}.csv").open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("transcript", "").strip()]


def _run_parser(transcript: str) -> dict:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from app.engine.parser import parse_utterance
    return parse_utterance(transcript)


def _amount_accuracy(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return sum(
        abs(float(r.get("got_amount") or 0) - float(r.get("expected_amount") or 0)) < 0.01
        for r in rows
    ) / len(rows)


def _name_accuracy(rows: list[dict]) -> float:
    from app.engine.aliases import phonetic_norm
    return sum(phonetic_norm(r["expected_name"]) == phonetic_norm(r["got_name"]) for r in rows) / len(rows)



def _top_mistakes(pairs: list[tuple[str, str]], n: int = 15) -> list[str]:
    counter: Counter = Counter(pairs)
    return [f"{ref!r} -> {got!r} (x{cnt})" for (ref, got), cnt in counter.most_common(n)]


def _not_run_row(engine: str, model: str) -> dict[str, object]:
    return {
        "engine": engine,
        "model": model,
        "n_clips": "not run",
        "n_speakers": "not run",
        "noisy_clips": "not run",
        "intent_acc": "not run",
        "name_acc": "not run",
        "amount_acc": "not run",
        "avg_latency_s": "not run",
        "p95_latency_s": "not run",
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


def run_browser_mode(prompts: str = "sentences") -> dict[str, object]:
    if not BROWSER_CSV.exists():
        print(f"[browser] {BROWSER_CSV} not found — recording 'not run'. Use /bench to collect browser transcripts.")
        return _not_run_row("browser", "Web Speech API")

    with BROWSER_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return _not_run_row("browser", "Web Speech API")

    sentences = {r.get("id", ""): r for r in _load_sentences(prompts)}
    results, latencies, mistakes = [], [], []
    wer_total, wer_count = 0.0, 0
    cer_total, cer_count = 0.0, 0

    for row in rows:
        ref_row = sentences.get(row.get("id", ""), {})
        transcript = row.get("transcript", "").strip()
        if not ref_row:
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
            "speaker": row.get("speaker") or "unknown",
            "expected_name": ref_row.get("expected_name") or "",
            "got_name": parsed.get("name") or "",
            "expected_amount": ref_row.get("expected_amount", "0"),
            "got_amount": str(parsed.get("amount") or 0),
        })

    if not results:
        return _not_run_row("browser", "Web Speech API")

    if mistakes:
        print("\n[browser] Top 15 transcript mistakes:")
        for m in _top_mistakes(mistakes, 15):
            print(f"  {m}")

    n = len(results)
    noisy_count = "not measured"  # Browser capture does not label recording conditions.
    return {
        "engine": "browser",
        "model": "Web Speech API",
        "n_clips": n,
        "n_speakers": len({r["speaker"] for r in results}),
        "noisy_clips": noisy_count,
        "intent_acc": f"{sum(1 for r in results if (r['expected_intent'] or None) == (r['got_intent'] or None)) / n:.3f}",
        "name_acc": f"{_name_accuracy(results):.3f}",
        "amount_acc": f"{_amount_accuracy(results):.3f}",
        "avg_latency_s": f"{statistics.mean(latencies):.3f}",
        "p95_latency_s": f"{sorted(latencies)[min(n - 1, int(0.95 * n))]:.3f}",
    }


def run_local_asr_mode(model_name: str, engine_label: str, prompts: str = "sentences") -> dict[str, object]:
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

    sentences_map = {r["id"]: r for r in _load_sentences(prompts) if r.get("id")}
    results, latencies, mistakes = [], [], []
    wer_total, wer_count = 0.0, 0
    cer_total, cer_count = 0.0, 0

    for clip in clips:
        row_id = clip.stem.split("_")[0]
        ref_row = sentences_map.get(row_id, {})

        if not ref_row:
            continue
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
            "clip": clip,
            "expected_name": ref_row.get("expected_name") or "",
            "got_name": parsed.get("name") or "",
            "expected_amount": ref_row.get("expected_amount", "0"),
            "got_amount": str(parsed.get("amount") or 0),
        })

    if mistakes:
        print(f"\n[{engine_label}/{model_name}] Top 15 transcript mistakes:")
        for m in _top_mistakes(mistakes, 15):
            print(f"  {m}")

    n = len(results)
    if not n:
        return _not_run_row(engine_label, model_name)
    clips = [r["clip"] for r in results]
    speakers = {c.stem.split("_")[1] if len(c.stem.split("_")) > 1 else "unknown" for c in clips}
    noisy_count = sum(1 for c in clips if len(c.stem.split("_")) > 2 and "noise" in c.stem.split("_")[2].lower())
    return {
        "engine": engine_label,
        "model": model_name,
        "n_clips": n,
        "n_speakers": len(speakers),
        "noisy_clips": noisy_count,
        "intent_acc": f"{sum(1 for r in results if (r['expected_intent'] or None) == (r['got_intent'] or None)) / n:.3f}",
        "name_acc": f"{_name_accuracy(results):.3f}",
        "amount_acc": f"{_amount_accuracy(results):.3f}",
        "avg_latency_s": f"{statistics.mean(latencies):.3f}",
        "p95_latency_s": f"{sorted(latencies)[min(n - 1, int(0.95 * n))]:.3f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ASR Bake-off")
    parser.add_argument("--mode", choices=["browser", "audio", "all"], default="all")
    parser.add_argument("--model", default=None, help="Override ASR_MODEL env var")
    parser.add_argument("--prompts", choices=["sentences", "heldout"], default="sentences")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    if args.mode in ("browser", "all"):
        rows.append(run_browser_mode(args.prompts))
    if args.mode in ("audio", "all"):
        rows.append(run_local_asr_mode("small", "local_whisper", args.prompts))
        env_model = (args.model or os.getenv("ASR_MODEL", "")).strip()
        if env_model and env_model != "small":
            rows.append(run_local_asr_mode(env_model, "local_asr_model", args.prompts))
        elif not env_model:
            rows.append(_not_run_row("local_asr_model", "ASR_MODEL unset"))

    output = OUT_PATH if args.prompts == "sentences" else OUT_PATH.with_name("asr_bakeoff_heldout.csv")
    output.parent.mkdir(exist_ok=True)
    fieldnames = [
        "engine", "model", "n_clips", "n_speakers", "noisy_clips",
        "intent_acc", "name_acc", "amount_acc",
        "avg_latency_s", "p95_latency_s",
    ]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== ASR Bake-off -> {output} ===")
    for r in rows:
        print(f"  {r['engine']} ({r['model']}): clips={r['n_clips']} noisy={r['noisy_clips']} intent={r['intent_acc']} amt={r['amount_acc']}")
    if all(r["n_clips"] == "not run" for r in rows):
        print("N-best reranking comparison: not run (0 clips / 0 browser transcripts)")


if __name__ == "__main__":
    main()
