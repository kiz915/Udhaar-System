"""Lightweight zero-dependency CPU NLP intent classifier (char + word n-grams).

Trains in <50ms at startup on curated shop-domain utterances in
app/engine/lexicon/training_utterances.json + keywords.json, and classifies
natural Tamil script, colloquial Tanglish, and English sentences without
requiring exact keyword matches.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

LEXICON_DIR = Path(__file__).resolve().parent / "lexicon"
TRAIN_PATH = LEXICON_DIR / "training_utterances.json"
KEYWORDS_PATH = LEXICON_DIR / "keywords.json"
JSONL_DATASET_PATH = Path(__file__).resolve().parent.parent.parent / "nlp" / "dataset_udhaar.jsonl"

_JSONL_TO_INTENT = {
    "CREDIT": "credit",
    "PAYMENT": "payment",
    "BALANCE_QUERY": "query",
    "CUSTOMER_QUERY": "query",
    "REMINDER": "remind",
}


def _mask_entities(text: str) -> str:
    """Normalize digits and strip punctuation so the classifier focuses on phrasing."""
    s = text.lower().strip()
    s = re.sub(r"[₹?!.,;:\"'()\[\]]+", " ", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", " <num> ", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_ngrams(text: str) -> list[str]:
    """Extract word 1-3 grams, skip-bigrams, and char 2-6 grams for high capacity."""
    norm = _mask_entities(text)
    if not norm:
        return []
    words = norm.split()
    feats: list[str] = []
    # Word unigrams, bigrams, trigrams, and 1-skip bigrams
    for i, w in enumerate(words):
        feats.append(f"w:{w}")
        if i + 1 < len(words):
            feats.append(f"w2:{w}_{words[i + 1]}")
        if i + 2 < len(words):
            feats.append(f"w3:{w}_{words[i + 1]}_{words[i + 2]}")
            feats.append(f"ws:{w}_{words[i + 2]}")
    # Character 3-5 grams (captures Tamil morphology & ASR spelling drift without 2-char noise)
    padded = f"^{norm}$"
    for n in (3, 4, 5):
        if len(padded) >= n:
            for i in range(len(padded) - n + 1):
                feats.append(f"c{n}:{padded[i : i + n]}")
    return feats


class NgramIntentClassifier:
    """IDF-weighted Multinomial Naive Bayes on char 3-5 grams + word 1-2 grams."""

    def __init__(self) -> None:
        self.classes: list[str] = []
        self.class_log_prior: dict[str, float] = {}
        self.feat_log_prob: dict[str, dict[str, float]] = {}
        self.default_log_prob: dict[str, float] = {}
        self.idf: dict[str, float] = {}
        self.vocab: set[str] = set()
        self.n_samples: int = 0

    def fit(self, samples: list[tuple[str, str]]) -> None:
        self.n_samples = len(samples)
        class_counts: Counter[str] = Counter()
        doc_freq: Counter[str] = Counter()
        sample_grams: list[tuple[str, list[str]]] = []

        for text, label in samples:
            class_counts[label] += 1
            grams = list(set(_extract_ngrams(text)))
            sample_grams.append((label, grams))
            for g in grams:
                doc_freq[g] += 1
                self.vocab.add(g)

        # Smooth IDF so high-signal intent phrases outweigh common fillers
        self.idf = {
            g: 1.0 + math.log((1.0 + self.n_samples) / (1.0 + df))
            for g, df in doc_freq.items()
        }

        feat_weights: dict[str, dict[str, float]] = {c: {} for c in class_counts}
        total_weights: Counter[str] = Counter()

        for label, grams in sample_grams:
            for g in grams:
                # Higher weights for word trigrams/bigrams/skip-grams than char n-grams
                if g.startswith("w3:") or g.startswith("ws:"):
                    w_mult = 2.5
                elif g.startswith("w2:"):
                    w_mult = 2.2
                elif g.startswith("w:"):
                    w_mult = 1.6
                else:
                    w_mult = 0.65
                wt = self.idf[g] * w_mult
                feat_weights[label][g] = feat_weights[label].get(g, 0.0) + wt
                total_weights[label] += wt

        self.classes = sorted(class_counts.keys())
        vocab_size = max(1, len(self.vocab))
        alpha = 1.0

        for c in self.classes:
            self.class_log_prior[c] = math.log(class_counts[c] / self.n_samples)
            denom = total_weights[c] + alpha * vocab_size
            self.default_log_prob[c] = math.log(alpha / denom)
            self.feat_log_prob[c] = {
                g: math.log((wt + alpha) / denom)
                for g, wt in feat_weights[c].items()
            }

    def predict(self, text: str) -> dict[str, Any]:
        grams = set(_extract_ngrams(text))
        if not grams or not self.classes:
            return {"intent": None, "confidence": 0.0, "probs": {}}

        log_scores: dict[str, float] = {}
        for c in self.classes:
            score = self.class_log_prior[c]
            probs_c = self.feat_log_prob[c]
            default_lp = self.default_log_prob[c]
            for g in grams:
                if g in self.vocab:
                    score += probs_c.get(g, default_lp)
            log_scores[c] = score

        max_ls = max(log_scores.values())
        exp_scores = {c: math.exp(s - max_ls) for c, s in log_scores.items()}
        total_exp = sum(exp_scores.values()) or 1.0
        probs = {c: round(v / total_exp, 4) for c, v in exp_scores.items()}

        best_intent = max(probs, key=probs.get)  # type: ignore[arg-type]
        return {
            "intent": best_intent,
            "confidence": probs[best_intent],
            "probs": probs,
        }


_CLASSIFIER: NgramIntentClassifier | None = None


def _build_training_samples(corrections: list[dict[str, Any]] | None = None) -> list[tuple[str, str]]:
    samples: list[tuple[str, str]] = []
    if TRAIN_PATH.exists():
        data = json.loads(TRAIN_PATH.read_text(encoding="utf-8"))
        for intent, phrases in data.get("intents", {}).items():
            for p in phrases:
                for _ in range(5):
                    samples.append((p, intent))
                    samples.append((p.replace("name", "").strip(), intent))
    if KEYWORDS_PATH.exists():
        kw = json.loads(KEYWORDS_PATH.read_text(encoding="utf-8"))
        for intent, phrases in kw.get("intents", {}).items():
            for p in phrases:
                samples.append((p, intent))
    if JSONL_DATASET_PATH.exists():
        with JSONL_DATASET_PATH.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    mapped = _JSONL_TO_INTENT.get(str(obj.get("intent", "")).strip())
                    text = str(obj.get("text", "")).strip()
                    if mapped and text:
                        samples.append((text, mapped))
                except Exception:
                    continue
    if corrections:
        for c in corrections:
            utt = (c.get("utterance") or "").strip()
            intent = (c.get("corrected_intent") or "").strip()
            if utt and intent:
                # Weight owner corrections so a single correction updates predictions immediately
                for _ in range(6):
                    samples.append((utt, intent))
    return samples


def reload_classifier(corrections: list[dict[str, Any]] | None = None) -> NgramIntentClassifier:
    """Rebuild and swap the in-memory classifier without restarting the server."""
    global _CLASSIFIER
    if corrections is None:
        try:
            from app import db
            corrections = db.list_intent_corrections()
        except Exception:
            corrections = []
    clf = NgramIntentClassifier()
    clf.fit(_build_training_samples(corrections))
    _CLASSIFIER = clf
    return clf


def get_classifier() -> NgramIntentClassifier:
    global _CLASSIFIER
    if _CLASSIFIER is None:
        return reload_classifier()
    return _CLASSIFIER


def predict_intent(text: str) -> dict[str, Any]:
    """Predict intent and calibrated probability for a natural utterance."""
    return get_classifier().predict(text)
