"""Generate a large, diverse Tamil/Tanglish/English dataset for IndicBERT v2 fine-tuning.

Writes nlp/dataset_udhaar.jsonl across all 6 intents:
  CREDIT, PAYMENT, BALANCE_QUERY, REMINDER, CUSTOMER_QUERY, OTHER
Strictly verifies zero overlap with app/tests/sentences.csv and app/tests/heldout.csv.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = Path(__file__).resolve().parent / "dataset_udhaar.jsonl"

NAMES_TA = ["அருண்", "ரமேஷ்", "பாஸ்கர்", "கவிதா", "சுரேஷ்", "ராஜா", "அனிதா", "தீபா", "மணி", "பிரியா", "விஜய்", "மீனா", "சந்தியா", "கணேஷ்", "விக்னேஷ்", "தினேஷ்"]
NAMES_EN = ["Arun", "Ramesh", "Baskar", "Kavitha", "Suresh", "Raja", "Anitha", "Deepa", "Mani", "Priya", "Kavin", "Vignesh", "Meena", "Ganesh", "Vijay", "Sandhya", "Dinesh", "Harish"]
AMOUNTS = ["25", "50", "75", "100", "120", "150", "200", "250", "300", "450", "500", "750", "1,250", "2,500", "நூறு", "இருநூறு", "ஐநூறு", "ஆயிரம்", "ஒரு லட்ச"]
ITEMS = ["பால்", "அரிசி", "சர்க்கரை", "பிரட்", "எண்ணெய்", "டீ", "பிஸ்கட்", "milk", "rice", "sugar", "bread", "oil", "groceries", "tea", "flour"]

TEMPLATES = {
    "CREDIT": [
        "{n_ta}க்கு {amt} ரூபாய் கடன் எழுதுங்க",
        "{n_ta} கணக்குல {amt} சேர்த்துக்கோ",
        "{n_ta} {item} {amt} கடன் போடு",
        "{n_ta} அப்புறம் தரேன்னு சொன்னார் {amt}",
        "{n_ta} நாளைக்கு தரேன்னு சொன்னாங்க {amt}",
        "{n_ta} வாங்கிட்டு போனார் {amt} ரூபாய்",
        "{n_ta} பில் போடு {amt}",
        "{n_ta} பாக்கி எழுதி வை {amt}",
        "{n_en}-ku {amt} kadan podu",
        "{n_en} account la {amt} add pannu",
        "{n_en} took {item} {amt} on credit",
        "put {amt} in {n_en} account",
        "write {amt} udhaar for {n_en}",
        "{n_en}-oda kanakku la {amt} serthu",
        "{n_en} will pay {amt} tomorrow",
        "charge {amt} to {n_en} for {item}",
    ],
    "PAYMENT": [
        "{n_ta} {amt} ரூபாய் கொடுத்துட்டான்",
        "{n_ta} {amt} ரூபாய் வரவு வச்சுக்கோ",
        "{n_ta} {amt} ரூபா தந்துட்டா",
        "{n_ta} பணம் கொடுத்தார் {amt}",
        "{n_ta} ஜிபே பண்ணிட்டார் {amt}",
        "{n_ta} கேஷ் கொடுத்தாங்க {amt}",
        "{n_ta} கடன் அடைச்சிட்டார் {amt}",
        "{n_ta} பைசா கொடுத்துட்டாங்க {amt}",
        "{n_en} {amt} kuduthaa",
        "{n_en} settled {amt} today",
        "received {amt} cash from {n_en}",
        "{n_en} gpay pannitaar {amt}",
        "{n_en} phonepe pannitaa {amt}",
        "{n_en} upi la anupitaar {amt}",
        "{n_en} cleared {amt} balance",
        "collected {amt} from {n_en}",
    ],
    "BALANCE_QUERY": [
        "{n_ta} கணக்கு என்ன",
        "{n_ta} எவ்வளவு தரணும்",
        "{n_ta} பாக்கி எவ்வளவு",
        "{n_ta} நிலுவை எவ்வளவு",
        "{n_ta} கணக்கு என்ன ஆச்சு",
        "மொத்த பாக்கி எவ்வளவு",
        "யார் யார் கொடுக்கணும்",
        "எவ்வளவு வரவேண்டியது இருக்கு",
        "{n_en} evlo baaki",
        "{n_en} kanakku paaru",
        "how much does {n_en} owe",
        "what is {n_en} balance",
        "check {n_en} balance",
        "show all pending balances",
        "who has not paid yet",
        "overdue list kaattu",
    ],
    "REMINDER": [
        "{n_ta}க்கு நினைவூட்டல் அனுப்பு",
        "{n_ta}க்கு வாட்ஸ்அப்ல போடு",
        "{n_ta}க்கு மெசேஜ் அனுப்பு",
        "{n_ta}க்கு ஞாபகப்படுத்து",
        "{n_ta}க்கு பணம் கேளு மெசேஜ் அனுப்பு",
        "send reminder to {n_en}",
        "{n_en}-ku whatsapp reminder podu",
        "ping {n_en} for payment",
        "remind {n_en} about balance",
        "notify {n_en} on whatsapp",
        "{n_en} ku message anuppu",
        "follow up with {n_en}",
    ],
    "CUSTOMER_QUERY": [
        "{n_ta} போன் நம்பர் என்ன",
        "{n_ta} விவரம் காட்டு",
        "{n_ta} மொபைல் நம்பர் சொல்லு",
        "புதிய வாடிக்கையாளர் சேர்க்கணும்",
        "வாடிக்கையாளர் பட்டியல் காட்டு",
        "show {n_en} customer details",
        "find customer phone for {n_en}",
        "check customer profile for {n_en}",
        "add new customer {n_en}",
        "what is {n_en} phone number",
    ],
    "OTHER": [
        "வணக்கம் எப்படி இருக்கீங்க",
        "இன்று கடை எப்போ திறக்கும்",
        "நல்லா இருக்கேன் நன்றி",
        "மழை பெய்யுதா இன்னைக்கு",
        "டீ சாப்பிட்டீங்களா",
        "கடை எத்தனை மணிக்கு மூடுவீங்க",
        "hello good morning",
        "what is the weather today",
        "open the door please",
        "how are you doing today",
        "thank you very much",
        "see you tomorrow morning",
    ],
}


def _load_forbidden_texts() -> set[str]:
    forbidden: set[str] = set()
    for fname in ("app/tests/sentences.csv", "app/tests/heldout.csv"):
        p = ROOT / fname
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    t = (row.get("transcript") or "").strip().lower()
                    if t:
                        forbidden.add(t)
    return forbidden


def main() -> None:
    rng = random.Random(42)
    forbidden = _load_forbidden_texts()
    seen: set[str] = set()
    rows: list[dict[str, str]] = []

    target_per_intent = 450  # ~2,400+ total balanced examples
    for intent, tmpls in TEMPLATES.items():
        count = 0
        attempts = 0
        while count < target_per_intent and attempts < 8000:
            attempts += 1
            t = rng.choice(tmpls).format(
                n_ta=rng.choice(NAMES_TA),
                n_en=rng.choice(NAMES_EN),
                amt=rng.choice(AMOUNTS),
                item=rng.choice(ITEMS),
            )
            key = t.strip().lower()
            if key in seen or key in forbidden:
                continue
            seen.add(key)
            rows.append({"text": t.strip(), "intent": intent})
            count += 1

    rng.shuffle(rows)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Generated {len(rows)} examples -> {OUT_PATH}")


if __name__ == "__main__":
    main()
