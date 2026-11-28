"""Safety gate: never save a guess; ask on unclear amount or ambiguous name."""

from __future__ import annotations

from typing import Any

from app import db
from app.engine.aliases import match_customer
from app.engine.parser import parse_utterance

HIGH_AMOUNT_THRESHOLD = 2000.0


def _bilingual_captions(
    intent: str | None,
    name: str | None,
    amount: float | None,
    question: str | None = None,
) -> tuple[str, str]:
    """Generate Tamil primary text and English caption for every result."""
    amt_str = (
        str(int(amount)) if amount is not None and float(amount).is_integer() else f"{amount:.2f}"
    ) if amount is not None else "?"
    disp_name = name or "வாடிக்கையாளர்"
    disp_name_en = name or "Customer"

    if question:
        return question, question

    if intent == "credit":
        return (
            f"{disp_name} — ₹{amt_str} கடன்",
            f"{disp_name_en}, Rs {amt_str}, Credit",
        )
    if intent == "payment":
        return (
            f"{disp_name} — ₹{amt_str} வரவு (செலுத்தப்பட்டது)",
            f"{disp_name_en}, Rs {amt_str}, Payment",
        )
    if intent == "query":
        if name:
            return (
                f"{disp_name} பாக்கி விவரம்",
                f"Balance query for {disp_name_en}",
            )
        return ("மொத்த பாக்கி பட்டியல்", "All pending balances")
    if intent == "remind":
        return (
            f"{disp_name} — நினைவூட்டல் தயார்",
            f"Reminder ready for {disp_name_en}",
        )
    return ("புரியவில்லை, மீண்டும் சொல்லவும்", "Couldn't understand, please try again")


def evaluate_utterance(text: str, lang: str = "ta") -> dict[str, Any]:
    """Run parser + customer matching + safety rules without saving to DB."""
    parsed = parse_utterance(text)
    intent = parsed["intent"]
    secondary_intent = parsed["secondary_intent"]
    spoken_name = parsed["name"]
    amount = parsed["amount"]
    amount_conf = parsed["amount_confidence"]
    intent_conf = parsed["intent_confidence"]

    # 1. Silence or unintelligible speech
    if not text.strip() or (intent is None and spoken_name is None and amount is None):
        return {
            "intent": None,
            "customer_id": None,
            "name": None,
            "spoken_name": None,
            "amount": None,
            "confidence": 0.0,
            "needs_question": True,
            "question_type": "retry",
            "question": "Couldn't hear, please try again"
            if lang == "en"
            else "சரியாக கேட்கவில்லை, மீண்டும் சொல்லவும்",
            "candidates": [],
            "secondary_intent": None,
            "caption_ta": "சரியாக கேட்கவில்லை, மீண்டும் சொல்லவும்",
            "caption_en": "Couldn't hear, please try again",
        }

    # 2. Unclear intent
    if intent is None or intent_conf < 0.6:
        return {
            "intent": None,
            "customer_id": None,
            "name": spoken_name,
            "spoken_name": spoken_name,
            "amount": amount,
            "confidence": 0.3,
            "needs_question": True,
            "question_type": "intent",
            "question": "Is this a credit or a payment?",
            "candidates": [],
            "secondary_intent": None,
            "caption_ta": "கடனா அல்லது வரவா? (Credit or Payment?)",
            "caption_en": "Unclear action — is this Credit or Payment?",
        }

    # 3. Customer matching (for credit, payment, remind, or named query)
    customers = db.list_customers_with_aliases()
    customer_id: int | None = None
    resolved_name = spoken_name
    candidates: list[dict[str, Any]] = []
    match_score = 1.0 if intent == "query" and not spoken_name else 0.0

    if spoken_name:
        match = match_customer(spoken_name, customers)
        match_score = match["score"]
        if match["status"] == "clear" and match["customer"]:
            customer_id = match["customer"]["id"]
            resolved_name = match["customer"]["name"]
            candidates = match["candidates"]
        elif match["status"] == "ambiguous":
            candidates = match["candidates"]
            q_text = f"Which {spoken_name}?"
            return {
                "intent": intent,
                "customer_id": None,
                "name": spoken_name,
                "spoken_name": spoken_name,
                "amount": amount,
                "confidence": round(min(intent_conf, match_score), 2),
                "needs_question": True,
                "question_type": "ambiguous_name",
                "question": q_text,
                "candidates": candidates,
                "secondary_intent": secondary_intent,
                "caption_ta": f"எந்த {spoken_name}? தேர்வு செய்யவும்",
                "caption_en": q_text,
            }
        else:
            # Unknown customer -> ask to add new or pick existing
            q_text = f"Add new customer '{spoken_name}'?"
            return {
                "intent": intent,
                "customer_id": None,
                "name": spoken_name,
                "spoken_name": spoken_name,
                "amount": amount,
                "confidence": 0.45,
                "needs_question": True,
                "question_type": "new_customer",
                "question": q_text,
                "candidates": match["candidates"],
                "secondary_intent": secondary_intent,
                "caption_ta": f"புதிய வாடிக்கையாளர் '{spoken_name}' சேர்க்கவா?",
                "caption_en": q_text,
            }
    elif intent in ("credit", "payment", "remind"):
        return {
            "intent": intent,
            "customer_id": None,
            "name": None,
            "spoken_name": None,
            "amount": amount,
            "confidence": 0.35,
            "needs_question": True,
            "question_type": "missing_name",
            "question": "Which customer is this for?",
            "candidates": customers[:5],
            "secondary_intent": secondary_intent,
            "caption_ta": "எந்த வாடிக்கையாளர்?",
            "caption_en": "Which customer is this for?",
        }

    # 4. Amount validation for credit/payment
    if intent in ("credit", "payment"):
        if amount is None or amount <= 0:
            return {
                "intent": intent,
                "customer_id": customer_id,
                "name": resolved_name,
                "spoken_name": spoken_name,
                "amount": None,
                "confidence": 0.4,
                "needs_question": True,
                "question_type": "missing_amount",
                "question": "How much is the amount?",
                "candidates": candidates,
                "secondary_intent": secondary_intent,
                "caption_ta": f"{resolved_name} — எவ்வளவு ரூபாய்?",
                "caption_en": f"How much for {resolved_name}?",
            }
        if amount_conf < 0.7:
            amt_disp = int(amount) if float(amount).is_integer() else amount
            q_text = f"Did you say {amt_disp}?"
            return {
                "intent": intent,
                "customer_id": customer_id,
                "name": resolved_name,
                "spoken_name": spoken_name,
                "amount": amount,
                "confidence": round(amount_conf, 2),
                "needs_question": True,
                "question_type": "confirm_amount",
                "question": q_text,
                "candidates": candidates,
                "secondary_intent": secondary_intent,
                "caption_ta": f"₹{amt_disp} சரியா?",
                "caption_en": q_text,
            }
        if amount > HIGH_AMOUNT_THRESHOLD:
            amt_disp = int(amount) if float(amount).is_integer() else amount
            q_text = f"Confirm large entry: Rs {amt_disp} for {resolved_name}?"
            return {
                "intent": intent,
                "customer_id": customer_id,
                "name": resolved_name,
                "spoken_name": spoken_name,
                "amount": amount,
                "confidence": round(min(intent_conf, amount_conf, match_score), 2),
                "needs_question": True,
                "question_type": "high_amount",
                "question": q_text,
                "candidates": candidates,
                "secondary_intent": secondary_intent,
                "caption_ta": f"பெரிய தொகை ₹{amt_disp} — உறுதிப்படுத்தவும்",
                "caption_en": q_text,
            }

    # 5. Two intents in one sentence -> handle first, ask about second
    overall_conf = round(
        min(intent_conf, amount_conf if intent in ("credit", "payment") else 1.0, match_score or 1.0),
        2,
    )
    cap_ta, cap_en = _bilingual_captions(intent, resolved_name, amount)
    question = None
    needs_question = False
    question_type = None
    if secondary_intent:
        question = f"Also run '{secondary_intent}' after this?"
        question_type = "secondary_intent"

    return {
        "intent": intent,
        "customer_id": customer_id,
        "name": resolved_name,
        "spoken_name": spoken_name,
        "amount": amount,
        "confidence": overall_conf,
        "needs_question": needs_question,
        "question_type": question_type,
        "question": question,
        "candidates": candidates,
        "secondary_intent": secondary_intent,
        "caption_ta": cap_ta,
        "caption_en": cap_en,
    }
