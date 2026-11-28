"""Safety gate: never save a guess; ask on unclear amount or ambiguous name.

2-turn dialogue: when the gate fires one question, the owner's short reply
fills the missing field.  Sessions are keyed ONLY by the X-Session-Id header
(never by IP).  Sessions expire after SESSION_TTL_SECONDS.
"""

from __future__ import annotations

import time
from typing import Any

from app import db
from app.engine import llm_repair
from app.engine.aliases import match_customer
from app.engine.parser import parse_utterance

HIGH_AMOUNT_THRESHOLD = 2000.0
SESSION_TTL_SECONDS = 60.0

# Module-level session store: {session_id: {"expires": float, "intent": str|None,
#                                            "customer_id": int|None, "amount": float|None,
#                                            "spoken_name": str|None}}
_SESSION: dict[str, dict[str, Any]] = {}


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


def _session_get(session_id: str | None) -> dict[str, Any] | None:
    """Return a live session context, evicting expired sessions."""
    now = time.time()
    expired = [k for k, v in _SESSION.items() if v["expires"] < now]
    for k in expired:
        del _SESSION[k]
    if not session_id or session_id not in _SESSION:
        return None
    ctx = _SESSION[session_id]
    if ctx["expires"] < now:
        del _SESSION[session_id]
        return None
    return ctx


def _session_save(session_id: str | None, data: dict[str, Any]) -> None:
    """Save or update a session context (overwrites TTL)."""
    if not session_id:
        return
    _SESSION[session_id] = {**data, "expires": time.time() + SESSION_TTL_SECONDS}


def _session_clear(session_id: str | None) -> None:
    if session_id and session_id in _SESSION:
        del _SESSION[session_id]


def evaluate_utterance(
    text: str,
    lang: str = "ta",
    session_id: str | None = None,
    *, preview: bool = False,
) -> dict[str, Any]:
    """Run parser + customer matching + safety rules without saving to DB.

    When session_id is provided, a 2-turn dialogue is supported:
    - After the gate fires one question, the owner's short reply fills the
      missing field from the previous turn's context.
    - Sessions expire after SESSION_TTL_SECONDS seconds.
    - Sessions are keyed ONLY by X-Session-Id (never by IP).
    """
    ctx = _SESSION.get(session_id) if session_id else None
    if ctx and ctx["expires"] < time.time():
        ctx = None
    if preview:
        session_id = None  # Candidates may read context but cannot save or clear it.
    parsed = parse_utterance(text)
    intent = parsed["intent"]
    secondary_intent = parsed["secondary_intent"]
    spoken_name = parsed["name"]
    amount = parsed["amount"]
    amount_conf = parsed["amount_confidence"]
    intent_conf = parsed["intent_confidence"]

    from app.engine import promise as promise_mod

    settings = db.get_settings()
    if settings.get("feature_item_notes_history", True) and intent == "history_readback":
        customers = db.list_customers_with_aliases()
        cleaned_cand = text
        for kw in ("last five entries", "last 5 entries", "history readback", "recent entries", "கடைசி ஐந்து பதிவு", "பட்டியல் படி"):
            cleaned_cand = cleaned_cand.replace(kw, "").replace(kw.title(), "")
        cand_name = cleaned_cand.strip() or spoken_name or (text.split()[0] if text.strip() else "")
        m_res = match_customer(cand_name, customers) if cand_name else {"status": "none"}
        if m_res.get("status") == "clear":
            c_obj = m_res["customer"]
            detail = db.get_customer_detail(c_obj["id"])
            entries = [t for t in (detail["transactions"] if detail else []) if not t["is_undone"]][:5]
            summary_en = "; ".join(
                f"{e['type']} Rs {int(e['amount']) if float(e['amount']).is_integer() else e['amount']}"
                + (f" ({e['note']})" if e.get("note") else "")
                for e in entries
            ) or "No entries"
            summary_ta = "; ".join(
                f"{'கடன்' if e['type']=='credit' else 'வரவு'} ₹{int(e['amount']) if float(e['amount']).is_integer() else e['amount']}"
                + (f" ({e['note']})" if e.get("note") else "")
                for e in entries
            ) or "பதிவுகள் இல்லை"
            return {
                "intent": "history_readback",
                "customer_id": c_obj["id"],
                "name": c_obj["name"],
                "spoken_name": spoken_name or cand_name,
                "amount": None,
                "entries": entries,
                "confidence": 0.95,
                "needs_question": False,
                "question_type": None,
                "question": None,
                "candidates": [],
                "secondary_intent": None,
                "caption_ta": f"{c_obj['name']} கடைசி {len(entries)} பதிவுகள்: {summary_ta}",
                "caption_en": f"{c_obj['name']} last {len(entries)} entries: {summary_en}",
                "session_id": session_id,
            }

    if settings.get("feature_voice_cancel_promise", True):
        if intent == "cancel":
            return {
                "intent": "cancel",
                "customer_id": None,
                "name": None,
                "spoken_name": None,
                "amount": None,
                "confidence": 0.95,
                "needs_question": False,
                "question_type": None,
                "question": None,
                "candidates": [],
                "secondary_intent": None,
                "caption_ta": "கடைசி பதிவை ரத்து செய்யவா?",
                "caption_en": "Undo the last entry?",
                "session_id": session_id,
            }
        if promise_mod.has_promise_intent(text):
            p_date, p_err = promise_mod.resolve_promise_date(text)
            customers = db.list_customers_with_aliases()
            # Try matching customer from text
            matched_c = None

            cand_name = spoken_name or text.split()[0] if text.strip() else ""
            if cand_name:
                m_res = match_customer(cand_name, customers)
                if m_res["status"] == "clear":
                    matched_c = m_res["customer"]
            if matched_c and p_date:
                return {
                    "intent": "promise",
                    "customer_id": matched_c["id"],
                    "name": matched_c["name"],
                    "spoken_name": spoken_name or cand_name,
                    "amount": None,
                    "promised_date": p_date,
                    "confidence": 0.9,
                    "needs_question": False,
                    "question_type": None,
                    "question": None,
                    "candidates": [],
                    "secondary_intent": None,
                    "caption_ta": f"{matched_c['name']} — {p_date} அன்று தருவதாக வாக்கு",
                    "caption_en": f"{matched_c['name']} promised to pay on {p_date}",
                    "session_id": session_id,
                }
            if matched_c and p_err in ("unclear_date", "past_date"):
                q_msg = (
                    "Past date cannot be promised. Pick a date:"
                    if p_err == "past_date"
                    else f"When will {matched_c['name']} pay?"
                )
                return {
                    "intent": "promise",
                    "customer_id": matched_c["id"],
                    "name": matched_c["name"],
                    "spoken_name": spoken_name or cand_name,
                    "amount": None,
                    "promised_date": None,
                    "confidence": 0.7,
                    "needs_question": True,
                    "question_type": "promise_date",
                    "question": q_msg,
                    "candidates": [],
                    "secondary_intent": None,
                    "caption_ta": f"{matched_c['name']} எப்போது கொடுப்பார்?",
                    "caption_en": q_msg,
                    "session_id": session_id,
                }

    # --- Optional LLM repair (only when rules + statistical NLP are below threshold) ---
    llm_used = False
    if text.strip() and not parsed.get("amount_choices") and (intent is None or intent_conf < 0.65):
        customers_for_llm = db.list_customers_with_aliases()
        repaired = llm_repair.repair_utterance(
            transcript=text,
            customer_names=[c["name"] for c in customers_for_llm],
        )
        if repaired:
            intent = repaired["intent"]
            intent_conf = repaired["confidence"]
            if repaired.get("name"):
                spoken_name = repaired["name"]
            if repaired.get("amount") is not None:
                amount = repaired["amount"]
                amount_conf = max(amount_conf, 0.8)
            llm_used = True

    # --- 2-turn dialogue: merge missing fields from previous turn ---
    if not preview:
        ctx = _session_get(session_id)
    if ctx:
        if intent is None and ctx.get("intent"):
            intent = ctx["intent"]
            intent_conf = 0.9
        if spoken_name is None and ctx.get("spoken_name"):
            spoken_name = ctx["spoken_name"]
        if amount is None and not parsed.get("amount_choices") and ctx.get("amount") is not None:
            amount = ctx["amount"]
            amount_conf = ctx.get("amount_conf", 0.85)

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
            "session_id": session_id,
        }

    # 2. Unclear intent — save context so owner can reply just "kadan"
    if intent is None or intent_conf < 0.6:
        _session_save(
            session_id,
            {"intent": None, "spoken_name": spoken_name, "amount": amount, "amount_conf": amount_conf},
        )
        lowered_txt = text.lower()
        has_remind_word = any(
            w in lowered_txt
            for w in ("remind", "reminder", "ninaivootu", "whatsapp", "anuppu", "நினைவூட்டு", "ரிமைண்ட்", "அனுப்பு")
        )
        has_pos_bal = False
        if spoken_name:
            m_prior = match_customer(spoken_name, db.list_customers_with_aliases())
            if m_prior["status"] == "clear":
                det = db.get_customer_detail(m_prior["customer"]["id"])
                has_pos_bal = bool(det and det["balance"] > 0)

        if has_remind_word:
            intent_options = ["remind", "payment", "credit", "query"]
        elif has_pos_bal:
            intent_options = ["payment", "credit", "query", "remind"]
        else:
            intent_options = ["credit", "payment", "query", "remind"]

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
            "intent_options": intent_options,
            "candidates": [],
            "secondary_intent": None,
            "caption_ta": "கடனா அல்லது வரவா? (Credit or Payment?)",
            "caption_en": "Unclear action — is this Credit or Payment?",
            "session_id": session_id,
        }

    # 3. Customer matching (for credit, payment, remind, or named query)
    customers = db.list_customers_with_aliases()
    customer_id: int | None = None
    resolved_name = spoken_name
    candidates: list[dict[str, Any]] = []
    match_score = 1.0 if intent == "query" and not spoken_name else 0.0

    if spoken_name:
        match = match_customer(spoken_name, customers)
        if match["status"] == "none" and " " in spoken_name:
            for tok in spoken_name.split():
                if len(tok) >= 3:
                    tok_match = match_customer(tok, customers)
                    if tok_match["status"] in ("clear", "ambiguous"):
                        match = tok_match
                        break
        match_score = match["score"]
        if match["status"] == "clear" and match["customer"]:
            customer_id = match["customer"]["id"]
            resolved_name = match["customer"]["name"]
            candidates = match["candidates"]
        elif match["status"] == "ambiguous":
            candidates = match["candidates"]
            q_text = f"Which {spoken_name}?"
            _session_save(
                session_id,
                {"intent": intent, "spoken_name": spoken_name, "amount": amount, "amount_conf": amount_conf},
            )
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
                "session_id": session_id,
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
                "session_id": session_id,
            }
    elif intent in ("credit", "payment", "remind"):
        _session_save(
            session_id,
            {"intent": intent, "spoken_name": None, "amount": amount, "amount_conf": amount_conf},
        )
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
            "session_id": session_id,
        }

    # 4. Amount validation for credit/payment
    if intent in ("credit", "payment"):
        if parsed.get("amount_choices"):
            options = parsed["amount_choices"]
            labels = " / ".join(f"₹{value:g}" for value in options)
            return {
                "intent": intent, "name": resolved_name, "customer_id": customer_id,
                "amount": None, "confidence": 0, "needs_question": True,
                "question_type": "entry_choice", "candidates": [], "secondary_intent": None,
                "caption_en": f"{resolved_name}: which amount, {labels}?",
                "caption_ta": f"{resolved_name} — எந்தத் தொகை, {labels}?",
                "choices": [{"label": f"₹{value:g}", "text": f"{resolved_name} {value:g} {intent}"} for value in options],
            }
        if amount is None or amount <= 0:
            _session_save(
                session_id,
                {"intent": intent, "spoken_name": spoken_name, "amount": None, "amount_conf": 0.0},
            )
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
                "session_id": session_id,
            }
        if amount_conf < 0.7:
            amt_disp = int(amount) if float(amount).is_integer() else amount
            q_text = f"Did you say {amt_disp}?"
            _session_save(
                session_id,
                {"intent": intent, "spoken_name": spoken_name, "amount": amount, "amount_conf": amount_conf},
            )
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
                "session_id": session_id,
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
                "session_id": session_id,
            }
        if intent == "credit" and customer_id is not None:
            detail = db.get_customer_detail(customer_id)
            limit_val = float(detail.get("credit_limit") or 0.0) if detail else 0.0
            if detail and limit_val > 0 and (detail["balance"] + amount) > limit_val:
                projected = round(detail["balance"] + amount, 2)
                q_text = f"Credit limit alert: {resolved_name} balance will reach Rs {int(projected) if float(projected).is_integer() else projected} (limit Rs {int(limit_val)}). Confirm?"
                return {
                    "intent": intent,
                    "customer_id": customer_id,
                    "name": resolved_name,
                    "spoken_name": spoken_name,
                    "amount": amount,
                    "confidence": round(min(intent_conf, amount_conf, match_score), 2),
                    "needs_question": True,
                    "question_type": "credit_limit",
                    "question": q_text,
                    "candidates": candidates,
                    "secondary_intent": secondary_intent,
                    "caption_ta": f"கடன் வரம்பு எச்சரிக்கை: {resolved_name} மொத்த பாக்கி ₹{int(projected) if float(projected).is_integer() else projected} (வரம்பு ₹{int(limit_val)})",
                    "caption_en": q_text,
                    "session_id": session_id,
                }

        if (
            customer_id is not None
            and settings.get("feature_duplicate_guard", True)
            and db.has_recent_duplicate(
                customer_id,
                intent,
                amount,
                int(settings.get("duplicate_window_sec", 120)),
            )
        ):
            q_text = "Same entry saved just now. Save again?"
            return {
                "intent": intent,
                "customer_id": customer_id,
                "name": resolved_name,
                "spoken_name": spoken_name,
                "amount": amount,
                "confidence": round(min(intent_conf, amount_conf, match_score), 2),
                "needs_question": True,
                "question_type": "duplicate_entry",
                "question": q_text,
                "candidates": candidates,
                "secondary_intent": secondary_intent,
                "caption_ta": "இதே பதிவு சற்று முன் சேமிக்கப்பட்டது. மீண்டும் சேமிக்கவா?",
                "caption_en": q_text,
                "session_id": session_id,
            }

        if customer_id is not None and settings.get("feature_amount_sanity", True):
            detail = db.get_customer_detail(customer_id)
            recent_amts = [float(t["amount"]) for t in (detail["transactions"] if detail else []) if not t["is_undone"]]
            if len(recent_amts) >= 3:
                import statistics

                med = statistics.median(recent_amts)
                mult = int(settings.get("amount_sanity_multiplier", 8))
                amt_str = str(int(amount)) if float(amount).is_integer() else str(amount)

                def _one_digit_edit(a: str, b: str) -> bool:
                    if abs(len(a) - len(b)) != 1:
                        return False
                    longer, shorter = (a, b) if len(a) > len(b) else (b, a)
                    return any(longer[:i] + longer[i + 1 :] == shorter for i in range(len(longer)))

                is_outlier = med > 0 and amount > (mult * med)
                is_digit_typo = any(
                    _one_digit_edit(amt_str, str(int(r)) if float(r).is_integer() else str(r))
                    for r in recent_amts[:10]
                )
                if is_outlier or is_digit_typo:
                    q_text = f"Rs {amt_str}, is that right?"
                    return {
                        "intent": intent,
                        "customer_id": customer_id,
                        "name": resolved_name,
                        "spoken_name": spoken_name,
                        "amount": amount,
                        "confidence": round(min(intent_conf, amount_conf, match_score), 2),
                        "needs_question": True,
                        "question_type": "amount_sanity",
                        "question": q_text,
                        "candidates": candidates,
                        "secondary_intent": secondary_intent,
                        "caption_ta": f"₹{amt_str} — இது சரியான தொகையா?",
                        "caption_en": q_text,
                        "session_id": session_id,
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

    # Successful resolution — clear session context
    _session_clear(session_id)

    return {
        "intent": intent,
        "customer_id": customer_id,
        "name": resolved_name,
        "spoken_name": spoken_name,
        "amount": amount,
        "note": parsed.get("note", "") if settings.get("feature_item_notes_history", True) else "",
        "confidence": overall_conf,
        "needs_question": needs_question,
        "question_type": question_type,
        "question": question,
        "candidates": candidates,
        "secondary_intent": secondary_intent,
        "caption_ta": cap_ta,
        "caption_en": cap_en,
        "nlp_backend": parsed.get("nlp_backend", "rules"),
        "session_id": session_id,
    }
