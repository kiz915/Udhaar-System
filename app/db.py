"""SQLite persistence for Udhaar Voice: customers, transactions, aliases, settings."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator


def get_db_path() -> Path:
    """Resolve the SQLite database path from DB_PATH env or local fallback."""
    env_path = os.getenv("DB_PATH")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent.parent / "data" / "udhaar.db"


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row_factory and foreign keys enabled."""
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if missing and seed initial settings and demo customers."""
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                phone TEXT,
                credit_limit REAL NOT NULL DEFAULT 0.0,
                is_demo INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
                type TEXT NOT NULL CHECK (type IN ('credit', 'payment')),
                amount REAL NOT NULL CHECK (amount > 0),
                raw_text TEXT DEFAULT '',
                idempotency_key TEXT,
                is_undone INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS aliases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
                alias TEXT NOT NULL,
                source_heard TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(customer_id, alias)
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS intent_corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                utterance TEXT NOT NULL,
                corrected_intent TEXT NOT NULL CHECK (corrected_intent IN ('credit', 'payment', 'query', 'remind')),
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pin_sessions (
                digest TEXT PRIMARY KEY, expires_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS failure_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                transcript TEXT NOT NULL,
                engine TEXT NOT NULL,
                predicted_intent TEXT,
                predicted_name TEXT,
                predicted_amount REAL,
                final_intent TEXT,
                final_name TEXT,
                final_amount REAL,
                reason TEXT NOT NULL
            );
            """
        )

        default_settings = {
            "shop_name": "Kaveri Stores (Demo)",
            "upi_id": "kaveristores@upi",
            "overdue_days": "7",
            "default_lang": os.getenv("DEFAULT_LANG", "ta"),
        }
        for key, value in default_settings.items():
            conn.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                (key, value),
            )

        # Safe migration: add source_heard column if it does not exist yet
        cols = {r[1] for r in conn.execute("PRAGMA table_info(aliases)").fetchall()}
        if "source_heard" not in cols:
            conn.execute("ALTER TABLE aliases ADD COLUMN source_heard TEXT")

        # Safe migration: add credit_limit column on customers
        cust_cols = {r[1] for r in conn.execute("PRAGMA table_info(customers)").fetchall()}
        if "credit_limit" not in cust_cols:
            conn.execute("ALTER TABLE customers ADD COLUMN credit_limit REAL NOT NULL DEFAULT 0.0")
        if "promised_date" not in cust_cols:
            conn.execute("ALTER TABLE customers ADD COLUMN promised_date TEXT")
        if "reminder_language" not in cust_cols:
            conn.execute("ALTER TABLE customers ADD COLUMN reminder_language TEXT")
        if "snooze_until" not in cust_cols:
            conn.execute("ALTER TABLE customers ADD COLUMN snooze_until TEXT")
        if "do_not_remind" not in cust_cols:
            conn.execute("ALTER TABLE customers ADD COLUMN do_not_remind INTEGER NOT NULL DEFAULT 0")

        # Safe migration: add idempotency_key column + unique partial index on transactions
        tx_cols = {r[1] for r in conn.execute("PRAGMA table_info(transactions)").fetchall()}
        if "idempotency_key" not in tx_cols:
            conn.execute("ALTER TABLE transactions ADD COLUMN idempotency_key TEXT")
        if "note" not in tx_cols:
            conn.execute("ALTER TABLE transactions ADD COLUMN note TEXT NOT NULL DEFAULT ''")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_transactions_idempotency "
            "ON transactions(idempotency_key) WHERE idempotency_key IS NOT NULL"
        )

        existing = conn.execute("SELECT COUNT(*) AS c FROM customers").fetchone()["c"]
        if existing == 0:
            _seed_demo_data(conn)


def reset_demo_data() -> list[dict[str, Any]]:
    """Restore the clearly labelled demo customers and their initial balances."""
    with get_conn() as conn:
        conn.execute("DELETE FROM customers WHERE is_demo = 1")
        _seed_demo_data(conn)
    return get_ledger()


def reset_shop_data() -> list[dict[str, Any]]:
    """Wipe all customers, transactions, aliases, and logs for a clean shop start (no demo seed)."""
    with get_conn() as conn:
        conn.execute("DELETE FROM transactions")
        conn.execute("DELETE FROM aliases")
        conn.execute("DELETE FROM customers")
        conn.execute("DELETE FROM intent_corrections")
        conn.execute("DELETE FROM failure_log")
    return get_ledger()


def _seed_demo_data(conn: sqlite3.Connection) -> None:
    """Insert clearly marked demo customers and sample transactions."""
    now = datetime.now(timezone.utc)
    demo_customers = [
        ("Murugan S", "9876543210", 450, 10),
        ("Murugan K", "9876501234", 120, 2),
        ("Selvi", "9840112233", 820, 12),
        ("Karthik", None, 300, 5),
        ("Lakshmi", "9894055667", 0, 1),
    ]
    for name, phone, balance, days_ago in demo_customers:
        created = (now - timedelta(days=days_ago)).isoformat()
        cur = conn.execute(
            "INSERT INTO customers (name, phone, is_demo, created_at) VALUES (?, ?, 1, ?)",
            (name, phone, created),
        )
        cid = cur.lastrowid
        if balance > 0:
            conn.execute(
                """
                INSERT INTO transactions (customer_id, type, amount, raw_text, is_undone, created_at)
                VALUES (?, 'credit', ?, '[DEMO SEED]', 0, ?)
                """,
                (cid, float(balance), created),
            )


def get_settings() -> dict[str, Any]:
    """Return all shop settings with typed defaults."""
    with get_conn() as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
        data = {r["key"]: r["value"] for r in rows}
    return {
        "shop_name": data.get("shop_name", "Kaveri Stores (Demo)"),
        "upi_id": data.get("upi_id", "kaveristores@upi"),
        "overdue_days": int(data.get("overdue_days", "7")),
        "default_lang": data.get("default_lang", "ta"),
        "onboarding_completed": data.get("onboarding_completed", "0") == "1",
        "show_demo_data": data.get("show_demo_data", "0") == "1",
        "feature_onboarding": data.get("feature_onboarding", "1") == "1",
        "feature_voice_cancel_promise": data.get("feature_voice_cancel_promise", "1") == "1",
        "feature_payment_receipt": data.get("feature_payment_receipt", "1") == "1",
        "feature_duplicate_guard": data.get("feature_duplicate_guard", "1") == "1",
        "duplicate_window_sec": int(data.get("duplicate_window_sec", "120")),
        "feature_customer_prefs": data.get("feature_customer_prefs", "1") == "1",
        "feature_collect_priority": data.get("feature_collect_priority", "1") == "1",
        "feature_backup_restore": data.get("feature_backup_restore", "1") == "1",
        "feature_item_notes_history": data.get("feature_item_notes_history", "1") == "1",
        "feature_pin_lock": data.get("feature_pin_lock", "0") == "1",
        "pin_idle_minutes": int(data.get("pin_idle_minutes", "5")),
        "has_pin": bool(data.get("pin_hash")),
        "feature_daily_summary": data.get("feature_daily_summary", "1") == "1",
        "feature_amount_sanity": data.get("feature_amount_sanity", "1") == "1",
        "amount_sanity_multiplier": int(data.get("amount_sanity_multiplier", "8")),
    }


def update_settings(updates: dict[str, Any]) -> dict[str, Any]:
    """Persist provided settings keys and return updated settings."""
    allowed = {
        "shop_name",
        "upi_id",
        "overdue_days",
        "default_lang",
        "onboarding_completed",
        "show_demo_data",
        "feature_onboarding",
        "feature_voice_cancel_promise",
        "feature_payment_receipt",
        "feature_duplicate_guard",
        "duplicate_window_sec",
        "feature_customer_prefs",
        "feature_collect_priority",
        "feature_backup_restore",
        "feature_item_notes_history",
        "feature_pin_lock",
        "pin_idle_minutes",
        "feature_daily_summary",
        "feature_amount_sanity",
        "amount_sanity_multiplier",
    }
    bool_keys = {
        "onboarding_completed",
        "show_demo_data",
        "feature_onboarding",
        "feature_voice_cancel_promise",
        "feature_payment_receipt",
        "feature_duplicate_guard",
        "feature_customer_prefs",
        "feature_collect_priority",
        "feature_backup_restore",
        "feature_item_notes_history",
        "feature_pin_lock",
        "feature_daily_summary",
        "feature_amount_sanity",
    }
    with get_conn() as conn:
        for key, val in updates.items():
            if key in allowed and val is not None:
                store_val = ("1" if val else "0") if (key in bool_keys and isinstance(val, bool)) else str(val)
                conn.execute(
                    """
                    INSERT INTO settings (key, value) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (key, store_val),
                )
    return get_settings()


def _compute_balance_expr() -> str:
    return """
        COALESCE(SUM(
            CASE
                WHEN t.is_undone = 0 AND t.type = 'credit' THEN t.amount
                WHEN t.is_undone = 0 AND t.type = 'payment' THEN -t.amount
                ELSE 0
            END
        ), 0)
    """


def get_ledger() -> list[dict[str, Any]]:
    """Return all customers with balances, overdue status, and last activity."""
    settings = get_settings()
    overdue_days = settings["overdue_days"]
    cutoff = datetime.now(timezone.utc) - timedelta(days=overdue_days)

    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT
                c.id,
                c.name,
                c.phone,
                COALESCE(c.credit_limit, 0.0) AS credit_limit,
                c.promised_date,
                c.reminder_language,
                c.snooze_until,
                COALESCE(c.do_not_remind, 0) AS do_not_remind,
                c.is_demo,
                c.created_at,
                {_compute_balance_expr()} AS balance,
                MAX(CASE WHEN t.is_undone = 0 THEN t.created_at ELSE NULL END) AS last_activity,
                MIN(CASE WHEN t.is_undone = 0 AND t.type = 'credit' THEN t.created_at ELSE NULL END) AS first_credit_at
            FROM customers c
            LEFT JOIN transactions t ON t.customer_id = c.id
            GROUP BY c.id
            """
        ).fetchall()

    from app.engine.promise import ist_today

    today_iso = ist_today().isoformat()
    items: list[dict[str, Any]] = []
    for r in rows:
        balance = round(float(r["balance"]), 2)
        last_act = r["last_activity"] or r["created_at"]
        promised_date = r["promised_date"]
        overdue = False
        if balance > 0 and last_act:
            try:
                last_dt = datetime.fromisoformat(last_act)
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                overdue = last_dt <= cutoff
            except ValueError:
                overdue = False
        promise_due_today = bool(promised_date and balance > 0 and promised_date == today_iso)
        promise_broken = bool(promised_date and balance > 0 and promised_date < today_iso)
        if promised_date and promised_date > today_iso:
            overdue = False
        snooze_until = r["snooze_until"]
        do_not_remind = bool(r["do_not_remind"])
        is_snoozed = bool(snooze_until and snooze_until >= today_iso)
        prefs_on = settings.get("feature_customer_prefs", True)
        remind_hidden = bool(prefs_on and (do_not_remind or is_snoozed))
        remind_eligible = bool(overdue and not remind_hidden)
        items.append(
            {
                "id": r["id"],
                "name": r["name"],
                "phone": r["phone"],
                "credit_limit": float(r["credit_limit"]),
                "promised_date": promised_date,
                "promise_due_today": promise_due_today,
                "promise_broken": promise_broken,
                "reminder_language": r["reminder_language"] or settings.get("default_lang", "ta"),
                "snooze_until": snooze_until,
                "do_not_remind": do_not_remind,
                "is_snoozed": is_snoozed,
                "remind_hidden": remind_hidden,
                "remind_eligible": remind_eligible,
                "is_demo": bool(r["is_demo"]),
                "balance": balance,
                "overdue": overdue,
                "last_activity": last_act,
            }
        )

    # Sort broken promises first, then overdue, then highest balance, then name
    items.sort(key=lambda x: (not x["promise_broken"], not x["overdue"], -x["balance"], x["name"].lower()))
    return items


def get_collect_priority(limit: int = 5) -> list[dict[str, Any]]:
    """Return top N customers by deterministic score: balance * (1 + days_overdue / 30)."""
    from app.engine.promise import ist_today

    today_iso = ist_today().isoformat()
    now_utc = datetime.now(timezone.utc)
    ledger = get_ledger()
    scored: list[dict[str, Any]] = []
    for c in ledger:
        if c["balance"] <= 0:
            continue
        if c.get("do_not_remind") or c.get("is_snoozed"):
            continue
        if c.get("promised_date") and c["promised_date"] > today_iso:
            continue
        days_overdue = 0
        last_act = c.get("last_activity") or ""
        if last_act:
            try:
                last_dt = datetime.fromisoformat(last_act)
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                days_overdue = max(0, (now_utc - last_dt).days)
            except ValueError:
                days_overdue = 0
        score = round(c["balance"] * (1.0 + days_overdue / 30.0), 2)
        amt_str = f"{int(c['balance']):,}" if float(c["balance"]).is_integer() else f"{c['balance']:,.2f}"
        scored.append(
            {
                "id": c["id"],
                "name": c["name"],
                "balance": c["balance"],
                "days_overdue": days_overdue,
                "score": score,
                "last_activity": last_act,
                "explanation_en": f"Rs {amt_str}, {days_overdue} days overdue",
                "explanation_ta": f"₹{amt_str}, {days_overdue} நாட்கள் பாக்கி",
            }
        )

    # Sort by highest score, tie-break by older last_activity (ascending)
    scored.sort(key=lambda x: (-x["score"], x["last_activity"] or "", x["name"].lower()))
    return scored[:limit]


BACKUP_SCHEMA_VERSION = 1


def export_backup() -> dict[str, Any]:
    """Export all SQLite tables as a JSON-serializable dict with schema_version."""
    with get_conn() as conn:
        tables = {}
        for tbl in ("customers", "transactions", "aliases", "settings", "intent_corrections"):
            rows = conn.execute(f"SELECT * FROM {tbl}").fetchall()
            tables[tbl] = [dict(r) for r in rows if tbl != "settings" or r["key"] not in PIN_SETTINGS]
    return {
        "schema_version": BACKUP_SCHEMA_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "tables": tables,
    }


PIN_SETTINGS = {"pin_hash", "pin_fail_count", "pin_locked_until", "feature_pin_lock", "pin_idle_minutes"}


def validate_and_summarize_backup(payload: dict[str, Any]) -> dict[str, int]:
    return restore_backup(payload, preview=True)


def restore_backup(payload: dict[str, Any], *, preview: bool = False) -> dict[str, int]:
    """Exercise the same constraints for preview and restore. Preview rolls back."""
    if payload.get("schema_version") != BACKUP_SCHEMA_VERSION:
        raise ValueError("Unsupported backup version")
    tables = payload.get("tables")
    if not isinstance(tables, dict):
        raise ValueError("Missing tables object")
    required = {
        "customers": ("id", "name", "created_at"),
        "transactions": ("id", "customer_id", "type", "amount", "created_at"),
        "aliases": ("id", "customer_id", "alias", "created_at"),
        "settings": ("key", "value"),
        "intent_corrections": ("id", "utterance", "corrected_intent", "created_at"),
    }
    counts = {}
    with get_conn() as conn:
        for table in reversed(required):
            if table == "settings":
                placeholders = ",".join("?" for _ in PIN_SETTINGS)
                conn.execute(f"DELETE FROM settings WHERE key NOT IN ({placeholders})", tuple(PIN_SETTINGS))
            else:
                conn.execute(f"DELETE FROM {table}")
        for table, fields in required.items():
            rows = tables.get(table, [] if table == "intent_corrections" else None)
            if not isinstance(rows, list):
                raise ValueError(f"Missing or invalid table: {table}")
            columns = [r["name"] for r in conn.execute(f"PRAGMA table_info({table})")]
            counts[table] = 0
            for number, row in enumerate(rows, 1):
                try:
                    if not isinstance(row, dict) or any(row.get(k) in (None, "") for k in fields if k != "value"):
                        raise ValueError("missing required field")
                    if table == "settings" and row["key"] in PIN_SETTINGS:
                        continue
                    for key in ("id", "customer_id"):
                        if key in fields and (type(row[key]) is not int or row[key] <= 0):
                            raise ValueError(f"invalid {key}")
                    for key in ("amount", "credit_limit"):
                        if key in row and (not math.isfinite(float(row[key])) or float(row[key]) < 0):
                            raise ValueError(f"invalid {key}")
                    if "created_at" in fields:
                        datetime.fromisoformat(row["created_at"])
                    if table == "settings" and row["key"] in {"overdue_days", "duplicate_window_sec", "amount_sanity_multiplier"}:
                        int(row["value"])
                    keys = [k for k in columns if k in row]
                    params = ",".join("?" for _ in keys)
                    conn.execute(f"INSERT INTO {table} ({','.join(keys)}) VALUES ({params})", [row[k] for k in keys])
                    counts[table] += 1
                except (KeyError, TypeError, ValueError, OverflowError, sqlite3.Error) as exc:
                    raise ValueError(f"{table} row {number}: {exc}") from exc
        if preview:
            conn.rollback()
    return counts


def pin_session_required(token: str) -> bool:
    """Check the active device lock and renew a valid session's idle deadline."""
    with get_conn() as conn:
        data = dict(conn.execute("SELECT key,value FROM settings WHERE key IN ('feature_pin_lock','pin_hash','pin_idle_minutes')"))
        if data.get("feature_pin_lock") != "1" or not data.get("pin_hash"):
            return False
        now = time.time()
        digest = hashlib.sha256(token.encode()).hexdigest()
        return not conn.execute(
            "UPDATE pin_sessions SET expires_at=? WHERE digest=? AND expires_at>?",
            (now + int(data.get("pin_idle_minutes", 5)) * 60, digest, now),
        ).rowcount


def _hash_pin(pin: str, salt_hex: str | None = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, 100_000)
    return f"{salt.hex()}:{digest.hex()}"


def set_pin(pin: str) -> dict[str, Any]:
    """Validate 4-digit PIN, store salted PBKDF2-HMAC hash, and enable PIN lock."""
    if not re.fullmatch(r"\d{4}", pin or ""):
        raise ValueError("PIN must be exactly 4 digits")
    hashed = _hash_pin(pin)
    with get_conn() as conn:
        conn.execute("DELETE FROM pin_sessions")
        for k, v in (("pin_hash", hashed), ("feature_pin_lock", "1"), ("pin_fail_count", "0"), ("pin_locked_until", "0")):
            conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (k, v),
            )
    return {"enabled": True, "has_pin": True}


def verify_pin(pin: str, now_ts: float | None = None, *, session_token: str | None = None) -> dict[str, Any]:
    """Verify 4-digit PIN with growing delay on wrong attempts."""
    import time as _time

    now = now_ts if now_ts is not None else _time.time()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        rows = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM settings WHERE key IN ('pin_hash', 'pin_fail_count', 'pin_locked_until', 'pin_idle_minutes')").fetchall()}
        locked_until = float(rows.get("pin_locked_until", "0") or "0")
        if locked_until > now:
            return {"verified": False, "retry_after_sec": int(locked_until - now) + 1, "locked": True}

        stored = rows.get("pin_hash", "")
        if ":" not in stored:
            return {"verified": True, "retry_after_sec": 0, "locked": False}
        salt_hex, expected_hex = stored.split(":", 1)
        cand_hex = _hash_pin(pin or "", salt_hex=salt_hex).split(":", 1)[1]
        if hmac.compare_digest(cand_hex, expected_hex):
            if session_token:
                conn.execute("DELETE FROM pin_sessions WHERE expires_at <= ?", (now,))
                conn.execute("INSERT INTO pin_sessions VALUES (?, ?)", (
                    hashlib.sha256(session_token.encode()).hexdigest(), now + int(rows.get("pin_idle_minutes", 5)) * 60,
                ))
            conn.execute("INSERT INTO settings (key, value) VALUES ('pin_fail_count', '0') ON CONFLICT(key) DO UPDATE SET value = '0'")
            conn.execute("INSERT INTO settings (key, value) VALUES ('pin_locked_until', '0') ON CONFLICT(key) DO UPDATE SET value = '0'")
            return {"verified": True, "retry_after_sec": 0, "locked": False}

        fails = int(rows.get("pin_fail_count", "0") or "0") + 1
        delay = 2 ** min(fails - 1, 5)
        new_locked = now + delay
        conn.execute(
            "INSERT INTO settings (key, value) VALUES ('pin_fail_count', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(fails),),
        )
        conn.execute(
            "INSERT INTO settings (key, value) VALUES ('pin_locked_until', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(new_locked),),
        )
        return {"verified": False, "retry_after_sec": delay, "attempts": fails, "locked": True}


def reset_app_data_and_pin() -> None:
    """Reset all app data and clear PIN (used for Forgot PIN)."""
    with get_conn() as conn:
        conn.execute("DELETE FROM transactions")
        conn.execute("DELETE FROM aliases")
        conn.execute("DELETE FROM customers")
        conn.execute("DELETE FROM settings")
        conn.execute("DELETE FROM intent_corrections")
        conn.execute("DELETE FROM failure_log")
        conn.execute("DELETE FROM pin_sessions")


def log_failure(
    transcript: str,
    engine: str,
    predicted_intent: str | None,
    predicted_name: str | None,
    predicted_amount: float | None,
    reason: str,
    final_intent: str | None = None,
    final_name: str | None = None,
    final_amount: float | None = None,
) -> int:
    """Append a local-only failure/correction record (never stores audio)."""
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO failure_log (
                timestamp, transcript, engine,
                predicted_intent, predicted_name, predicted_amount,
                final_intent, final_name, final_amount, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                (transcript or "")[:500],
                engine or "unknown",
                predicted_intent,
                predicted_name,
                predicted_amount,
                final_intent,
                final_name,
                final_amount,
                reason,
            ),
        )
        return int(cur.lastrowid)


def get_failure_log(limit: int = 500) -> list[dict[str, Any]]:
    """Return recent failure_log entries."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM failure_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def clear_failure_log() -> int:
    """Delete all rows from failure_log and return deleted count."""
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM failure_log")
        return int(cur.rowcount)


def get_daily_summary() -> dict[str, Any]:
    """Compute today's credit/payment totals and overall shop pending summary."""
    from app.engine.promise import IST, ist_today
    midnight = datetime.combine(ist_today(), datetime.min.time(), tzinfo=IST)
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS today_count,
                COALESCE(SUM(CASE WHEN type='credit' THEN amount END), 0) AS today_credit,
                COALESCE(SUM(CASE WHEN type='payment' THEN amount END), 0) AS today_payment
            FROM transactions WHERE is_undone=0
                AND julianday(created_at) >= julianday(?) AND julianday(created_at) < julianday(?)
            """,
            (midnight.isoformat(), (midnight + timedelta(days=1)).isoformat()),
        ).fetchone()
    ledger = get_ledger()
    total_pending = sum(max(0.0, c["balance"]) for c in ledger)
    overdue_count = sum(1 for c in ledger if c["overdue"])
    return {
        "today_count": int(row["today_count"] or 0),
        "today_credit": round(float(row["today_credit"]), 2),
        "today_payment": round(float(row["today_payment"]), 2),
        "total_pending": round(float(total_pending), 2),
        "overdue_count": overdue_count,
    }


def get_customer_detail(customer_id: int) -> dict[str, Any] | None:
    """Return customer metadata, balance, aliases, and transaction history."""
    with get_conn() as conn:
        cust = conn.execute(
            "SELECT id, name, phone, COALESCE(credit_limit, 0.0) AS credit_limit, promised_date, reminder_language, snooze_until, COALESCE(do_not_remind, 0) AS do_not_remind, is_demo, created_at FROM customers WHERE id = ?",
            (customer_id,),
        ).fetchone()
        if not cust:
            return None

        tx_rows = conn.execute(
            """
            SELECT id, customer_id, type, amount, raw_text, COALESCE(note, '') AS note, is_undone, created_at
            FROM transactions
            WHERE customer_id = ?
            ORDER BY id DESC
            """,
            (customer_id,),
        ).fetchall()

        alias_rows = conn.execute(
            "SELECT alias FROM aliases WHERE customer_id = ? ORDER BY id ASC",
            (customer_id,),
        ).fetchall()

    balance = 0.0
    history = []
    for t in tx_rows:
        undone = bool(t["is_undone"])
        if not undone:
            balance += t["amount"] if t["type"] == "credit" else -t["amount"]
        history.append(
            {
                "id": t["id"],
                "type": t["type"],
                "amount": float(t["amount"]),
                "raw_text": t["raw_text"],
                "note": t["note"],
                "is_undone": undone,
                "created_at": t["created_at"],
            }
        )

    return {
        "id": cust["id"],
        "name": cust["name"],
        "phone": cust["phone"],
        "credit_limit": float(cust["credit_limit"]),
        "promised_date": cust["promised_date"],
        "reminder_language": cust["reminder_language"],
        "snooze_until": cust["snooze_until"],
        "do_not_remind": bool(cust["do_not_remind"]),
        "is_demo": bool(cust["is_demo"]),
        "balance": round(balance, 2),
        "aliases": [a["alias"] for a in alias_rows],
        "transactions": history,
    }


def normalize_indian_phone(phone: str | None) -> str | None:
    """Validate and normalize Indian phone numbers to +91XXXXXXXXXX."""
    if phone is None or not str(phone).strip():
        return None
    digits = re.sub(r"[\s\-()]+", "", str(phone).strip())
    if digits.startswith("+91"):
        digits = digits[3:]
    elif digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    elif digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]
    if not re.fullmatch(r"\d{10}", digits):
        raise ValueError("Phone number must be 10 digits (optional +91)")
    return f"+91{digits}"


def add_customer(
    name: str,
    phone: str | None = None,
    is_demo: bool = False,
    credit_limit: float = 0.0,
) -> dict[str, Any]:
    """Create a new customer and return its record."""
    clean_name = name.strip()
    clean_phone = normalize_indian_phone(phone)
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO customers (name, phone, credit_limit, is_demo, created_at) VALUES (?, ?, ?, ?, ?)",
            (clean_name, clean_phone, float(credit_limit), 1 if is_demo else 0, now),
        )
        cid = cur.lastrowid
    return {
        "id": cid,
        "name": clean_name,
        "phone": clean_phone,
        "credit_limit": float(credit_limit),
        "is_demo": is_demo,
        "balance": 0.0,
    }


def has_recent_duplicate(
    customer_id: int,
    tx_type: str,
    amount: float,
    window_seconds: int = 120,
) -> bool:
    """Return True if an identical non-undone transaction was saved within window_seconds."""
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT created_at FROM transactions
            WHERE customer_id = ? AND type = ? AND ABS(amount - ?) < 0.005 AND is_undone = 0
            ORDER BY id DESC LIMIT 1
            """,
            (customer_id, tx_type, float(amount)),
        ).fetchone()
        if not row:
            return False
        try:
            created = datetime.fromisoformat(row["created_at"])
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - created).total_seconds() <= window_seconds
        except ValueError:
            return False


class CommitConflict(ValueError):
    """A retry key already belongs to a different ledger entry."""


def commit_transaction(
    customer_id: int,
    tx_type: str,
    amount: float,
    raw_text: str = "",
    idempotency_key: str | None = None,
    note: str = "",
) -> dict[str, Any] | None:
    """Record a confirmed credit or payment atomically, preventing duplicate retries."""
    if tx_type not in ("credit", "payment"):
        raise ValueError("tx_type must be 'credit' or 'payment'")
    if amount <= 0:
        raise ValueError("amount must be positive")

    clean_key = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cust = conn.execute(
            "SELECT id, name FROM customers WHERE id = ?",
            (customer_id,),
        ).fetchone()
        if not cust:
            return None

        if clean_key:
            existing = conn.execute(
                "SELECT id, customer_id, type, amount FROM transactions WHERE idempotency_key = ?",
                (clean_key,),
            ).fetchone()
            if existing:
                if (existing["customer_id"], existing["type"], existing["amount"]) != (customer_id, tx_type, amount):
                    raise CommitConflict("This retry key belongs to a different ledger entry")
                bal_row = conn.execute(
                    f"SELECT {_compute_balance_expr()} AS balance FROM transactions t WHERE t.customer_id = ?",
                    (existing["customer_id"],),
                ).fetchone()
                return {
                    "transaction_id": existing["id"],
                    "customer_id": existing["customer_id"],
                    "name": cust["name"],
                    "type": existing["type"],
                    "amount": float(existing["amount"]),
                    "new_balance": round(float(bal_row["balance"]), 2),
                    "duplicate_prevented": True,
                }

        cur = conn.execute(
            """
            INSERT INTO transactions (customer_id, type, amount, raw_text, note, idempotency_key, is_undone, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (customer_id, tx_type, float(amount), raw_text, (note or "").strip(), clean_key, now),
        )
        tx_id = cur.lastrowid

        bal_row = conn.execute(
            f"SELECT {_compute_balance_expr()} AS balance FROM transactions t WHERE t.customer_id = ?",
            (customer_id,),
        ).fetchone()

    return {
        "transaction_id": tx_id,
        "customer_id": customer_id,
        "name": cust["name"],
        "type": tx_type,
        "amount": float(amount),
        "new_balance": round(float(bal_row["balance"]), 2),
        "duplicate_prevented": False,
    }


def undo_transaction(transaction_id: int) -> dict[str, Any] | None:
    """Mark a transaction as undone and return the updated balance."""
    with get_conn() as conn:
        tx = conn.execute(
            "SELECT id, customer_id, is_undone FROM transactions WHERE id = ?",
            (transaction_id,),
        ).fetchone()
        if not tx:
            return None

        conn.execute(
            "UPDATE transactions SET is_undone = 1 WHERE id = ?",
            (transaction_id,),
        )
        bal_row = conn.execute(
            f"SELECT {_compute_balance_expr()} AS balance FROM transactions t WHERE t.customer_id = ?",
            (tx["customer_id"],),
        ).fetchone()

    return {
        "transaction_id": transaction_id,
        "customer_id": tx["customer_id"],
        "is_undone": True,
        "new_balance": round(float(bal_row["balance"]), 2),
    }


def undo_latest_transaction(within_seconds: int = 600) -> dict[str, Any] | None:
    """Undo the most recent non-undone transaction if within `within_seconds`."""
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT t.id, t.customer_id, t.type, t.amount, t.created_at, c.name
            FROM transactions t
            JOIN customers c ON c.id = t.customer_id
            WHERE t.is_undone = 0
            ORDER BY t.id DESC
            LIMIT 1
            """
        ).fetchone()
        if not row:
            return None
        try:
            created = datetime.fromisoformat(row["created_at"])
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - created).total_seconds()
            if age > within_seconds:
                return None
        except ValueError:
            return None

        conn.execute("UPDATE transactions SET is_undone = 1 WHERE id = ?", (row["id"],))
        bal_row = conn.execute(
            f"SELECT {_compute_balance_expr()} AS balance FROM transactions t WHERE t.customer_id = ?",
            (row["customer_id"],),
        ).fetchone()
    return {
        "transaction_id": row["id"],
        "customer_id": row["customer_id"],
        "name": row["name"],
        "type": row["type"],
        "amount": float(row["amount"]),
        "is_undone": True,
        "new_balance": round(float(bal_row["balance"]), 2),
    }


def redo_transaction(transaction_id: int) -> dict[str, Any] | None:
    """Restore an undone transaction (Undo-of-undo)."""
    with get_conn() as conn:
        tx = conn.execute(
            "SELECT id, customer_id FROM transactions WHERE id = ?",
            (transaction_id,),
        ).fetchone()
        if not tx:
            return None
        conn.execute("UPDATE transactions SET is_undone = 0 WHERE id = ?", (transaction_id,))
        bal_row = conn.execute(
            f"SELECT {_compute_balance_expr()} AS balance FROM transactions t WHERE t.customer_id = ?",
            (tx["customer_id"],),
        ).fetchone()
    return {
        "transaction_id": transaction_id,
        "customer_id": tx["customer_id"],
        "is_undone": False,
        "new_balance": round(float(bal_row["balance"]), 2),
    }


def set_promised_date(customer_id: int, promised_date: str | None) -> dict[str, Any] | None:
    """Set or clear a customer's promise-to-pay date (rejects past dates)."""
    from app.engine.promise import ist_today

    if promised_date is not None:
        parsed = datetime.fromisoformat(promised_date).date()
        if parsed < ist_today():
            raise ValueError("Promised date cannot be in the past")
        promised_date = parsed.isoformat()

    with get_conn() as conn:
        cust = conn.execute("SELECT id, name FROM customers WHERE id = ?", (customer_id,)).fetchone()
        if not cust:
            return None
        conn.execute("UPDATE customers SET promised_date = ? WHERE id = ?", (promised_date, customer_id))
    return {"customer_id": customer_id, "name": cust["name"], "promised_date": promised_date}


def update_customer(
    customer_id: int,
    name: str | None = None,
    phone: str | None = None,
    credit_limit: float | None = None,
    reminder_language: str | None = None,
    snooze_until: str | None = None,
    do_not_remind: bool | None = None,
) -> dict[str, Any] | None:
    """Update customer metadata and reminder preferences."""
    with get_conn() as conn:
        cust = conn.execute(
            "SELECT id, name, phone, COALESCE(credit_limit, 0.0) AS credit_limit, reminder_language, snooze_until, COALESCE(do_not_remind, 0) AS do_not_remind FROM customers WHERE id = ?",
            (customer_id,),
        ).fetchone()
        if not cust:
            return None
        new_name = name.strip() if name is not None and name.strip() else cust["name"]
        new_phone = (phone.strip() or None) if phone is not None else cust["phone"]
        new_limit = float(credit_limit) if credit_limit is not None else float(cust["credit_limit"])
        new_lang = reminder_language if reminder_language in ("ta", "en") else cust["reminder_language"]
        new_snooze = snooze_until if snooze_until is not None else cust["snooze_until"]
        if new_snooze == "":
            new_snooze = None
        new_dnr = (1 if do_not_remind else 0) if do_not_remind is not None else int(cust["do_not_remind"])
        conn.execute(
            "UPDATE customers SET name = ?, phone = ?, credit_limit = ?, reminder_language = ?, snooze_until = ?, do_not_remind = ? WHERE id = ?",
            (new_name, new_phone, new_limit, new_lang, new_snooze, new_dnr, customer_id),
        )
    return get_customer_detail(customer_id)


def delete_customer(customer_id: int) -> bool:
    """Delete a customer and cascade-delete their transactions/aliases."""
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM customers WHERE id = ?", (customer_id,))
        return cur.rowcount > 0


def update_transaction(
    transaction_id: int,
    tx_type: str | None = None,
    amount: float | None = None,
    raw_text: str | None = None,
) -> dict[str, Any] | None:
    """Edit an existing transaction's type, amount, or note and recompute balance."""
    with get_conn() as conn:
        tx = conn.execute(
            "SELECT id, customer_id, type, amount, raw_text FROM transactions WHERE id = ?",
            (transaction_id,),
        ).fetchone()
        if not tx:
            return None
        new_type = tx_type if tx_type in ("credit", "payment") else tx["type"]
        new_amt = float(amount) if amount is not None and amount > 0 else float(tx["amount"])
        new_text = raw_text if raw_text is not None else tx["raw_text"]
        conn.execute(
            "UPDATE transactions SET type = ?, amount = ?, raw_text = ? WHERE id = ?",
            (new_type, new_amt, new_text, transaction_id),
        )
        bal_row = conn.execute(
            f"SELECT {_compute_balance_expr()} AS balance FROM transactions t WHERE t.customer_id = ?",
            (tx["customer_id"],),
        ).fetchone()
    return {
        "transaction_id": transaction_id,
        "customer_id": tx["customer_id"],
        "type": new_type,
        "amount": new_amt,
        "raw_text": new_text,
        "new_balance": round(float(bal_row["balance"]), 2),
    }


def add_alias(customer_id: int, alias: str, source_heard: str | None = None) -> dict[str, Any] | None:
    """Attach a spoken name variant to an existing customer."""
    clean_alias = alias.strip().lower()
    if not clean_alias:
        raise ValueError("alias must not be empty")
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cust = conn.execute("SELECT id, name FROM customers WHERE id = ?", (customer_id,)).fetchone()
        if not cust:
            return None
        conn.execute(
            "INSERT OR IGNORE INTO aliases (customer_id, alias, source_heard, created_at) VALUES (?, ?, ?, ?)",
            (customer_id, clean_alias, source_heard, now),
        )
    return {"customer_id": customer_id, "name": cust["name"], "alias": clean_alias}


def list_customers_with_aliases() -> list[dict[str, Any]]:
    """Return all customers and their aliases for name matching."""
    with get_conn() as conn:
        custs = conn.execute("SELECT id, name, phone FROM customers ORDER BY id ASC").fetchall()
        aliases = conn.execute("SELECT customer_id, alias FROM aliases").fetchall()

    alias_map: dict[int, list[str]] = {}
    for a in aliases:
        alias_map.setdefault(a["customer_id"], []).append(a["alias"])

    return [
        {
            "id": c["id"],
            "name": c["name"],
            "phone": c["phone"],
            "aliases": alias_map.get(c["id"], []),
        }
        for c in custs
    ]


def add_intent_correction(utterance: str, corrected_intent: str) -> dict[str, Any]:
    """Store an owner intent correction for live classifier updates."""
    clean = utterance.strip()
    if not clean:
        raise ValueError("utterance must not be empty")
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO intent_corrections (utterance, corrected_intent, created_at) VALUES (?, ?, ?)",
            (clean, corrected_intent, now),
        )
        cid = cur.lastrowid
    return {"id": cid, "utterance": clean, "corrected_intent": corrected_intent, "created_at": now}


def list_intent_corrections() -> list[dict[str, Any]]:
    """Return all saved intent corrections."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, utterance, corrected_intent, created_at FROM intent_corrections ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_intent_correction(correction_id: int) -> bool:
    """Delete a saved intent correction ('forget this')."""
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM intent_corrections WHERE id = ?", (correction_id,))
        return cur.rowcount > 0
