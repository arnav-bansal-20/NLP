"""Local HS256 JWT authentication and PBKDF2 password hashing for CivicLens Authority."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("CIVICLENS_DB_PATH", str(ROOT / "data" / "civiclens_operator.db")))

# Ephemeral fallback secret per process if env var is not set
_JWT_SECRET = os.environ.get("CIVICLENS_JWT_SECRET") or secrets.token_hex(32)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + pad)


def hash_password(password: str, salt: Optional[str] = None) -> str:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt, expected = stored_hash.split("$", 1)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return hmac.compare_digest(dk.hex(), expected)


def create_jwt(username: str, role: str = "municipal_authority", exp_hours: int = 12) -> str:
    """Create an RFC 7519 HS256 JWT token."""
    header = {"alg": "HS256", "typ": "JWT"}
    now = int(time.time())
    payload = {
        "sub": username,
        "role": role,
        "iat": now,
        "exp": now + exp_hours * 3600,
    }
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(_JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def verify_jwt(token: str) -> Optional[Dict[str, Any]]:
    """Verify HS256 signature and expiration; return payload dict or None."""
    try:
        parts = token.strip().split(".")
        if len(parts) != 3:
            return None
        h_b64, p_b64, s_b64 = parts
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        expected_sig = hmac.new(_JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(s_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            return None
        payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def init_authority_users() -> None:
    """Ensure authority_users table exists and seed default local authority account."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(DB_PATH)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS authority_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                display_name TEXT NOT NULL,
                role TEXT NOT NULL
            )
            """
        )
        cols = {r[1] for r in conn.execute("PRAGMA table_info(authority_users)").fetchall()}
        if "email" not in cols and "username" in cols:
            conn.execute("ALTER TABLE authority_users ADD COLUMN email TEXT DEFAULT ''")
            conn.execute("UPDATE authority_users SET email = username || '@civiclens.gov.in' WHERE email = ''")
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_auth_email ON authority_users(email)")
        existing = conn.execute("SELECT COUNT(*) FROM authority_users").fetchone()[0]
        default_pass = os.environ.get("CIVICLENS_AUTH_PASS")
        if existing == 0 and default_pass:
            default_email = os.environ.get("CIVICLENS_AUTH_EMAIL", "authority@civiclens.gov.in")
            conn.execute(
                "INSERT INTO authority_users (email, password_hash, display_name, role) VALUES (?, ?, ?, ?)",
                (default_email, hash_password(default_pass), "Municipal Authority Officer", "municipal_authority"),
            )
        # Seed Admin account when CIVICLENS_ADMIN_PASS is provided
        admin_pass = os.environ.get("CIVICLENS_ADMIN_PASS")
        admin_exists = conn.execute("SELECT 1 FROM authority_users WHERE lower(email) = 'admin@civiclens.gov.in'").fetchone()
        if not admin_exists and admin_pass:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(authority_users)").fetchall()}
            if "username" in cols:
                conn.execute(
                    "INSERT INTO authority_users (username, email, password_hash, display_name, role) VALUES (?, ?, ?, ?, ?)",
                    ("admin@civiclens.gov.in", "admin@civiclens.gov.in", hash_password(admin_pass), "System Admin", "admin"),
                )
            else:
                conn.execute(
                    "INSERT INTO authority_users (email, password_hash, display_name, role) VALUES (?, ?, ?, ?)",
                    ("admin@civiclens.gov.in", hash_password(admin_pass), "System Admin", "admin"),
                )
        conn.commit()


def authenticate_authority(email: str, password: str) -> Optional[Dict[str, Any]]:
    """Verify authority email & password and return user dict if valid."""
    init_authority_users()
    em = email.strip().lower()
    with sqlite3.connect(str(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM authority_users WHERE lower(email) = ?", (em,)).fetchone()
    if row and verify_password(password, row["password_hash"]):
        return {
            "email": row["email"],
            "display_name": row["display_name"],
            "role": row["role"],
        }
    return None


def register_authority_user(email: str, password: str, display_name: str = "") -> Dict[str, Any]:
    """Create a new authority operator account in SQLite using email-id and PBKDF2-HMAC-SHA256."""
    init_authority_users()
    em = email.strip().lower()
    dname = display_name.strip() or em.split("@")[0]
    if not EMAIL_RE.match(em):
        raise ValueError("Please enter a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    with sqlite3.connect(str(DB_PATH)) as conn:
        exists = conn.execute("SELECT 1 FROM authority_users WHERE lower(email) = ?", (em,)).fetchone()
        if exists:
            raise ValueError("An account with this email already exists.")
        cols = {r[1] for r in conn.execute("PRAGMA table_info(authority_users)").fetchall()}
        if "username" in cols:
            conn.execute(
                "INSERT INTO authority_users (username, email, password_hash, display_name, role) VALUES (?, ?, ?, ?, ?)",
                (em, em, hash_password(password), dname, "municipal_authority"),
            )
        else:
            conn.execute(
                "INSERT INTO authority_users (email, password_hash, display_name, role) VALUES (?, ?, ?, ?)",
                (em, hash_password(password), dname, "municipal_authority"),
            )
        conn.commit()
    return {"email": em, "display_name": dname, "role": "municipal_authority"}


def register_authority_user(email: str, password: str, display_name: str = "") -> Dict[str, Any]:
    """Create a new authority operator account in SQLite using email-id and PBKDF2-HMAC-SHA256."""
    init_authority_users()
    em = email.strip().lower()
    dname = display_name.strip() or em.split("@")[0]
    if not EMAIL_RE.match(em):
        raise ValueError("Please enter a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    with sqlite3.connect(str(DB_PATH)) as conn:
        exists = conn.execute("SELECT 1 FROM authority_users WHERE lower(email) = ?", (em,)).fetchone()
        if exists:
            raise ValueError("An account with this email already exists.")
        cols = {r[1] for r in conn.execute("PRAGMA table_info(authority_users)").fetchall()}
        if "username" in cols:
            conn.execute(
                "INSERT INTO authority_users (username, email, password_hash, display_name, role) VALUES (?, ?, ?, ?, ?)",
                (em, em, hash_password(password), dname, "municipal_authority"),
            )
        else:
            conn.execute(
                "INSERT INTO authority_users (email, password_hash, display_name, role) VALUES (?, ?, ?, ?)",
                (em, hash_password(password), dname, "municipal_authority"),
            )
        conn.commit()
    return {"email": em, "display_name": dname, "role": "municipal_authority"}
