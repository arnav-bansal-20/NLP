"""Local SQLite database for CivicLens Municipal Operator uploaded/analyzed complaints.

Kept strictly separate from Phase 1/2 model-training datasets in `data/raw/` and `data/processed/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("CIVICLENS_DB_PATH", str(ROOT / "data" / "civiclens_operator.db")))


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS operator_complaints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                public_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source_file TEXT NOT NULL,
                ward TEXT DEFAULT '',
                text TEXT NOT NULL,
                urgency TEXT NOT NULL,
                manual_review INTEGER NOT NULL,
                negated_risk INTEGER NOT NULL,
                entities_json TEXT NOT NULL,
                review_status TEXT DEFAULT 'pending',
                validated_category TEXT DEFAULT '',
                validated_urgency TEXT DEFAULT ''
            )
            """
        )
        # Safe migration if older table exists without new columns
        cols = {r[1] for r in conn.execute("PRAGMA table_info(operator_complaints)").fetchall()}
        if "public_id" not in cols:
            conn.execute("ALTER TABLE operator_complaints ADD COLUMN public_id TEXT DEFAULT ''")
        if "validated_category" not in cols:
            conn.execute("ALTER TABLE operator_complaints ADD COLUMN validated_category TEXT DEFAULT ''")
        if "validated_urgency" not in cols:
            conn.execute("ALTER TABLE operator_complaints ADD COLUMN validated_urgency TEXT DEFAULT ''")
        conn.commit()


def _make_public_id(text: str, ts: str) -> str:
    h = hashlib.sha1(f"{text}|{ts}".encode("utf-8")).hexdigest()[:8].upper()
    return f"CL_{h}"


def insert_complaint(
    text: str,
    ward: str,
    urgency: str,
    manual_review: bool,
    negated_risk: bool,
    entities: List[Dict[str, Any]],
    source_file: str = "manual_input",
) -> Dict[str, Any]:
    init_db()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    pub_id = _make_public_id(text, now)
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO operator_complaints
            (public_id, created_at, source_file, ward, text, urgency, manual_review, negated_risk, entities_json, review_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pub_id,
                now,
                source_file,
                ward,
                text,
                urgency,
                int(manual_review),
                int(negated_risk),
                json.dumps(entities, ensure_ascii=False),
                "pending" if manual_review else "auto_cleared",
            ),
        )
        conn.commit()
        return {"id": int(cur.lastrowid), "public_id": pub_id}


def list_complaints(limit: int = 500, only_pending_review: bool = False) -> List[Dict[str, Any]]:
    init_db()
    query = "SELECT * FROM operator_complaints"
    if only_pending_review:
        query += " WHERE manual_review = 1 AND review_status = 'pending'"
    query += " ORDER BY id DESC LIMIT ?"
    with get_conn() as conn:
        rows = conn.execute(query, (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        if not d.get("public_id"):
            d["public_id"] = f"CL_{int(d['id']):06d}"
        d["entities"] = json.loads(d.pop("entities_json", "[]"))
        d["manual_review"] = bool(d["manual_review"])
        d["negated_risk"] = bool(d["negated_risk"])
        out.append(d)
    return out


def save_validated_annotation(complaint_id: int, category: str, urgency: str) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute(
            "UPDATE operator_complaints SET review_status = 'reviewed', validated_category = ?, validated_urgency = ? WHERE id = ?",
            (category, urgency, complaint_id),
        )
        conn.commit()


def clear_all_complaints() -> None:
    init_db()
    with get_conn() as conn:
        conn.execute("DELETE FROM operator_complaints")
        conn.commit()
