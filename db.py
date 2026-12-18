"""SQLite persistence layer for DocIntel (tables: documents, line_items)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from validator import ValidationResult

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "docintel.db"


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the active SQLite database path."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("DOCINTEL_DB_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


@contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a configured SQLite connection with foreign keys enabled."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Create the ``documents`` and ``line_items`` tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                vendor_name TEXT NOT NULL,
                invoice_number TEXT NOT NULL,
                invoice_date TEXT NOT NULL,
                currency TEXT NOT NULL,
                subtotal REAL NOT NULL,
                tax REAL NOT NULL,
                total REAL NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('PASS', 'FAIL')),
                is_duplicate INTEGER NOT NULL DEFAULT 0,
                issues_json TEXT NOT NULL DEFAULT '[]',
                checks_json TEXT NOT NULL DEFAULT '{}',
                raw_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS line_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                description TEXT NOT NULL,
                quantity REAL NOT NULL,
                unit_price REAL NOT NULL,
                amount REAL NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_documents_vendor_invoice
                ON documents (LOWER(TRIM(vendor_name)), LOWER(TRIM(invoice_number)));

            CREATE INDEX IF NOT EXISTS idx_line_items_document_id
                ON line_items (document_id);
            """
        )


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
        if parsed != parsed or parsed in (float("inf"), float("-inf")):
            return default
        return parsed
    except (TypeError, ValueError):
        return default


def _normalize_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def find_duplicate(
    vendor_name: str,
    invoice_number: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return the first matching saved document for (vendor_name, invoice_number)."""
    norm_vendor = _normalize_text(vendor_name)
    norm_invoice = _normalize_text(invoice_number)
    if not norm_vendor or not norm_invoice:
        return None

    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, filename, vendor_name, invoice_number, created_at
            FROM documents
            WHERE LOWER(TRIM(vendor_name)) = LOWER(TRIM(?))
              AND LOWER(TRIM(invoice_number)) = LOWER(TRIM(?))
            ORDER BY id ASC
            LIMIT 1
            """,
            (vendor_name, invoice_number),
        ).fetchall()

        if rows:
            return dict(rows[0])

        # Fallback whitespace-collapsed match if spacing differs inside names/numbers.
        candidates = conn.execute(
            """
            SELECT id, filename, vendor_name, invoice_number, created_at
            FROM documents
            ORDER BY id ASC
            """
        ).fetchall()
        for row in candidates:
            if (
                _normalize_text(row["vendor_name"]) == norm_vendor
                and _normalize_text(row["invoice_number"]) == norm_invoice
            ):
                return dict(row)

    return None


def save_document(
    document_data: dict[str, Any],
    validation: ValidationResult | dict[str, Any],
    *,
    filename: str,
    file_type: str,
    raw_json: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert an extracted document and its line items inside a single transaction."""
    validation_dict = (
        validation.to_dict() if isinstance(validation, ValidationResult) else dict(validation)
    )
    status = "PASS" if validation_dict.get("passed") else "FAIL"
    is_duplicate = 1 if validation_dict.get("is_duplicate") else 0
    issues = validation_dict.get("issues") or []
    checks = validation_dict.get("checks") or {}
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    serialized_raw = raw_json if raw_json is not None else json.dumps(document_data, ensure_ascii=False)

    vendor_name = str(document_data.get("vendor_name") or "").strip()
    invoice_number = str(document_data.get("invoice_number") or "").strip()
    invoice_date = str(document_data.get("date") or "").strip()
    currency = str(document_data.get("currency") or "USD").strip().upper() or "USD"
    subtotal = _safe_float(document_data.get("subtotal"))
    tax = _safe_float(document_data.get("tax"))
    total = _safe_float(document_data.get("total"))

    raw_items = document_data.get("line_items")
    line_items = raw_items if isinstance(raw_items, list) else []

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO documents (
                filename,
                file_type,
                vendor_name,
                invoice_number,
                invoice_date,
                currency,
                subtotal,
                tax,
                total,
                status,
                is_duplicate,
                issues_json,
                checks_json,
                raw_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                file_type,
                vendor_name,
                invoice_number,
                invoice_date,
                currency,
                subtotal,
                tax,
                total,
                status,
                is_duplicate,
                json.dumps(issues, ensure_ascii=False),
                json.dumps(checks, ensure_ascii=False),
                serialized_raw,
                created_at,
            ),
        )
        document_id = int(cursor.lastrowid)

        for item in line_items:
            if not isinstance(item, dict):
                continue
            conn.execute(
                """
                INSERT INTO line_items (
                    document_id,
                    description,
                    quantity,
                    unit_price,
                    amount
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    str(item.get("description") or "").strip(),
                    _safe_float(item.get("quantity")),
                    _safe_float(item.get("unit_price")),
                    _safe_float(item.get("amount")),
                ),
            )

    return document_id


def _hydrate_document(
    row: sqlite3.Row,
    line_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    try:
        issues = json.loads(row["issues_json"] or "[]")
        if not isinstance(issues, list):
            issues = []
    except json.JSONDecodeError:
        issues = []

    try:
        checks = json.loads(row["checks_json"] or "{}")
        if not isinstance(checks, dict):
            checks = {}
    except json.JSONDecodeError:
        checks = {}

    record: dict[str, Any] = {
        "id": int(row["id"]),
        "filename": row["filename"],
        "file_type": row["file_type"],
        "vendor_name": row["vendor_name"],
        "invoice_number": row["invoice_number"],
        "date": row["invoice_date"],
        "currency": row["currency"],
        "subtotal": float(row["subtotal"]),
        "tax": float(row["tax"]),
        "total": float(row["total"]),
        "status": row["status"],
        "is_duplicate": bool(row["is_duplicate"]),
        "issues": issues,
        "checks": checks,
        "raw_json": row["raw_json"],
        "created_at": row["created_at"],
    }
    if "item_count" in row.keys():
        record["item_count"] = int(row["item_count"])
    if line_items is not None:
        record["line_items"] = line_items
    return record


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_documents(
    *,
    search: str = "",
    status: str = "ALL",
    include_items: bool = False,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Query saved documents with optional text search and PASS/FAIL filtering."""
    clauses: list[str] = []
    params: list[Any] = []

    normalized_status = status.strip().upper()
    if normalized_status in ("PASS", "FAIL"):
        clauses.append("d.status = ?")
        params.append(normalized_status)

    trimmed_search = search.strip()
    if trimmed_search:
        pattern = f"%{_escape_like(trimmed_search)}%"
        clauses.append(
            """
            (
                d.vendor_name LIKE ? ESCAPE '\\'
                OR d.invoice_number LIKE ? ESCAPE '\\'
                OR d.filename LIKE ? ESCAPE '\\'
                OR d.invoice_date LIKE ? ESCAPE '\\'
                OR d.currency LIKE ? ESCAPE '\\'
                OR d.issues_json LIKE ? ESCAPE '\\'
                OR EXISTS (
                    SELECT 1
                    FROM line_items li
                    WHERE li.document_id = d.id
                      AND li.description LIKE ? ESCAPE '\\'
                )
            )
            """
        )
        params.extend([pattern] * 7)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT
            d.*,
            (SELECT COUNT(*) FROM line_items li WHERE li.document_id = d.id) AS item_count
        FROM documents d
        {where_sql}
        ORDER BY d.id DESC
    """

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        items_by_doc: dict[int, list[dict[str, Any]]] = {}
        if include_items and rows:
            doc_ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in doc_ids)
            item_rows = conn.execute(
                f"""
                SELECT id, document_id, description, quantity, unit_price, amount
                FROM line_items
                WHERE document_id IN ({placeholders})
                ORDER BY id ASC
                """,
                doc_ids,
            ).fetchall()
            for item_row in item_rows:
                items_by_doc.setdefault(int(item_row["document_id"]), []).append(
                    {
                        "id": int(item_row["id"]),
                        "description": item_row["description"],
                        "quantity": float(item_row["quantity"]),
                        "unit_price": float(item_row["unit_price"]),
                        "amount": float(item_row["amount"]),
                    }
                )

    return [
        _hydrate_document(
            row,
            items_by_doc.get(int(row["id"]), []) if include_items else None,
        )
        for row in rows
    ]


def get_document(doc_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Fetch a single saved document along with its line items."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                d.*,
                (SELECT COUNT(*) FROM line_items li WHERE li.document_id = d.id) AS item_count
            FROM documents d
            WHERE d.id = ?
            """,
            (int(doc_id),),
        ).fetchone()
        if row is None:
            return None

        item_rows = conn.execute(
            """
            SELECT id, description, quantity, unit_price, amount
            FROM line_items
            WHERE document_id = ?
            ORDER BY id ASC
            """,
            (int(doc_id),),
        ).fetchall()

    line_items = [
        {
            "id": int(item["id"]),
            "description": item["description"],
            "quantity": float(item["quantity"]),
            "unit_price": float(item["unit_price"]),
            "amount": float(item["amount"]),
        }
        for item in item_rows
    ]
    return _hydrate_document(row, line_items)


def delete_document(doc_id: int, db_path: str | Path | None = None) -> bool:
    """Delete a document (and its cascaded line items) by ID."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM documents WHERE id = ?", (int(doc_id),))
        return cursor.rowcount > 0


def get_summary_stats(db_path: str | Path | None = None) -> dict[str, Any]:
    """Compute aggregate counts and currency-grouped totals across saved documents."""
    with get_connection(db_path) as conn:
        counts = conn.execute(
            """
            SELECT
                COUNT(*) AS total_count,
                COALESCE(SUM(CASE WHEN status = 'PASS' THEN 1 ELSE 0 END), 0) AS passed_count,
                COALESCE(SUM(CASE WHEN status = 'FAIL' THEN 1 ELSE 0 END), 0) AS failed_count,
                COALESCE(SUM(CASE WHEN is_duplicate = 1 THEN 1 ELSE 0 END), 0) AS duplicate_count
            FROM documents
            """
        ).fetchone()

        currency_rows = conn.execute(
            """
            SELECT currency, ROUND(SUM(total), 2) AS total_amount
            FROM documents
            GROUP BY currency
            ORDER BY total_amount DESC
            """
        ).fetchall()

    return {
        "total_count": int(counts["total_count"]),
        "passed_count": int(counts["passed_count"]),
        "failed_count": int(counts["failed_count"]),
        "duplicate_count": int(counts["duplicate_count"]),
        "totals_by_currency": [
            {"currency": row["currency"], "total": float(row["total_amount"] or 0.0)}
            for row in currency_rows
        ],
    }
