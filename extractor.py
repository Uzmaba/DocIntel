"""Gemini Vision extraction module for invoices and receipts.

Reads ``GEMINI_API_KEY`` from ``.env`` via ``python-dotenv``, sends uploaded
JPG, PNG, or PDF bytes to Gemini with a strict structured JSON response schema,
retries transient and rate-limit API failures up to 4 attempts, and raises a
clear error if the model returns invalid JSON.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
import math
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-4-hydrogen"
SUPPORTED_MIME_TYPES = frozenset({"image/jpeg", "image/png", "application/pdf"})
MAX_ATTEMPTS = 4
DEFAULT_MAX_RETRIES = MAX_ATTEMPTS - 1
EXPONENTIAL_BACKOFF_BASE = 2

RETRY_DELAY_PATTERNS = (
    re.compile(
        r"""['"]?retry_?[Dd]elay['"]?\s*[:=]\s*['"]?(\d+(?:\.\d+)?)\s*s?['"]?"""
    ),
    re.compile(r"""retry\s+in\s+(\d+(?:\.\d+)?)\s*s\b""", re.IGNORECASE),
)

SYSTEM_INSTRUCTION = (
    "You are a precise accounting document parser. Extract the exact values "
    "printed on the invoice or receipt without altering, fixing, or inventing "
    "numbers. If the printed totals contain arithmetic errors, copy the printed "
    "numbers verbatim so downstream validation can detect discrepancies."
)

EXTRACTION_PROMPT = (
    "Extract the following fields from this invoice or receipt into the JSON "
    "response schema:\n"
    "- vendor_name: merchant or issuer name\n"
    "- invoice_number: invoice or receipt identifier (empty string if absent)\n"
    "- date: document date normalized to YYYY-MM-DD (empty string if absent)\n"
    "- currency: 3-letter ISO 4217 currency code such as USD, EUR, GBP\n"
    "- line_items: array of objects with description, quantity, unit_price, amount\n"
    "- subtotal: numeric subtotal before tax (0 if absent)\n"
    "- tax: numeric total tax amount (0 if absent)\n"
    "- total: numeric grand total amount\n"
    "Return plain JSON matching the schema with numeric fields as numbers."
)


class LineItem(BaseModel):
    """Single line item on an invoice or receipt."""

    description: str = Field(description="Item or service description.")
    quantity: float = Field(description="Quantity purchased.")
    unit_price: float = Field(description="Price per unit.")
    amount: float = Field(description="Line total printed for this item.")


class InvoiceData(BaseModel):
    """Structured invoice/receipt payload returned by Gemini."""

    vendor_name: str = Field(description="Name of the vendor or merchant.")
    invoice_number: str = Field(description="Invoice or receipt number.")
    date: str = Field(description="Invoice date in YYYY-MM-DD format.")
    currency: str = Field(description="3-letter ISO currency code, e.g. USD.")
    line_items: list[LineItem] = Field(
        default_factory=list,
        description="Extracted line items from the document.",
    )
    subtotal: float = Field(description="Subtotal before tax.")
    tax: float = Field(description="Total tax amount.")
    total: float = Field(description="Final total printed on the document.")


class ExtractionError(RuntimeError):
    """Raised when document extraction cannot be completed."""


class InvalidExtractionError(ExtractionError):
    """Raised when Gemini returns empty, malformed, or schema-invalid JSON."""

    def __init__(self, message: str, raw_response: str = "") -> None:
        super().__init__(message)
        self.raw_response = raw_response


def get_api_key() -> str:
    """Load and return GEMINI_API_KEY from the environment or .env file."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "MY_GEMINI_API_KEY":
        raise ExtractionError(
            "GEMINI_API_KEY is missing. Add it to your .env file and restart the app."
        )
    return api_key


def normalize_mime_type(filename: str, mime_type: str | None = None) -> str:
    """Validate and normalize the MIME type for JPG, PNG, or PDF files."""
    if mime_type:
        cleaned = mime_type.strip().lower()
        if cleaned == "image/jpg":
            cleaned = "image/jpeg"
        if cleaned in SUPPORTED_MIME_TYPES:
            return cleaned

    lower_name = filename.lower()
    if lower_name.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower_name.endswith(".png"):
        return "image/png"
    if lower_name.endswith(".pdf"):
        return "application/pdf"

    raise ExtractionError(
        f"Unsupported file type for '{filename}'. Please upload a JPG, PNG, or PDF."
    )


def _is_non_retryable_api_error(exc: Exception) -> bool:
    """Return True for client/auth errors that will not succeed on retry."""
    if isinstance(exc, errors.APIError):
        return exc.code in (400, 401, 403, 404)
    return False


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True when the exception represents a 429 RESOURCE_EXHAUSTED error."""
    if isinstance(exc, errors.APIError) and exc.code == 429:
        return True
    if getattr(exc, "code", None) == 429:
        return True
    text = str(exc).upper()
    return "RESOURCE_EXHAUSTED" in text or "429" in text


def _parse_delay_value(value: Any) -> float | None:
    """Convert a retryDelay value (e.g. '21s', '21.5s', 21) into seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if value >= 0 else None
    if isinstance(value, str):
        match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*$", value, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def _find_retry_delay_in_obj(obj: Any) -> float | None:
    """Recursively look for a 'retryDelay' or 'retry_delay' key in error details."""
    if isinstance(obj, dict):
        for key in ("retryDelay", "retry_delay"):
            if key in obj:
                parsed = _parse_delay_value(obj[key])
                if parsed is not None:
                    return parsed
        for nested in obj.values():
            found = _find_retry_delay_in_obj(nested)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found = _find_retry_delay_in_obj(item)
            if found is not None:
                return found
    return None


def _extract_retry_delay_seconds(exc: Exception) -> float | None:
    """Extract a server-provided retryDelay (in seconds) from an API error."""
    for attr in ("details", "response_json"):
        payload = getattr(exc, attr, None)
        if payload is not None:
            found = _find_retry_delay_in_obj(payload)
            if found is not None:
                return found

    message = f"{getattr(exc, 'message', '')} {exc}"
    for pattern in RETRY_DELAY_PATTERNS:
        match = pattern.search(message)
        if match:
            return float(match.group(1))

    return None


def _compute_retry_wait_seconds(exc: Exception, attempt: int) -> int:
    """Return wait seconds before the next retry.

    For 429 RESOURCE_EXHAUSTED errors with a ``retryDelay``, waits that long
    plus 1 second. Otherwise uses exponential backoff (2s, 4s, 8s).
    """
    if _is_rate_limit_error(exc):
        server_delay = _extract_retry_delay_seconds(exc)
        if server_delay is not None:
            return math.ceil(server_delay) + 1
    return EXPONENTIAL_BACKOFF_BASE**attempt


def _notify_rate_limit(
    wait_seconds: int,
    on_status: Callable[[str], None] | None = None,
) -> None:
    """Surface a friendly rate-limit wait message to the user and logs."""
    message = f"Rate limit reached, waiting {wait_seconds} seconds..."
    logger.warning(message)
    print(message)
    if on_status is not None:
        on_status(message)
        return
    try:
        import streamlit as st

        if st.runtime.exists():
            st.warning(message)
    except Exception:
        pass


def _parse_invoice_json(raw_text: str) -> dict[str, Any]:
    """Parse and validate raw JSON returned by Gemini without crashing."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise InvalidExtractionError(
            "The model returned an empty response instead of JSON.",
            raw_response=raw_text,
        )

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise InvalidExtractionError(
            f"The model returned invalid JSON (line {exc.lineno}, column {exc.colno}: {exc.msg}).",
            raw_response=cleaned,
        ) from exc

    if not isinstance(payload, dict):
        raise InvalidExtractionError(
            f"Expected a JSON object from the model, but received {type(payload).__name__}.",
            raw_response=cleaned,
        )

    try:
        validated = InvoiceData.model_validate(payload)
    except ValidationError as exc:
        first_error = exc.errors()[0] if exc.errors() else {}
        location = ".".join(str(part) for part in first_error.get("loc", ())) or "payload"
        detail = first_error.get("msg", "schema mismatch")
        raise InvalidExtractionError(
            f"The model JSON did not match the expected invoice schema at '{location}': {detail}.",
            raw_response=cleaned,
        ) from exc

    return validated.model_dump()


def extract_invoice(
    file_bytes: bytes,
    filename: str,
    mime_type: str | None = None,
    *,
    model: str | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    on_status: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], str]:
    """Send an invoice or receipt to Gemini Vision and return ``(data, raw_json)``.

    Retries failed API calls up to a maximum of 4 attempts. For 429
    ``RESOURCE_EXHAUSTED`` errors, waits ``retryDelay + 1`` seconds when
    provided, or falls back to exponential backoff (2s, 4s, 8s).
    """
    if not file_bytes:
        raise ExtractionError(f"File '{filename}' is empty.")

    resolved_mime = normalize_mime_type(filename, mime_type)
    api_key = get_api_key()
    selected_model = (model or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_MODEL

    client = genai.Client(api_key=api_key)
    document_part = types.Part.from_bytes(data=file_bytes, mime_type=resolved_mime)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=InvoiceData,
    )

    last_error: Exception | None = None
    total_attempts = min(MAX_ATTEMPTS, 1 + max(0, max_retries))

    for attempt in range(1, total_attempts + 1):
        try:
            response = client.models.generate_content(
                model=selected_model,
                contents=[document_part, EXTRACTION_PROMPT],
                config=config,
            )
            raw_text = (response.text or "").strip()
            parsed = _parse_invoice_json(raw_text)
            return parsed, raw_text
        except InvalidExtractionError:
            raise
        except Exception as exc:
            last_error = exc
            if _is_non_retryable_api_error(exc) or attempt >= total_attempts:
                break

            wait_seconds = _compute_retry_wait_seconds(exc, attempt)
            if _is_rate_limit_error(exc):
                _notify_rate_limit(wait_seconds, on_status=on_status)
            time.sleep(wait_seconds)

    raise ExtractionError(
        f"Gemini API request failed after {total_attempts} attempt(s): {last_error}"
    ) from last_error