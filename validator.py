"""Plain-Python validation rules for extracted invoice and receipt data.

All checks run deterministically using Python's standard library (Decimal and
datetime) rather than relying on the language model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from typing import Any, Literal

TOLERANCE = Decimal("0.01")
TWO_PLACES = Decimal("0.01")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class ValidationChecks:
    """Boolean outcome for each deterministic validation rule."""

    line_items_subtotal: bool
    subtotal_tax_total: bool
    date_valid: bool
    not_duplicate: bool
    vendor_present: bool = True
    has_line_items: bool = True
    total_positive: bool = True


@dataclass(frozen=True)
class ValidationResult:
    """Structured result returned by :func:`validate_invoice`."""

    passed: bool
    status: Literal["PASS", "FAIL"]
    is_duplicate: bool
    issues: list[str] = field(default_factory=list)
    checks: ValidationChecks = field(
        default_factory=lambda: ValidationChecks(
            line_items_subtotal=True,
            subtotal_tax_total=True,
            date_valid=True,
            not_duplicate=True,
            vendor_present=True,
            has_line_items=True,
            total_positive=True,
        )
    )
    computed_subtotal: float | None = None
    computed_total: float | None = None
    duplicate_of_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_decimal(value: Any) -> Decimal | None:
    """Convert a numeric value safely into a finite Decimal."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, (int, float)):
        try:
            parsed = Decimal(str(value))
            return parsed if parsed.is_finite() else None
        except InvalidOperation:
            return None
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if not cleaned:
            return None
        try:
            parsed = Decimal(cleaned)
            return parsed if parsed.is_finite() else None
        except InvalidOperation:
            return None
    return None


def _fmt_money(value: Decimal) -> str:
    """Format a Decimal with two fixed fractional digits."""
    return str(value.quantize(TWO_PLACES, rounding=ROUND_HALF_UP))


def normalize_invoice_key(vendor_name: Any, invoice_number: Any) -> tuple[str, str] | None:
    """Return a normalized (vendor, invoice_number) tuple if both are non-empty."""
    vendor = " ".join(str(vendor_name or "").strip().lower().split())
    invoice_no = " ".join(str(invoice_number or "").strip().lower().split())
    if not vendor or not invoice_no:
        return None
    return (vendor, invoice_no)


def validate_invoice(
    data: Any,
    *,
    existing_duplicate: dict[str, Any] | None = None,
    is_duplicate: bool = False,
    today: date | None = None,
    tolerance: Decimal = TOLERANCE,
) -> ValidationResult:
    """Validate an extracted invoice/receipt dictionary in plain Python.

    Checks performed:
      1. ``vendor_name`` is present and non-empty.
      2. At least one line item is present and line item amounts sum to
         ``subtotal`` (within ``tolerance``).
      3. ``total`` is greater than 0 and ``subtotal + tax`` equals ``total``
         (within ``tolerance``).
      4. ``date`` is a valid ``YYYY-MM-DD`` calendar date and not in the future.
      5. The ``vendor_name`` + ``invoice_number`` pair is not a duplicate of an
         already saved document.
    """
    issues: list[str] = []

    if not isinstance(data, dict):
        return ValidationResult(
            passed=False,
            status="FAIL",
            is_duplicate=False,
            issues=["Extracted payload is not a JSON object."],
            checks=ValidationChecks(
                line_items_subtotal=False,
                subtotal_tax_total=False,
                date_valid=False,
                not_duplicate=True,
                vendor_present=False,
                has_line_items=False,
                total_positive=False,
            ),
        )

    # 1. Vendor name is present
    vendor_name = str(data.get("vendor_name") or "").strip()
    vendor_present_ok = bool(vendor_name)
    if not vendor_present_ok:
        issues.append("Vendor name is missing.")

    # 2. Line items exist and amounts add up to subtotal
    raw_items = data.get("line_items")
    subtotal = _to_decimal(data.get("subtotal"))
    computed_subtotal_dec: Decimal | None = None
    line_items_ok = True
    has_line_items_ok = True

    if not isinstance(raw_items, list):
        line_items_ok = False
        has_line_items_ok = False
        issues.append("Line items field is missing or not a list.")
    elif len(raw_items) == 0:
        has_line_items_ok = False
        computed_subtotal_dec = Decimal("0")
        issues.append("No line items found.")
    else:
        running_sum = Decimal("0")
        invalid_rows: list[int] = []
        for idx, item in enumerate(raw_items, start=1):
            if not isinstance(item, dict):
                invalid_rows.append(idx)
                continue
            amount = _to_decimal(item.get("amount"))
            if amount is None:
                invalid_rows.append(idx)
            else:
                running_sum += amount

        if invalid_rows:
            line_items_ok = False
            row_list = ", ".join(str(r) for r in invalid_rows)
            issues.append(f"Line item row(s) {row_list} have a missing or invalid amount.")
        else:
            computed_subtotal_dec = running_sum

    if subtotal is None:
        line_items_ok = False
        issues.append("Subtotal is missing or not a valid number.")
    elif computed_subtotal_dec is not None:
        diff = computed_subtotal_dec - subtotal
        if abs(diff) > tolerance:
            line_items_ok = False
            sign = "+" if diff > 0 else ""
            issues.append(
                f"Line item amounts sum to {_fmt_money(computed_subtotal_dec)}, "
                f"which does not match subtotal {_fmt_money(subtotal)} "
                f"(difference: {sign}{_fmt_money(diff)})."
            )

    # 3. total > 0 and subtotal + tax equals total
    tax = _to_decimal(data.get("tax"))
    total = _to_decimal(data.get("total"))
    computed_total_dec: Decimal | None = None
    subtotal_tax_ok = True
    total_positive_ok = True

    if total is not None and total <= Decimal("0"):
        total_positive_ok = False
        issues.append(f"Total must be greater than 0 (got {_fmt_money(total)}).")
    elif total is None:
        total_positive_ok = False

    missing_totals: list[str] = []
    if subtotal is None:
        missing_totals.append("subtotal")
    if tax is None:
        missing_totals.append("tax")
    if total is None:
        missing_totals.append("total")

    if missing_totals:
        subtotal_tax_ok = False
        if "tax" in missing_totals or "total" in missing_totals:
            issues.append(
                f"Cannot verify total because {', '.join(missing_totals)} "
                "is missing or not a valid number."
            )
    else:
        assert subtotal is not None and tax is not None and total is not None
        computed_total_dec = subtotal + tax
        total_diff = computed_total_dec - total
        if abs(total_diff) > tolerance:
            subtotal_tax_ok = False
            sign = "+" if total_diff > 0 else ""
            issues.append(
                f"Subtotal ({_fmt_money(subtotal)}) + tax ({_fmt_money(tax)}) "
                f"equals {_fmt_money(computed_total_dec)}, which does not match "
                f"total {_fmt_money(total)} (difference: {sign}{_fmt_money(total_diff)})."
            )

    # 4. Date is valid YYYY-MM-DD and not in the future
    raw_date = str(data.get("date") or "").strip()
    reference_today = today or date.today()
    date_ok = True

    if not raw_date:
        date_ok = False
        issues.append("Invoice date is missing.")
    elif not ISO_DATE_RE.match(raw_date):
        date_ok = False
        issues.append(
            f"Invoice date '{raw_date}' is not in the required YYYY-MM-DD format."
        )
    else:
        try:
            parsed_date = date.fromisoformat(raw_date)
        except ValueError:
            date_ok = False
            issues.append(f"Invoice date '{raw_date}' is not a valid calendar date.")
        else:
            if parsed_date > reference_today:
                date_ok = False
                issues.append(
                    f"Invoice date {parsed_date.isoformat()} is in the future "
                    f"(today is {reference_today.isoformat()})."
                )

    # 5. Duplicate check (vendor_name + invoice_number)
    duplicate_flagged = bool(is_duplicate or existing_duplicate is not None)
    duplicate_of_id: int | None = None
    not_duplicate_ok = True

    if duplicate_flagged:
        not_duplicate_ok = False
        vendor_label = vendor_name or "Unknown vendor"
        invoice_label = str(data.get("invoice_number") or "").strip() or "Unknown #"
        if existing_duplicate and existing_duplicate.get("id") is not None:
            duplicate_of_id = int(existing_duplicate["id"])
            existing_file = str(existing_duplicate.get("filename") or "").strip()
            detail = f" (matches saved document #{duplicate_of_id}"
            if existing_file:
                detail += f", {existing_file}"
            detail += ")"
        else:
            detail = ""
        issues.append(
            f"Duplicate invoice detected for '{vendor_label}' "
            f"with invoice number '{invoice_label}'{detail}."
        )

    passed = (
        vendor_present_ok
        and has_line_items_ok
        and line_items_ok
        and total_positive_ok
        and subtotal_tax_ok
        and date_ok
        and not_duplicate_ok
    )
    return ValidationResult(
        passed=passed,
        status="PASS" if passed else "FAIL",
        is_duplicate=duplicate_flagged,
        issues=issues,
        checks=ValidationChecks(
            line_items_subtotal=line_items_ok,
            subtotal_tax_total=subtotal_tax_ok,
            date_valid=date_ok,
            not_duplicate=not_duplicate_ok,
            vendor_present=vendor_present_ok,
            has_line_items=has_line_items_ok,
            total_positive=total_positive_ok,
        ),
        computed_subtotal=(
            float(computed_subtotal_dec.quantize(TWO_PLACES, rounding=ROUND_HALF_UP))
            if computed_subtotal_dec is not None
            else None
        ),
        computed_total=(
            float(computed_total_dec.quantize(TWO_PLACES, rounding=ROUND_HALF_UP))
            if computed_total_dec is not None
            else None
        ),
        duplicate_of_id=duplicate_of_id,
    )