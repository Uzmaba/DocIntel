"""DocIntel — Streamlit app for invoice/receipt extraction and validation."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from db import (
    delete_document,
    find_duplicate,
    get_document,
    get_summary_stats,
    init_db,
    list_documents,
    save_document,
)
from extractor import ExtractionError, InvalidExtractionError, extract_invoice
from validator import validate_invoice

st.set_page_config(
    page_title="DocIntel",
    page_icon="DI",
    layout="wide",
    initial_sidebar_state="expanded",
)

BADGE_STYLES = """
<style>
.di-badge {
    display: inline-block;
    padding: 0.15rem 0.5rem;
    border-radius: 0.25rem;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    font-family: monospace;
    border: 1px solid transparent;
}
.di-badge-pass {
    background-color: #ecfdf5;
    color: #166534;
    border-color: #bbf7d0;
}
.di-badge-fail {
    background-color: #fef2f2;
    color: #991b1b;
    border-color: #fecaca;
}
.di-badge-dup {
    background-color: #fffbeb;
    color: #92400e;
    border-color: #fde68a;
    margin-left: 0.35rem;
}
</style>
"""


def _render_status_badge(status: str, is_duplicate: bool = False) -> None:
    """Render a static, escaped PASS/FAIL badge without interpolating user input."""
    badge_html = (
        '<span class="di-badge di-badge-pass">PASS</span>'
        if status == "PASS"
        else '<span class="di-badge di-badge-fail">FAIL</span>'
    )
    if is_duplicate:
        badge_html += '<span class="di-badge di-badge-dup">DUPLICATE</span>'
    st.markdown(badge_html, unsafe_allow_html=True)


def _format_money(amount: float, currency: str) -> str:
    code = (currency or "USD").strip().upper()
    return f"{code} {amount:,.2f}"


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, str):
        value = value.strip().replace(",", "")
        if not value:
            return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _render_document_card(entry: dict[str, Any]) -> None:
    """Display an extracted document, its validation badge/issues, and line items."""
    data = entry["data"]
    validation = entry["validation"]
    status = validation["status"]
    is_duplicate = bool(validation.get("is_duplicate"))

    with st.container(border=True):
        header_left, header_right = st.columns([4, 1])
        with header_left:
            st.subheader(data.get("vendor_name") or "Unknown Vendor")
            st.caption(
                f"Invoice: {data.get('invoice_number') or 'N/A'}  ·  "
                f"Date: {data.get('date') or 'N/A'}  ·  "
                f"File: {entry['filename']}  ·  "
                f"Saved ID: #{entry['document_id']}"
            )
        with header_right:
            _render_status_badge(status, is_duplicate)
            st.markdown(
                f"**{_format_money(float(data.get('total', 0.0)), str(data.get('currency', 'USD')))}**"
            )

        issues = validation.get("issues") or []
        if issues:
            st.error("Validation issues found:")
            for issue in issues:
                st.markdown(f"- {issue}")
        else:
            st.success("All validation checks passed.")

        line_items = data.get("line_items") or []
        if line_items:
            st.dataframe(
                pd.DataFrame(line_items)[["description", "quantity", "unit_price", "amount"]],
                width='stretch',
                hide_index=True,
            )
        else:
            st.info("No line items extracted.")

        m1, m2, m3 = st.columns(3)
        currency = str(data.get("currency", "USD"))
        m1.metric("Subtotal", _format_money(float(data.get("subtotal", 0.0)), currency))
        m2.metric("Tax", _format_money(float(data.get("tax", 0.0)), currency))
        m3.metric("Total", _format_money(float(data.get("total", 0.0)), currency))

        with st.expander("Raw extracted JSON"):
            st.json(data)


def render_extract_page() -> None:
    """Render the multi-file upload, extraction, and validation workflow."""
    st.title("Extract & Validate")
    st.write(
        "Upload one or more invoices or receipts (JPG, PNG, or PDF). "
        "Each file is parsed with Gemini Vision into structured JSON, checked in "
        "plain Python, and stored in SQLite."
    )

    uploaded_files = st.file_uploader(
        "Invoices or receipts",
        type=["jpg", "jpeg", "png", "pdf"],
        accept_multiple_files=True,
    )

    run_clicked = st.button(
        "Extract & Validate",
        type="primary",
        disabled=not uploaded_files,
    )

    if run_clicked and uploaded_files:
        results: list[dict[str, Any]] = []
        errors_list: list[dict[str, str]] = []
        warnings_list: list[str] = []
        progress = st.progress(0.0, text="Starting extraction...")

        total_files = len(uploaded_files)
        for index, uploaded in enumerate(uploaded_files, start=1):
            progress.progress(
                (index - 1) / total_files,
                text=f"Processing {uploaded.name} ({index}/{total_files})...",
            )
            file_bytes = uploaded.getvalue()
            mime_type = uploaded.type or ""

            try:
                extracted, raw_json = extract_invoice(
                    file_bytes=file_bytes,
                    filename=uploaded.name,
                    mime_type=mime_type,
                )
            except InvalidExtractionError as exc:
                errors_list.append(
                    {
                        "filename": uploaded.name,
                        "message": str(exc),
                        "raw": exc.raw_response,
                    }
                )
                continue
            except ExtractionError as exc:
                errors_list.append(
                    {
                        "filename": uploaded.name,
                        "message": str(exc),
                        "raw": "",
                    }
                )
                continue

            vendor_name = str(extracted.get("vendor_name") or "").strip()
            total_amount = _to_float(extracted.get("total"), 0.0)
            if not vendor_name and total_amount <= 0:
                warnings_list.append(uploaded.name)
                continue

            existing = find_duplicate(
                vendor_name,
                extracted.get("invoice_number", ""),
            )
            validation = validate_invoice(extracted, existing_duplicate=existing)
            doc_id = save_document(
                extracted,
                validation,
                filename=uploaded.name,
                file_type=mime_type or "application/octet-stream",
                raw_json=raw_json,
            )
            results.append(
                {
                    "document_id": doc_id,
                    "filename": uploaded.name,
                    "data": extracted,
                    "validation": validation.to_dict(),
                }
            )

        progress.progress(1.0, text="Processing complete.")
        st.session_state["last_batch_results"] = results
        st.session_state["last_batch_errors"] = errors_list
        st.session_state["last_batch_warnings"] = warnings_list

    batch_warnings = st.session_state.get("last_batch_warnings", [])
    for warned_file in batch_warnings:
        st.warning(f"**{warned_file}** — This doesn't look like an invoice.")

    batch_errors = st.session_state.get("last_batch_errors", [])
    for err in batch_errors:
        st.error(f"**{err['filename']}** — {err['message']}")
        if err.get("raw"):
            with st.expander(f"Raw model response for {err['filename']}"):
                st.code(err["raw"], language="text")

    batch_results = st.session_state.get("last_batch_results", [])
    if batch_results:
        st.divider()
        st.subheader(f"Batch Results ({len(batch_results)})")
        for entry in batch_results:
            _render_document_card(entry)


def render_documents_page() -> None:
    """Render the searchable SQLite table of all saved documents."""
    st.title("Saved Documents")

    stats = get_summary_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Documents", stats["total_count"])
    c2.metric("Passed", stats["passed_count"])
    c3.metric("Failed", stats["failed_count"])
    c4.metric("Duplicates", stats["duplicate_count"])

    st.divider()

    col_search, col_status = st.columns([3, 1])
    with col_search:
        search_query = st.text_input(
            "Search documents",
            placeholder="Search vendor, invoice number, filename, date, or line item...",
            label_visibility="collapsed",
        )
    with col_status:
        status_filter = st.selectbox(
            "Status filter",
            options=["ALL", "PASS", "FAIL"],
            label_visibility="collapsed",
        )

    docs = list_documents(search=search_query, status=status_filter)
    if not docs:
        if search_query or status_filter != "ALL":
            st.info("No saved documents match your current search or filter.")
        else:
            st.info("No documents saved yet. Upload an invoice or receipt on the Extract tab.")
        return

    table_rows = [
        {
            "ID": doc["id"],
            "Status": doc["status"],
            "Duplicate": "Yes" if doc["is_duplicate"] else "No",
            "Vendor": doc["vendor_name"],
            "Invoice #": doc["invoice_number"],
            "Date": doc["date"],
            "Currency": doc["currency"],
            "Total": doc["total"],
            "Items": doc.get("item_count", 0),
            "Issues": len(doc["issues"]),
            "File": doc["filename"],
            "Saved At": doc["created_at"],
        }
        for doc in docs
    ]
    df = pd.DataFrame(table_rows)
    st.dataframe(df, width='stretch', hide_index=True)

    st.divider()
    options = {
        f"#{doc['id']} — {doc['vendor_name'] or 'Unknown'} ({doc['invoice_number'] or 'N/A'}) [{doc['status']}]": doc["id"]
        for doc in docs
    }
    selected_label = st.selectbox("Inspect saved document", list(options.keys()))
    selected_doc = get_document(options[selected_label])

    if selected_doc:
        head_left, head_right = st.columns([4, 1])
        with head_left:
            st.subheader(selected_doc["vendor_name"] or "Unknown Vendor")
            st.caption(
                f"Invoice: {selected_doc['invoice_number'] or 'N/A'}  ·  "
                f"Date: {selected_doc['date'] or 'N/A'}  ·  "
                f"File: {selected_doc['filename']}"
            )
        with head_right:
            _render_status_badge(selected_doc["status"], selected_doc["is_duplicate"])

        if selected_doc["issues"]:
            st.error("Validation issues:")
            for issue in selected_doc["issues"]:
                st.markdown(f"- {issue}")
        else:
            st.success("All validation checks passed.")

        if selected_doc.get("line_items"):
            st.dataframe(
                pd.DataFrame(selected_doc["line_items"])[
                    ["description", "quantity", "unit_price", "amount"]
                ],
                width='stretch',
                hide_index=True,
            )

        if st.button(f"Delete document #{selected_doc['id']}", type="secondary"):
            delete_document(selected_doc["id"])
            st.rerun()


def main() -> None:
    init_db()
    st.markdown(BADGE_STYLES, unsafe_allow_html=True)

    with st.sidebar:
        st.header("DocIntel")
        page = st.radio(
            "Navigation",
            options=["Extract & Validate", "Saved Documents"],
            label_visibility="collapsed",
        )
        st.caption("Storage: SQLite (docintel.db)")

    if page == "Extract & Validate":
        render_extract_page()
    else:
        render_documents_page()


if __name__ == "__main__":
    main()