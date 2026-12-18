# DocIntel

DocIntel is a Python and Streamlit application that extracts structured data from invoices and receipts (JPG, PNG, or PDF) using the Gemini Vision API, validates every document in plain Python, and saves results to a local SQLite database.

## Features

- **Multi-file upload**: Process one or more JPG, PNG, or PDF invoices and receipts in a batch.
- **Structured Gemini Vision extraction**: Extracts `vendor_name`, `invoice_number`, `date` (`YYYY-MM-DD`), `currency`, `line_items` (`description`, `quantity`, `unit_price`, `amount`), `subtotal`, `tax`, and `total` using a response schema.
- **Plain-Python validation** (`validator.py`):
  - Line item amounts sum to `subtotal` (using exact `Decimal` math with a `0.01` rounding tolerance).
  - `subtotal + tax` equals `total`.
  - `date` is a valid `YYYY-MM-DD` calendar date and not in the future.
  - Flags duplicates when the same `vendor_name` + `invoice_number` already exists in SQLite.
- **SQLite storage** (`db.py`): Persists documents and line items in `docintel.db` with `documents` and `line_items` tables (`FOREIGN KEY ... ON DELETE CASCADE`).
- **Searchable table**: Browse, search, filter by `PASS`/`FAIL`, inspect line items and issues, and delete saved documents.
- **Resilient API handling**: Reads `GEMINI_API_KEY` from `.env` via `python-dotenv`, retries failed API calls up to 3 times with a short delay, and displays a clear error if the model returns invalid JSON.

## Project Structure

```text
.
├── app.py             # Streamlit user interface
├── extractor.py       # Gemini Vision extraction with response schema and retries
├── validator.py       # Plain-Python validation rules (Decimal, datetime, duplicates)
├── db.py              # SQLite schema and parameterized queries (documents, line_items)
├── requirements.txt   # Python dependencies
├── .env.example       # Environment variable template
├── .gitignore         # Ignores .env, caches, virtualenvs, and SQLite files
└── README.md
```

## Quick Start (Python / Streamlit)

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure your API key:

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set `GEMINI_API_KEY` to your Gemini API key.

4. Run the Streamlit app:

   ```bash
   streamlit run app.py
   ```

## Database Schema

- **`documents`**: `id`, `filename`, `file_type`, `vendor_name`, `invoice_number`, `invoice_date`, `currency`, `subtotal`, `tax`, `total`, `status` (`PASS` / `FAIL`), `is_duplicate`, `issues_json`, `checks_json`, `raw_json`, `created_at`.
- **`line_items`**: `id`, `document_id` (foreign key to `documents.id`), `description`, `quantity`, `unit_price`, `amount`.

## Interactive Web Preview

In environments without Python's `pip`/`streamlit` runtime, the included web preview (`server.ts` + React) executes the exact same `validator.py` and `db.py` (SQLite) modules on the server and pairs them with server-side Gemini Vision extraction.
