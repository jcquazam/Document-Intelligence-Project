# Document Intelligence

Document extraction demo built with Google ADK, Gemini, Streamlit and SQLite.
Replicates the core functionality of
https://github.com/Prasun0512/document-intelligence-llm-pipeline

**Status:** demo MVP. No database, authentication or confidence scoring.

## Run the demo

```sh
.venv/bin/python -m streamlit run app.py
```

Open http://localhost:8501 (this computer only). Needs `GOOGLE_API_KEY` in `.env`
and an internet connection. Use synthetic documents only.

## Setup

Requires Python 3.11.

```sh
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env   # then add your GOOGLE_API_KEY
```

OCR of scanned pages also needs the Tesseract binary; `pytesseract` is only a
wrapper around it. The app uses `TESSERACT_CMD` if set, then a project-local copy
in `.ocr-env/`, then `tesseract` on `PATH`. To create the local copy (Apple
Silicon, prebuilt from conda-forge, needs
[micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)):

```sh
micromamba create -p .ocr-env/env --override-channels -c conda-forge tesseract
```

## Container (Cloud Run)

```sh
docker build --platform linux/amd64 -t document-intelligence:local .
docker run --rm --platform linux/amd64 -p 127.0.0.1:8080:8080 \
  -e GOOGLE_API_KEY document-intelligence:local   # key taken from your shell
```

The image has no `.env`; settings come from environment variables. It listens on
`$PORT` (default 8080). `.dockerignore` and `.gcloudignore` are allowlists: add a
line to **both** when a new folder, non-Python file or sample must be shipped.

## Layout

| Path | Purpose |
| --- | --- |
| `agents/` | ADK extraction agent |
| `services/` | Processing, PII redaction, validation, confidence, review routing |
| `database/` | SQLite access |
| `schemas/` | Pydantic models |
| `data/` | `samples/` inputs, `processed/` outputs |
| `tests/` | pytest tests |

## Usage

```sh
.venv/bin/python generate_samples.py   # synthetic documents in data/samples/
.venv/bin/python -m pytest
```

`services.document_processor.process_document(path)` extracts text (10 MB and
5 PDF page limits); `services.pii_redaction.redact_pii(text)` redacts it.

## Extraction

Put your key in `.env` (`GOOGLE_API_KEY=`), then:

```sh
.venv/bin/python -m agents.extraction_agent data/samples/bank_statement.pdf
```

This makes a live Gemini call. Only redacted text is sent. If redaction looks
uncertain the result is `needs_review` and nothing is sent; read `redacted_text`,
and if it is safe, rerun with `--approve <redacted_sha256>`.

Values that cannot be found in the sent text are returned as null. This checks
that a value appears in the document, not that it was assigned to the right field.

## Validation

```python
from services.validation import validate
checked = validate(extraction_result, document_id)
```

Pure Python with `Decimal`; no model is involved. Status is `PASSED`, `FAILED` or
`INCOMPLETE`. **Auto-accept only when `review_required` is false**: an ambiguous
case can be `PASSED` and still need a person. Totals are recognised by English
wording (claimed, receipt total, amount to be paid, grand total and similar), and
expense items are not summed.

## Known limitations

- The review gate catches common leftovers only. Passing it does not prove the
  text is free of personal data.

- Redaction is rule based. Names, and addresses without a recognisable street
  line, are only found next to a label such as `Requester Name:` or `Address:`.
  Treat it as risk reduction, not a guarantee, and use synthetic data in demos.
- A PDF page with 200 or more characters of native text is not OCRed, so text
  inside images on that page is not read.
