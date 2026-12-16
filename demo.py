"""Process your own financial documents from the command line.

    Put PDF, PNG, JPG or TXT files in data/incoming/, then:

    .venv/bin/python demo.py ingest | ocr | redact      (this computer only)
    .venv/bin/python demo.py review                     (this computer only)
    .venv/bin/python demo.py extract | validate | all   (asks before using Gemini)
    .venv/bin/python demo.py audit                      (this computer only)

Nothing is sent to Gemini unless the redacted text passes the privacy checks and
you then type "yes" for that document. A sign of remaining personal data blocks
the document, and there is no override. The checks are pattern based and cannot
prove that text is free of personal data, so read it before you approve.
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import textwrap
import warnings
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

import demo_review
from config import BASE_DIR
from schemas.document_schema import PipelineResult, ProcessedDocument, RedactionResult
from services.document_processor import MAX_FILE_SIZE, process_document
from services.pii_redaction import redact_pii
from services.pipeline import STAGES, run_pipeline, summarise
from services.redaction_review import clear_for_model

INCOMING_DIR = BASE_DIR / "data" / "incoming"
AUDIT_FILE = BASE_DIR / "data" / "processed" / "demo_audit.jsonl"
SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".txt"}
NAME_WIDTH = 32
AUDIT_ROWS = 20
OCCURRENCE_ROWS = 15
WIDTH = 78


@dataclass
class Doc:
    path: Path
    name: str  # safe to print
    data: bytes = b""
    document: ProcessedDocument | None = None
    error: str | None = None  # a fixed code or an exception type, never a message
    redaction: RedactionResult | None = None
    signals: list[str] = field(default_factory=list)  # residual PII, as codes
    reasons: list[str] = field(default_factory=list)  # fixed sentences for a reviewer


@dataclass
class Outcome:
    status: str  # DONE, BLOCKED, NOT APPROVED or FAILED
    result: PipelineResult | None = None


# --- Output -----------------------------------------------------------------

def clean(value) -> str:
    """Stop text taken from a document or file name from driving the terminal."""
    return "".join(c if c.isprintable() else "?" for c in str(value))


def column_name(name: str, width: int) -> str:
    name = clean(name)
    if len(name) <= width:
        return name
    suffix = Path(name).suffix
    return f"{name[: width - len(suffix) - 3]}...{suffix}"


def heading(title: str):
    print(f"\n{'=' * WIDTH}\n {title}\n{'=' * WIDTH}")


def table(headers: list[str], rows: list[list], right: tuple[str, ...] = ()):
    cells = [headers] + [[clean(value) for value in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for number, row in enumerate(cells):
        line = "  ".join(
            value.rjust(width) if title in right else value.ljust(width)
            for value, width, title in zip(row, widths, headers))
        print("  " + line.rstrip())
        if number == 0:
            print("  " + "-" * (sum(widths) + 2 * (len(widths) - 1)))


def wrap(text: str, indent: str = "    - "):
    print(textwrap.fill(clean(text), WIDTH, initial_indent=indent,
                        subsequent_indent=" " * len(indent)))


def money(value) -> str:
    return "-" if value is None else f"{value:,.2f}"


def show_redacted(doc: Doc):
    print(f"\n  Redacted text of {doc.name}:")
    for line in doc.redaction.redacted_text.split("\n"):
        print(f"    | {clean(line)}")


# --- Local work -------------------------------------------------------------

def load(path: Path) -> Doc:
    """Read, redact and assess one document. All on this computer."""
    doc = Doc(path, column_name(path.name, NAME_WIDTH))
    try:
        if path.stat().st_size > MAX_FILE_SIZE:
            doc.document = process_document(path)  # refuses without reading it all
        else:
            doc.data = path.read_bytes()
            doc.document = process_document(doc.data, path.name)
        if doc.document.processing_status != "success":
            doc.error = doc.document.error_code
            return doc
        doc.redaction = redact_pii(doc.document.extracted_text)
        doc.signals = demo_review.signals(doc.redaction.redacted_text)
        _, doc.reasons = clear_for_model(doc.redaction)
    except Exception as error:  # the message could quote the document
        doc.error, doc.redaction = type(error).__name__, None
    return doc


def gate(doc: Doc) -> str:
    if doc.redaction is None:
        return "FAILED"
    return "BLOCKED" if doc.signals else "NEEDS APPROVAL"


class Session:
    """Each document is read once, and sent to Gemini at most once."""

    def __init__(self, only: str | None = None):
        self.only = only
        self.records: list[dict] = []
        self.outcomes: dict[Path, Outcome] = {}
        self._documents: list[Doc] | None = None
        self.skipped = 0
        self.failed = False

    def documents(self) -> list[Doc]:
        if self._documents is None:
            files = [
                path for path in (INCOMING_DIR.iterdir() if INCOMING_DIR.is_dir() else [])
                if path.is_file() and not path.name.startswith(".")
            ]
            found = sorted((p for p in files if p.suffix.lower() in SUPPORTED),
                           key=lambda p: p.name.lower())
            self.skipped = len(files) - len(found)
            if self.only:
                found = [path for path in found if path.name == self.only]
            self._documents = [load(path) for path in found]
            self.failed = any(doc.error for doc in self._documents)
        return self._documents

    def record(self, *records: dict):
        """Keep audit records on this computer. They hold codes and numbers only."""
        self.records += records
        AUDIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(AUDIT_FILE, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as file:
            file.writelines(json.dumps(record) + "\n" for record in records)

    def decision(self, doc: Doc, decision: str):
        self.record({
            "event": "privacy_decision",
            "time": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "document_id": doc.document.document_id,
            "decision": decision,
            "signals": doc.signals,
            "pii_redactions": doc.redaction.total,
        })


# --- Gemini, only after approval --------------------------------------------

def approve() -> bool:
    """True only if the person types "yes"."""
    try:
        return input('  Type "yes" to send this redacted text to Gemini: ').strip().lower() == "yes"
    except EOFError:
        return False


def send(session: Session, doc: Doc) -> Outcome:
    def progress(stage: str):
        sys.__stdout__.flush()  # keep the order when piped
        print(f"    ... {STAGES[stage]}", file=sys.stderr, flush=True)

    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            result = run_pipeline(
                doc.data, doc.path.name,  # the very bytes whose redaction was shown
                approved_sha256=hashlib.sha256(doc.redaction.redacted_text.encode()).hexdigest(),
                reviewed_document_id=doc.document.document_id, on_stage=progress)
    finally:  # keeps the record of a run that was stopped, too
        lines = [line for line in output.getvalue().splitlines() if line.startswith("{")]
        if lines:
            session.record(*map(json.loads, lines))
    if result.decision == "ERROR":
        code = result.extraction.error_code if result.extraction else result.document.error_code
        session.failed = True
        print(f"  Processing failed: {code}")
        return Outcome("FAILED", result)
    if result.extraction.status == "needs_review":
        return Outcome("BLOCKED", result)
    return Outcome("DONE", result)


def process(session: Session):
    """Ask about each document that is allowed to be sent, then run it."""
    heading("PRIVACY APPROVAL")
    if not session.documents():
        print("  There are no documents to send.")
    for doc in session.documents():
        if doc.path in session.outcomes:
            continue
        status = gate(doc)
        if status == "NEEDS APPROVAL" and not sys.stdin.isatty():
            # Nobody can answer, so the text is not printed either (it could be a log).
            session.decision(doc, "NOT_ASKED")
            print(f"\n  {doc.name}: not sent. Approval needs an interactive terminal.")
            status = "NOT APPROVED"
        elif status == "NEEDS APPROVAL":
            show_redacted(doc)
            for reason in doc.reasons:
                wrap(reason)
            if approve():
                session.decision(doc, "APPROVED")
                session.outcomes[doc.path] = send(session, doc)
                continue
            session.decision(doc, "DECLINED")
            status = "NOT APPROVED"
        elif status == "BLOCKED":
            session.decision(doc, "BLOCKED_RESIDUAL_PII")
            print(f"\n  {doc.name}: BLOCKED, personal data may remain. Nothing was sent.")
            for reason in doc.reasons:
                wrap(reason)
        session.outcomes[doc.path] = Outcome(status)


def outcomes(session: Session) -> list[tuple[Doc, Outcome]]:
    if len(session.outcomes) < len(session.documents()):
        process(session)
    return [(doc, session.outcomes[doc.path]) for doc in session.documents()]


# --- Commands ---------------------------------------------------------------

def no_documents(session: Session) -> bool:
    if session.documents():
        return False
    print(f"  No PDF, PNG, JPG or TXT documents found in {INCOMING_DIR}")
    return True


def footer(session: Session):
    if session.skipped:
        print(f"  Unsupported files skipped: {session.skipped}.")
    for doc in session.documents():
        if doc.error:
            wrap(f"{doc.name}: {doc.error}")


def ingest(session: Session, options):
    heading(f"INGEST  {len(session.documents())} documents in data/incoming")
    if no_documents(session):
        return
    rows = []
    for doc in session.documents():
        d = doc.document
        rows.append([
            doc.name, d.document_id if d else "-", (d and d.file_type) or "-",
            d.page_count if d else "-", (d and d.extraction_method) or "-",
            f"{d.processing_time_ms:,.0f} ms" if d else "-", "FAILED" if doc.error else "OK"])
    table(["Filename", "Document ID", "Type", "Pages", "Method", "Duration", "Status"], rows,
          right=("Pages", "Duration"))
    good = sum(not doc.error for doc in session.documents())
    print(f"\n  {good} of {len(rows)} ingested on this computer. Nothing was sent to Gemini.")
    footer(session)


def ocr(session: Session, options):
    heading("OCR  (on this computer)")
    if no_documents(session):
        return
    rows = []
    for doc in session.documents():
        d = doc.document
        rows.append([
            doc.name, (d and d.extraction_method) or "-",
            ", ".join(map(str, d.ocr_pages)) if d and d.ocr_pages else "not needed" if d else "-",
            f"{d.character_count:,}" if d else "-",
            f"{d.processing_time_ms:,.0f} ms" if d else "-", "FAILED" if doc.error else "OK"])
    table(["Filename", "Text source", "OCR pages", "Characters", "Duration", "Status"], rows,
          right=("Characters", "Duration"))
    footer(session)
    if options.preview:
        for doc in session.documents():
            if doc.redaction:
                show_redacted(doc)


def redact(session: Session, options):
    heading("REDACT  (on this computer)")
    if no_documents(session):
        return
    groups = {
        "Names": ("customer_name",), "Cards": ("credit_card",),
        "Accounts": ("bank_account", "routing_number"), "IDs": ("identifier",),
        "Other": ("email", "phone", "ssn", "address"),
    }
    rows = []
    for doc in session.documents():
        counts = doc.redaction.counts if doc.redaction else None
        rows.append([
            doc.name, doc.redaction.total if counts else "-",
            *(sum(counts[k] for k in keys) if counts else "-" for keys in groups.values()),
            gate(doc)])
    table(["Filename", "Redacted", *groups, "Gemini status"], rows,
          right=("Redacted", *groups))
    print("\n  Nothing was sent to Gemini.")
    footer(session)
    for doc in session.documents():
        if doc.reasons:
            print(f"\n  {doc.name}: {gate(doc)}")
            for reason in doc.reasons:
                wrap(reason)
    if options.preview:
        for doc in session.documents():
            if doc.redaction:
                show_redacted(doc)


def show_review(doc: Doc, full: bool, flagged: list) -> dict:
    """Print one document's review and return its summary. Appends to ``flagged``."""
    original = doc.document.extracted_text.split("\n")
    redacted = doc.redaction.redacted_text.split("\n")
    source = demo_review.align(original, redacted)
    where = demo_review.positions(doc.data, doc.document.file_type, doc.document.extracted_text)
    print(f"\n  --- {doc.name} " + "-" * max(WIDTH - len(doc.name) - 7, 3))

    print("\n  Redactions by category\n")
    counts = [[name.replace("_", " "), n] for name, n in doc.redaction.counts.items() if n]
    table(["Category", "Count"], counts or [["none", 0]], right=("Count",))

    grouped = Counter(demo_review.occurrences(original, redacted, source))
    rows = [[*where[line], category, placeholder, number]
            for (line, category, placeholder), number in grouped.items()]
    print("\n  Redacted occurrences\n")
    if rows:
        shown = rows if full else rows[:OCCURRENCE_ROWS]
        table(["Page", "Line", "Category", "Replacement", "Count"], shown,
              right=("Page", "Line", "Count"))
        if len(rows) > len(shown):
            print(f"  ... {len(rows) - len(shown)} more rows (use --full)")
    else:
        print("  Nothing was redacted.")

    def findings(title: str, kind: str, items: list, empty: str):
        print(f"\n  {title}\n")
        lines = []
        for index, code in items:
            flagged.append((doc, redacted, None if index is None else index,
                            None if index is None else where[source[index]], code))
            page, line = where[source[index]] if index is not None else ("-", "-")
            context = "(whole document)"
            if index is not None:
                masked = demo_review.mask(redacted[index])
                start = max(masked.find("[") - 30, 0) if kind == "check" else 0
                context = ("..." if start else "") + textwrap.shorten(
                    masked[start:], 62, placeholder=" ...")
            lines.append([len(flagged), page, line, code, context])
        if lines:
            table(["#", "Page", "Line", "Finding", "Masked context"], lines,
                  right=("#", "Page", "Line"))
        else:
            print(f"  {empty}")

    blocking = demo_review.locate(doc.redaction.redacted_text)
    checks = demo_review.ambiguities(original, redacted, source, doc.redaction.uncertain)
    findings("Suspicious residual PII (blocks sending)", "block", blocking, "None found.")
    findings("Ambiguous removals to confirm", "check", checks, "None.")

    print("\n  Financial data integrity\n")
    integrity = demo_review.integrity(doc.document.extracted_text, doc.redaction.redacted_text)
    table(["Check", "Before", "After", "Missing", "Added", "Result"],
          [[*row, "PASS" if not row[3] and not row[4] else "FAIL"] for row in integrity],
          right=("Before", "After", "Missing", "Added"))

    print(f"\n  Privacy decision: {gate(doc)}")
    for reason in doc.reasons:
        wrap(reason)
    if gate(doc) != "BLOCKED":
        wrap('Nothing is sent unless you also type "yes" during extract or validate.')
    return {"total": doc.redaction.total, "blocking": len(blocking), "checks": len(checks),
            "integrity": "PASS" if all(not r[3] and not r[4] for r in integrity) else "FAIL"}


def inspect(flagged: list):
    """Show one flagged line and its neighbours, masked, as often as asked."""
    while True:
        try:
            answer = input(f"\n  Inspect which finding (1-{len(flagged)}, Enter to finish)? ").strip()
        except EOFError:
            return
        if not answer:
            return
        if not (answer.isdecimal() and 1 <= int(answer) <= len(flagged)):
            print("  Enter a number from the tables above.")
            continue
        doc, redacted, index, place, code = flagged[int(answer) - 1]
        if index is None:
            print(f"  {code} applies to {doc.name} as a whole; there is no single line.")
            continue
        print(f"\n  {doc.name}, page {place[0]}, line {place[1]}: {code}")
        for number in range(max(index - 2, 0), min(index + 3, len(redacted))):
            mark = ">>" if number == index else "  "
            print(textwrap.fill(demo_review.mask(redacted[number]), WIDTH,
                                initial_indent=f"  {mark} | ", subsequent_indent="     | ")
                  or f"  {mark} |")


def review(session: Session, options):
    """Why each document may or may not be sent. Local, and always masked."""
    heading("REVIEW  (on this computer; names shown as a, numbers as 9)")
    if no_documents(session):
        return
    flagged: list = []
    summary = []
    for doc in session.documents():
        if doc.redaction is None:
            summary.append([doc.name, "-", "-", "-", "-", "FAILED"])
            continue
        result = show_review(doc, options.full, flagged)
        summary.append([doc.name, result["total"], result["blocking"], result["checks"],
                        result["integrity"], gate(doc)])
    heading("REVIEW SUMMARY")
    table(["Filename", "Redacted", "Residual", "To confirm", "Integrity", "Decision"], summary,
          right=("Redacted", "Residual", "To confirm"))
    print("\n  Nothing was sent to Gemini.")
    footer(session)
    if flagged and sys.stdin.isatty():
        inspect(flagged)


def extract(session: Session, options):
    done = outcomes(session)
    heading("EXTRACT")
    if no_documents(session):
        return
    rows = []
    for doc, outcome in done:
        extraction = outcome.result and outcome.result.extraction
        statement = extraction and extraction.bank_statement
        kind = extraction and extraction.document_type
        rows.append([
            doc.name, outcome.status, kind.value.replace("_", " ").title() if kind else "-",
            len(statement.transactions) if statement else "-",
            money(statement.opening_balance) if statement else "-",
            money(statement.closing_balance) if statement else "-",
            f"{sum(c.total_tokens or 0 for c in extraction.calls):,}" if extraction else "-"])
    table(["Filename", "Status", "Type", "Rows", "Opening", "Closing", "Tokens"], rows,
          right=("Rows", "Opening", "Closing", "Tokens"))
    for doc, outcome in done:
        if outcome.status != "DONE":
            continue
        extraction = outcome.result.extraction
        if statement := extraction.bank_statement:
            print(f"\n  {doc.name}: {clean(statement.bank_name or 'bank not found')}, "
                  f"{statement.statement_start_date} to {statement.statement_end_date}, "
                  f"{clean(statement.currency or '')}\n")
            table(["Date", "Description", "Debit", "Credit", "Balance"], [[
                row.date or "-", textwrap.shorten(row.description or "", 40, placeholder="..."),
                money(row.debit), money(row.credit), money(row.running_balance),
            ] for row in statement.transactions], right=("Debit", "Credit", "Balance"))
        elif claim := extraction.reimbursement:
            print(f"\n  {doc.name}:\n")
            table(["Field", "Value"], [
                ["Reference ID", claim.reference_id or "not found"],
                ["Request date", claim.request_date or "not found"],
                ["Requested amount", f"{claim.currency or ''} {money(claim.requested_amount)}"],
                ["Expense category", claim.expense_category or "not found"]])


def validate(session: Session, options):
    done = outcomes(session)
    heading("VALIDATE")
    if no_documents(session):
        return
    rows, details = [], []
    for doc, outcome in done:
        if outcome.status != "DONE":
            rows.append([doc.name, outcome.status, "-", "-", "-", "-", "-"])
            continue
        result = outcome.result
        sections = summarise(result)
        rows.append([
            doc.name, outcome.status, *(section.status for section in sections),
            money(result.validation.reconciliation_difference),
            result.decision.replace("_", " ")])
        messages = [m for section in sections for m in section.messages]
        messages += [section.row_summary for section in sections if section.row_summary]
        if messages:
            details.append((doc.name, messages))
    table(["Filename", "Status", "Reconciliation", "Completeness", "Privacy", "Difference",
           "Decision"], rows, right=("Difference",))
    for name, messages in details:
        print(f"\n  {name}:")
        for message in messages:
            wrap(message)


def conflict(session: Session, options):
    done = outcomes(session)
    heading("CONFLICT CHECK")
    if no_documents(session):
        return
    rows = []
    for doc, outcome in done:
        if outcome.status != "DONE":
            rows.append([doc.name, outcome.status, "-", "-"])
            continue
        values = outcome.result.validation.conflicting_values
        rows += [[doc.name, value.kind.title(), money(value.amount), value.currency or "-"]
                 for value in values] or [[doc.name, "no conflict found", "-", "-"]]
    table(["Filename", "Finding", "Amount", "Currency"], rows, right=("Amount",))


def stored_records() -> list[dict]:
    if not AUDIT_FILE.is_file():
        return []
    return [json.loads(line) for line in AUDIT_FILE.read_text().splitlines() if line.startswith("{")]


def audit_row(record: dict) -> list:
    short = record["document_id"][:8]
    if record["event"] == "privacy_decision":
        return [record["time"][:19], short, record["decision"], "-", record["pii_redactions"], "-",
                ", ".join(record["signals"]) or "none", "-"]
    kpi, kri = record["kpi"], record.get("kri")
    if not kri:  # an interrupted run
        return [record["time"][:19], short, "INTERRUPTED",
                f"{kpi['processing_duration_ms'] / 1000:.1f} s", "-", "unknown", "-", "-"]
    redactions, tokens = kpi["pii_redactions"] or {}, kpi["gemini_tokens"] or {}
    return [
        record["time"][:19], short, kri["human_review"]["decision"],
        f"{kpi['processing_duration_ms'] / 1000:.1f} s", redactions.get("total", "unknown"),
        f"{tokens['total']:,}" if tokens else "unknown",
        ", ".join((kri["residual_pii"] or {}).get("signals", [])) or "none",
        kri["financial_reconciliation"]["status"]]


def audit(session: Session, options):
    # On its own the command reads the stored trail; in "all" it shows this run.
    records = session.records if options.command == "all" else stored_records()[-AUDIT_ROWS:]
    heading("AUDIT TRAIL  (codes and numbers only)")
    if not records:
        print("  No records yet. Run extract, validate or all first.")
        return
    table(["Time (UTC)", "Document", "Decision", "Duration", "PII", "Tokens", "Residual PII",
           "Reconciliation"], [audit_row(record) for record in records],
          right=("Duration", "PII", "Tokens"))
    if options.json:
        for record in records:
            print(json.dumps(record))


COMMANDS = {
    "ingest": (ingest, "read every document and tabulate its metadata (local)"),
    "ocr": (ocr, "read text, using OCR where needed (local)"),
    "redact": (redact, "redact personal data and apply the privacy checks (local)"),
    "review": (review, "explain every redaction and flag, masked (local)"),
    "extract": (extract, "extract fields with Gemini, after approval"),
    "validate": (validate, "extract and check the arithmetic, after approval"),
    "conflict": (conflict, "find totals that disagree, after approval"),
    "audit": (audit, "show the stored audit trail (local)"),
    "all": (None, "run every step in order"),
}


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="demo.py", description="Document Intelligence on the files in data/incoming.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, text) in COMMANDS.items():
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(preview=False, json=False, full=False, file=None)
        if name != "audit":
            command.add_argument("--file", help="only this file name in data/incoming")
        if name in ("ocr", "redact"):
            command.add_argument("--preview", action="store_true", help="show the redacted text")
        if name == "review":
            command.add_argument("--full", action="store_true", help="list every occurrence")
        if name in ("audit", "all"):
            command.add_argument("--json", action="store_true", help="also print raw records")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    options = parse(argv)
    warnings.filterwarnings("ignore")  # library deprecation notices
    pymupdf.TOOLS.mupdf_display_errors(False)  # parser messages can quote a file
    session = Session(options.file)
    try:
        if options.file and options.command != "audit" and not session.documents():
            print("\n  ERROR: no supported document with that name in data/incoming.")
            return 1
        if options.command == "all":
            for step in (ingest, ocr, redact, extract, validate, conflict, audit):
                step(session, options)
        else:
            COMMANDS[options.command][0](session, options)
    except KeyboardInterrupt:
        print("\n  Stopped.")
        return 130
    except Exception as error:  # the message could quote document text
        print(f"\n  ERROR: unexpected {type(error).__name__}.")
        return 1
    return 1 if session.failed else 0


if __name__ == "__main__":
    sys.exit(main())
