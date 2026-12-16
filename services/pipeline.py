"""One call from a file to a routing decision, reusing the existing services."""

import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from agents.extraction_agent import extract_document
from schemas.document_schema import (
    ExtractionResult,
    PipelineResult,
    ProcessedDocument,
    ValidationResult,
)
from services.audit_log import log_document, log_interrupted
from services.document_processor import process_document
from services.validation import validate

STAGES = {
    "ingestion": "Reading the document (OCR if needed)",
    "redaction": "Redacting personal data",
    "privacy_gate": "Privacy review gate",
    "classification": "Classifying with Gemini",
    "extraction": "Extracting with Gemini",
    "validation": "Validating amounts",
    "routing": "Routing decision",
}


def route(
    document: ProcessedDocument,
    extraction: ExtractionResult | None,
    validation: ValidationResult | None,
) -> tuple[str, list[str]]:
    """ACCEPTED only for a successful extraction that needs no review."""
    if document.processing_status != "success":
        return "ERROR", [document.error_message or "The document could not be read."]
    if extraction is None or extraction.status == "failed":
        message = extraction.error_message if extraction else None
        return "ERROR", [message or "Extraction failed."]
    if extraction.status == "needs_review":
        return "HUMAN_REVIEW", [
            "Nothing was sent to Gemini: the redaction needs a human check.",
            *extraction.review_reasons,
        ]
    if validation is None:
        return "HUMAN_REVIEW", ["The result was not validated."]

    reasons = [*validation.validation_errors, *validation.warnings, *document.warnings,
               *extraction.warnings]
    if validation.review_required or validation.validation_status != "PASSED" or document.warnings:
        return "HUMAN_REVIEW", reasons or ["Validation requires a person to check this document."]
    return "ACCEPTED", ["All validation checks passed.", *reasons]


# --- Summary for display: one place per kind of check ------------------------

_COMPLETENESS_CODES = {
    "MISSING_FIELD", "MISSING_TRANSACTION_DATA", "EXTRACTION_INCOMPLETE",
    "UNSUPPORTED_DOCUMENT", "VALUE_NOT_VERIFIED",
}
# Ambiguities that need a person but do not show the figures to be wrong.
_AMBIGUOUS_CODES = {
    "AMBIGUOUS_INCLUSION", "AMBIGUOUS_SIGN_CONVENTION", "POSSIBLE_DUPLICATE",
    "UNCONFIRMED_AMOUNT", "MULTIPLE_CURRENCIES",
}
_ROW_LABELS = {
    "RUNNING_BALANCE_MISMATCH": "running balance does not follow",
    "DATE_INCONSISTENCY": "outside the statement period",
    "DUPLICATE_TRANSACTION": "duplicated",
    "POSSIBLE_DUPLICATE": "possibly duplicated",
}
_EXTRACTION_ROW = re.compile(r"^transaction \d+ (\w+):")
_VALIDATION_ROW = re.compile(r"^(?:\d{4}-\d{2}-\d{2}|undated) ")
UNRESOLVED = {"Failed", "Needs review", "Incomplete", "Review required"}


@dataclass
class Section:
    title: str
    status: str = "Not checked"
    messages: list[str] = field(default_factory=list)
    row_summary: str | None = None  # one line standing for all row_details
    row_details: list[str] = field(default_factory=list)


def _add_rows(section: Section, rows: list[tuple[str, str]]):
    """Collapse per-transaction messages into one summary line."""
    if len(rows) == 1:
        section.messages.append(rows[0][1])
    elif rows:
        kinds = Counter(kind for kind, _ in rows)
        section.row_summary = f"{len(rows)} transaction warnings: " + ", ".join(
            f"{kind} ({count})" for kind, count in kinds.most_common())
        section.row_details = [message for _, message in rows]


def summarise(result: PipelineResult) -> list[Section]:
    """Financial reconciliation, data completeness and privacy, kept apart."""
    financial = Section("Financial reconciliation")
    completeness = Section("Data completeness")
    privacy = Section("Privacy validation")
    extraction, validation = result.extraction, result.validation

    if extraction and extraction.redacted_sha256:
        if extraction.status == "needs_review":
            privacy.status = "Review required"
            privacy.messages = ["Nothing was sent to Gemini.", *extraction.review_reasons]
        elif extraction.review_reasons and extraction.calls:
            privacy.status = "Released after human review"
            privacy.messages = list(extraction.review_reasons)
        else:
            privacy.status = "Passed"

    sections = [financial, completeness, privacy]
    if not (extraction and validation and extraction.status == "success"):
        return sections

    money_rows, data_rows, codes = [], [], set()
    for finding in validation.findings:
        is_data = finding.code in _COMPLETENESS_CODES
        section = completeness if is_data else financial
        codes.add(finding.code)
        if _VALIDATION_ROW.match(finding.message):
            (data_rows if is_data else money_rows).append(
                (_ROW_LABELS.get(finding.code, "other"), finding.message))
        else:
            section.messages.append(finding.message)
    for message in extraction.warnings:
        row = _EXTRACTION_ROW.match(message)
        if row:
            data_rows.append((f"{row[1]} not verified", message))
        else:
            completeness.messages.append(message)
    completeness.messages += result.document.warnings

    money_codes = codes - _COMPLETENESS_CODES
    if money_codes - _AMBIGUOUS_CODES:
        financial.status = "Failed"
    elif money_codes:
        financial.status = "Needs review"
    elif validation.reconciliation_difference is not None or extraction.reimbursement:
        financial.status = "Passed"

    if codes & {"MISSING_FIELD", "MISSING_TRANSACTION_DATA", "UNSUPPORTED_DOCUMENT"}:
        completeness.status = "Incomplete"
    elif codes & _COMPLETENESS_CODES or extraction.warnings or result.document.warnings:
        completeness.status = "Needs review"
    else:
        completeness.status = "Complete"

    # Informational notes come last and do not change a status.
    flagged = {finding.message for finding in validation.findings}
    completeness.messages += [note for note in validation.warnings if note not in flagged]
    financial.messages += validation.normalizations
    _add_rows(financial, money_rows)
    _add_rows(completeness, data_rows)
    return sections


def run_pipeline(
    source: bytes,
    filename: str,
    *,
    approved_sha256: str | None = None,
    reviewed_document_id: str | None = None,
    on_stage: Callable[[str], None] = lambda stage: None,
) -> PipelineResult:
    """Ingest, redact, gate, classify, extract, validate and route one document.

    Writes one audit record. ``reviewed_document_id`` links a run released by a
    reviewer to the record of the run that was blocked.
    """
    started = time.perf_counter()
    marks: list[tuple[str, float]] = []

    def stage(name: str):
        marks.append((name, time.perf_counter()))
        on_stage(name)

    stage("ingestion")
    document = process_document(source, filename)
    try:
        extraction = validation = None
        if document.processing_status == "success":
            try:
                extraction = extract_document(
                    document.extracted_text, approved_sha256=approved_sha256, on_stage=stage
                )
                stage("validation")
                validation = validate(extraction, document.document_id)
            except Exception as error:  # the UI must survive; details may quote input
                extraction = ExtractionResult(
                    status="failed",
                    error_code="unexpected_error",
                    error_message=f"Processing failed ({type(error).__name__}).",
                )
        stage("routing")
        decision, reasons = route(document, extraction, validation)
    except BaseException:  # Streamlit stops a run this way: record it, then let it stop
        log_interrupted(
            document.document_id, stage=marks[-1][0],
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
            reviewed_document_id=reviewed_document_id,
        )
        raise

    ended = time.perf_counter()
    times = [mark for _, mark in marks] + [ended]
    result = PipelineResult(
        decision=decision,
        reasons=list(dict.fromkeys(reasons)),
        # The unredacted text stops here and is never kept or shown.
        document=document.model_copy(update={"extracted_text": ""}),
        extraction=extraction,
        validation=validation,
        total_ms=round((ended - started) * 1000, 1),
        stage_ms={name: round((times[i + 1] - mark) * 1000, 1) for i, (name, mark) in enumerate(marks)},
    )
    log_document(
        result, financial_status=summarise(result)[0].status,
        approved_sha256=approved_sha256, reviewed_document_id=reviewed_document_id,
    )
    return result
