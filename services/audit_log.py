"""One JSON audit record per processed document, written to stdout.

Cloud Logging reads ``severity``, ``message`` and ``time`` from each line and
keeps the other keys in ``jsonPayload``.

Privacy rule: a record is built only from numbers, booleans and fixed codes.
No filename, document text, extracted value, error message, checksum, prompt or
credential is ever copied into it.
"""

import json
import logging
import re
import sys
from datetime import datetime, timezone

from schemas.document_schema import PipelineResult
from services.redaction_review import residual_pii, review_reasons

# The gate's reason messages, as codes. NO_NAME_IDENTIFIED is a reason to
# review, but not a sign that personal data is still there.
SIGNAL_CODES = {
    "No person's name was identified, so one may still be in the text.": "NO_NAME_IDENTIFIED",
    "Text resembling an email address remains.": "EMAIL",
    "A long number that could be an identifier remains.": "LONG_NUMBER",
    "A long number remains.": "LONG_NUMBER",
    "A title followed by a possible name remains.": "TITLE_AND_NAME",
    "A name label is still followed by what looks like a name.": "NAME_AFTER_LABEL",
    "A transaction description may name a person.": "PAYMENT_PARTY",
    "A person named on a payment entry may remain.": "PAYMENT_PARTY",
    "The statement header has a line that could be a name.": "HEADER_NAME",
    "A masked account or card suffix remains.": "MASKED_SUFFIX",
    "A labelled identifier remains.": "LABELLED_IDENTIFIER",
    "A phone or social security number shape remains.": "PHONE_OR_SSN",
    "A street address or post box remains.": "STREET_OR_PO_BOX",
    "A state and postal code remain.": "STATE_AND_POSTCODE",
    "Capitalised words near the address could be a name.": "NAME_NEAR_ADDRESS",
    "A peer-to-peer payment line may name a person.": "PAYMENT_PARTY",
}
_ERROR_CODE = re.compile(r"[a-z_]{1,64}")
_REASON_CODE = re.compile(r"[A-Z_]{1,64}")
_MODEL = re.compile(r"gemini-[a-z0-9.\-]{1,60}")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({
            "severity": record.levelname,
            "message": record.getMessage(),
            "time": datetime.fromtimestamp(record.created, timezone.utc)
            .isoformat().replace("+00:00", "Z"),
            "logger": record.name,
            **getattr(record, "audit", {}),
        })


class _StdoutHandler(logging.Handler):
    """Looks up ``sys.stdout`` on each record, so redirection is respected."""

    def emit(self, record: logging.LogRecord):
        try:
            sys.stdout.write(self.format(record) + "\n")
            sys.stdout.flush()
        except Exception:
            self.handleError(record)


logger = logging.getLogger("document_intelligence.audit")
if not logger.handlers:
    _handler = _StdoutHandler()
    _handler.setFormatter(_JsonFormatter())
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # one line per record, never re-formatted by the root logger


def _safe(value: str | None, pattern: re.Pattern) -> str | None:
    """``value`` only if it has the shape of a fixed code."""
    if value is None:
        return None
    return value if pattern.fullmatch(value) else "OTHER"


def _record(
    result: PipelineResult, financial_status: str, approved_sha256: str | None,
    reviewed_document_id: str | None,
) -> dict:
    extraction, validation = result.extraction, result.validation
    # Without a redaction digest nothing was redacted, so report "unknown", not zero.
    redacted = extraction if extraction and extraction.redacted_sha256 else None

    redactions = residual = tokens = gate = None
    if redacted:
        by_category = {name: int(count) for name, count in redacted.redaction_counts.items()}
        redactions = {"total": sum(by_category.values()), "by_category": by_category}

        text = redacted.redacted_text
        signals = sorted({
            SIGNAL_CODES.get(reason, "OTHER")
            for reason in [*review_reasons(text), *residual_pii(text)]
        } - {"NO_NAME_IDENTIFIED"})
        residual = {"detected": bool(signals), "signals": signals}

        gate = {
            "blocked": redacted.status == "needs_review",
            "released_by_reviewer": bool(
                redacted.status != "needs_review" and redacted.review_reasons
                and approved_sha256 == redacted.redacted_sha256
            ),
            "reason_count": len(redacted.review_reasons),
        }

        calls = redacted.calls
        tokens = {
            kind: sum(getattr(call, f"{kind}_tokens") or 0 for call in calls)
            for kind in ("input", "output", "thinking", "total")
        } | {
            "model_calls": len(calls),
            "failed_calls": sum(not call.succeeded for call in calls),
            "calls_without_usage": sum(call.total_tokens is None for call in calls),
        }

    document_type = extraction.document_type if extraction else None
    error_code = result.document.error_code or (extraction.error_code if extraction else None)
    return {
        "event": "document_processed",
        "document_id": result.document.document_id,
        "reviewed_document_id": reviewed_document_id,
        "document_type": document_type.value if document_type else None,
        "model": _safe(extraction.model if extraction else None, _MODEL),
        "kpi": {
            "processing_duration_ms": result.total_ms,
            "stage_duration_ms": result.stage_ms,
            "pii_redactions": redactions,
            "gemini_tokens": tokens,
        },
        "kri": {
            "residual_pii": residual,
            "privacy_gate": gate,
            "financial_reconciliation": {
                "status": financial_status,
                "failed": financial_status == "Failed",
                "reason_codes": [
                    _safe(code, _REASON_CODE) for code in validation.reason_codes
                ] if validation else [],
            },
            "human_review": {
                "decision": result.decision,
                "required": result.decision == "HUMAN_REVIEW",
            },
        },
        "error_code": _safe(error_code, _ERROR_CODE),
    }


def log_interrupted(
    document_id: str, *, stage: str, duration_ms: float, reviewed_document_id: str | None = None,
):
    """A run stopped before it finished. Gemini may have been called, and the
    token count for those calls is not known.
    """
    logger.warning("document_interrupted", extra={"audit": {
        "event": "document_interrupted",
        "document_id": document_id,
        "reviewed_document_id": reviewed_document_id,
        "stage": stage,
        "kpi": {"processing_duration_ms": duration_ms, "gemini_tokens": None},
    }})


def log_document(
    result: PipelineResult,
    *,
    financial_status: str,
    approved_sha256: str | None = None,
    reviewed_document_id: str | None = None,
):
    """Write the audit record. A logging fault never stops document processing."""
    try:
        record = _record(result, financial_status, approved_sha256, reviewed_document_id)
        kri = record["kri"]
        if result.decision == "ERROR":
            level = logging.ERROR
        elif (result.decision == "HUMAN_REVIEW" or kri["financial_reconciliation"]["failed"]
              or (kri["residual_pii"] or {}).get("detected")):
            level = logging.WARNING
        else:
            level = logging.INFO
        logger.log(level, "document_processed", extra={"audit": record})
    except Exception as error:  # the exception text could quote input: type only
        logger.error(
            "audit_record_failed",
            extra={"audit": {"event": "audit_record_failed", "error_type": type(error).__name__}},
        )
