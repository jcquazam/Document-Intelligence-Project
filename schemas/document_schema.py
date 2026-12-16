"""Pydantic schemas for document processing."""

import datetime
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

FileType = Literal["pdf", "png", "jpeg", "txt"]
ExtractionMethod = Literal["native_text", "ocr", "hybrid", "plain_text"]
ProcessingStatus = Literal["success", "failed"]


class ProcessedDocument(BaseModel):
    """Result of ingesting one document.

    On failure, ``processing_status`` is ``"failed"``, ``extracted_text`` is
    empty and ``error_code`` / ``error_message`` say why. Fields that could not
    be determined before the failure are ``None``.
    """

    document_id: str
    filename: str
    file_type: FileType | None = None
    page_count: int = 0
    extraction_method: ExtractionMethod | None = None
    extracted_text: str = ""
    character_count: int = 0
    processing_time_ms: float = 0.0
    checksum: str | None = Field(default=None, description="SHA-256 of the file bytes")
    processing_status: ProcessingStatus
    error_code: str | None = None
    error_message: str | None = None
    ocr_pages: list[int] = Field(default_factory=list, description="1-based page numbers")
    warnings: list[str] = Field(default_factory=list)


class RedactionResult(BaseModel):
    """Redacted text and counts. Deliberately holds none of the original values."""

    redacted_text: str
    counts: dict[str, int] = Field(description="Number of redactions per category")
    uncertain: list[str] = Field(
        default_factory=list, exclude=True,
        description="Why a person should check the result. Never quotes document values.",
    )

    @property
    def total(self) -> int:
        return sum(self.counts.values())


class DocumentType(str, Enum):
    BANK_STATEMENT = "BANK_STATEMENT"
    REIMBURSEMENT_REQUEST = "REIMBURSEMENT_REQUEST"
    UNKNOWN = "UNKNOWN"


# --- Model-facing schemas -------------------------------------------------
# Every field is required but nullable, so the model must say null explicitly.
# Values are strings copied from the document; they are parsed and verified
# locally, never trusted as numbers.


class Classification(BaseModel):
    document_type: DocumentType


class RawTransaction(BaseModel):
    section: str | None = Field(description="Heading the row is listed under")
    date: str | None = Field(description="YYYY-MM-DD")
    description: str | None
    debit: str | None = Field(description="Money out, exactly as printed")
    credit: str | None = Field(description="Money in, exactly as printed")
    running_balance: str | None


class RawBankStatement(BaseModel):
    bank_name: str | None
    statement_start_date: str | None = Field(description="YYYY-MM-DD")
    statement_end_date: str | None = Field(description="YYYY-MM-DD")
    opening_balance: str | None
    total_deposits: str | None
    total_withdrawals: str | None
    interest_earned: str | None
    service_charges: str | None
    closing_balance: str | None
    currency: str | None = Field(description="ISO 4217 code")
    transactions: list[RawTransaction]


class RawStatedAmount(BaseModel):
    amount: str | None = Field(description="Exactly as printed")
    label: str | None = Field(description="Words that label this total")
    evidence: str | None = Field(description="The line it appears on, copied exactly")


class RawReimbursement(BaseModel):
    reference_id: str | None
    request_date: str | None = Field(description="YYYY-MM-DD")
    requested_amount: str | None
    expense_category: str | None
    currency: str | None = Field(description="ISO 4217 code")
    claimed_amount: RawStatedAmount | None
    receipt_total: RawStatedAmount | None
    email_stated_amount: RawStatedAmount | None
    other_stated_totals: list[RawStatedAmount] | None


# --- Verified results -----------------------------------------------------


class Transaction(BaseModel):
    date: datetime.date | None = None
    description: str | None = None
    debit: Decimal | None = None
    credit: Decimal | None = None
    running_balance: Decimal | None = None
    printed: dict[str, str] = Field(default_factory=dict, description="Amounts exactly as extracted")


class BankStatement(BaseModel):
    bank_name: str | None = None
    statement_start_date: datetime.date | None = None
    statement_end_date: datetime.date | None = None
    opening_balance: Decimal | None = None
    total_deposits: Decimal | None = None
    total_withdrawals: Decimal | None = None
    interest_earned: Decimal | None = None
    service_charges: Decimal | None = None
    closing_balance: Decimal | None = None
    currency: str | None = None
    transactions: list[Transaction] = Field(default_factory=list)
    printed: dict[str, str] = Field(default_factory=dict, description="Amounts exactly as extracted")


class StatedAmount(BaseModel):
    """A total the document states, with where it came from."""

    amount: Decimal
    kind: Literal["claimed", "receipt", "email", "other"]
    label: str | None = None
    evidence: str | None = Field(default=None, description="Line of redacted text")
    currency: str | None = None
    found_by: Literal["document_text", "gemini"] = "gemini"


class Reimbursement(BaseModel):
    reference_id: str | None = None
    request_date: datetime.date | None = None
    requested_amount: Decimal | None = None
    expense_category: str | None = None
    currency: str | None = None
    claimed_amount: StatedAmount | None = None
    receipt_total: StatedAmount | None = None
    email_stated_amount: StatedAmount | None = None
    other_stated_totals: list[StatedAmount] | None = None


class ModelCall(BaseModel):
    """One request to the model, successful or not."""

    step: str
    latency_ms: float
    succeeded: bool
    model_version: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    total_tokens: int | None = None


class ExtractionResult(BaseModel):
    """Outcome of extraction. Holds redacted text only."""

    status: Literal["success", "needs_review", "failed"]
    document_type: DocumentType | None = None
    bank_statement: BankStatement | None = None
    reimbursement: Reimbursement | None = None
    redacted_text: str = ""
    redacted_sha256: str | None = None
    redaction_counts: dict[str, int] = Field(default_factory=dict)
    review_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    duplicates_removed: int = 0
    model: str | None = None
    calls: list[ModelCall] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None


class Finding(BaseModel):
    """One validation message with its reason code, so it can be grouped."""

    code: str
    message: str


class ValidationResult(BaseModel):
    """Deterministic checks on an extraction. No model is involved."""

    document_id: str
    validation_status: Literal["PASSED", "FAILED", "INCOMPLETE"]
    expected_closing_balance: Decimal | None = None
    actual_closing_balance: Decimal | None = None
    reconciliation_difference: Decimal | None = None
    conflicting_values: list[StatedAmount] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    normalizations: list[str] = Field(
        default_factory=list, description="Signs changed for the arithmetic; extraction keeps the originals"
    )
    review_required: bool


class PipelineResult(BaseModel):
    """Everything the UI shows for one document. Holds redacted text only."""

    decision: Literal["ACCEPTED", "HUMAN_REVIEW", "ERROR"]
    reasons: list[str] = Field(default_factory=list)
    document: ProcessedDocument
    extraction: ExtractionResult | None = None
    validation: ValidationResult | None = None
    total_ms: float
    stage_ms: dict[str, float] = Field(default_factory=dict)
