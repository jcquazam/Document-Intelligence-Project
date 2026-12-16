"""Local check for signs that redaction may be incomplete.

Runs before anything is sent to Gemini. Reasons never quote document values.
It catches common leftovers only and cannot prove that text is free of PII.

``clear_for_model`` is the only way to obtain the ``Cleared`` text that the
extraction agent will send, so every model call passes the same gate.
"""

import hashlib
import re
from dataclasses import dataclass

from schemas.document_schema import RedactionResult
from services.pii_redaction import PAYEE, ROW_START, header_name_candidates, is_bank_statement

_SAFE_NUMBERS = re.compile(
    r"\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})\b"  # dates
    r"|\b(?:REQ|REF|INV|CLM|EXP)[-/][\w/-]+"  # business reference IDs
    r"|\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+\.\d{2}\b"  # amounts
)
_LONG_NUMBER = re.compile(r"\d(?:[ -]?\d){7,}")
_HONORIFIC = re.compile(r"\b(?:Mr|Mrs|Ms|Mx|Dr)\.?[ \t]+[A-Z][a-z]+")
# A personal-role label still followed by two capitalised words: the redaction
# rules missed it, typically because OCR damaged the punctuation.
_UNREDACTED_ROLE = re.compile(
    r"(?i:approver|approved[ \t]+by|requester|requestor|claimant|applicant|beneficiary|payee|"
    r"card[ \t]*holder|account[ \t]*holder|(?:customer|employee)[ \t]+name)"
    r"(?i:[ \t]+name)?[^A-Za-z0-9\n\[]{1,6}[A-Z][A-Za-z'’-]+[ \t]+[A-Z][A-Za-z'’-]+"
)
_PAYMENT_PARTY = re.compile(
    r"\b(?i:transfer|payment|zelle|venmo|upi|neft|imps|cheque|check|paid)\b[^\n\[]{0,20}?"
    r"\b(?i:to|from)\b[ \t:/-]+(?:[A-Z][a-z]+|[A-Z]{2,})[ \t]+(?:[A-Z][a-z]+|[A-Z]{2,})"
)


def review_reasons(redacted_text: str) -> list[str]:
    """Why a person should check this redacted text before it leaves the machine."""
    reasons = []
    if "[CUSTOMER_NAME]" not in redacted_text:
        reasons.append("No person's name was identified, so one may still be in the text.")
    if "@" in redacted_text:
        reasons.append("Text resembling an email address remains.")
    if _LONG_NUMBER.search(_SAFE_NUMBERS.sub(" ", redacted_text)):
        reasons.append("A long number that could be an identifier remains.")
    if _HONORIFIC.search(redacted_text):
        reasons.append("A title followed by a possible name remains.")
    if _UNREDACTED_ROLE.search(redacted_text.replace(PAYEE, "|")):
        reasons.append("A name label is still followed by what looks like a name.")
    if _PAYMENT_PARTY.search(redacted_text):
        reasons.append("A transaction description may name a person.")
    if is_bank_statement(redacted_text) and header_name_candidates(redacted_text):
        reasons.append("The statement header has a line that could be a name.")
    return reasons


# --- Second, independent check ---------------------------------------------
# Deliberately shares no patterns with the redaction rules, so that a gap in one
# is not automatically a gap in the other.

_HARMLESS = re.compile(
    r"\[[A-Z_]+\]"
    r"|\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2}))\b"
    r"|\b(?i:REQ|REF|INV|CLM|EXP)[-/][\w/-]+"
    r"|\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+\.\d{2}\b"
)
_RESIDUAL = [
    ("A long number remains.", re.compile(r"\d{7,}")),
    ("A masked account or card suffix remains.",
     re.compile(r"(?:[x*•#]{2,}[ -]?\d{3,}|\bx\d{4}\b|(?<![\w*])\*\d{4}(?![\d/.,-])"
                r"|\b(?:card|crd|visa|mastercard|amex)\b[^\n\d\[]{0,12}\d{4}(?![\d/.,-]))", re.I)),
    ("A labelled identifier remains.",
     re.compile(r"\b(?:ppd|indn|ind id|co id|trace|payroll id|employee id|ssn|acct|account|routing)\b"
                r"[^\n\[]{0,8}?\d{4,}(?![.,/-]\d)", re.I)),
    ("A phone or social security number shape remains.",
     re.compile(r"(?<![\d.,])(?:\(\d{3}\)[ .-]?|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\d)|\b\d{3}-\d{2}-\d{4}\b")),
    ("A street address or post box remains.",
     re.compile(r"(?<![\w.,/-])\d{1,6}[A-Z]?[ \t]+(?:[A-Z][\w'.]*[ \t]+){1,4}"
                r"(?:street|road|avenue|ave|lane|drive|boulevard|blvd)\b|\bp\.?o\.? ?box \d", re.I)),
    ("A state and postal code remain.", re.compile(r"\b[A-Z]{2}[ \t]+\d{5}(?:-\d{4})?(?![\d.,])")),
    ("A person named on a payment entry may remain.",
     re.compile(r"\bINDN[ \t]*:?[ \t]*[A-Za-z]{2,}", re.I)),
]
_CAPITAL_PAIR = re.compile(r"\b[A-Z]{2,}(?:[ \t]+[A-Z]\.?)?[ \t,]+[A-Z]{2,}\b")
_HEADINGS = frozenset(
    "BANK BANKING NATIONAL FEDERAL SAVINGS CHECKING ACCOUNT STATEMENT SUMMARY CUSTOMER SERVICE "
    "MONTHLY CREDIT UNION TRUST FINANCIAL EXAMPLE BALANCE DATE DESCRIPTION DEBIT OPENING CLOSING "
    "TOTAL DEPOSITS WITHDRAWALS PAGE OF THE IMPORTANT INFORMATION PERIOD CURRENCY NUMBER".split()
)


def residual_pii(redacted_text: str) -> list[str]:
    """What still looks personal in text that has already been redacted."""
    text = _HARMLESS.sub(" | ", redacted_text)
    reasons = [reason for reason, pattern in _RESIDUAL if pattern.search(text)]
    if is_bank_statement(redacted_text):
        lines = [line for line in redacted_text.split("\n") if line.strip()][:25]
        for index, line in enumerate(lines):
            near = "\n".join(lines[max(index - 3, 0) : index + 4])
            if "[ADDRESS]" not in near and not re.search(r"customer service", line, re.I):
                continue
            if any(not set(re.findall(r"[A-Z]{2,}", pair)) & _HEADINGS
                   for pair in _CAPITAL_PAIR.findall(re.sub(r"\[[A-Z_]+\]", " | ", line))):
                reasons.append("Capitalised words near the address could be a name.")
                break
    if _p2p_names(redacted_text):
        reasons.append("A peer-to-peer payment line may name a person.")
    return reasons


_P2P = re.compile(r"\b(?:zelle|venmo|cash ?app|apple cash|paypal|upi|imps|neft)\b", re.I)
_P2P_WORDS = frozenset(
    "ZELLE VENMO CASH APP APPLE PAYPAL UPI IMPS NEFT PAYMENT TRANSFER CONF CONFIRMATION TO FROM ON "
    "INSTANT MONEY SENT RECEIVED ONLINE MOBILE REF CREDIT DEBIT".split()
)


# Wording of service terms and company names, ignored only outside transaction rows.
_TERMS_WORDS = frozenset(
    "SERVICE SERVICES AGREEMENT NOTICE PRIVACY TERMS CONDITIONS DISCLOSURE DIGITAL".split())
_COMPANY = re.compile(r"(?:\b[A-Z][a-z]+[ \t]+){1,3}(?:Services,?[ \t]+)?(?:LLC|Inc\b|Corporation)")
_NAME_PAIR = re.compile(r"\b[A-Z][A-Za-z'’-]+[ \t,]+[A-Z][A-Za-z'’-]+\b")
# City and state after a name that has already been removed: "[PAYEE]* Town ST Card".
_PLACE_AFTER_PAYEE = re.compile(
    r"(?<=\[PAYEE\]\*)[ \t]*[A-Z][A-Za-z]+(?:[ \t][A-Z][A-Za-z]+)?[ \t]+[A-Z]{2}(?=[ \t]+Card\b)")


def _payment_rows(text: str) -> list[tuple[str, bool]]:
    """``(text, is a transaction)``, with a wrapped description joined to its row."""
    rows: list[tuple[str, bool]] = []
    wrapped = 0
    for line in text.split("\n"):
        if ROW_START.match(line):
            rows.append((line, True))
            wrapped = 2
        elif wrapped and line.strip():
            rows[-1] = (f"{rows[-1][0]} {line}", True)
            wrapped -= 1
        else:
            rows.append((line, bool(re.search(r"\d\.\d{2}(?!\d)", line))))
            wrapped = 0
    return rows


def _p2p_names(text: str) -> bool:
    """A name, or part of one, on a person-to-person payment."""
    for row, transaction in _payment_rows(text):
        if not _P2P.search(row):
            continue
        # A word left straight after a removed name is probably the rest of it.
        if transaction and re.search(r"\[PAYEE\][ \t,]+[A-Z][a-z]+\b", row):
            return True
        if not transaction:
            row = _COMPANY.sub(" | ", row)
        words = re.sub(r"\[[A-Z_]+\]", " | ", _PLACE_AFTER_PAYEE.sub(" | ", row))
        # Payment words are cut out first, so that they cannot hide half a name.
        words = re.sub(r"\b[A-Za-z]+\b",
                       lambda m: "|" if m[0].upper() in _P2P_WORDS else m[0], words)
        for pair in _NAME_PAIR.findall(words):
            found = set(re.findall(r"[A-Z]+", pair.upper()))
            if transaction or not found & _TERMS_WORDS:
                return True
    return False


# --- The gate ---------------------------------------------------------------

@dataclass(frozen=True)
class Cleared:
    """Redacted text that passed the gate, or that a person released."""

    text: str


def clear_for_model(
    redaction: RedactionResult, approved_sha256: str | None = None
) -> tuple[Cleared | None, list[str]]:
    """``(cleared text or None, reasons for review)``. Any reason blocks sending
    until a person approves this exact text by its SHA-256.
    """
    text = redaction.redacted_text
    reasons = list(dict.fromkeys(
        [*review_reasons(text), *redaction.uncertain, *residual_pii(text)]))
    released = approved_sha256 == hashlib.sha256(text.encode()).hexdigest()
    return (Cleared(text) if not reasons or released else None), reasons
