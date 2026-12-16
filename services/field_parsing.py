"""Turn model-reported strings into typed values that are present in the source.

A value that cannot be found in the text sent to the model becomes ``None``, so
an invented or calculated figure never reaches later steps.
"""

import datetime
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from schemas.document_schema import (
    BankStatement,
    RawBankStatement,
    RawReimbursement,
    RawTransaction,
    Reimbursement,
    StatedAmount,
    Transaction,
)

_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{2,3})*(?:\.\d+)?(?![\d])")
_AMOUNT_TEXT = re.compile(
    r"^(?P<open>\()?(?P<sign>[-+−])?(?:USD|INR|EUR|GBP|Rs\.?|[$₹€£])?(?P<sign2>[-+−])?"
    r"(?P<number>\d+(?:,\d{2,3})*(?:\.\d+)?|\.\d+)(?:USD|INR|EUR|GBP)?(?P<suffix>-|CR|DR)?\)?$",
    re.IGNORECASE,
)
_MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1)}
_MONTH = r"(?P<mon>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"\b(?P<y>\d{4})[-/.](?P<m>\d{1,2})[-/.](?P<d>\d{1,2})\b",
    r"\b(?P<a>\d{1,2})[-/.](?P<b>\d{1,2})(?:[-/.](?P<y>\d{4}|\d{2}))?\b",
    rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?[ -]{_MONTH}(?:[ -,]+(?P<y>\d{{4}}))?",
    rf"\b{_MONTH} (?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?:,? (?P<y>\d{{4}}))?",
)]
_CURRENCY_MARKS = {
    "USD": r"\bUSD\b|\$", "INR": r"\bINR\b|₹|\bRs\.?(?=\s?\d)|\brupees?\b",
    "EUR": r"\bEUR\b|€", "GBP": r"\bGBP\b|£",
}


_DASHES = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")
                        | {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
_PLACEHOLDER = re.compile(r"\[\s*([A-Za-z]+(?:[ _]+[A-Za-z]+)*)\s*\]")

# A transaction row starts with a date. Without a year, only "/" or "-" count,
# so that an amount such as 12.00 is not read as a date.
_ROW_DATE = re.compile(
    r"^(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2})|\d{1,2}[/-]\d{1,2}"
    rf"|{_MONTH} \d{{1,2}}(?:,? \d{{4}})?|\d{{1,2}}[ -]{_MONTH.replace('mon', 'mon2')}(?:[ -]\d{{4}})?)(?![\w.,/])\s*",
    re.IGNORECASE,
)
_CELL = (r"\(?[-+\u2212]?(?:[$₹€£][ \t]?)?[-+\u2212]?(?:\d{1,3}(?:,\d{2,3})+|\d+)\.\d{2}\)?"
         r"(?:-(?![\w])|[ \t]?(?:CR|DR)\b)?")
_TRAILING_CELLS = re.compile(rf"(?:(?:^|[ \t]+){_CELL})+[ \t]*$", re.IGNORECASE)
# Lines that can never continue the description above them.
_NOT_CONTINUATION = re.compile(
    r"\b(?:total|subtotal|balance|statement|page|summary|activity|continued|date description|"
    r"deposits and|withdrawals and)\b", re.IGNORECASE)


def _fold(text: str) -> str:
    """A form for comparing text only; extracted values are never rewritten from it.

    NFKC is safe here because it is never applied to amounts or dates.
    """
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).replace("\u00ad", "")
    text = _PLACEHOLDER.sub(lambda m: "[" + re.sub(r"[ _]+", "_", m[1]) + "]", text)
    return " ".join(text.split()).casefold()


def _contains(haystack: str, needle: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack))


def _in_order(haystack: str, needle: str) -> bool:
    words = iter(haystack.split())
    return all(word in words for word in needle.split())


@dataclass
class _Row:
    """One transaction as printed: its date, figures and description lines."""

    date: tuple[int | None, int, int]
    lines: list[str]  # description text, one item per printed line
    raw: list[str]
    amounts: set[Decimal]


def _date_keys(text: str) -> set[tuple[int | None, int, int]]:
    dates = set()
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            parts = match.groupdict()
            year = int(parts["y"]) if parts.get("y") else None
            if year is not None and year < 100:
                year += 2000
            if parts.get("a"):  # day/month order is ambiguous: allow both
                a, b = int(parts["a"]), int(parts["b"])
                dates.update({(year, a, b), (year, b, a)})
            else:
                month = int(parts["m"]) if parts.get("m") else _MONTHS[parts["mon"].lower()]
                dates.add((year, month, int(parts["d"])))
    return dates


def _source_rows(text: str) -> list[_Row]:
    rows: list[_Row] = []
    current = None
    for line in text.split("\n"):
        line = line.strip()
        start = _ROW_DATE.match(line)
        if start:
            rest = line[start.end():]
            while again := _ROW_DATE.match(rest):  # posting date after the transaction date
                rest = rest[again.end():]
            current = []
            for key in _date_keys(start[0]):
                current.append(_Row(key, [], [], set()))
            rows.extend(current)
        elif not current or not line or _NOT_CONTINUATION.search(line) or len(current[0].raw) > 3:
            current = None
            continue
        else:
            rest = line
        description = " ".join(_TRAILING_CELLS.sub("", rest).split())
        figures = {Decimal(m[0].replace(",", "")) for m in _NUMBER.finditer(rest)}
        for row in current:
            row.raw.append(rest)
            row.amounts |= figures
            if description:
                row.lines.append(description)
    return rows


def parse_amount(value: str | None) -> Decimal | None:
    """Parse a printed amount such as ``$1,250.00``, ``(45.00)`` or ``90.00 DR``."""
    if value is None:
        return None
    match = _AMOUNT_TEXT.match(re.sub(r"\s+", "", value))
    if not match:
        return None
    try:
        amount = Decimal(match["number"].replace(",", ""))
    except InvalidOperation:
        return None
    negative = (
        match["open"] or match["sign"] in ("-", "−") or match["sign2"] in ("-", "−")
        or (match["suffix"] or "").upper() in ("-", "DR")
    )
    return -amount if negative else amount


class Source:
    """The redacted text, indexed for verifying extracted values."""

    def __init__(self, text: str):
        self.text = text
        self.squashed = _fold(text)
        self.rows = _source_rows(text)
        self.amounts = {Decimal(m[0].replace(",", "")) for m in _NUMBER.finditer(text)}
        self.dates = _date_keys(text)

    def amount(self, value: str | None) -> Decimal | None:
        amount = parse_amount(value)
        return amount if amount is not None and abs(amount) in self.amounts else None

    def date(self, value: str | None) -> datetime.date | None:
        try:
            date = datetime.date.fromisoformat(value or "")
        except ValueError:
            return None
        found = {(date.year, date.month, date.day), (None, date.month, date.day)} & self.dates
        return date if found else None

    def string(self, value: str | None) -> str | None:
        value = " ".join((value or "").split())
        return value if value and _fold(value) in self.squashed else None

    def description(self, value: str | None, row: Transaction) -> tuple[str | None, bool]:
        """``(description, supported)`` for one transaction.

        Where the source row can be identified by its date and figures, the
        description is taken from that row's own text. ``supported`` is False
        when the model's wording is not in it.
        """
        wanted = _fold(value or "")
        matches = self._rows_for(row)
        if not matches:  # no row layout: the words must appear together in the text
            text = " ".join((value or "").split())
            found = bool(wanted) and _contains(self.squashed, wanted)
            return (text if found else None), found or not wanted

        found = []
        for match in matches:
            for count in range(1, len(match.lines) + 1):
                candidate = " ".join(match.lines[:count])
                folded = _fold(candidate)
                if wanted and (_contains(folded, wanted) or _in_order(folded, wanted)):
                    found.append(candidate)
                    break
        if not found and wanted:  # wording that includes a figure inside the row
            if any(_contains(_fold(" ".join(match.raw)), wanted) for match in matches):
                return " ".join(value.split()), True
        if len({_fold(item) for item in found}) == 1:
            return found[0], True
        if found:  # several rows fit: keep the model's words only if printed as such
            text = " ".join(value.split())
            return (text, True) if _contains(self.squashed, wanted) else (None, False)
        firsts = {match.lines[0] for match in matches if match.lines}
        return (firsts.pop() if len(firsts) == 1 else None), not wanted

    def _rows_for(self, row: Transaction) -> list[_Row]:
        amount = row.debit if row.debit is not None else row.credit
        if row.date is None or amount is None:
            return []
        figures = {abs(amount)}
        if row.running_balance is not None:
            figures.add(abs(row.running_balance))
        keys = {(row.date.year, row.date.month, row.date.day), (None, row.date.month, row.date.day)}
        return [item for item in self.rows if item.date in keys and figures <= item.amounts]

    def stated(self, kind: str) -> Callable:
        """Checker for a reported total: the amount must be in the text."""

        def check(raw) -> StatedAmount | None:
            amount = self.amount(raw.amount) if raw else None
            if amount is None:
                return None
            return StatedAmount(
                amount=amount, kind=kind,
                label=self.string(raw.label), evidence=self.string(raw.evidence),
            )

        return check

    def currency(self, value: str | None) -> str | None:
        code = (value or "").strip().upper()
        pattern = _CURRENCY_MARKS.get(code) or (rf"\b{code}\b" if re.fullmatch("[A-Z]{3}", code) else None)
        return code if pattern and re.search(pattern, self.text, re.IGNORECASE) else None


def _verify(source: Source, raw, fields: dict, warnings: list[str], prefix: str = "") -> dict:
    """Apply one checker per field, noting values the model gave that were dropped."""
    values = {}
    for name, check in fields.items():
        given = getattr(raw, name)
        values[name] = check(given)
        blank = given in (None, "") or getattr(given, "amount", "set") is None
        if values[name] is None and not blank:
            warnings.append(f"{prefix}{name}: value not found in the document; set to null.")
    return values


def _same_row(first: RawTransaction, second: RawTransaction, a: Transaction, b: Transaction) -> bool:
    if (a.date, a.credit) != (b.date, b.credit) or (a.debit, a.credit) == (None, None):
        return False
    x, y = (" ".join((r.description or "").split()).casefold() for r in (first, second))
    if a.debit != b.debit:
        # Sections may print the same debit with and without a minus sign.
        if None in (a.debit, b.debit) or abs(a.debit) != abs(b.debit) or x != y:
            return False
    balances = (a.running_balance, b.running_balance)
    if None not in balances and balances[0] != balances[1]:
        return False
    return x in y or y in x


def deduplicate(raw: list[RawTransaction], parsed: list[Transaction]) -> tuple[list[Transaction], int]:
    """Drop rows that a statement repeats in another section.

    Identical rows within one section are separate transactions and are kept,
    unless their running balance is also identical.
    """
    kept: list[tuple[RawTransaction, Transaction, set]] = []
    removed = 0
    for row, value in zip(raw, parsed):
        section = (row.section or "").strip().casefold()
        for index, (other_row, other, sections) in enumerate(kept):
            same_balance = value.running_balance is not None and other.running_balance == value.running_balance
            if (section not in sections or same_balance) and _same_row(other_row, row, other, value):
                if other.running_balance is None and value.running_balance is not None:
                    other = value
                kept[index] = (other_row, other, sections | {section})
                removed += 1
                break
        else:
            kept.append((row, value, {section}))
    return [value for _, value, _ in kept], removed


def build_bank_statement(raw: RawBankStatement, text: str) -> tuple[BankStatement, list[str], int]:
    source, warnings = Source(text), []
    amounts = dict.fromkeys(
        ("opening_balance", "total_deposits", "total_withdrawals", "interest_earned",
         "service_charges", "closing_balance"), source.amount)
    values = _verify(source, raw, {
        "bank_name": source.string,
        "statement_start_date": source.date,
        "statement_end_date": source.date,
        "currency": source.currency,
        **amounts,
    }, warnings)
    rows = []
    for number, row in enumerate(raw.transactions, start=1):
        parsed = Transaction(**_verify(source, row, {
            "date": source.date,
            "debit": source.amount,
            "credit": source.amount,
            "running_balance": source.amount,
        }, warnings, prefix=f"transaction {number} "))
        parsed.description, supported = source.description(row.description, parsed)
        if not supported:
            warnings.append(f"transaction {number} description: " + (
                "value not found in the document; set to null." if parsed.description is None
                else "not found in the source row; replaced with the row's own text."))
        parsed.printed = _printed(row, parsed, ("debit", "credit", "running_balance"))
        rows.append(parsed)
    transactions, removed = deduplicate(raw.transactions, rows)
    return BankStatement(**values, printed=_printed(raw, values, amounts),
                         transactions=transactions), warnings, removed


def _printed(raw, verified, names) -> dict[str, str]:
    """The extracted strings behind each verified amount, for traceability."""
    get = verified.get if isinstance(verified, dict) else lambda name: getattr(verified, name)
    return {name: getattr(raw, name) for name in names if get(name) is not None}


def build_reimbursement(raw: RawReimbursement, text: str) -> tuple[Reimbursement, list[str]]:
    source, warnings = Source(text), []
    values = _verify(source, raw, {
        "reference_id": source.string,
        "request_date": source.date,
        "requested_amount": source.amount,
        "expense_category": source.string,
        "currency": source.currency,
        "claimed_amount": source.stated("claimed"),
        "receipt_total": source.stated("receipt"),
        "email_stated_amount": source.stated("email"),
    }, warnings)
    others = None
    if raw.other_stated_totals is not None:
        others = [item for item in map(source.stated("other"), raw.other_stated_totals) if item]
        if len(others) < len(raw.other_stated_totals):
            warnings.append("other_stated_totals: value not found in the document; dropped.")
    return Reimbursement(**values, other_stated_totals=others), warnings
