"""Deterministic financial validation and conflict detection.

Pure Python with ``Decimal``. Gemini's output is one input; the redacted source
text is read independently, so an omitted figure can still be caught. A missing
amount is never treated as zero.
"""

import re
from collections import Counter
from decimal import Decimal

from schemas.document_schema import (
    BankStatement,
    DocumentType,
    ExtractionResult,
    Finding,
    Reimbursement,
    StatedAmount,
    Transaction,
    ValidationResult,
)
from services.field_parsing import parse_amount

_DATE = re.compile(r"\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})\b")
_CURRENCIES = {
    "USD": r"\bUSD\b|\$", "INR": r"\bINR\b|₹|\bRs\.?(?=\s?\d)",
    "EUR": r"\bEUR\b|€", "GBP": r"\bGBP\b|£",
}
_MARK = r"(?:\b(?:USD|INR|EUR|GBP|Rs\.?)|[$₹€£])"
_NUMBER = r"\d+(?:,\d{2,3})*(?:\.\d+)?"
# Money is a number with a currency mark, thousands separators or two decimals.
_MONEY = re.compile(
    rf"(?:{_MARK}\s?-?{_NUMBER}|(?<![\w.,-])-?(?:\d{{1,3}}(?:,\d{{2,3}})+(?:\.\d+)?|\d+\.\d{{2}})(?![\d.,]*\d))",
    re.IGNORECASE,
)
_BARE_AFTER_LABEL = re.compile(rf"^\s*(?:[:=\-]|\bis\b)\s*({_NUMBER})\s*$", re.IGNORECASE)

# Wording that states a total for the whole request. Items never match.
_TOTALS = [
    ("receipt", r"(?<![^\W_])receipts?[ \t]+total\b|(?<![^\W_])total[ \t]+(?:of[ \t]+)?(?:all[ \t]+)?receipts\b"),
    ("claimed",
     r"(?<![^\W_])(?:total[ \t]+)?(?:amount[ \t]+(?:claimed|requested)|(?:claimed|requested)[ \t]+amount)\b"
     r"|(?<![^\W_])total[ \t]+claim(?:ed)?\b|(?<![^\W_])claim[ \t]+total\b|(?<![^\W_])reimbursement[ \t]+(?:amount|total)\b"),
    ("other",
     r"(?<![^\W_])(?:total[ \t]+)?amount[ \t]+(?:to[ \t]+be[ \t]+(?:paid|reimbursed)|payable|due)\b"
     r"|(?<![^\W_])(?:grand[ \t]+total|total[ \t]+(?:amount|reimbursement|payable|due|expenses?))\b"
     r"|^[\W_]*total\b(?=[ \t]*(?:[:=\-]|is\b|(?:USD|INR|EUR|GBP|Rs)\b|[$₹€£\d]))"
     r"|(?<![^\W_])please[ \t]+(?:reimburse|pay)\b"),
]
_QUOTED = re.compile(r"\b(?:e-?mail|mail|letter|message|covering|cover[ \t]+note)\b", re.IGNORECASE)
# Figures that are totals of something other than this request.
_NOT_THIS_CLAIM = re.compile(
    r"\b(?:sub-?total|limit|budget|maximum|policy|previous|year[ \t]+to[ \t]+date|balance)\b",
    re.IGNORECASE,
)
_TOTAL_WORDS = re.compile(r"total|claim|request|reimburs|paid|pay|due", re.IGNORECASE)


class _Report:
    def __init__(self):
        self.failures: dict[str, list[str]] = {}
        self.missing: list[str] = []
        self.review: list[str] = []
        self.warnings: list[str] = []
        self.codes: list[str] = []
        self.values: dict = {}
        self.findings: list[Finding] = []
        self.normalizations: list[str] = []

    def _code(self, code: str, message: str):
        self.findings.append(Finding(code=code, message=message))
        if code not in self.codes:
            self.codes.append(code)

    def fail(self, code: str, message: str):
        self._code(code, message)
        self.failures.setdefault(code, []).append(message)

    def incomplete(self, code: str, message: str):
        self._code(code, message)
        self.missing.append(message)

    def flag(self, code: str, message: str):
        """Ambiguous: needs a person, but is not proof of an error."""
        self._code(code, message)
        self.review.append(code)
        self.warnings.append(message)

    def result(self, document_id: str) -> ValidationResult:
        status = "FAILED" if self.failures else "INCOMPLETE" if self.missing else "PASSED"
        return ValidationResult(
            document_id=document_id,
            validation_status=status,
            validation_errors=[m for group in self.failures.values() for m in group] + self.missing,
            warnings=self.warnings,
            reason_codes=self.codes,
            findings=self.findings,
            normalizations=self.normalizations,
            review_required=status != "PASSED" or bool(self.review),
            **self.values,
        )


def _currencies(text: str) -> set[str]:
    return {code for code, pattern in _CURRENCIES.items() if re.search(pattern, text, re.IGNORECASE)}


def _money_in(segment: str) -> tuple[Decimal, str] | None:
    found = _MONEY.search(_DATE.sub(" ", segment))
    if found:
        amount = parse_amount(found[0])
        if amount is not None:
            return amount, found[0]
    bare = _BARE_AFTER_LABEL.match(segment)
    return (parse_amount(bare[1]), bare[1]) if bare else None


def find_stated_totals(text: str) -> list[StatedAmount]:
    """Totals stated in the text, found without any help from the model."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    found = []
    for index, line in enumerate(lines):
        for kind, pattern in _TOTALS:
            label = re.search(pattern, line, re.IGNORECASE)
            if not label:
                continue
            if _NOT_THIS_CLAIM.search(line):
                break
            after = line[label.end():]
            money = _money_in(after) or _money_in(line[: label.start()])
            evidence = line
            if not money and index + 1 < len(lines):  # value wrapped to the next line
                following = lines[index + 1]
                if _MONEY.match(following) or re.fullmatch(_NUMBER, following) or line.endswith(" is"):
                    money = _money_in(following) or _money_in(f": {following}")
                    evidence = f"{line} {following}"
            if money:
                currency = _currencies(money[1])
                found.append(StatedAmount(
                    amount=money[0],
                    kind="email" if kind == "other" and _QUOTED.search(line) else kind,
                    label=label[0].strip(" :"),
                    evidence=evidence,
                    currency=currency.pop() if currency else None,
                    found_by="document_text",
                ))
            break  # one total per line: the most specific wording wins
    return found


def _validate_reimbursement(data: Reimbursement, text: str, report: _Report):
    for name in ("reference_id", "request_date", "requested_amount", "currency"):
        if getattr(data, name) is None:
            report.incomplete("MISSING_FIELD", f"Mandatory field is missing: {name}.")
    if data.expense_category is None:
        report.warnings.append("No expense category was found.")

    totals = find_stated_totals(text)
    reported = [data.claimed_amount, data.receipt_total, data.email_stated_amount,
                *(data.other_stated_totals or [])]
    if data.requested_amount is not None:
        reported.append(StatedAmount(amount=data.requested_amount, kind="claimed", label="requested_amount"))
    for item in filter(None, reported):
        if any(item.amount == known.amount for known in totals):
            continue
        # A figure only the model calls a total must be on a line that reads like
        # one; otherwise it may be an expense item and is left for a person.
        if item.evidence and _TOTAL_WORDS.search(item.evidence) and not _NOT_THIS_CLAIM.search(item.evidence):
            totals.append(item)
        else:
            report.flag("UNCONFIRMED_AMOUNT",
                        f"Gemini reported a total of {item.amount} that the text does not clearly label.")

    marked = {t.currency for t in totals if t.currency}
    if len(marked) > 1:
        report.fail("CURRENCY_MISMATCH", f"Totals use different currencies: {', '.join(sorted(marked))}.")
        report.values["conflicting_values"] = totals
    elif len({t.amount for t in totals}) > 1:
        amounts = ", ".join(str(a) for a in sorted({t.amount for t in totals}))
        report.fail("AMOUNT_MISMATCH", f"The document states different totals: {amounts}.")
        report.values["conflicting_values"] = totals
    _check_currency(data.currency, text, report)


def _check_currency(currency: str | None, text: str, report: _Report):
    present = _currencies(text)
    if currency and present and currency not in present:
        report.fail("CURRENCY_MISMATCH", f"Extracted currency {currency} differs from the document's.")
    elif len(present) > 1:
        report.flag("MULTIPLE_CURRENCIES", f"Several currencies appear: {', '.join(sorted(present))}.")


def _stated_balances(text: str, words: str) -> set[Decimal]:
    amounts = set()
    for line in text.split("\n"):
        label = re.search(rf"\b(?:{words})[ \t]+balance\b", line, re.IGNORECASE)
        if label:
            rest = _DATE.sub(" ", line[label.end():])
            money = _money_in(rest)
            if money:
                amounts.add(-abs(money[0]) if _marked_negative(rest, money[1]) else money[0])
    return amounts


def _marked_negative(segment: str, printed: str) -> bool:
    """A sign that sits outside the matched figure."""
    before, found, after = segment.partition(printed)
    return bool(found) and (
        before.endswith(("-", "\u2212"))
        or (before.endswith("(") and after.startswith(")"))
        or bool(re.match(r"[ \t]?DR\b|-(?!\S)", after))
    )


def _describe(row: Transaction) -> str:
    return f"{row.date or 'undated'} {row.description or 'unnamed'}"


def _delta(row: Transaction) -> Decimal | None:
    if (row.debit is None) == (row.credit is None):
        return None  # neither, or both: the movement is unknown
    return row.credit if row.credit is not None else -row.debit  # debit is money out


def _running_balance_breaks(data: BankStatement, rows: list[Transaction]) -> list[str]:
    """Follow the balance from opening to closing, date by date.

    Rows sharing a date are taken in whichever order continues the chain,
    because extraction from several sections need not preserve print order.
    """
    balance, breaks = data.opening_balance, []
    if balance is None or not rows:
        return breaks
    for date in sorted({row.date for row in rows}):
        pending = [row for row in rows if row.date == date]
        while pending:
            row = next((r for r in pending if r.running_balance == balance + _delta(r)), pending[0])
            pending.remove(row)
            expected = balance + _delta(row)
            if row.running_balance is None:
                balance = expected
                continue
            if row.running_balance != expected:
                breaks.append(f"{_describe(row)}: balance is {row.running_balance}, expected {expected}.")
            balance = row.running_balance  # report each break once
    if data.closing_balance is not None and balance != data.closing_balance:
        breaks.append(f"Transactions end at {balance}, but the closing balance is {data.closing_balance}.")
    return breaks


def _check_duplicates(rows: list[Transaction], report: _Report):
    seen = Counter((r.date, (r.description or "").casefold(), r.debit, r.credit) for r in rows)
    for key, count in seen.items():
        if count < 2:
            continue
        same = [r for r in rows if (r.date, (r.description or "").casefold(), r.debit, r.credit) == key]
        balances = [r.running_balance for r in same if r.running_balance is not None]
        if len(balances) != len(set(balances)):
            report.fail("DUPLICATE_TRANSACTION",
                        f"{_describe(same[0])} is listed twice with the same running balance.")
        elif len(balances) < len(same):
            report.flag("POSSIBLE_DUPLICATE",
                        f"{_describe(same[0])} appears {count} times and balances cannot tell them apart.")


def _inclusion(
    total: Decimal | None, rows: list[Decimal], special: list[Decimal], extra: Decimal | None,
    said_included: bool,
) -> bool | None:
    """Is interest (or a fee) already inside the deposit (withdrawal) total?

    Decided from the wording or the transaction rows, never from the closing
    balance. ``None`` means the document does not settle it.
    """
    if not extra:
        return False
    if said_included:
        return True
    if total is not None and special and sum(special) == extra:
        everything = sum(rows)
        if total == everything:
            return True
        if total == everything - extra:
            return False
    return None


def _money_out(rows: list[Transaction], sign: int) -> list[Transaction]:
    return [row if row.debit is None else row.model_copy(update={"debit": sign * row.debit})
            for row in rows]


def _debit_sign(data: BankStatement) -> tuple[int, bool]:
    """``(sign, ambiguous)``: what turns a printed debit into money out.

    Statements print withdrawals either as positive amounts or as negative ones.
    In either style, a row of the opposite sign is a refund or reversal.
    """
    debits = [row.debit for row in data.transactions if row.debit]
    signs = {1 if debit > 0 else -1 for debit in debits}
    total = data.total_withdrawals
    negative_total = total is not None and total < 0
    if not signs:
        return (-1 if negative_total else 1), False
    if signs == {1}:
        return 1, False
    rows = data.transactions
    fits = []
    if (any(row.running_balance is not None for row in rows)
            and all(row.date is not None and _delta(row) is not None for row in rows)):
        fits = [sign for sign in (1, -1)
                if not _running_balance_breaks(data, _money_out(rows, sign))]
    if len(fits) == 1:
        return fits[0], signs == {-1} and fits[0] == 1 and negative_total
    if signs == {-1}:
        return -1, False
    if total is not None:
        fits = [sign for sign in (1, -1) if sum(sign * debit for debit in debits) == abs(total)]
        if len(fits) == 1:
            return fits[0], False
    return (-1 if negative_total else 1), True


def normalise_signs(data: BankStatement) -> tuple[BankStatement, list[str], list[str]]:
    """The single place where printed signs become arithmetic signs.

    Returns a copy in which withdrawals, fees and debits are money out (negative
    only for a refund or reversal), what was changed, and anything ambiguous.
    Balances, deposits, credits and interest are never altered; ``data`` keeps
    the values as extracted.
    """
    notes, doubts, changes = [], [], {}
    sign, unsure = _debit_sign(data)
    if unsure:
        doubts.append("Debit signs are mixed and the statement does not show which are reversals.")
    flipped = sum(1 for row in data.transactions if row.debit and sign * row.debit != row.debit)
    if flipped:
        changes["transactions"] = _money_out(data.transactions, sign)
        notes.append(f"{flipped} transaction debits read with the opposite sign (money out).")

    signed_style = sign == -1 or (data.total_withdrawals or 0) < 0
    if data.total_withdrawals is not None and data.total_withdrawals < 0:
        changes["total_withdrawals"] = -data.total_withdrawals
        notes.append(f"Total withdrawals printed as {data.total_withdrawals}, used as money out.")
    if data.service_charges is not None and data.service_charges < 0:
        if signed_style:
            changes["service_charges"] = -data.service_charges
            notes.append(f"Service charges printed as {data.service_charges}, used as money out.")
        else:
            doubts.append("A negative service charge may be a refund or a charge.")
    if data.total_deposits is not None and data.total_deposits < 0:
        doubts.append("Total deposits are negative.")
    return data.model_copy(update=changes), notes, doubts


def _validate_statement(data: BankStatement, text: str, report: _Report):
    for name in ("opening_balance", "closing_balance", "total_deposits", "total_withdrawals",
                 "statement_start_date", "statement_end_date", "currency"):
        if getattr(data, name) is None:
            report.incomplete("MISSING_FIELD", f"Mandatory field is missing: {name}.")
    if data.bank_name is None:
        report.warnings.append("No bank name was found.")

    for name, words, value in (
        ("opening_balance", "opening|beginning", data.opening_balance),
        ("closing_balance", "closing|ending", data.closing_balance),
    ):
        stated = _stated_balances(text, words)
        if len(stated | ({value} - {None})) > 1:
            report.fail("CONFLICTING_BALANCE",
                        f"Different values for {name}: {', '.join(map(str, sorted(stated | ({value} - {None}))))}.")

    start, end = data.statement_start_date, data.statement_end_date
    if start and end and start > end:
        report.fail("DATE_INCONSISTENCY", "The statement starts after it ends.")
    for row in data.transactions:
        if row.date and ((start and row.date < start) or (end and row.date > end)):
            report.fail("DATE_INCONSISTENCY", f"{_describe(row)} is outside the statement period.")
    _check_currency(data.currency, text, report)

    data, notes, doubts = normalise_signs(data)
    report.normalizations.extend(notes)
    for doubt in doubts:
        report.flag("AMBIGUOUS_SIGN_CONVENTION", doubt)

    rows = data.transactions
    usable = all(row.date is not None and _delta(row) is not None for row in rows)
    if not usable:
        report.incomplete("MISSING_TRANSACTION_DATA",
                          "A transaction lacks a date or a single debit/credit amount.")
    elif not rows:
        if data.total_deposits or data.total_withdrawals:
            report.incomplete("MISSING_TRANSACTION_DATA", "Totals are stated but no transactions were read.")
    else:
        for message in _running_balance_breaks(data, rows):
            report.fail("RUNNING_BALANCE_MISMATCH", message)
    _check_duplicates(rows, report)

    credits = [r.credit for r in rows if r.credit is not None]
    debits = [r.debit for r in rows if r.debit is not None]
    interest_rows = [r.credit for r in rows
                     if r.credit is not None and re.search(r"\binterest\b", r.description or "", re.I)]
    fee_rows = [r.debit for r in rows if r.debit is not None
                and re.search(r"\b(?:fees?|service[ \t]+charges?)\b", r.description or "", re.I)]

    # Interest and fees: separately reported, already included, or not mentioned.
    extras = {}
    for key, value, pattern, total_words, extra_words, rows_of_kind, all_rows, total in (
        ("interest", data.interest_earned, r"\binterest\b", "deposits|credits", "interest",
         interest_rows, credits, data.total_deposits),
        ("service charges", data.service_charges, r"\b(?:fees?|service[ \t]+charges?)\b",
         "withdrawals|debits", "fees?|charges?", fee_rows, debits, data.total_withdrawals),
    ):
        if value is None:
            if re.search(pattern, text, re.IGNORECASE):
                report.incomplete("MISSING_FIELD", f"The document mentions {key} but no amount was extracted.")
            else:
                report.warnings.append(f"No {key} are reported; none were added to the calculation.")
            # Mentioned but unread leaves the matching total unverifiable (None).
            extras[key] = (None, None if re.search(pattern, text, re.IGNORECASE) else False)
            continue
        said = bool(re.search(
            rf"(?:{total_words})[^\n]*\bincl(?:udes?|uding|usive of)\b[^\n]*(?:{extra_words})", text, re.I))
        extras[key] = (value, _inclusion(total, all_rows, rows_of_kind, value, said))

    base = (data.opening_balance, data.total_deposits, data.total_withdrawals)
    unread = any(value is None and re.search(pattern, text, re.I) for value, pattern in (
        (data.interest_earned, r"\binterest\b"),
        (data.service_charges, r"\b(?:fees?|service[ \t]+charges?)\b")))
    if None not in base and data.closing_balance is not None and not unread:
        opening, deposits, withdrawals = base
        (interest, has_interest), (fees, has_fees) = extras["interest"], extras["service charges"]

        def closing(interest_in: bool, fees_in: bool) -> Decimal:
            total = opening + deposits - withdrawals
            if interest is not None and not interest_in:
                total += interest
            if fees is not None and not fees_in:
                total -= fees
            return total

        expected = closing(bool(has_interest), bool(has_fees))
        if expected != data.closing_balance and None in (has_interest, has_fees):
            options = {
                closing(i, f)
                for i in ([True, False] if has_interest is None else [has_interest])
                for f in ([True, False] if has_fees is None else [has_fees])
            }
            if data.closing_balance in options:
                report.flag("AMBIGUOUS_INCLUSION",
                            "Balances reconcile only if interest or fees are already inside the totals.")
                expected = data.closing_balance
        report.values.update(
            expected_closing_balance=expected,
            actual_closing_balance=data.closing_balance,
            reconciliation_difference=data.closing_balance - expected,
        )
        if expected != data.closing_balance:
            report.fail("BALANCE_MISMATCH",
                        f"Closing balance is {data.closing_balance}, expected {expected}.")
    else:
        report.values["actual_closing_balance"] = data.closing_balance

    if rows and usable:
        for name, total, amounts, (extra, included), special in (
            ("deposits", data.total_deposits, credits, extras["interest"], interest_rows),
            ("withdrawals", data.total_withdrawals, debits, extras["service charges"], fee_rows),
        ):
            if total is None or (extra is None and included is None):
                continue
            listed = sum(amounts, Decimal(0))
            # Separately reported interest or fees may also appear as rows.
            separate = sum(special, Decimal(0)) if included is False and sum(special) == extra else Decimal(0)
            if total != listed - separate:
                report.fail("TRANSACTION_TOTAL_MISMATCH",
                            f"Total {name} is {total}, but the transactions add up to {listed - separate}.")


def validate(extraction: ExtractionResult, document_id: str) -> ValidationResult:
    """Check one extraction result. Anything not PASSED cannot be auto-accepted."""
    report = _Report()
    if extraction.status != "success":
        report.incomplete("EXTRACTION_INCOMPLETE", f"Extraction status is {extraction.status}.")
    elif extraction.document_type is DocumentType.BANK_STATEMENT and extraction.bank_statement:
        _validate_statement(extraction.bank_statement, extraction.redacted_text, report)
    elif extraction.document_type is DocumentType.REIMBURSEMENT_REQUEST and extraction.reimbursement:
        _validate_reimbursement(extraction.reimbursement, extraction.redacted_text, report)
    else:
        report.incomplete("UNSUPPORTED_DOCUMENT", "The document type is unknown, so it cannot be validated.")

    if extraction.warnings:
        report.flag("VALUE_NOT_VERIFIED", "Extraction dropped values that were not found in the document.")
    if extraction.duplicates_removed:
        report.warnings.append(
            f"{extraction.duplicates_removed} rows repeated across sections were counted once.")
    return report.result(document_id)
