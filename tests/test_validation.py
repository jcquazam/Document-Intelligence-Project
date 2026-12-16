"""Synthetic data only. Validation is pure Python: no model is involved."""

from decimal import Decimal as D

import pytest

import generate_samples as samples
from schemas.document_schema import (
    BankStatement, DocumentType, ExtractionResult, Reimbursement, StatedAmount, Transaction,
)
from services.pii_redaction import redact_pii
from services.validation import find_stated_totals, validate


def tx(day, description, debit=None, credit=None, balance=None):
    return Transaction(date=f"2026-11-{day:02}", description=description,
                       debit=debit and D(debit), credit=credit and D(credit),
                       running_balance=balance and D(balance))


ROWS = [
    tx(5, "Payroll deposit", credit="3200.00", balance="5700.00"),
    tx(9, "Rent payment", debit="1200.00", balance="4500.00"),
    tx(18, "Grocery store", debit="275.50", balance="4224.50"),
    tx(30, "Service charge", debit="12.00", balance="4212.50"),
    tx(30, "Interest earned", credit="1.25", balance="4213.75"),
]


def statement(text=samples.STATEMENT, **changes):
    fields = dict(
        bank_name="EXAMPLE NATIONAL BANK", statement_start_date="2026-11-01",
        statement_end_date="2026-11-30", opening_balance=D("2500.00"), total_deposits=D("3200.00"),
        total_withdrawals=D("1475.50"), interest_earned=D("1.25"), service_charges=D("12.00"),
        closing_balance=D("4213.75"), currency="USD", transactions=list(ROWS),
    ) | changes
    return ExtractionResult(
        status="success", document_type=DocumentType.BANK_STATEMENT,
        bank_statement=BankStatement(**fields), redacted_text=redact_pii(text).redacted_text,
    )


def claim(text, **changes):
    fields = dict(reference_id="REQ-2026-10424", request_date="2026-12-10",
                  requested_amount=D("1250.00"), expense_category="Client Entertainment",
                  currency="USD") | changes
    return ExtractionResult(
        status="success", document_type=DocumentType.REIMBURSEMENT_REQUEST,
        reimbursement=Reimbursement(**fields), redacted_text=redact_pii(text).redacted_text,
    )


def check(extraction, status, *codes, review=None):
    result = validate(extraction, "doc-1")
    assert result.validation_status == status, result
    assert set(codes) <= set(result.reason_codes), result
    assert result.review_required is (status != "PASSED" if review is None else review), result
    return result


# --- bank statements -------------------------------------------------------

def test_correct_statement():
    result = check(statement(), "PASSED")
    assert result.expected_closing_balance == result.actual_closing_balance == D("4213.75")
    assert result.reconciliation_difference == 0
    assert result.reason_codes == [] and result.validation_errors == []
    assert result.document_id == "doc-1"


def test_order_of_same_day_rows_does_not_matter():
    check(statement(transactions=[ROWS[0], ROWS[4], ROWS[1], ROWS[2], ROWS[3]]), "PASSED")


def test_incorrect_closing_balance():
    text = samples.STATEMENT.replace("Closing Balance: 4,213.75", "Closing Balance: 4,300.00")
    result = check(statement(text, closing_balance=D("4300.00")), "FAILED",
                   "BALANCE_MISMATCH", "RUNNING_BALANCE_MISMATCH")
    assert result.expected_closing_balance == D("4213.75")
    assert result.reconciliation_difference == D("86.25")


def test_extracted_closing_balance_disagrees_with_text():
    check(statement(closing_balance=D("4224.50")), "FAILED", "CONFLICTING_BALANCE")


def test_missing_transaction():
    result = check(statement(transactions=ROWS[:2] + ROWS[3:]), "FAILED",
                   "TRANSACTION_TOTAL_MISMATCH", "RUNNING_BALANCE_MISMATCH")
    assert result.reconciliation_difference == 0  # the summary itself still adds up


def test_duplicate_transaction():
    check(statement(transactions=ROWS[:2] + [ROWS[1]] + ROWS[2:]), "FAILED",
          "DUPLICATE_TRANSACTION", "TRANSACTION_TOTAL_MISMATCH")


def coffee_statement(balances):
    rows = [tx(3, "Coffee", debit="5.00", balance=b) for b in balances]
    return statement(
        "Opening Balance: 100.00\nClosing Balance: 90.00\nCurrency: USD",
        opening_balance=D("100.00"), closing_balance=D("90.00"), total_deposits=D("0"),
        total_withdrawals=D("10.00"), interest_earned=None, service_charges=None,
        transactions=rows,
    )


def test_legitimate_repeated_transaction():
    result = check(coffee_statement(["95.00", "90.00"]), "PASSED")
    assert "DUPLICATE_TRANSACTION" not in result.reason_codes
    assert any("No interest" in warning for warning in result.warnings)


def test_repeated_transaction_without_balances_is_reviewed():
    check(coffee_statement([None, None]), "PASSED", "POSSIBLE_DUPLICATE", review=True)


def test_incorrect_running_balance():
    rows = list(ROWS)
    rows[1] = tx(9, "Rent payment", debit="1200.00", balance="4550.00")
    result = check(statement(transactions=rows), "FAILED", "RUNNING_BALANCE_MISMATCH")
    assert "4550.00" in result.validation_errors[0]


@pytest.mark.parametrize("name", [
    "opening_balance", "closing_balance", "total_deposits", "total_withdrawals",
    "statement_start_date", "statement_end_date", "currency",
])
def test_missing_statement_field(name):
    result = check(statement(**{name: None}), "INCOMPLETE", "MISSING_FIELD")
    assert any(name in error for error in result.validation_errors)
    if name != "currency" and "date" not in name:
        assert result.reconciliation_difference is None  # never computed from a gap


@pytest.mark.parametrize("name", ["interest_earned", "service_charges"])
def test_mentioned_but_unread_interest_or_fee_is_not_zero(name):
    result = check(statement(**{name: None}), "INCOMPLETE", "MISSING_FIELD")
    assert result.expected_closing_balance is None


def test_transaction_without_amount():
    rows = ROWS[:4] + [tx(30, "Interest earned", balance="4213.75")]
    check(statement(transactions=rows), "INCOMPLETE", "MISSING_TRANSACTION_DATA")


@pytest.mark.parametrize("withdrawals,deposits", [
    ("1487.50", "3200.00"),  # fees already in withdrawals
    ("1475.50", "3201.25"),  # interest already in deposits
    ("1487.50", "3201.25"),  # both
])
def test_interest_or_fees_already_in_totals(withdrawals, deposits):
    text = samples.STATEMENT.replace("1,475.50", withdrawals).replace(
        "Total Deposits: 3,200.00", f"Total Deposits: {deposits}")
    result = check(statement(text, total_withdrawals=D(withdrawals), total_deposits=D(deposits)), "PASSED")
    assert result.expected_closing_balance == D("4213.75")


def test_inclusion_stated_in_wording_without_rows():
    text = ("Opening Balance: 100.00\nTotal Deposits: 50.00\n"
            "Total Withdrawals (including fees): 30.00\nService Charges: 5.00\n"
            "Closing Balance: 120.00\nCurrency: USD")
    result = validate(statement(
        text, opening_balance=D("100"), total_deposits=D("50"), total_withdrawals=D("30"),
        service_charges=D("5"), interest_earned=None, closing_balance=D("120"), transactions=[],
    ), "d")
    assert result.expected_closing_balance == D("120")
    assert "BALANCE_MISMATCH" not in result.reason_codes


def test_unexplained_inclusion_is_ambiguous():
    result = validate(statement(total_withdrawals=D("1487.50"), transactions=[]), "d")
    assert "AMBIGUOUS_INCLUSION" in result.reason_codes and result.review_required
    assert result.validation_status != "PASSED"  # no rows to confirm the totals


@pytest.mark.parametrize("changes", [
    dict(statement_start_date="2026-12-01"),
    dict(statement_end_date="2026-11-15"),
])
def test_date_inconsistency(changes):
    check(statement(**changes), "FAILED", "DATE_INCONSISTENCY")


def test_currency_inconsistency():
    check(statement(currency="INR"), "FAILED", "CURRENCY_MISMATCH")


# --- reimbursements --------------------------------------------------------

def test_conflicting_amounts_found_without_any_model_totals():
    result = check(claim(samples.CONFLICTING), "FAILED", "AMOUNT_MISMATCH")
    values = {(v.kind, v.amount) for v in result.conflicting_values}
    assert values == {("claimed", D("1250.00")), ("receipt", D("907.50")), ("email", D("1520.00"))}
    for value in result.conflicting_values:
        assert value.label and value.evidence and value.found_by == "document_text"
    assert result.expected_closing_balance is None


@pytest.mark.parametrize("text", [samples.DIGITAL, samples.SCANNED, samples.IMAGE])
def test_items_are_not_totals(text):
    assert len(find_stated_totals(text)) == 1


@pytest.mark.parametrize("line", [
    "Grand Total: USD 1,300.00", "Total: 1300", "Please reimburse $1,300.00",
    "Amount payable\nUSD 1,300.00", "USD 1,300.00 is the total amount claimed",
    "The email says the amount to be paid is\nUSD 1,300.00.",
    "_Grand Total: USD 1,300.00", "|Receipt total: USD 1,300.00", "_Total: 1,300.00",
])
def test_other_total_wordings(line):
    check(claim(f"Total Amount Claimed: USD 1,250.00\n{line}"), "FAILED", "AMOUNT_MISMATCH")


@pytest.mark.parametrize("line", [
    "Subtotal: USD 900.00", "Policy limit total amount: USD 2,000.00", "Dinner: USD 640.00",
    "Total receipts attached: 3", "Receipt total: USD 1,250.00",
])
def test_non_conflicting_lines(line):
    check(claim(f"Total Amount Claimed: USD 1,250.00\n{line}"), "PASSED")


def test_model_total_on_an_item_line_is_not_a_conflict():
    item = StatedAmount(amount=D("640.00"), kind="other", evidence="Dinner: USD 640.00")
    extraction = claim("Total Amount Claimed: USD 1,250.00\nDinner: USD 640.00",
                       other_stated_totals=[item])
    check(extraction, "PASSED", "UNCONFIRMED_AMOUNT", review=True)


def test_model_total_with_unusual_wording_is_a_conflict():
    item = StatedAmount(amount=D("1300.00"), kind="other", evidence="We will pay back 1,300.00")
    extraction = claim("Total Amount Claimed: USD 1,250.00\nWe will pay back 1,300.00",
                       other_stated_totals=[item])
    check(extraction, "FAILED", "AMOUNT_MISMATCH")


def test_different_currencies():
    check(claim("Total Amount Claimed: USD 1,250.00\nReceipt total: EUR 1,250.00"),
          "FAILED", "CURRENCY_MISMATCH")


@pytest.mark.parametrize("name", ["reference_id", "request_date", "requested_amount", "currency"])
def test_missing_reimbursement_field(name):
    result = check(claim(samples.DIGITAL.replace("775.75", "1,250.00"), **{name: None}),
                   "INCOMPLETE", "MISSING_FIELD")
    assert any(name in error for error in result.validation_errors)


# --- other outcomes ---------------------------------------------------------

@pytest.mark.parametrize("extraction,code", [
    (ExtractionResult(status="needs_review"), "EXTRACTION_INCOMPLETE"),
    (ExtractionResult(status="failed"), "EXTRACTION_INCOMPLETE"),
    (ExtractionResult(status="success", document_type=DocumentType.UNKNOWN), "UNSUPPORTED_DOCUMENT"),
])
def test_unvalidatable(extraction, code):
    check(extraction, "INCOMPLETE", code)


def test_dropped_values_require_review():
    extraction = statement()
    extraction.warnings = ["closing_balance: value not found in the document; set to null."]
    check(extraction, "PASSED", "VALUE_NOT_VERIFIED", review=True)
