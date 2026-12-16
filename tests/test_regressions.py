"""Regression tests for three bank-statement defects. All data is invented.

No network: the model is a fake, and every person, account and company here is
fictional.
"""

import logging
from decimal import Decimal as D

import pytest

import generate_samples as samples
from agents import extraction_agent as agent
from config import BASE_DIR
from schemas.document_schema import (
    BankStatement, DocumentType, ExtractionResult, ProcessedDocument, RawBankStatement,
    Transaction,
)
from services.document_processor import process_document
from services.field_parsing import build_bank_statement
from services.pii_redaction import redact_pii
from services.pipeline import route, run_pipeline, summarise
from services.redaction_review import clear_for_model, residual_pii, review_reasons
from services.validation import normalise_signs, validate
from tests.test_app import app, button, fake, shown  # noqa: F401 (fake is a fixture)
from tests.test_extraction_agent import answers, api_error, row, run, sent

SIGNED_STATEMENT = """EXAMPLE HARBOR BANK
Account Statement
Customer Service 1-800-555-0100 ROWAN Q SAMPLEMAN
1200 SAMPLE ORCHARD DRIVE Questions? Visit us online
TESTVILLE OH 44999
Account Number: XXXXXX4321
Statement Period: 2026-11-01 to 2026-11-30
Currency: USD
Opening Balance: 4,053.87
Total Deposits: 612.24
Total Withdrawals: -955.29
Closing Balance: 3,710.82
Date Description Amount Balance
2026-11-03 ACH CREDIT EXAMPLE PAYROLL 612.24 4,666.11
PPD ID: 9001234567 INDN:SAMPLEMAN,ROWAN
2026-11-10 DEBIT CARD PURCHASE CARD 4321 -155.29 4,510.82
EXAMPLE GROCERY MARKET
2026-11-20 RENT PAYMENT -800.00 3,710.82
"""

SIGNED_PAYLOAD = dict(
    bank_name="EXAMPLE HARBOR BANK",
    statement_start_date="2026-11-01", statement_end_date="2026-11-30",
    opening_balance="4,053.87", total_deposits="612.24", total_withdrawals="-955.29",
    interest_earned=None, service_charges=None, closing_balance="3,710.82", currency="USD",
    transactions=[
        row(None, "2026-11-03", "ACH CREDIT EXAMPLE PAYROLL PPD ID: [IDENTIFIER]",
            credit="612.24", balance="4,666.11"),
        row(None, "2026-11-10", "Debit card purchase card [CREDIT_CARD] example grocery market",
            debit="-155.29", balance="4,510.82"),
        row(None, "2026-11-20", "RENT   PAYMENT", debit="-800.00", balance="3,710.82"),
    ],
)

SECRETS = ["ROWAN", "SAMPLEMAN", "ORCHARD", "TESTVILLE", "44999", "9001234567", "4321", "555-0100"]


# --- Bug 1: signs -----------------------------------------------------------

def tx(day, debit=None, credit=None, balance=None, description="row"):
    return Transaction(date=f"2026-11-{day:02}", description=description,
                       debit=debit and D(debit), credit=credit and D(credit),
                       running_balance=balance and D(balance))


def checked(rows=(), text="", **changes):
    fields = dict(
        bank_name="EXAMPLE HARBOR BANK", statement_start_date="2026-11-01",
        statement_end_date="2026-11-30", opening_balance=D("100.00"), total_deposits=D("0.00"),
        total_withdrawals=D("30.00"), closing_balance=D("70.00"), currency="USD",
        transactions=list(rows),
    ) | changes
    statement = BankStatement(**fields)
    extraction = ExtractionResult(
        status="success", document_type=DocumentType.BANK_STATEMENT,
        bank_statement=statement, redacted_text=text or "Currency: USD",
    )
    return validate(extraction, "d"), statement


@pytest.mark.parametrize("sign", ["-", ""])
def test_reported_figures_reconcile_in_either_convention(sign):
    result, statement = checked(
        [tx(10, debit=f"{sign}955.29", balance="3098.58", description="Rent"),
         tx(12, credit="612.24", balance="3710.82", description="Payroll")],
        opening_balance=D("4053.87"), total_deposits=D("612.24"),
        total_withdrawals=D(f"{sign}955.29"), closing_balance=D("3710.82"),
    )
    assert result.validation_status == "PASSED" and not result.review_required, result
    assert result.expected_closing_balance == D("3710.82")
    assert result.reconciliation_difference == 0
    # The extracted values are untouched.
    assert statement.total_withdrawals == D(f"{sign}955.29")
    assert statement.transactions[0].debit == D(f"{sign}955.29")
    assert bool(result.normalizations) is (sign == "-")


def test_signed_total_with_unsigned_rows():
    result, _ = checked([tx(2, debit="30.00", balance="70.00")], total_withdrawals=D("-30.00"))
    assert result.validation_status == "PASSED" and not result.review_required


@pytest.mark.parametrize("sign", [1, -1])
def test_reversal_is_preserved_in_either_convention(sign):
    rows = [tx(2, debit=str(sign * 50), balance="50.00"),
            tx(3, debit=str(sign * -20), balance="70.00", description="Reversal")]
    result, _ = checked(rows, total_withdrawals=D(sign * 30))
    assert result.validation_status == "PASSED" and not result.review_required, result
    normalised, _, doubts = normalise_signs(checked(rows)[1])
    assert [t.debit for t in normalised.transactions] == [50, -20] and not doubts


def test_refund_as_negative_credit_reduces_deposits():
    result, _ = checked(
        [tx(2, credit="25.00", balance="125.00"), tx(3, credit="-5.00", balance="120.00")],
        total_deposits=D("20.00"), total_withdrawals=D("0"), closing_balance=D("120.00"))
    assert result.validation_status == "PASSED", result


@pytest.mark.parametrize("printed", ["-20.00", "-$20.00", "($20.00)", "$20.00 DR"])
def test_negative_balance_is_preserved(printed):
    text = f"Currency: USD\nOpening Balance: $10.00\nClosing Balance: {printed}"
    result, _ = checked([tx(2, debit="30.00", balance="-20.00")], text,
                        opening_balance=D("10.00"), closing_balance=D("-20.00"))
    assert result.validation_status == "PASSED", result
    assert result.actual_closing_balance == D("-20.00")


def test_dash_used_as_a_separator_is_not_a_minus_sign():
    result, _ = checked([tx(2, debit="30.00", balance="70.00")],
                        "Currency: USD\nOpening Balance - $100.00\nClosing Balance - $70.00")
    assert "CONFLICTING_BALANCE" not in result.reason_codes


def test_mixed_signs_without_evidence_go_to_review():
    result, _ = checked([tx(2, debit="40.00"), tx(3, debit="-10.00")],
                        total_withdrawals=D("99.00"))
    assert "AMBIGUOUS_SIGN_CONVENTION" in result.reason_codes and result.review_required


def test_negative_service_charge_in_unsigned_statement_is_ambiguous():
    result, _ = checked([tx(2, debit="30.00")], service_charges=D("-5.00"))
    assert "AMBIGUOUS_SIGN_CONVENTION" in result.reason_codes and result.review_required


def test_signed_service_charge_follows_the_withdrawals():
    result, _ = checked(
        [tx(2, debit="-25.00", balance="75.00"),
         tx(3, debit="-5.00", balance="70.00", description="Service charge")],
        total_withdrawals=D("-30.00"), service_charges=D("-5.00"),
        text="Currency: USD\nTotal Withdrawals including fees: -30.00\nService Charges: -5.00")
    assert result.reconciliation_difference == 0 and result.validation_status == "PASSED", result


def test_a_wrong_total_still_fails_with_signed_debits():
    result, _ = checked([tx(2, debit="-25.00")], total_withdrawals=D("-30.00"))
    assert "TRANSACTION_TOTAL_MISMATCH" in result.reason_codes


def test_printed_amounts_are_kept_for_traceability():
    raw = RawBankStatement(**SIGNED_PAYLOAD)
    statement, _, _ = build_bank_statement(raw, redact_pii(SIGNED_STATEMENT).redacted_text)
    assert statement.printed["total_withdrawals"] == "-955.29"
    assert statement.transactions[1].printed["debit"] == "-155.29"
    assert statement.transactions[1].debit == D("-155.29")


def test_sections_printing_a_debit_with_and_without_minus_count_once():
    payload = SIGNED_PAYLOAD | dict(transactions=[
        row("Withdrawals", "2026-11-20", "RENT PAYMENT", debit="800.00"),
        row("Daily Activity", "2026-11-20", "RENT PAYMENT", debit="-800.00", balance="3,710.82"),
    ])
    statement, _, removed = build_bank_statement(RawBankStatement(**payload), SIGNED_STATEMENT)
    assert removed == 1 and len(statement.transactions) == 1


# --- Bug 2: personal data ---------------------------------------------------

def test_column_statement_leaks_nothing():
    text = redact_pii(SIGNED_STATEMENT).redacted_text
    for secret in SECRETS:
        assert secret not in text, (secret, text)
    for kept in ["EXAMPLE HARBOR BANK", "EXAMPLE GROCERY MARKET", "RENT PAYMENT", "-955.29",
                 "3,710.82", "2026-11-10"]:
        assert kept in text, (kept, text)
    assert residual_pii(text) == []


@pytest.mark.parametrize("line", [
    "ROWAN SAMPLEMAN",
    "ROWAN Q SAMPLEMAN Customer Service: 1-800-555-0100",
    "Customer Service Information ROWAN SAMPLEMAN",
    "ROWAN Q. SAMPLEMAN EXAMPLE NATIONAL BANK",
])
def test_unlabelled_capital_name_is_removed_and_reviewed(line):
    result = redact_pii(f"Account Statement\n{line}\nOpening Balance: 10.00")
    assert "ROWAN" not in result.redacted_text and "SAMPLEMAN" not in result.redacted_text
    cleared, reasons = clear_for_model(result)
    assert cleared is None and reasons  # nothing confirms it, so a person decides


@pytest.mark.parametrize("bank", [
    "EXAMPLE HARBOR BANK", "WELLS FARGO", "BANK OF AMERICA", "NORTHWIND FEDERAL CREDIT UNION",
    "FIRST PRAIRIE NATIONAL BANK", "Capital One",
])
def test_institution_names_are_not_personal_names(bank):
    result = redact_pii(f"{bank}\nAccount Statement\nOpening Balance: 10.00")
    assert bank in result.redacted_text and result.counts["customer_name"] == 0


@pytest.mark.parametrize("line,secret", [
    ("1200 SAMPLE ORCHARD DRIVE Questions? Visit us online", "ORCHARD"),
    ("Call us any time 1200 SAMPLE ORCHARD ROAD APT 4B", "ORCHARD"),
    ("1200 SAMPLE ORCHARD CT Account Number: XXXX4321", "ORCHARD"),
    ("Member FDIC TESTVILLE OH 44999-1234 see reverse", "44999"),
    ("TESTVILLE OH 449O9 see reverse", "449O9"),
])
def test_address_in_a_mixed_column_line(line, secret):
    text = redact_pii(f"Account Statement\n{line}\nOpening Balance: 10.00").redacted_text
    assert secret not in text and "[ADDRESS]" in text, text


@pytest.mark.parametrize("line,secret", [
    ("PPD ID: 9001234567", "9001234567"),
    ("PPD lD 9001234567", "9001234567"),
    ("PPD 1D:9001234567", "9001234567"),
    ("CO ID: XXXXX12345", "12345"),
    ("Payroll ID 77A88-99", "77A88"),
    ("Employee No. 0045821", "0045821"),
    ("TRACE# 091000012345678", "091000012345678"),
    ("Confirmation # QX7781234", "QX7781234"),
    ("Entry 123456789012345", "123456789012345"),
    ("Entry 9OO12345678", "9OO12345678"),
])
def test_payroll_and_long_identifiers(line, secret):
    result = redact_pii(line)
    assert secret not in result.redacted_text, result.redacted_text
    assert result.counts["identifier"] + result.counts["bank_account"] >= 1


@pytest.mark.parametrize("line", [
    "CARD 4321 PURCHASE", "DEBIT C4RD 4321", "Card #4321", "XXXXXXXXXXXX4321",
    "**** **** **** 4321", "Purchase x4321", "Account ending 4321", "ending in 4321",
])
def test_card_suffixes(line):
    assert "4321" not in redact_pii(line).redacted_text


@pytest.mark.parametrize("line", [
    "INDN:SAMPLEMAN,ROWAN CO ID:XXXXX12345 PPD",
    "1NDN: ROWAN SAMPLEMAN",
    "indn : Rowan Sampleman ID:7788",
])
def test_ach_individual_name(line):
    text = redact_pii(line).redacted_text
    assert "sampleman" not in text.lower() and "rowan" not in text.lower(), text


def test_mixed_case_name_beside_customer_service_is_removed_and_reviewed():
    result = redact_pii("Account Statement\nCustomer Service Rowan Sampleman\nOpening Balance: 10.00")
    assert "Sampleman" not in result.redacted_text
    assert clear_for_model(result)[0] is None


def test_rows_dated_by_month_name_are_not_read_as_header():
    text = ("Account Statement\nAccount Holder: Rowan Sampleman\nOpening Balance: 10.00\n"
            "Nov 3 Example Grocery Market 5.00")
    result = redact_pii(text)
    assert "Example Grocery Market" in result.redacted_text
    assert clear_for_model(result)[0] is not None


def test_name_without_its_middle_initial_is_removed_too():
    text = redact_pii("Account Holder: Rowan Q Sampleman\nMemo for Rowan Sampleman").redacted_text
    assert "Sampleman" not in text


@pytest.mark.parametrize("leftover", [
    "Ref 12345678", "card 4321", "xxxx4321", "PPD 90012", "call 800.555.0100",
    "12 SAMPLE ORCHARD ROAD", "PO BOX 991", "TESTVILLE OH 44999", "INDN: ROWAN",
    "Account Statement\nOpening Balance: 1.00\nROWAN SAMPLEMAN\n[ADDRESS]",
])
def test_second_check_works_without_the_redaction_rules(leftover):
    assert residual_pii(leftover)


def test_second_check_blocks_even_if_redaction_misses(monkeypatch):
    """The first layer is disabled; the gate must still stop the call."""
    from schemas.document_schema import RedactionResult
    monkeypatch.setattr(agent, "redact_pii", lambda text: RedactionResult(redacted_text=text, counts={}))
    result, model = run("Name: [CUSTOMER_NAME]\nTESTVILLE OH 44999")
    assert result.status == "needs_review" and model.requests == []


def test_model_calls_require_cleared_text():
    import asyncio
    with pytest.raises(TypeError):
        asyncio.run(agent._ask(None, None, "s", "n", "i", None, "raw text", "tag", []))


def test_only_the_gated_agent_can_call_a_model():
    callers = [
        path.relative_to(BASE_DIR).as_posix()
        for folder in ("agents", "services", "database", "schemas", ".")
        for path in (BASE_DIR / folder).glob("*.py")
        if any(mark in path.read_text() for mark in ("genai.Client", "generate_content", "Runner("))
    ]
    assert callers == ["agents/extraction_agent.py"]


def test_blocked_document_sends_nothing_and_logs_no_pii(caplog, capsys):
    text = "Account Statement\nROWAN SAMPLEMAN\nTrace 123456789012\nOpening Balance: 1.00"
    with caplog.at_level(logging.DEBUG):
        result, model = run(text)
    assert result.status == "needs_review" and model.requests == []
    everything = caplog.text + "".join(capsys.readouterr()) + result.model_dump_json()
    for secret in ["ROWAN", "SAMPLEMAN", "123456789012"]:
        assert secret not in everything


# --- Bug 3: descriptions ----------------------------------------------------

def described(source_text, model_text, **figures):
    values = dict(date="2026-11-10", debit="155.29", balance=None) | figures
    payload = SIGNED_PAYLOAD | dict(transactions=[
        row(None, values["date"], model_text, debit=values["debit"], balance=values["balance"])])
    statement, warnings, _ = build_bank_statement(RawBankStatement(**payload), source_text)
    return statement.transactions[0].description, [w for w in warnings if "description" in w]


@pytest.mark.parametrize("source,model,expected", [
    ("2026-11-10 EXAMPLE   GROCERY\tMARKET 155.29", "Example Grocery Market", "EXAMPLE GROCERY MARKET"),
    ("2026-11-10 CAFÉ EXAMPLE 155.29", "CAFÉ EXAMPLE", "CAFÉ EXAMPLE"),
    ("2026-11-10 ＥＸＡＭＰＬＥ MARKET 155.29", "EXAMPLE MARKET", "ＥＸＡＭＰＬＥ MARKET"),
    ("2026-11-10 SAM’S EXAMPLE – STORE 155.29", "Sam's Example - Store",
     "SAM’S EXAMPLE – STORE"),
    ("11/10 EXAMPLE MARKET 155.29 4,510.82", "EXAMPLE MARKET", "EXAMPLE MARKET"),
    ("2026-11-10 2026-11-11 EXAMPLE MARKET $155.29", "EXAMPLE MARKET", "EXAMPLE MARKET"),
    ("Nov 10 EXAMPLE MARKET (155.29)", "EXAMPLE MARKET", "EXAMPLE MARKET"),
    ("2026-11-10 CARD PURCHASE 155.29 4,510.82\nEXAMPLE MARKET TESTVILLE",
     "Card purchase Example Market Testville", "CARD PURCHASE EXAMPLE MARKET TESTVILLE"),
    ("2026-11-10 TRANSFER PPD ID: [IDENTIFIER] 155.29", "Transfer PPD ID: [ identifier ]",
     "TRANSFER PPD ID: [IDENTIFIER]"),
    ("2026-11-10 CARD [CREDIT_CARD] EXAMPLE MARKET 155.29", "Card Example Market",
     "CARD [CREDIT_CARD] EXAMPLE MARKET"),
])
def test_description_is_grounded_in_its_row(source, model, expected):
    description, warnings = described(source, model)
    assert (description, warnings) == (expected, [])


def test_unsupported_description_is_replaced_by_the_row_and_reviewed():
    description, warnings = described("2026-11-10 EXAMPLE MARKET 155.29", "Casino winnings")
    assert description == "EXAMPLE MARKET" and len(warnings) == 1
    assert "Casino" not in warnings[0]


def test_description_from_another_row_is_not_accepted():
    source = "2026-11-10 EXAMPLE MARKET 155.29\n2026-11-11 EXAMPLE RENT 800.00"
    description, warnings = described(source, "EXAMPLE RENT")
    assert description == "EXAMPLE MARKET" and warnings


def test_invented_description_without_a_source_row_is_dropped():
    description, warnings = described("Some unrelated text", "Casino winnings")
    assert description is None and warnings


def test_description_does_not_absorb_totals_or_headings():
    source = "2026-11-10 EXAMPLE MARKET 155.29\nTotal withdrawals 155.29"
    _, warnings = described(source, "EXAMPLE MARKET Total withdrawals")
    assert warnings


def test_partial_words_are_not_grounding():
    description, warnings = described("no rows here: GROCERY", "ROCER")
    assert description is None and warnings


# --- end to end -------------------------------------------------------------

def test_column_statement_through_the_pipeline(fake):  # noqa: F811
    fake.replies = answers("BANK_STATEMENT", SIGNED_PAYLOAD)
    data = samples.build_pdf(SIGNED_STATEMENT)
    result = run_pipeline(data, "statement.pdf")
    if result.extraction.status == "needs_review":
        pytest.fail(str(result.extraction.review_reasons) + result.extraction.redacted_text)
    assert result.decision == "ACCEPTED", result.reasons
    assert result.validation.reconciliation_difference == 0
    assert result.validation.expected_closing_balance == D("3710.82")
    assert result.extraction.warnings == []
    assert [s.status for s in summarise(result)] == ["Passed", "Complete", "Passed"]
    for request in fake.requests:
        for secret in SECRETS:
            assert secret not in sent(request), secret
    for secret in SECRETS[:6]:
        assert secret not in result.model_dump_json()


def flawed_payload():
    rows = [dict(item, description="Invented wording") for item in SIGNED_PAYLOAD["transactions"]]
    return SIGNED_PAYLOAD | dict(transactions=rows)


def test_repeated_transaction_warnings_are_grouped(fake):  # noqa: F811
    fake.replies = answers("BANK_STATEMENT", flawed_payload())
    result = run_pipeline(samples.build_pdf(SIGNED_STATEMENT), "statement.pdf")
    financial, completeness, privacy = summarise(result)
    assert result.decision == "HUMAN_REVIEW"
    assert (financial.status, completeness.status, privacy.status) == ("Passed", "Needs review", "Passed")
    assert completeness.row_summary == "3 transaction warnings: description not verified (3)"
    assert len(completeness.row_details) == 3


def test_blocked_privacy_keeps_the_review_decision():
    document = ProcessedDocument(document_id="d", filename="a.pdf", processing_status="success")
    extraction = ExtractionResult(status="needs_review", redacted_sha256="x",
                                  review_reasons=["A long number remains."])
    assert route(document, extraction, None)[0] == "HUMAN_REVIEW"
    result = run_pipeline(b"Trace 123456789012 and USD 1.00", "a.txt")
    statuses = [s.status for s in summarise(result)]
    assert result.decision == "HUMAN_REVIEW"
    assert statuses == ["Not checked", "Not checked", "Review required"]


def test_screen_shows_the_three_sections_and_one_grouped_warning(fake):  # noqa: F811
    at = app()
    at.sidebar.file_uploader[0].upload(
        "statement.pdf", samples.build_pdf(SIGNED_STATEMENT), "application/pdf").run()
    at.sidebar.checkbox[0].check().run()
    fake.replies = answers("BANK_STATEMENT", flawed_payload())
    button(at, "Process Document").click().run()
    assert not at.exception
    text = shown(at)
    for heading in ["Financial reconciliation:", "Data completeness:", "Privacy validation:",
                    "3 transaction warnings", "Unresolved: Data completeness", "USD 0.00"]:
        assert heading in text, (heading, text)
    assert [e.label for e in at.expander][0] == "Transaction warning details"


def test_digital_text_extraction_keeps_the_fixture_layout():
    document = process_document(samples.build_pdf(SIGNED_STATEMENT), "s.pdf")
    assert "-955.29" in document.extracted_text


# --- cloud deployment -------------------------------------------------------

@pytest.mark.parametrize("service,expected,absent", [
    ("document-intelligence", "uploaded to this app on Google Cloud", "this computer"),
    ("", "redacted on this computer", "Google Cloud"),
])
def test_privacy_wording_matches_where_the_app_runs(monkeypatch, fake, service, expected, absent):  # noqa: F811
    monkeypatch.setenv("K_SERVICE", service)
    notice = next(c.value for c in app().sidebar.caption if "Synthetic documents" in c.value)
    assert expected in notice and absent not in notice


@pytest.mark.parametrize("failure", [api_error(401), api_error(503), RuntimeError("MARKER-IN-ERROR")])
def test_model_failures_are_not_logged(failure, caplog, capsys, monkeypatch):
    monkeypatch.setattr(agent, "RETRY_BASE_DELAY_SECONDS", 0)
    with caplog.at_level(logging.INFO):
        result, _ = run(samples.DIGITAL, *[failure] * 3)
    assert result.status == "failed"
    everything = caplog.text + "".join(capsys.readouterr())
    for secret in ["secret detail", "MARKER-IN-ERROR", "Client workshop", "test-key-not-real"]:
        assert secret not in everything
