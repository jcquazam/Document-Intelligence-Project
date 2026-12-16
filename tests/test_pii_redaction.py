"""All values below are synthetic (example.com, 555-01xx, test card numbers)."""

import logging

import pytest

import generate_samples as samples
from services.pii_redaction import PLACEHOLDERS, redact_pii
from services.redaction_review import review_reasons


def check(text: str, category: str, *secrets: str):
    result = redact_pii(text)
    for secret in secrets:
        assert secret not in result.redacted_text, result.redacted_text
    assert PLACEHOLDERS[category] in result.redacted_text, result.redacted_text
    assert result.counts[category] >= 1
    assert result.total == result.counts[category], (result.counts, result.redacted_text)
    return result


@pytest.mark.parametrize("email", [
    "priya.raman@example.com",
    "p.raman+claims@mail.example.co.in",
    "priya.raman @ example . com",
    "priya.raman@ example. com",
    "priya.raman(at)example.com",
    "priya.raman [at] example [dot] com",
    "priya.raman©example.com",
    "priya.raman@example,com",
])
def test_email(email):
    check(f"Write to {email} today", "email", email, "example")


@pytest.mark.parametrize("text,secret", [
    ("Call +1-202-555-0147 now", "555-0147"),
    ("Call (202) 555-0147 now", "555-0147"),
    ("Call 202.555.0147 now", "555.0147"),
    ("Call 202 555 0147 now", "555 0147"),
    ("Call +1 - 202 - 555 - 0147 now", "0147"),
    ("Call +91 98765 43210 now", "43210"),
    ("Phone: 2025550147", "2025550147"),
    ("Ph0ne : 202-555-O147", "O147"),
    ("Mobile No. 98765-43210", "43210"),
    ("Contact Number\n202 555 0147", "0147"),
])
def test_phone(text, secret):
    check(text, "phone", secret)


@pytest.mark.parametrize("text,secret", [
    ("Bank Account Number: 004512367890", "004512367890"),
    ("Account No. 0045 1236 7890", "1236"),
    ("A/C #: 0045-1236-7890", "1236"),
    ("Acct: XXXXXX7890", "7890"),
    ("Acc0unt Numbar : OO45l2367890", "2367890"),
    ("Please credit account ending in 7890", "7890"),
    ("Account Number\n004512367890", "004512367890"),
    ("IBAN: GB29 NWBK 6016 1331 9268 19", "NWBK"),
])
def test_bank_account(text, secret):
    check(text, "bank_account", secret)


@pytest.mark.parametrize("text", [
    "Routing Number: 021000021",
    "ABA Routing No. 021000021",
    "R0uting #: 0210 0002 1",
    "RTN 021000021",
])
def test_routing_number(text):
    check(text, "routing_number", "021", "0210")


@pytest.mark.parametrize("text,secret", [
    ("SSN: 123-45-6789", "6789"),
    ("SSN 123456789", "123456789"),
    ("Social Security Number: 123 45 6789", "6789"),
    ("S.S.N. XXX-XX-6789", "6789"),
    ("The number 123-45-6789 was given", "6789"),
    ("Id 123 - 45 – 6789 on file", "6789"),
])
def test_ssn(text, secret):
    check(text, "ssn", secret)


@pytest.mark.parametrize("text,secret", [
    ("Paid with 4111 1111 1111 1111 today", "1111"),
    ("Paid with 4111-1111-1111-1111 today", "1111"),
    ("Paid with 378282246310005 today", "378282246310005"),
    ("Credit Card: 4111 1111 1111 1112", "1112"),
    ("Card No: XXXX-XXXX-XXXX-1234", "1234"),
    ("Visa ending in 4242", "4242"),
    ("Credit Card Number: 4lll llll llll llll", "llll"),
])
def test_credit_card(text, secret):
    check(text, "credit_card", secret)


@pytest.mark.parametrize("text,secrets", [
    ("Address: 221 Baker Street, Springfield, IL 62704", ["Baker", "62704"]),
    ("Residential Address:\n12 Rose Lane\nApt 4B\nAustin, TX 78701", ["Rose", "78701", "Austin"]),
    ("Home Address: Flat 302, Green Residency,\nPune 411045", ["Green", "411045"]),
    ("Ships to 1600 Maple Avenue, Suite 5, Dayton, OH 45402 soon", ["Maple", "45402"]),
    ("Send to P.O. Box 4521, Reno, NV 89501", ["4521", "89501"]),
])
def test_address(text, secrets):
    check(text, "address", *secrets)


@pytest.mark.parametrize("text,secrets", [
    ("Requester Name: Priya Raman", ["Priya", "Raman"]),
    ("Customer: MARCUS LINDQVIST", ["MARCUS"]),
    ("Name: Raman, Priya", ["Priya", "Raman"]),
    ("Account Holder - none\nAccount Holder: Dr. Aiko Tanaka", ["Aiko", "Tanaka"]),
    ("Customer Narne : jordan ellis", ["jordan", "ellis"]),
    ("Cardholder Name:\nSamuel Adeyemi", ["Adeyemi"]),
    ("Dear Hannah,\nYour claim is approved.", ["Hannah"]),
    ("Kind regards,\nDaniel Okafor", ["Okafor"]),
])
def test_names(text, secrets):
    check(text, "customer_name", *secrets)


@pytest.mark.parametrize("text,category,secret", [
    ("_Approver: Hannah Weiss", "customer_name", "Weiss"),
    ("|Requester Name:_ Hannah Weiss", "customer_name", "Weiss"),
    ("_Name: Hannah Weiss", "customer_name", "Weiss"),
    ("_Account Number: 004512367890", "bank_account", "0045"),
    ("_Phone:_ 2025550147", "phone", "0147"),
    ("_Address: 9 Unmarked Way North", "address", "Unmarked"),
])
def test_ocr_specks_around_labels(text, category, secret):
    check(text, category, secret)


@pytest.mark.parametrize("line", [
    "Approver. Hannah Weiss", "Approver  Hannah Weiss", "Approved by - Hannah Weiss",
])
def test_gate_catches_damaged_name_labels(line):
    text = redact_pii(f"Requester Name: Priya Raman\n{line}").redacted_text
    assert "Weiss" not in text or review_reasons(text)


def test_name_is_redacted_everywhere_once_found():
    result = redact_pii("Requester Name: Priya Raman\nNote: priya  raman attended.")
    assert result.counts["customer_name"] == 2
    assert "raman" not in result.redacted_text.lower()


def test_name_stops_before_next_field():
    result = redact_pii("Employee Name: Priya Raman Department: Sales")
    assert result.redacted_text == "Employee Name: [CUSTOMER_NAME] Department: Sales"


@pytest.mark.parametrize("text", [
    "Total Amount Claimed: USD 1,250.00",
    "Receipt total: USD 907.50",
    "Opening Balance: 1234567.89\nClosing Balance: 12,34,567.00",
    "Account Balance: 45,000.00",
    "Current account balance is $3,500",
    "Amount: 4111111111111111.00",
    "Payment of ₹ 98765 made on 2026-12-01",
    "Dates: 2026-12-01, 01/12/2026, 01.12.2026, 2026-12-01 to 2026-12-10",
    "Reference ID: REQ-2026-10421",
    "Invoice INV-202555 0147 units",
    "Totals: 100 200 3000",
    "Expense Category: Client Entertainment",
    "Description: Flight and hotel for client workshop",
    "Dear Sir,\nThe customer account was opened.",
    "Email Address: not provided",
])
def test_preserves_non_pii(text):
    result = redact_pii(text)
    assert result.redacted_text == text, result.counts
    assert result.total == 0


@pytest.mark.parametrize("text,expected", [
    ("Account: 004512367890 2026-12-01", "Account: [BANK_ACCOUNT] 2026-12-01"),
    ("Account No: 004512367890 500.00", "Account No: [BANK_ACCOUNT] 500.00"),
    ("Phone: 202-555-0147 USD 40.00", "Phone: [PHONE] USD 40.00"),
    ("Address: 9 Oak Road Total: USD 500.00", "Address: [ADDRESS] Total: USD 500.00"),
])
def test_neighbouring_values_survive(text, expected):
    assert redact_pii(text).redacted_text == expected


ALL_CATEGORIES = """Customer Name: Priya Raman
Email: priya.raman@example.com
Phone: (202) 555-0147
Bank Account Number: 004512367890
Routing Number: 021000021
SSN: 123-45-6789
Trace ID: 9X8Y7654321
Credit Card: 4111 1111 1111 1111
Address:
221 Baker Street
Springfield, IL 62704
Balance: USD 9,876.54
Date: 2026-12-01
Regards,
Priya Raman"""


def test_all_categories_together():
    result = redact_pii(ALL_CATEGORIES)
    assert result.counts == {**dict.fromkeys(PLACEHOLDERS, 1), "customer_name": 2}
    for secret in ["Priya", "example", "0147", "0045", "02100", "6789", "1111", "Baker", "62704"]:
        assert secret not in result.redacted_text
    assert "Balance: USD 9,876.54" in result.redacted_text
    assert "Date: 2026-12-01" in result.redacted_text


@pytest.mark.parametrize("text", [
    ALL_CATEGORIES, samples.DIGITAL, samples.SCANNED, samples.IMAGE, samples.CONFLICTING,
    "Address:\n[ADDRESS]\nAustin, TX 78701", "Dear Hannah,\nHannah, call 202-555-0147.",
])
def test_idempotent(text):
    once = redact_pii(text)
    twice = redact_pii(once.redacted_text)
    assert twice.redacted_text == once.redacted_text
    assert twice.total == 0


@pytest.mark.parametrize("text", [samples.DIGITAL, samples.SCANNED, samples.IMAGE, samples.CONFLICTING])
def test_samples(text):
    result = redact_pii(text)
    counts = result.counts
    assert counts["email"] == counts["phone"] == counts["bank_account"] == 1
    assert counts["customer_name"] >= 1
    assert "@example.com" not in result.redacted_text
    for line in text.splitlines():
        if "USD" in line or line.startswith(("Date:", "Reference ID:")):
            assert line in result.redacted_text


def test_nothing_raw_is_logged_or_returned(caplog, capsys):
    with caplog.at_level(logging.DEBUG):
        result = redact_pii(ALL_CATEGORIES)
    dumped = caplog.text + "".join(capsys.readouterr()) + repr(result) + result.model_dump_json()
    for secret in ["Priya", "priya.raman", "004512367890", "123-45-6789", "4111 1111"]:
        assert secret not in dumped
    assert set(result.model_dump()) == {"redacted_text", "counts"}


def test_empty_text():
    assert redact_pii("").total == 0
