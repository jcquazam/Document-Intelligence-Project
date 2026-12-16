"""Payment recipients and card identifiers in transaction lines. All values synthetic."""

import pytest

from services.pii_redaction import redact_pii
from services.redaction_review import clear_for_model, residual_pii, review_reasons


@pytest.mark.parametrize("line", [
    "Zelle payment to ROWAN SAMPLEMAN 40.00",
    "Zelle Transfer From rowan sampleman 40.00",
    "Venmo Rowan Sampleman 40.00",
    "Cash App sent to Rowan Sampleman",
    "UPI/Rowan Sampleman/ref",
    "Online Transfer to Rowan Sampleman 40.00",
    "WIRE FROM SAMPLEMAN, ROWAN 40.00",
    "Payment to Rowan 40.00",
    "BEN: ROWAN SAMPLEMAN",
    "ORIG=Rowan Sampleman",
])
def test_payment_recipient_is_removed_and_reviewed(line):
    result = redact_pii(line)
    assert "rowan" not in result.redacted_text.lower(), result.redacted_text
    assert "sampleman" not in result.redacted_text.lower(), result.redacted_text
    assert "[PAYEE]" in result.redacted_text and result.counts["customer_name"] >= 1
    assert clear_for_model(result)[0] is None
    assert redact_pii(result.redacted_text).redacted_text == result.redacted_text


@pytest.mark.parametrize("line", [
    "Rent payment 1,200.00", "Payroll deposit 3,200.00", "Online Transfer to savings account",
    "Payment from Payroll", "Wire from EXAMPLE NATIONAL BANK", "Payment to Capital One",
    "Total amount to be paid is USD 10.00",
])
def test_ordinary_descriptions_survive(line):
    assert redact_pii(line).redacted_text == line


@pytest.mark.parametrize("line", [
    "CARD 4321", "Debit Card XXXX4321", "CRD 4321", "VISA *4321", "Mastercard ending in 4321",
    "amex x4321", "POS PURCHASE *4321", "card no. 4321",
])
def test_card_identifiers(line):
    assert "4321" not in redact_pii(line).redacted_text


def test_upi_handle():
    assert "rowan" not in redact_pii("UPI rowan.s@okaxis 40.00").redacted_text


@pytest.mark.parametrize("leftover", [
    "Zelle Conf 1; ROWAN SAMPLEMAN", "Venmo memo Rowan Sampleman", "VISA 4321", "POS *4321",
])
def test_second_check_catches_leftovers_without_the_redaction_rules(leftover):
    assert residual_pii(leftover)


@pytest.mark.parametrize("line", [
    "Zelle payment to [PAYEE] Conf 1", "Venmo [CUSTOMER_NAME]", "Cash App Transfer 40.00",
])
def test_second_check_accepts_redacted_lines(line):
    assert residual_pii(line) == []


# --- Layouts found in statements (all names and numbers synthetic) ----------

ROWS = "Account Statement\nAccount Holder: Morgan Example\nOpening Balance: 100.00\n"


def assert_removed(text: str, *secrets: str) -> str:
    redacted = redact_pii(text).redacted_text
    for secret in secrets:
        assert secret.lower() not in redacted.lower(), redacted
    return redacted


@pytest.mark.parametrize("number", ["800-5550100", "402-9357733"])
def test_merchant_phone_on_a_card_row(number):
    line = f"11/05 Card Purchase 11/04 Example Store {number} CO Card 4321 -25.00 1,975.00"
    redacted = assert_removed(ROWS + line, number, "4321")
    assert "-25.00 1,975.00" in redacted and residual_pii(redacted) == []


def test_name_after_an_asterisk():
    line = "0001 11/05 Payment Sent 11/04 Cash App*Rowan Sampleman* Testville CA Card 4321 -25.00 75.00"
    redacted = assert_removed(ROWS + line, "Rowan", "Sampleman")
    assert "Cash App*[PAYEE]*" in redacted and "-25.00 75.00" in redacted
    assert residual_pii(redacted) == []


def test_long_name_is_removed_whole_with_its_reference():
    line = "11/05 Zelle Payment From Rowan Quill Ash Vale Sampleman Bac0Xy1Zq2R 25.00 125.00"
    redacted = assert_removed(ROWS + line, "Rowan", "Quill", "Vale", "Sampleman", "Bac0Xy1Zq2R")
    assert "[PAYEE] [IDENTIFIER] 25.00 125.00" in redacted
    assert residual_pii(redacted) == []


def test_name_words_that_are_also_ordinary_words_are_still_removed():
    assert_removed(ROWS + "11/05 Zelle Payment To Rowan May Sampleman 25.00", "Rowan", "Sampleman")


@pytest.mark.parametrize("row", [
    "11/05 Zelle Payment From Rowan\nSampleman Bac0Xy1Zq2R 25.00 125.00",
    "11/05 Zelle Payment From\nRowan Sampleman Bac0Xy1Zq2R 25.00 125.00",
    "11/05 Zelle Payment\nFrom Rowan Sampleman 25.00 125.00",
    "11/05 Zelle Payment From Rowan Quill\nSampleman\n25.00 125.00",
])
def test_wrapped_descriptions(row):
    redacted = assert_removed(ROWS + row, "Rowan", "Sampleman", "Quill")
    assert "25.00" in redacted
    assert clear_for_model(redact_pii(ROWS + row))[0] is None
    assert redact_pii(redacted).redacted_text == redacted


def test_next_transaction_is_not_read_as_a_wrapped_name():
    text = ROWS + "11/05 Zelle Payment From Rowan Sampleman\n11/06 Example Grocery Market -5.00"
    assert "11/06 Example Grocery Market -5.00" in redact_pii(text).redacted_text


@pytest.mark.parametrize("leftover", [
    "11/05 Zelle Payment From [PAYEE] Sampleman Bac0 25.00",
    "11/05 Zelle Payment From Rowan\nSampleman 25.00",
    "11/05 Cash App*Rowan Sampleman* 25.00",
    "11/05 Zelle Payment Early Warning Services LLC 25.00",  # no exemption on a row
    "Questions about Zelle? Ask Rowan Sampleman today.",  # a name in prose
])
def test_second_check_still_catches_names(leftover):
    assert residual_pii(leftover)


@pytest.mark.parametrize("notice", [
    "Please see our Zelle ® Service Agreement and Privacy Notice for details.",
    "the Zelle ® Service Agreement in our Digital Services Agreement with the terms that apply",
    "Zelle and the Zelle related marks are wholly owned by Early Warning Services, LLC and are used under license.",
    "You can send money with Zelle to friends and family.",
])
def test_service_boilerplate_is_not_a_person(notice):
    assert redact_pii(notice).redacted_text == notice
    assert residual_pii(notice) == []


def test_placeholder_is_not_read_as_a_payee_label():
    assert not any("name label" in reason for reason in review_reasons("Note [PAYEE] Example Grocery"))
    assert any("name label" in reason for reason in review_reasons("Payee: Rowan Sampleman"))


def test_menu_name_in_instructions_is_not_a_header_name():
    prose = "• On the site: sign in to your account, go to the Help Desk (the three line menu)."
    reasons = review_reasons(f"Account Statement\n{prose}\nOpening Balance: 1.00")
    assert not any("header" in reason for reason in reasons)


@pytest.mark.parametrize("line", [
    "the ROWAN SAMPLEMAN", "Rowan Sampleman", "Statement prepared for Rowan Sampleman",
])
def test_names_in_the_header_are_still_found(line):
    result = redact_pii(f"Account Statement\n{line}\nOpening Balance: 1.00")
    assert clear_for_model(result)[0] is None


def test_place_names_are_only_ignored_after_a_removed_name():
    assert residual_pii("11/05 Cash App*Rowan Sampleman CA Card 25.00")
    assert residual_pii("11/05 Cash App*[PAYEE]* Rowan Sampleman 25.00")
