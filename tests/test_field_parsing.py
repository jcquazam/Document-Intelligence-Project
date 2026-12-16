from decimal import Decimal

import pytest

from schemas.document_schema import RawTransaction, Transaction
from services.field_parsing import Source, deduplicate, parse_amount


@pytest.mark.parametrize("text,expected", [
    ("1,250.00", "1250.00"), ("$1,250.00", "1250.00"), ("USD 45", "45"),
    ("₹1,00,000.50", "100000.50"), ("(45.00)", "-45.00"), ("-$45.00", "-45.00"),
    ("$-45.00", "-45.00"), ("45.00-", "-45.00"), ("90.00 DR", "-90.00"), ("90.00 CR", "90.00"),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == Decimal(expected)


@pytest.mark.parametrize("text", [None, "", "about 40", "40 or 50", "N/A", "1.2.3"])
def test_parse_amount_rejects(text):
    assert parse_amount(text) is None


@pytest.mark.parametrize("printed", [
    "2026-12-01", "12/01/2026", "01/12/2026", "1 December 2026", "Dec 1, 2026", "01-Dec-2026",
])
def test_date_formats_are_grounded(printed):
    assert Source(f"Date: {printed}").date("2026-12-01") is not None


def test_date_and_currency_grounding():
    source = Source("Paid $5 on 01 Dec. Year 2026")
    assert source.date("2026-12-01") and source.date("2026-12-02") is None
    assert source.currency("usd") == "USD" and source.currency("INR") is None


def rows(*specs):
    raw, parsed = [], []
    for section, balance in specs:
        raw.append(RawTransaction(section=section, date="2026-11-01", description="Coffee",
                                  debit="5.00", credit=None, running_balance=balance))
        parsed.append(Transaction(date="2026-11-01", description="Coffee", debit=Decimal("5.00"),
                                  running_balance=Decimal(balance) if balance else None))
    return raw, parsed


@pytest.mark.parametrize("specs,kept", [
    ([("A", None), ("A", None)], 2),  # two real purchases
    ([("A", "10"), ("A", "5")], 2),
    ([("A", None), ("B", None)], 1),  # same purchase listed twice
    ([("A", None), ("A", None), ("B", "10"), ("B", "5")], 2),
    ([("A", "10"), ("A", "10")], 1),
])
def test_deduplicate(specs, kept):
    transactions, removed = deduplicate(*rows(*specs))
    assert len(transactions) == kept and removed == len(specs) - kept
