"""``demo.py review`` on synthetic documents. No network, no model."""

import socket

import pymupdf
import pytest

import demo
import demo_review
import generate_samples as samples
from tests.test_app import fake  # noqa: F401 (fixture)

SECRETS = ["Rowan", "Sampleman", "Quark", "Vale", "004512367890", "8005550100", "Orchard",
           "rowan@example.com", "Bac0Xy1Zq2R", "77123456789"]
HEAD = "Account Statement\nAccount Holder: Rowan Sampleman\nOpening Balance: 100.00\n"


@pytest.fixture(autouse=True)
def incoming(monkeypatch, tmp_path):
    folder = tmp_path / "incoming"
    folder.mkdir()
    monkeypatch.setattr(demo, "INCOMING_DIR", folder)
    monkeypatch.setattr(demo, "AUDIT_FILE", tmp_path / "audit.jsonl")

    def forbidden(*args, **kwargs):
        raise AssertionError("review must stay local")

    monkeypatch.setattr(demo, "run_pipeline", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("sys.stdin", type("Pipe", (), {"isatty": lambda self: False})())
    return folder


def review(capsys, *argv) -> str:
    assert demo.main(["review", *argv]) == 0
    output = capsys.readouterr()
    for secret in SECRETS:
        assert secret.lower() not in (output.out + output.err).lower(), secret
    assert not demo.AUDIT_FILE.exists()
    return output.out


def rows(text: str, title: str) -> list[list[str]]:
    """The body rows of the table under ``title``."""
    block = text.split(title, 1)[1].split("---\n", 1)[1]
    return [line.split() for line in block.split("\n\n", 1)[0].splitlines()
            if not line.startswith("  ...")]


def pdf(path, *pages):
    with pymupdf.open() as document:
        for text in pages:
            document.new_page().insert_text((72, 72), text, fontsize=10)
        document.save(path)


def test_page_and_line_of_each_redaction(incoming, fake, capsys):  # noqa: F811
    pdf(incoming / "two.pdf",
        HEAD + "11/02 Example Grocery -10.00",
        "Daily activity\nEmail: rowan@example.com\nAccount Number: 004512367890")
    out = review(capsys)
    found = {(r[0], r[1], r[-2]) for r in rows(out, "Redacted occurrences")}
    assert ("1", "2", "[CUSTOMER_NAME]") in found
    assert ("2", "2", "[EMAIL]") in found
    assert ("2", "3", "[BANK_ACCOUNT]") in found
    assert not fake.requests


def test_dropped_address_lines_do_not_shift_line_numbers(incoming, capsys):
    (incoming / "a.txt").write_text(
        "Address:\n12 Orchard Lane\nApt 4\nTestville, TX 78701\nNotes follow\n"
        "Email: rowan@example.com\n")
    out = review(capsys)
    found = rows(out, "Redacted occurrences")
    assert [r for r in found if "removed)" in r[-2]]
    assert ["1", "6", "email", "[EMAIL]", "1"] in found


def test_residual_findings_are_located_and_masked(incoming, fake, capsys):  # noqa: F811
    (incoming / "held.txt").write_text(
        f"{samples.DIGITAL}\nPlease call Dr. Quark today.\nfiller\nThen ask Mr. Vale.\n")
    out = review(capsys)
    found = rows(out, "Suspicious residual PII")
    first = samples.DIGITAL.count("\n") + 1
    assert [r[3] for r in found] == ["TITLE_AND_NAME"] * 2
    assert int(found[1][2]) - int(found[0][2]) == 2 and int(found[0][2]) >= first
    assert "Dr. Aaaaa" in out and "Mr. Aaaa" in out
    assert "Privacy decision: BLOCKED" in out and not fake.requests


def test_ambiguous_removals_are_listed_with_context(incoming, capsys):
    (incoming / "pay.txt").write_text(
        HEAD + "11/03 Zelle Payment To Rowan Vale Bac0Xy1Zq2R -5.00\n11/04 Entry 77123456789 -1.00\n")
    out = review(capsys)
    codes = {r[3]: (r[1], r[2]) for r in rows(out, "Ambiguous removals to confirm")}
    assert codes["RECIPIENT_REMOVED"] == ("1", "4")
    assert codes["UNLABELLED_NUMBER_REMOVED"] == ("1", "5")
    assert "[PAYEE]" in out and "-9.99" in out and "Privacy decision: NEEDS APPROVAL" in out


def test_integrity_passes_and_reports_amounts_and_dates(incoming, capsys):
    (incoming / "s.txt").write_text(samples.STATEMENT)
    table = {r[0]: r[1:] for r in rows(review(capsys), "Financial data integrity")}
    for name in ("Amounts", "Dates"):
        before, after, missing, added, result = table[name]
        assert before == after != "0" and (missing, added, result) == ("0", "0", "PASS")


def test_integrity_detects_a_lost_or_changed_figure():
    amounts, dates = demo_review.integrity(
        "11/02 rent 1,200.00 and 5.00 on 2026-12-01", "11/02 rent 1,200.00 and 6.00")
    assert amounts == ("Amounts", 2, 2, 1, 1)
    assert dates == ("Dates", 2, 1, 1, 0)


def test_mask_hides_every_unknown_word_and_digit():
    line = "11/05 Zelle payment from April Sampleman ref X9 [PAYEE] [FORGED] é"
    assert demo_review.mask(line) == (
        "99/99 Zelle payment from Aaaaa Aaaaaaaaa ref A9 [PAYEE] [AAAAAA] a")


def test_inspect_shows_only_masked_lines(incoming, capsys, monkeypatch):
    (incoming / "held.txt").write_text(f"{samples.DIGITAL}\nRowan note\nPlease call Dr. Quark.\n")
    answers = iter(["nonsense", "99", "1", ""])
    monkeypatch.setattr("sys.stdin", type("Terminal", (), {"isatty": lambda self: True})())
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    out = review(capsys)
    assert out.count("Enter a number") == 2
    assert ">> | Please call Dr. Aaaaa." in out
    assert "| Aaaaa aaaa" in out  # the neighbouring line, masked too


def test_no_prompt_without_a_terminal(incoming, capsys, monkeypatch):
    (incoming / "held.txt").write_text(f"{samples.DIGITAL}\nPlease call Dr. Quark.\n")
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("prompted"))
    review(capsys)


def test_review_covers_every_document_and_does_not_change_the_gate(incoming, capsys):
    (incoming / "held.txt").write_text(f"{samples.DIGITAL}\nPlease call Dr. Quark.\n")
    (incoming / "ok.txt").write_text(samples.DIGITAL)
    (incoming / "empty.txt").write_bytes(b"")
    assert demo.main(["review"]) == 1  # one document could not be read
    out = capsys.readouterr().out
    summary = {r[0]: r[-1] for r in rows(out, "REVIEW SUMMARY\n" + "=" * 78)}
    assert summary == {"empty.txt": "FAILED", "held.txt": "BLOCKED", "ok.txt": "APPROVAL"}
    session = demo.Session()
    assert [demo.gate(d) for d in session.documents()] == ["FAILED", "BLOCKED", "NEEDS APPROVAL"]
