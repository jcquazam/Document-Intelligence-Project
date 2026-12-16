"""The demo CLI on synthetic documents in a temporary "incoming" folder.

No test reads the real data/incoming folder, and no test uses the network.
"""

import json
import socket
import uuid

import pytest

import demo
import generate_samples as samples
from config import BASE_DIR
from tests.test_app import FAKE_KEY, PAYLOADS, fake, needs_tesseract  # noqa: F401

PERSONAL = ["Priya", "Raman", "Marcus", "Jordan", "Ellis", "TAYLOR", "@example.com", "555-01",
            "Zebulon", "Quark", "123-45", FAKE_KEY]
BANK = "bank_statement.pdf"
CLAIM = "conflicting_amounts.txt"
HELD = "held.txt"


@pytest.fixture(autouse=True)
def incoming(monkeypatch, tmp_path):
    folder = tmp_path / "incoming"
    folder.mkdir()
    (folder / ".gitkeep").touch()
    monkeypatch.setattr(demo, "INCOMING_DIR", folder)
    monkeypatch.setattr(demo, "AUDIT_FILE", tmp_path / "audit.jsonl")
    return folder


def add(folder, *names):
    content = {
        BANK: samples.build_pdf(samples.STATEMENT),
        CLAIM: samples.CONFLICTING.encode(),
        # An honorific in prose is residual PII: the redaction rules leave it.
        HELD: f"{samples.DIGITAL}\nPlease call Dr. Quark about this.\n".encode(),
    }
    for name in names:
        (folder / name).write_bytes(content[name])


def terminal(monkeypatch, *answers, before=lambda: None):
    """A person at a terminal giving these answers to the approval prompts."""
    remaining = list(answers)

    def ask(prompt):
        before()
        return remaining.pop(0)

    monkeypatch.setattr("sys.stdin", type("Terminal", (), {"isatty": lambda self: True})())
    monkeypatch.setattr("builtins.input", ask)
    return remaining


def run(capsys, *argv, code=0) -> str:
    assert demo.main(list(argv)) == code
    output = capsys.readouterr()
    text = output.out + output.err
    for item in PERSONAL:
        assert item not in text, item
    stored = demo.AUDIT_FILE.read_text() if demo.AUDIT_FILE.exists() else ""
    for item in [*PERSONAL, "4,213.75", "REQ-2026", "Payroll", ".pdf", ".txt"]:
        assert item not in stored, item
    return output.out


def replies(*names):
    return [reply for name in names for reply in PAYLOADS[name]]


def events() -> list[dict]:
    return [json.loads(line) for line in demo.AUDIT_FILE.read_text().splitlines()]


def test_empty_folder(capsys):
    assert "No PDF, PNG, JPG or TXT documents" in run(capsys, "ingest")


@needs_tesseract
def test_every_type_is_discovered_and_stays_local(incoming, fake, capsys, monkeypatch):  # noqa: F811
    text = "Name: Zebulon Quark\nSSN: 123-45-6789\n"
    (incoming / "a.txt").write_text(text)
    (incoming / "b.PDF").write_bytes(samples.build_pdf(text))
    (incoming / "c.jpg").write_bytes(samples.build_image(text, "JPEG"))
    (incoming / "d.png").write_bytes(samples.build_image(text))
    (incoming / "e.docx").write_bytes(b"unsupported")

    def forbidden(*args, **kwargs):
        raise AssertionError("must stay local")

    monkeypatch.setattr(demo, "run_pipeline", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    for command in ("ingest", "ocr", "redact"):
        out = run(capsys, command)
        for name in ("a.txt", "b.PDF", "c.jpg", "d.png"):
            assert name in out
        assert "e.docx" not in out and ".gitkeep" not in out
    listing = run(capsys, "ingest")
    for column in ("Filename", "Document ID", "Type", "Pages", "Method", "Duration", "Status"):
        assert column in listing
    assert "4 of 4 ingested" in listing and "Unsupported files skipped: 1." in listing
    ids = [line.split()[1] for line in listing.splitlines() if line.split()[:1] == ["a.txt"]]
    assert uuid.UUID(ids[0])
    assert not fake.requests and not demo.AUDIT_FILE.exists()


def test_redact_table_and_preview(incoming, fake, capsys):  # noqa: F811
    add(incoming, CLAIM, HELD)
    out = run(capsys, "redact")
    assert "NEEDS APPROVAL" in out and "BLOCKED" in out and "[CUSTOMER_NAME]" not in out
    preview = run(capsys, "redact", "--preview", "--file", CLAIM)
    assert "[CUSTOMER_NAME]" in preview and HELD not in preview
    assert not fake.requests


def test_unreadable_document(incoming, capsys):
    (incoming / "empty.txt").write_bytes(b"")
    add(incoming, CLAIM)
    out = run(capsys, "ingest", code=1)
    assert "empty.txt: empty_file" in out and "1 of 2 ingested" in out


@pytest.mark.parametrize("command", ["extract", "validate", "conflict", "all"])
def test_nothing_is_sent_without_a_terminal(incoming, fake, capsys, monkeypatch, command):  # noqa: F811
    add(incoming, CLAIM)
    monkeypatch.setattr("sys.stdin", type("Pipe", (), {"isatty": lambda self: False})())
    out = run(capsys, command)
    assert "Approval needs an interactive terminal" in out and "NOT APPROVED" in out
    if command != "all":
        assert "[CUSTOMER_NAME]" not in out and "Redacted text of" not in out
    assert "NOT_ASKED" in [e["decision"] for e in events()]
    assert not fake.requests


@pytest.mark.parametrize("answer", ["", "y", "no", "YES please"])
def test_only_yes_approves(incoming, fake, capsys, monkeypatch, answer):  # noqa: F811
    add(incoming, CLAIM)
    terminal(monkeypatch, answer)
    assert "NOT APPROVED" in run(capsys, "extract")
    assert not fake.requests
    assert [e["decision"] for e in events()] == ["DECLINED"]


def test_approved_document_sends_redacted_text_only(incoming, fake, capsys, monkeypatch):  # noqa: F811
    add(incoming, BANK)
    fake.replies = replies(BANK)
    terminal(monkeypatch, "yes")
    out = run(capsys, "extract")
    assert "[CUSTOMER_NAME]" in out and "Payroll deposit" in out and "4,213.75" in out
    assert len(fake.requests) == 2
    sent = " ".join(str(request.contents) for request in fake.requests)
    for item in PERSONAL:
        assert item not in sent, item
    decision, record = events()
    assert decision["decision"] == "APPROVED"
    assert record["event"] == "document_processed"
    assert record["reviewed_document_id"] == decision["document_id"]


def test_residual_pii_blocks_with_no_way_to_approve(incoming, fake, capsys, monkeypatch):  # noqa: F811
    add(incoming, HELD)
    terminal(monkeypatch)  # any prompt would raise: there are no answers
    out = run(capsys, "extract")
    assert "BLOCKED" in out and "Redacted text" not in out
    assert not fake.requests
    assert [(e["decision"], e["signals"]) for e in events()] == [
        ("BLOCKED_RESIDUAL_PII", ["TITLE_AND_NAME"])]


def test_removed_recipient_needs_approval_and_is_not_sent(incoming, fake, capsys, monkeypatch):  # noqa: F811
    (incoming / "pay.txt").write_text(f"{samples.DIGITAL}\nZelle payment to Zebulon Quark 4.00\n")
    fake.replies = replies("reimbursement_request.pdf")
    terminal(monkeypatch, "yes")
    out = run(capsys, "extract")
    assert "[PAYEE]" in out and "recipient was removed" in out
    assert "Zebulon" not in " ".join(str(request.contents) for request in fake.requests)


def test_what_was_shown_is_what_is_sent(incoming, fake, capsys, monkeypatch):  # noqa: F811
    add(incoming, CLAIM)
    fake.replies = replies(CLAIM)
    terminal(monkeypatch, "yes", before=lambda: (incoming / CLAIM).write_text(
        "Name: Someone Else\nSwapped after the preview"))
    run(capsys, "extract")
    sent = " ".join(str(request.contents) for request in fake.requests)
    assert "1,520.00" in sent and "Swapped" not in sent


def test_validate_and_conflict(incoming, fake, capsys, monkeypatch):  # noqa: F811
    add(incoming, CLAIM)
    fake.replies = replies(CLAIM)
    terminal(monkeypatch, "yes")
    out = run(capsys, "validate")
    assert "Failed" in out and "HUMAN REVIEW" in out
    fake.replies = replies(CLAIM)
    terminal(monkeypatch, "yes")
    out = run(capsys, "conflict")
    for amount in ("1,250.00", "907.50", "1,520.00"):
        assert amount in out


def test_all_sends_each_document_once_and_audit_reads_it_back(incoming, fake, capsys, monkeypatch):  # noqa: F811
    add(incoming, BANK, CLAIM, HELD)
    fake.replies = replies(BANK, CLAIM)
    remaining = terminal(monkeypatch, "yes", "yes")
    out = run(capsys, "all")
    for title in ("INGEST", "OCR", "REDACT", "PRIVACY APPROVAL", "EXTRACT", "VALIDATE",
                  "CONFLICT CHECK", "AUDIT TRAIL"):
        assert title in out
    assert len(fake.requests) == 4 and not remaining
    trail = run(capsys, "audit")
    assert "BLOCKED_RESIDUAL_PII" in trail and "ACCEPTED" in trail and "HUMAN_REVIEW" in trail
    assert len(fake.requests) == 4  # reading the trail sends nothing
    assert '"event"' in run(capsys, "audit", "--json")


def test_model_failure_shows_a_code_only(incoming, fake, capsys, monkeypatch):  # noqa: F811
    add(incoming, CLAIM)
    fake.replies = [RuntimeError("secret detail")]
    terminal(monkeypatch, "yes")
    out = run(capsys, "extract", code=1)
    assert "Processing failed: unexpected_error" in out and "secret detail" not in out


def test_only_incoming_files_can_be_chosen(incoming, capsys):
    add(incoming, CLAIM)
    for name in ("/etc/hosts", "../config.py", "missing.txt"):
        assert "no supported document" in run(capsys, "ingest", "--file", name, code=1)


@pytest.mark.parametrize("file,line", [
    (".gitignore", "data/incoming/*"),
    (".dockerignore", "**/data/incoming"),
    (".gcloudignore", "data/incoming/"),
])
def test_incoming_is_excluded_from_git_and_uploads(file, line):
    lines = (BASE_DIR / file).read_text().splitlines()
    assert line in lines
    assert not any(item.startswith("!") and "incoming" in item and file != ".gitignore"
                   for item in lines)
