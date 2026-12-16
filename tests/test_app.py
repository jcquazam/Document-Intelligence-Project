"""Pipeline and UI tests with a fake model. No network."""

import json
import shutil

import pytest
import pytesseract
from streamlit.testing.v1 import AppTest

import generate_samples as samples
from agents import extraction_agent as agent
from config import BASE_DIR, Settings
from services.pipeline import run_pipeline
from tests.test_extraction_agent import (
    REIMBURSEMENT_PAYLOAD,
    STATEMENT_PAYLOAD,
    FakeLlm,
    answers,
    api_error,
)

FAKE_KEY = "test-key-not-real"
needs_tesseract = pytest.mark.skipif(
    shutil.which(pytesseract.pytesseract.tesseract_cmd) is None, reason="Tesseract is not installed"
)


def claim_payload(reference, date, amount, category):
    return REIMBURSEMENT_PAYLOAD | dict(
        reference_id=reference, request_date=date, requested_amount=amount,
        expense_category=category, claimed_amount=None,
    )


PAYLOADS = {
    "bank_statement.pdf": answers("BANK_STATEMENT", STATEMENT_PAYLOAD),
    "reimbursement_request.pdf": answers("REIMBURSEMENT_REQUEST", REIMBURSEMENT_PAYLOAD),
    "scanned_reimbursement.pdf": answers("REIMBURSEMENT_REQUEST", claim_payload(
        "REQ-2026-10422", "2026-12-03", "364.49", "Office Equipment")),
    "conflicting_amounts.txt": answers("REIMBURSEMENT_REQUEST", claim_payload(
        "REQ-2026-10424", "2026-12-10", "1,250.00", "Client Entertainment")),
}


@pytest.fixture
def fake(monkeypatch):
    model = FakeLlm(replies=[], requests=[])
    monkeypatch.setattr(agent, "_gemini_model", lambda settings: (model, None))
    monkeypatch.setattr(agent, "load_settings", lambda: Settings(api_key=FAKE_KEY))
    monkeypatch.setattr(agent, "RETRY_BASE_DELAY_SECONDS", 0)
    return model


def app() -> AppTest:
    return AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=120).run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def process_sample(at, fake, name):
    fake.replies = list(PAYLOADS[name])
    at.sidebar.selectbox[0].select(name).run()
    button(at, "Process Document").click().run()
    assert not at.exception, at.exception
    return at


def metrics(at):
    return {m.label: m.value for m in at.metric}


def shown(at) -> str:
    """All visible text, without Markdown escapes."""
    elements = [*at.success, *at.warning, *at.error, *at.info, *at.markdown, *at.code]
    frames = [d.value.to_string() for d in [*at.dataframe, *at.table]]
    return " ".join([str(e.value) for e in elements] + frames).replace("\\", "")


def test_initial_screen(fake):
    at = app()
    assert not at.exception
    assert at.title[0].value == "AI Document Intelligence"
    assert at.caption[0].value == "Powered by Google ADK and Gemini"
    assert set(metrics(at).values()) == {"—"}
    assert button(at, "Process Document").disabled


@pytest.mark.parametrize("name,kind,decision,banner,expected", [
    ("bank_statement.pdf", "Bank statement", "Accepted", "success",
     ["USD 4,213.75", "USD 0.00", "Payroll deposit", "USD 2,500.00"]),
    ("reimbursement_request.pdf", "Reimbursement", "Accepted", "success",
     ["REQ-2026-10421", "USD 775.75", "Business Travel"]),
    pytest.param("scanned_reimbursement.pdf", "Reimbursement", "Accepted", "success",
                 ["REQ-2026-10422", "USD 364.49"], marks=needs_tesseract),
    ("conflicting_amounts.txt", "Reimbursement", "Review", "warning",
     ["USD 1,250.00", "USD 907.50", "USD 1,520.00", "Conflicting amounts"]),
])
def test_demo_scenarios(fake, name, kind, decision, banner, expected):
    at = process_sample(app(), fake, name)
    values = metrics(at)
    assert (values["Document type"], values["Validation decision"]) == (kind, decision), shown(at)
    assert int(values["PII entities redacted"]) >= 4
    assert getattr(at, banner)
    text = shown(at)
    for item in expected:
        assert item in text, (item, text)
    for secret in ["Priya", "Marcus", "Jordan", "TAYLOR", "@example.com", "555-01"]:
        assert secret not in text
    assert at.download_button[0].label == "Download JSON"
    assert [e.label for e in at.expander] == [
        "Structured JSON", "Validation results", "Processing metadata", "Model and token usage"]


def test_reruns_do_not_call_the_model_again(fake):
    at = process_sample(app(), fake, "reimbursement_request.pdf")
    assert len(fake.requests) == 2
    at.run()
    at.run()
    assert len(fake.requests) == 2 and metrics(at)["Validation decision"] == "Accepted"


def test_changing_document_and_reset_clear_results(fake):
    at = process_sample(app(), fake, "reimbursement_request.pdf")
    at.sidebar.selectbox[0].select("conflicting_amounts.txt").run()
    assert set(metrics(at).values()) == {"—"} and not at.success
    assert len(fake.requests) == 2

    at = process_sample(at, fake, "conflicting_amounts.txt")
    button(at, "Reset").click().run()
    assert set(metrics(at).values()) == {"—"}
    assert at.sidebar.selectbox[0].value is None


def test_api_failure_is_shown_without_details(fake):
    at = app()
    fake.replies = [api_error(401)]
    at.sidebar.selectbox[0].select("reimbursement_request.pdf").run()
    button(at, "Process Document").click().run()
    assert not at.exception
    assert "PROCESSING ERROR" in shown(at) and "rejected the API key" in shown(at)
    assert "secret detail" not in shown(at) and FAKE_KEY not in shown(at)


def test_upload_needs_confirmation_and_the_privacy_gate_holds(fake):
    at = app()
    text = b"Please repay USD 40.00 for the taxi Priya took."
    at.sidebar.file_uploader[0].upload("note.txt", text, "text/plain").run()
    assert button(at, "Process Document").disabled
    at.sidebar.checkbox[0].check().run()
    button(at, "Process Document").click().run()
    assert not at.exception
    assert "HUMAN REVIEW REQUIRED" in shown(at) and fake.requests == []
    assert button(at, "Send redacted text to Gemini").disabled

    fake.replies = answers("UNKNOWN")
    next(c for c in at.checkbox if c.label.startswith("I read it")).check().run()
    assert fake.requests == []  # ticking the box alone sends nothing
    button(at, "Send redacted text to Gemini").click().run()
    assert not at.exception and len(fake.requests) == 1
    assert metrics(at)["Document type"] == "Unknown"
    assert metrics(at)["Validation decision"] == "Review"


def test_bad_upload_is_an_error(fake):
    at = app()
    at.sidebar.file_uploader[0].upload("broken.pdf", b"not a pdf", "application/pdf").run()
    at.sidebar.checkbox[0].check().run()
    button(at, "Process Document").click().run()
    assert "PROCESSING ERROR" in shown(at) and fake.requests == []


def test_pipeline_result_holds_no_raw_text(fake):
    fake.replies = list(PAYLOADS["reimbursement_request.pdf"])
    stages = []
    result = run_pipeline(samples.build_pdf(samples.DIGITAL), "a.pdf", on_stage=stages.append)
    assert result.decision == "ACCEPTED", result.reasons
    assert stages == ["ingestion", "redaction", "privacy_gate", "classification",
                      "extraction", "validation", "routing"]
    assert [c.step for c in result.extraction.calls] == ["classifier", "reimbursement_extractor"]
    dumped = result.model_dump_json()
    for secret in ["Priya", "priya.raman", "004512367890", FAKE_KEY]:
        assert secret not in dumped
    assert json.loads(dumped)["document"]["extracted_text"] == ""


def test_damaged_document_is_not_auto_accepted():
    from schemas.document_schema import ExtractionResult, ProcessedDocument, ValidationResult
    from services.pipeline import route

    document = ProcessedDocument(document_id="d", filename="a.pdf", processing_status="success",
                                 warnings=["The PDF was damaged and repaired."])
    passed = ValidationResult(document_id="d", validation_status="PASSED", review_required=False)
    extraction = ExtractionResult(status="success")
    assert route(document, extraction, passed)[0] == "HUMAN_REVIEW"
    assert route(document.model_copy(update={"warnings": []}), extraction, passed)[0] == "ACCEPTED"
    flagged = passed.model_copy(update={"review_required": True})
    assert route(document.model_copy(update={"warnings": []}), extraction, flagged)[0] == "HUMAN_REVIEW"
