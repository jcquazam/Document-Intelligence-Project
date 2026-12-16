"""Audit records: KPIs and KRIs present, nothing from the document. No network."""

import inspect
import json
import re
import uuid
from datetime import datetime

import pytest
from streamlit.runtime.scriptrunner_utils.exceptions import StopException

import generate_samples as samples
from agents import extraction_agent as agent
from services import audit_log, redaction_review
from services.pipeline import run_pipeline
from tests.test_app import FAKE_KEY, app, button, fake  # noqa: F401 (fake is a fixture)
from tests.test_extraction_agent import (
    REIMBURSEMENT_PAYLOAD,
    STATEMENT_PAYLOAD,
    answers,
    api_error,
)

# Everything identifying or financial in the synthetic documents used here.
PRIVATE = [
    "Jordan", "Ellis", "Priya", "Raman", "Marcus", "TAYLOR", "@example.com", "555-01",
    "REQ-2026", "775.75", "4,213.75", "2,500.00", "Payroll", "Rent payment", "Grocery",
    "EXAMPLE NATIONAL BANK", "secret-file-name", FAKE_KEY, "<document",
    "secret detail",
]


def records(capsys) -> list[dict]:
    """Audit lines on stdout; each must be one complete JSON object."""
    output = capsys.readouterr().out
    for private in PRIVATE:
        assert private not in output, private
    return [json.loads(line) for line in output.splitlines() if line.startswith("{")]


def process(fake, replies, text=samples.DIGITAL, **options):  # noqa: F811
    fake.replies = list(replies)
    return run_pipeline(text.encode(), "secret-file-name.txt", **options)


REIMBURSEMENT = answers("REIMBURSEMENT_REQUEST", REIMBURSEMENT_PAYLOAD)


def test_record_has_id_timestamp_and_kpis(fake, capsys):  # noqa: F811
    result = process(fake, REIMBURSEMENT)
    [record] = records(capsys)
    assert record["message"] == record["event"] == "document_processed"
    assert record["severity"] == "INFO"
    assert uuid.UUID(record["document_id"]) == uuid.UUID(result.document.document_id)
    assert datetime.fromisoformat(record["time"].replace("Z", "+00:00")).utcoffset().total_seconds() == 0
    kpi = record["kpi"]
    assert kpi["processing_duration_ms"] == result.total_ms
    assert kpi["stage_duration_ms"] == result.stage_ms
    counts = result.extraction.redaction_counts
    assert kpi["pii_redactions"] == {"total": sum(counts.values()), "by_category": counts}
    assert kpi["pii_redactions"]["total"] > 0
    assert kpi["gemini_tokens"]["model_calls"] == 2
    assert record["kri"]["residual_pii"] == {"detected": False, "signals": []}
    assert record["kri"]["human_review"] == {"decision": "ACCEPTED", "required": False}
    assert record["kri"]["financial_reconciliation"]["status"] == "Passed"


def test_each_document_gets_its_own_id(fake, capsys):  # noqa: F811
    process(fake, REIMBURSEMENT)
    process(fake, REIMBURSEMENT)
    first, second = records(capsys)
    assert first["document_id"] != second["document_id"]


def test_token_usage_is_summed_over_calls(fake, capsys, monkeypatch):  # noqa: F811
    original = type(fake).generate_content_async

    async def with_usage(self, request, stream=False):
        async for response in original(self, request, stream):
            response.usage_metadata = agent.types.GenerateContentResponseUsageMetadata(
                prompt_token_count=100, candidates_token_count=20,
                thoughts_token_count=5, total_token_count=125)
            yield response

    monkeypatch.setattr(type(fake), "generate_content_async", with_usage)
    process(fake, REIMBURSEMENT)
    [record] = records(capsys)
    assert record["kpi"]["gemini_tokens"] == {
        "input": 200, "output": 40, "thinking": 10, "total": 250,
        "model_calls": 2, "failed_calls": 0, "calls_without_usage": 0,
    }


def test_reconciliation_failure(fake, capsys):  # noqa: F811
    text = samples.STATEMENT.replace("4,213.75", "4,300.00")
    payload = STATEMENT_PAYLOAD | {"closing_balance": "4,300.00"}
    process(fake, answers("BANK_STATEMENT", payload), text=text)
    output = records(capsys)
    [record] = output
    financial = record["kri"]["financial_reconciliation"]
    assert (financial["status"], financial["failed"]) == ("Failed", True)
    assert "BALANCE_MISMATCH" in financial["reason_codes"]
    assert record["severity"] == "WARNING"
    assert record["kri"]["human_review"]["required"]
    assert "4,300" not in json.dumps(output) and "4300" not in json.dumps(output)


def test_blocked_then_released_by_reviewer(fake, capsys):  # noqa: F811
    text = f"{samples.DIGITAL}\nPlease call Dr. Okafor about this.\n"
    blocked = process(fake, [], text=text)
    released = process(
        fake, REIMBURSEMENT, text=text, approved_sha256=blocked.extraction.redacted_sha256,
        reviewed_document_id=blocked.document.document_id)
    assert released.extraction.status == "success"
    first, second = records(capsys)
    assert first["kri"]["privacy_gate"] == {
        "blocked": True, "released_by_reviewer": False,
        "reason_count": len(blocked.extraction.review_reasons)}
    assert first["kri"]["residual_pii"] == {"detected": True, "signals": ["TITLE_AND_NAME"]}
    assert first["kpi"]["gemini_tokens"]["model_calls"] == 0
    assert (first["severity"], first["kri"]["human_review"]["decision"]) == ("WARNING", "HUMAN_REVIEW")
    assert second["kri"]["privacy_gate"]["released_by_reviewer"]
    assert second["reviewed_document_id"] == first["document_id"]
    assert "Okafor" not in json.dumps([first, second])


def test_approval_that_does_not_match_is_not_a_release(fake, capsys):  # noqa: F811
    text = f"{samples.DIGITAL}\nPlease call Dr. Okafor about this.\n"
    process(fake, [], text=text, approved_sha256="0" * 64)
    [record] = records(capsys)
    assert record["kri"]["privacy_gate"]["blocked"]
    assert not record["kri"]["privacy_gate"]["released_by_reviewer"]


def test_model_failure_logs_a_code_only(fake, capsys):  # noqa: F811
    process(fake, [api_error(400)])
    [record] = records(capsys)
    assert (record["severity"], record["error_code"]) == ("ERROR", "api_error")
    assert record["kpi"]["gemini_tokens"]["failed_calls"] == 1
    assert record["kpi"]["gemini_tokens"]["calls_without_usage"] == 1


def test_unreadable_document_reports_unknown_not_zero(fake, capsys):  # noqa: F811
    run_pipeline(b"", "secret-file-name.txt")
    [record] = records(capsys)
    assert record["error_code"] == "empty_file"
    assert record["kpi"]["pii_redactions"] is None
    assert record["kpi"]["gemini_tokens"] is None
    assert record["kri"]["residual_pii"] is None


def test_logging_fault_does_not_stop_processing(fake, capsys, monkeypatch):  # noqa: F811
    def broken(*args):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(audit_log, "_record", broken)
    assert process(fake, REIMBURSEMENT).decision == "ACCEPTED"
    [record] = records(capsys)
    assert (record["event"], record["error_type"]) == ("audit_record_failed", "RuntimeError")


@pytest.mark.parametrize("stage", ["privacy_gate", "extraction", "validation"])
def test_stopped_run_is_recorded_and_still_stops(fake, capsys, stage):  # noqa: F811
    def stop(name):
        if name == stage:
            raise StopException()  # what Streamlit raises on Reset or a closed tab

    fake.replies = list(REIMBURSEMENT)
    with pytest.raises(StopException):
        run_pipeline(samples.DIGITAL.encode(), "secret-file-name.txt", on_stage=stop)
    [record] = records(capsys)
    assert (record["event"], record["stage"]) == ("document_interrupted", stage)
    assert uuid.UUID(record["document_id"])
    assert record["kpi"]["gemini_tokens"] is None


def test_every_gate_reason_has_a_code():
    reasons = re.findall(
        r'reasons\.append\("([^"]+)"\)', inspect.getsource(redaction_review.review_reasons))
    reasons += [reason for reason, _ in redaction_review._RESIDUAL]
    reasons += re.findall(
        r'reasons\.append\("([^"]+)"\)', inspect.getsource(redaction_review.residual_pii))
    assert len(reasons) >= 15
    assert not set(reasons) - set(audit_log.SIGNAL_CODES)


def test_review_button_links_the_two_records(fake, capsys):  # noqa: F811
    text = f"{samples.DIGITAL}\nPlease call Dr. Okafor about this.\n"
    at = app()
    at.sidebar.file_uploader[0].set_value(("secret-file-name.txt", text.encode(), "text/plain")).run()
    at.sidebar.checkbox[0].check().run()
    button(at, "Process Document").click().run()
    fake.replies = list(REIMBURSEMENT)
    next(c for c in at.checkbox if c.label.startswith("I read it")).check().run()
    button(at, "Send redacted text to Gemini").click().run()
    assert not at.exception
    first, second = records(capsys)
    assert second["reviewed_document_id"] == first["document_id"]
    assert second["kri"]["privacy_gate"]["released_by_reviewer"]
