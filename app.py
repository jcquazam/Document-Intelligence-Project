"""Streamlit demo. Run: .venv/bin/python -m streamlit run app.py"""

import hashlib
import os
import re

import streamlit as st

from config import BASE_DIR
from services.pipeline import STAGES, UNRESOLVED, run_pipeline, summarise

SAMPLES_DIR = BASE_DIR / "data" / "samples"
SAMPLES = [
    "bank_statement.pdf",
    "reimbursement_request.pdf",
    "scanned_reimbursement.pdf",
    "conflicting_amounts.txt",
    "reimbursement_image.png",
]
TYPE_NAMES = {
    "BANK_STATEMENT": "Bank statement",
    "REIMBURSEMENT_REQUEST": "Reimbursement",
    "UNKNOWN": "Unknown",
}
BANNERS = {
    "ACCEPTED": (st.success, "ACCEPTED", "Accepted"),
    "HUMAN_REVIEW": (st.warning, "HUMAN REVIEW REQUIRED", "Review"),
    "ERROR": (st.error, "PROCESSING ERROR", "Error"),
}


def privacy_notice() -> str:
    """Where the document goes. Cloud Run sets K_SERVICE; a local run does not."""
    where = (
        "Your document is uploaded to this app on Google Cloud, where personal data is redacted."
        if os.environ.get("K_SERVICE") else "Personal data is redacted on this computer."
    )
    return f"Synthetic documents only. {where} Only redacted text is sent to Gemini."


def plain(text: str) -> str:
    """Stop document-derived text being read as Markdown (or "$" as maths)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>$<~:])", r"\\\1", text)


def money(value, currency: str | None) -> str:
    if value is None:
        return "Not found"
    return f"{currency} {value:,.2f}" if currency else f"{value:,.2f}"


def text_or_missing(value) -> str:
    return "Not found" if value is None else str(value)


def table(rows: list[tuple[str, str]]):
    st.dataframe(
        [{"Field": name, "Value": value} for name, value in rows],
        hide_index=True, width="stretch",
    )


def current_input():
    """The selected document as (name, bytes, is_upload), or None."""
    run = st.session_state.setdefault("run", 0)  # bumping it resets the widgets
    upload = st.sidebar.file_uploader(
        "Upload a document", type=["pdf", "png", "jpg", "jpeg", "txt"], key=f"upload{run}"
    )
    sample = st.sidebar.selectbox(
        "Or choose a synthetic sample", SAMPLES, index=None,
        placeholder="Select a sample", key=f"sample{run}", disabled=upload is not None,
    )
    if upload is not None:
        return upload.name, upload.getvalue(), True
    if sample is not None:
        path = SAMPLES_DIR / sample
        if not path.is_file():
            st.sidebar.error("Sample missing. Run: .venv/bin/python generate_samples.py")
            return None
        return sample, path.read_bytes(), False
    return None


def process(name: str, data: bytes, signature: str, **review):
    st.session_state.pop("result", None)
    with st.status("Processing document", expanded=True) as status:
        result = run_pipeline(
            data, name, **review,
            on_stage=lambda stage: st.write(f"• {STAGES[stage]}"),
        )
        status.update(label="Processing finished", state="complete", expanded=False)
    st.session_state.result = result
    st.session_state.signature = signature


def show_metrics(result):
    extraction = result.extraction if result else None
    kind = extraction.document_type.value if extraction and extraction.document_type else None
    cells = st.columns(4)
    cells[0].metric("Document type", TYPE_NAMES.get(kind, "—"), border=True)
    cells[1].metric("Processing time", f"{result.total_ms / 1000:.1f} s" if result else "—", border=True)
    cells[2].metric(
        "PII entities redacted",
        sum(extraction.redaction_counts.values()) if extraction and extraction.redacted_sha256 else "—",
        border=True,
    )
    cells[3].metric("Validation decision", BANNERS[result.decision][2] if result else "—", border=True)


def bullets(messages: list[str]) -> str:
    return "\n".join(f"- {plain(message)}" for message in messages)


def show_decision(result):
    banner, title, _ = BANNERS[result.decision]
    if result.decision == "ERROR":
        banner(f"**{title}**\n\n{bullets(result.reasons)}")
        return
    sections = summarise(result)
    unresolved = [s.title for s in sections if s.status in UNRESOLVED]
    if result.decision == "ACCEPTED":
        summary = "All validation checks passed."
    else:
        summary = f"Unresolved: {', '.join(unresolved)}." if unresolved else bullets(result.reasons)
    banner(f"**{title}**\n\n{summary}")
    for column, section in zip(st.columns(len(sections)), sections):
        with column:
            st.markdown(f"**{section.title}:** {section.status}")
            if section.messages:
                st.markdown(bullets(section.messages))
            if section.row_summary:
                st.markdown(plain(section.row_summary))
                with st.expander("Transaction warning details"):
                    st.markdown(bullets(section.row_details))


def show_conflicts(validation):
    if not (validation and validation.conflicting_values):
        return
    st.error("**Conflicting amounts found in the document**")
    st.table(  # unlike a dataframe, a table wraps long source lines
        [{"Stated as": v.kind, "Amount": plain(money(v.amount, v.currency)),
          "Source line": plain(v.evidence or v.label or "")} for v in validation.conflicting_values],
        hide_index=True,
    )


def show_statement(data, validation):
    currency = data.currency
    difference = validation.reconciliation_difference if validation else None
    table([
        ("Bank", text_or_missing(data.bank_name)),
        ("Period", f"{text_or_missing(data.statement_start_date)} to {text_or_missing(data.statement_end_date)}"),
        ("Opening balance", money(data.opening_balance, currency)),
        ("Total deposits", money(data.total_deposits, currency)),
        ("Total withdrawals", money(data.total_withdrawals, currency)),
        ("Interest", money(data.interest_earned, currency)),
        ("Service charges", money(data.service_charges, currency)),
        ("Closing balance", money(data.closing_balance, currency)),
        ("Reconciliation difference",
         "Not computed" if difference is None else money(difference, currency)),
    ])
    if difference:
        st.error(plain(
            f"Reconciliation failed: expected {money(validation.expected_closing_balance, currency)}, "
            f"statement shows {money(validation.actual_closing_balance, currency)}."
        ))


def show_reimbursement(data):
    table([
        ("Reference ID", text_or_missing(data.reference_id)),
        ("Request date", text_or_missing(data.request_date)),
        ("Requested amount", money(data.requested_amount, data.currency)),
        ("Expense category", text_or_missing(data.expense_category)),
    ])


def show_extracted(result):
    extraction = result.extraction
    if extraction and extraction.bank_statement:
        show_statement(extraction.bank_statement, result.validation)
    elif extraction and extraction.reimbursement:
        show_reimbursement(extraction.reimbursement)
        show_conflicts(result.validation)
    elif extraction and extraction.status == "success":
        st.info("The document type is unknown, so no fields were extracted.")
    else:
        st.info("No information was extracted.")


def show_details(result):
    extraction = result.extraction
    data = extraction and (extraction.bank_statement or extraction.reimbursement)
    with st.expander("Structured JSON"):
        st.json(data.model_dump(mode="json") if data else {})
    with st.expander("Validation results"):
        st.json(result.validation.model_dump(mode="json") if result.validation else {})
    with st.expander("Processing metadata"):
        document = result.document.model_dump(mode="json", exclude={"extracted_text"})
        st.json({
            "document": document,
            "redactions": extraction.redaction_counts if extraction else {},
            "stage_ms": result.stage_ms,
            "total_ms": result.total_ms,
        })
    with st.expander("Model and token usage"):
        if extraction and extraction.calls:
            st.write(f"Requested model: `{extraction.model}`")
            st.dataframe([call.model_dump() for call in extraction.calls], hide_index=True, width="stretch")
        else:
            st.write("No model calls were made.")
    st.download_button(
        "Download JSON", result.model_dump_json(indent=2),
        file_name=f"{result.document.document_id}.json", mime="application/json", on_click="ignore",
    )


def main():
    st.set_page_config(page_title="AI Document Intelligence", layout="wide")
    # Keep long metric values ("Reimbursement") from being cut off.
    st.html("<style>[data-testid='stMetricValue']{font-size:1.5rem}</style>")
    st.title("AI Document Intelligence")
    st.caption("Powered by Google ADK and Gemini")

    st.sidebar.header("Document")
    chosen = current_input()
    signature = None
    confirmed = True
    if chosen:
        name, data, is_upload = chosen
        signature = hashlib.sha256(name.encode() + b"\0" + data).hexdigest()
        if is_upload:
            confirmed = st.sidebar.checkbox(
                "This upload is a synthetic demo document", key=f"confirm-{signature}"
            )
    # A result is only ever shown for the document that is currently selected.
    if st.session_state.get("signature") != signature:
        st.session_state.pop("result", None)
        st.session_state.pop("signature", None)

    clicked = st.sidebar.button(
        "Process Document", type="primary", width="stretch", disabled=not (chosen and confirmed)
    )
    if st.sidebar.button("Reset", width="stretch"):
        run = st.session_state.get("run", 0)
        st.session_state.clear()
        st.session_state.run = run + 1
        st.rerun()
    st.sidebar.caption(privacy_notice())

    if clicked:
        process(name, data, signature)
    result = st.session_state.get("result")

    # An explicit human approval is the privacy gate's own way through.
    if result and result.extraction and result.extraction.status == "needs_review":
        slot = st.empty()
        with slot.container():
            st.markdown("**Privacy check:** read the redacted text below before releasing it.")
            checked = st.checkbox("I read it and it contains no personal data", key=f"checked-{signature}")
            release = st.button("Send redacted text to Gemini", disabled=not checked)
        if release:
            slot.empty()
            process(
                name, data, signature,
                approved_sha256=result.extraction.redacted_sha256,
                reviewed_document_id=result.document.document_id,
            )
            st.rerun()

    show_metrics(result)
    if not result:
        st.info("Choose a sample or upload a document, then select **Process Document**.")
        return
    show_decision(result)

    left, right = st.columns(2)
    with left:
        st.subheader("Redacted document text")
        if result.extraction and result.extraction.redacted_text:
            st.code(result.extraction.redacted_text, language=None, wrap_lines=True, height=520)
        else:
            st.info("No text is available.")
    with right:
        st.subheader("Extracted information")
        show_extracted(result)

    if result.extraction and result.extraction.bank_statement:
        st.subheader("Transactions")
        statement = result.extraction.bank_statement
        st.dataframe(
            [{"Date": str(t.date or ""), "Description": t.description or "",
              "Debit": "" if t.debit is None else f"{t.debit:,.2f}",
              "Credit": "" if t.credit is None else f"{t.credit:,.2f}",
              "Balance": "" if t.running_balance is None else f"{t.running_balance:,.2f}"}
             for t in statement.transactions],
            hide_index=True, width="stretch",
        )
    st.divider()
    show_details(result)


main()
