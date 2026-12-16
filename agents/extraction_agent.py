"""Classify and extract a document with Google ADK and Gemini.

Text is redacted here, immediately before the model call, so no caller can send
raw text. Files and images are never attached.
"""

import asyncio
import hashlib
import logging
import secrets
import time
import uuid
from collections.abc import Callable

from google import genai
from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm
from google.adk.models.google_llm import Gemini
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from agents import prompts
from config import ConfigError, Settings, load_settings
from schemas.document_schema import (
    Classification,
    DocumentType,
    ExtractionResult,
    ModelCall,
    RawBankStatement,
    RawReimbursement,
)
from services.field_parsing import build_bank_statement, build_reimbursement
from services.pii_redaction import redact_pii
from services.redaction_review import Cleared, clear_for_model

# ADK logs failed model calls with the exception text, which can echo the request.
# Failures are reported through ExtractionResult instead, so nothing is logged.
logging.getLogger("google_adk").setLevel(logging.CRITICAL + 1)

APP_NAME = "document_intelligence"
# google-genai defaults to v1, which lacks aliases such as gemini-flash-latest.
# ADK selects v1beta itself only when it builds the client.
API_VERSION = "v1beta"
USER_ID = "local"
REQUEST_TIMEOUT_SECONDS = 60
MAX_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 1.0
TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
MAX_TEXT_CHARS = 100_000


class ExtractionError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _gemini_model(settings: Settings) -> tuple[BaseLlm, genai.Client]:
    client = genai.Client(
        api_key=settings.require_api_key(),
        vertexai=False,
        http_options=types.HttpOptions(
            api_version=API_VERSION,
            timeout=REQUEST_TIMEOUT_SECONDS * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),  # retries are handled here
        ),
    )
    return Gemini(model=settings.model, client=client), client


def _classify_error(error: Exception) -> tuple[ExtractionError, bool]:
    """Map a failure to a safe message and whether retrying may help.

    Exception text is not reused: it can echo request details.
    """
    if isinstance(error, errors.APIError):
        if error.code in TRANSIENT_STATUS:
            return ExtractionError("api_unavailable", f"Gemini is unavailable (HTTP {error.code})."), True
        if error.code in (401, 403) or "API_KEY" in str(error.details):
            return ExtractionError("authentication_failed", "Gemini rejected the API key."), False
        if error.code == 404:
            return ExtractionError("model_not_found", "The configured Gemini model was not found."), False
        return ExtractionError("api_error", f"Gemini rejected the request (HTTP {error.code})."), False
    if isinstance(error, TimeoutError) or "Timeout" in type(error).__name__:
        return ExtractionError("timeout", "Gemini did not respond in time."), True
    if isinstance(error, ConnectionError) or type(error).__module__.startswith(("httpx", "httpcore", "aiohttp")):
        return ExtractionError("connection_failed", "Could not connect to Gemini."), True
    if isinstance(error, (ValidationError, ValueError)):
        return ExtractionError("invalid_response", "Gemini returned a response that could not be read."), True
    return ExtractionError("unexpected_error", f"Extraction failed ({type(error).__name__})."), False


async def _ask(
    model: BaseLlm, sessions: InMemorySessionService, session_id: str,
    name: str, instruction: str, schema: type[BaseModel], document: Cleared, tag: str,
    calls: list[ModelCall],
) -> BaseModel:
    """The only place a model is called, and it accepts only gate-cleared text."""
    if not isinstance(document, Cleared):
        raise TypeError("model calls require text cleared by the privacy gate")
    message = f"<document>\n<{tag}>\n{document.text}\n</{tag}>\n</document>"
    agent = LlmAgent(
        name=name,
        model=model,
        instruction=instruction,
        output_schema=schema,
        include_contents="none",  # each call sees only its own message
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )
    runner = Runner(app_name=APP_NAME, agent=agent, session_service=sessions)
    content = types.Content(role="user", parts=[types.Part(text=message)])

    async def call(usage: dict) -> str:
        reply, error_event = "", False
        async for event in runner.run_async(
            user_id=USER_ID, session_id=session_id, new_message=content
        ):
            # ADK emits an error event and then re-raises the original
            # exception, so keep reading to get the real error type.
            error_event = error_event or bool(event.error_code)
            if event.model_version:
                usage["model_version"] = event.model_version
            if counts := event.usage_metadata:
                usage.update(
                    input_tokens=counts.prompt_token_count,
                    output_tokens=counts.candidates_token_count,
                    thinking_tokens=counts.thoughts_token_count,
                    total_tokens=counts.total_token_count,
                )
            if event.is_final_response() and event.content and event.content.parts:
                reply = "".join(p.text for p in event.content.parts if p.text and not p.thought)
        if error_event:  # e.g. a response blocked or cut off, with no exception
            raise ValueError("model returned an error event")
        return reply

    for attempt in range(1, MAX_ATTEMPTS + 1):
        usage, started, succeeded = {}, time.perf_counter(), False
        try:
            reply = await asyncio.wait_for(call(usage), REQUEST_TIMEOUT_SECONDS)
            parsed = schema.model_validate_json(reply)
            succeeded = True
            return parsed
        except Exception as error:
            failure, retryable = _classify_error(error)
            if not retryable or attempt == MAX_ATTEMPTS:
                raise failure from None
            await asyncio.sleep(RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1))
        finally:
            elapsed = round((time.perf_counter() - started) * 1000, 1)
            calls.append(ModelCall(step=name, latency_ms=elapsed, succeeded=succeeded, **usage))


async def extract_document_async(
    text: str,
    *,
    approved_sha256: str | None = None,
    settings: Settings | None = None,
    model_factory: Callable[[Settings], tuple[BaseLlm, genai.Client | None]] | None = None,
    on_stage: Callable[[str], None] = lambda stage: None,
) -> ExtractionResult:
    """Redact ``text``, then classify and extract it.

    If redaction looks uncertain, nothing is sent and the result has status
    ``needs_review``. After a person has checked ``redacted_text``, call again
    with ``approved_sha256`` set to that result's ``redacted_sha256``.
    """
    on_stage("redaction")
    redaction = redact_pii(text)
    safe_text = redaction.redacted_text
    digest = hashlib.sha256(safe_text.encode()).hexdigest()
    result = ExtractionResult(
        status="failed",
        redacted_text=safe_text,
        redacted_sha256=digest,
        redaction_counts=redaction.counts,
    )
    on_stage("privacy_gate")
    cleared, result.review_reasons = clear_for_model(redaction, approved_sha256)

    def fail(code: str, message: str) -> ExtractionResult:
        result.error_code, result.error_message = code, message
        return result

    if not safe_text.strip():
        return fail("empty_document", "There is no text to extract.")
    if len(safe_text) > MAX_TEXT_CHARS:
        return fail("document_too_long", "The document text is too long to process.")
    if cleared is None:
        result.status = "needs_review"
        return result

    client = None
    try:
        settings = settings or load_settings()
        result.model = settings.model
        model, client = (model_factory or _gemini_model)(settings)
        sessions = InMemorySessionService()  # nothing is shared between documents
        session = await sessions.create_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=uuid.uuid4().hex
        )
        # A random tag stops document text from closing the block early.
        tag = f"document-{secrets.token_hex(8)}"

        async def ask(name, instruction, schema):
            return await _ask(
                model, sessions, session.id, name, instruction, schema, cleared, tag, result.calls
            )

        on_stage("classification")
        kind = (await ask("classifier", prompts.CLASSIFIER_INSTRUCTION, Classification)).document_type
        result.document_type = kind
        if kind is not DocumentType.UNKNOWN:
            on_stage("extraction")
        if kind is DocumentType.BANK_STATEMENT:
            raw = await ask("bank_statement_extractor", prompts.BANK_STATEMENT_INSTRUCTION, RawBankStatement)
            result.bank_statement, result.warnings, result.duplicates_removed = (
                build_bank_statement(raw, safe_text)
            )
        elif kind is DocumentType.REIMBURSEMENT_REQUEST:
            raw = await ask("reimbursement_extractor", prompts.REIMBURSEMENT_INSTRUCTION, RawReimbursement)
            result.reimbursement, result.warnings = build_reimbursement(raw, safe_text)
        result.status = "success"
    except ConfigError as error:
        return fail("missing_credentials", str(error))
    except ExtractionError as error:
        return fail(error.code, error.message)
    finally:
        if client is not None:
            await client.aio.aclose()
    return result


def extract_document(text: str, **options) -> ExtractionResult:
    """Synchronous form of :func:`extract_document_async`."""
    return asyncio.run(extract_document_async(text, **options))


if __name__ == "__main__":  # makes a live Gemini call
    import argparse

    from services.document_processor import process_document

    parser = argparse.ArgumentParser(description="Extract one document (live Gemini call).")
    parser.add_argument("path")
    parser.add_argument("--approve", help="redacted_sha256 of text you have reviewed")
    arguments = parser.parse_args()
    document = process_document(arguments.path)
    if document.processing_status != "success":
        raise SystemExit(f"{document.error_code}: {document.error_message}")
    outcome = extract_document(document.extracted_text, approved_sha256=arguments.approve)
    print(outcome.model_dump_json(indent=2, exclude_none=False))
