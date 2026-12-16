"""Local analysis behind ``demo.py review``. No model, no network.

Nothing here returns text for display except through :func:`mask`: a line that
the redaction rules missed something on is still safe to show, because every
word outside a short banking vocabulary and every digit is replaced.

The privacy gate is only consulted, never changed.
"""

import difflib
import re
from collections import Counter

import pymupdf

from services.audit_log import SIGNAL_CODES
from services.document_processor import process_document
from services.pii_redaction import PAYEE, PLACEHOLDERS, is_bank_statement, redact_pii
from services.redaction_review import residual_pii, review_reasons

CATEGORY_OF = {placeholder: name.replace("_", " ") for name, placeholder in PLACEHOLDERS.items()}
CATEGORY_OF[PAYEE] = "payment recipient"
_PLACEHOLDER = re.compile("|".join(map(re.escape, CATEGORY_OF)))

# Words safe to leave readable. Deliberately small, and without words that are
# also common names (April, May, June and the like).
_VOCABULARY = frozenset(
    "a an account acct ach address agreement amount and app apple are as at atm authorized balance "
    "bank banking be beneficiary bill bnf by call can card cash ccd check checking claim co "
    "company conf confirmation continued crd credit customer date debit deposit description "
    "details direct eed employee entry ending fee for from history holder id if in indn is it "
    "memo mobile name no notice number of on online or orig originator our pay payee payment "
    "payroll paypal pmt please pos ppd privacy purchase questions received recipient recurring ref "
    "reference request requester savings sec see sender sent service services statement summary "
    "terms the this to total trace transaction transfer us venmo web we wire with withdrawal xfer "
    "you your zelle dr mr mrs ms mx".split())

_AMOUNT = re.compile(r"(?<![\d.,])-?\$?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}(?!\d)")
_DATE = re.compile(
    r"(?<![\d/.-])(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/(?:\d{4}|\d{2}))?)(?![\d/-])"
    r"|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"[ \t]+\d{1,2},[ \t]*\d{4}\b")

_UNLABELLED = "unlabelled long number"
_UNCONFIRMED = "name in the statement header was removed"


def mask(line: str) -> str:
    """The layout of a line, with names and numbers replaced by ``a`` and ``9``."""
    out = []
    # Only our own placeholders pass whole: a document may contain "[SURNAME]".
    for token in re.findall(rf"{_PLACEHOLDER.pattern}|[^\W\d_]+|\d|.", line):
        if _PLACEHOLDER.fullmatch(token):
            out.append(token)
        elif token.isdigit():
            out.append("9")
        elif token.isalpha() and token.lower() not in _VOCABULARY:
            out.append("".join("A" if char.isupper() else "a" for char in token))
        else:
            out.append(token if token.isprintable() else " ")
    return "".join(out)


def signals(text: str) -> list[str]:
    """What the gate still sees as personal data, as codes. Any one blocks."""
    return sorted({
        SIGNAL_CODES.get(reason, "OTHER")
        for reason in [*review_reasons(text), *residual_pii(text)]
    } - {"NO_NAME_IDENTIFIED"})


def positions(data: bytes, file_type: str, text: str) -> list[tuple[int, int]]:
    """``(page, line on that page)`` for every line of the ingested ``text``."""
    lines = text.split("\n")
    pages = [text]
    if file_type == "pdf":
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.page_count > 1:
                pages = []
                for number in range(document.page_count):
                    with pymupdf.open() as single:
                        single.insert_pdf(document, from_page=number, to_page=number)
                        pages.append(process_document(single.tobytes(), "page.pdf").extracted_text)
    where: list[tuple[int, int] | None] = [None] * len(lines)
    at = 0
    for page, page_text in enumerate(pages, start=1):
        for number, line in enumerate(page_text.split("\n"), start=1):
            if not line:
                continue
            found = next((i for i in range(at, len(lines)) if lines[i] == line), None)
            if found is not None:
                where[found], at = (page, number), found + 1
    last = (1, 0)
    for index, item in enumerate(where):  # blank lines follow the line before
        last = item or (last[0], last[1] + 1)
        where[index] = last
    return where


def align(original: list[str], redacted: list[str]) -> list[int]:
    """For each redacted line, the original line it came from.

    Redaction edits lines and can drop an address's continuation lines.
    """
    source: list[int] = []
    at = 0
    for index, line in enumerate(redacted):
        spare = max(len(original) - at - (len(redacted) - index), 0)
        window = range(at, min(at + spare + 1, len(original)))
        fixed = _PLACEHOLDER.split(line)

        def score(i: int) -> float:
            if original[i] == line:
                return 2.0
            kept = sum(len(part) for part in fixed if part and part in original[i])
            return kept / max(len(line), 1) + difflib.SequenceMatcher(
                None, original[i], line, autojunk=False).ratio() / 10

        best = max(window, key=score, default=max(len(original) - 1, 0))
        source.append(best)
        at = best + 1
    return source


def occurrences(original: list[str], redacted: list[str], source: list[int]) -> list[tuple[int, str, str]]:
    """``(original line, category, placeholder)`` for everything removed."""
    found = []
    for index, line in enumerate(redacted):
        before = Counter(_PLACEHOLDER.findall(original[source[index]]))
        for placeholder in _PLACEHOLDER.findall(line):
            if before[placeholder]:  # already in the document
                before[placeholder] -= 1
                continue
            found.append((source[index], CATEGORY_OF[placeholder], placeholder))
    kept = set(source)
    found += [(i, "address", "(line removed)")
              for i, line in enumerate(original) if line.strip() and i not in kept]
    return sorted(found, key=lambda item: item[0])


def locate(text: str) -> list[tuple[int | None, str]]:
    """``(redacted line, code)`` for each blocking signal; None if document-wide.

    Uses the gate's own functions: a signal belongs to the first line at which
    it appears as the text grows. That line is then blanked to find the next.
    """
    lines = text.split("\n")
    # Keeps the statement-only checks switched on while the text is partial.
    tail = "\n" * 8 + "statement balance" if is_bank_statement(text) else ""
    found: list[tuple[int | None, str]] = []
    for code in signals(text):
        work = list(lines)
        for _ in range(50):
            if code not in signals("\n".join(work)):
                break
            index = next((i for i in range(len(work))
                          if code in signals("\n".join(work[: i + 1]) + tail)), None)
            if index is None or not work[index]:
                found.append((None, code))
                break
            found.append((index, code))
            work[index] = ""
    return found


def ambiguities(original: list[str], redacted: list[str], source: list[int],
                uncertain: list[str]) -> list[tuple[int | None, str]]:
    """``(redacted line, code)`` for removals that a person should confirm."""
    found: list[tuple[int | None, str]] = [
        (i, "RECIPIENT_REMOVED") for i, line in enumerate(redacted) if PAYEE in line]
    if any(_UNLABELLED in reason for reason in uncertain):
        rows = [
            i for i, line in enumerate(redacted)
            if PLACEHOLDERS["identifier"] in line
            and any(_UNLABELLED in r for r in redact_pii(original[source[i]]).uncertain)]
        found += [(i, "UNLABELLED_NUMBER_REMOVED") for i in rows or [None]]
    if any(_UNCONFIRMED in reason for reason in uncertain):
        rows = [i for i, line in enumerate(redacted[:60]) if PLACEHOLDERS["customer_name"] in line]
        found += [(i, "UNCONFIRMED_NAME_REMOVED") for i in rows or [None]]
    return sorted(found, key=lambda item: (item[0] is None, item[0] or 0))


def integrity(before: str, after: str) -> list[tuple[str, int, int, int, int]]:
    """``(what, before, after, missing, added)``. Counts only, never values."""
    rows = []
    for name, pattern in (("Amounts", _AMOUNT), ("Dates", _DATE)):
        old, new = Counter(pattern.findall(before)), Counter(pattern.findall(after))
        rows.append((name, sum(old.values()), sum(new.values()),
                     sum((old - new).values()), sum((new - old).values())))
    return rows
