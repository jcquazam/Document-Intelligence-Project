"""Deterministic PII redaction using regular expressions and context labels.

No model or network call is involved, and nothing is logged. Names and most
addresses are found only next to a label ("Requester Name:", "Address:",
"Dear ...,"), so PII mentioned in free prose can be missed.
"""

import re
from collections.abc import Callable

from schemas.document_schema import RedactionResult

PLACEHOLDERS = {
    "customer_name": "[CUSTOMER_NAME]",
    "email": "[EMAIL]",
    "phone": "[PHONE]",
    "bank_account": "[BANK_ACCOUNT]",
    "routing_number": "[ROUTING_NUMBER]",
    "ssn": "[SSN]",
    "address": "[ADDRESS]",
    "credit_card": "[CREDIT_CARD]",
    "identifier": "[IDENTIFIER]",
}

# The other person in a payment. A separate placeholder, so that removing a
# recipient never looks like having found the account holder's name.
PAYEE = "[PAYEE]"

# A digit, including OCR misreadings (O/0, l/1, S/5, B/8) and masking characters.
_D = r"[0-9OoIlSB|Xx*•]"
# Start of a label. Unlike \b, treats a stray "_" from OCR as a boundary.
_B = r"(?<![^\W_])"
# End of a label: optional punctuation or "is", possibly wrapping to the next line.
_SEP = r"[ \t_|]*(?:[:;#=]|\bis\b|[-–—])?[ \t_|]*\n?[ \t_|]*"
_NUMBER_WORD = r"(?:[ \t]*(?:n[o0]\b\.?|num(?:ber|bar)?\b\.?|#))?"

_DATE = re.compile(r"\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})\b")
_AMOUNT = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{2,3})+(?:\.\d{2})?|\d+\.\d{2})(?![\d.])")


def _labelled(label: str, value: str) -> re.Pattern:
    return re.compile(
        rf"(?P<label>{_B}(?:{label}){_SEP})(?P<value>{value})(?![A-Za-z0-9])", re.IGNORECASE
    )


def _digit_run(separators: str) -> str:
    # The guard stops a run before a decimal amount such as "500.00".
    digit = rf"(?!\d+[.,]\d{{2}}\b){_D}"
    return rf"{digit}(?:{separators}{{0,3}}{digit})*"


EMAIL = re.compile(
    r"""(?<![\w.+-])
    [\w.+-]+(?:[ \t]?\.[ \t]?[\w+-]+)*           # local part
    [ \t]?(?:@|©|®|[\[(][ \t]?at[ \t]?[\])])[ \t]?  # @, or how OCR/people write it
    [A-Za-z0-9-]+(?:[ \t]?\.[ \t]?[A-Za-z0-9-]+)*?  # domain
    (?:[ \t]?(?:\.|,|[\[(]dot[\])])[ \t]?(?:com|org|net|edu|gov|info|biz|co|io|in|uk|us)
       (?:\.(?:in|uk|au|nz))?
     |\.[A-Za-z]{2,})
    (?![A-Za-z0-9])""",
    re.VERBOSE | re.IGNORECASE,
)

CARD_LABELLED = _labelled(
    r"(?:credit|debit)[ \t]*card" + _NUMBER_WORD
    + r"(?:[ \t]*ending(?:[ \t]*(?:in|with))?)?"
    + r"|card[ \t]*(?:n[o0]\b\.?|num(?:ber|bar)?\b\.?|#)"
    + r"|(?:card|visa|master[ \t]?card|amex|american express|rupay)[ \t]*ending(?:[ \t]*(?:in|with))?",
    _digit_run(r"[ \t\-–—]"),
)
SSN_LABELLED = _labelled(
    r"(?:ssn|s\.s\.n\.?|social[ \t]*security(?:[ \t]*(?:n[o0]\b\.?|number|#))?)",
    _digit_run(r"[ \t\-–—.]"),
)
ROUTING_LABELLED = _labelled(
    r"(?:(?:bank[ \t]*)?r[o0]uting(?:[ \t]*/?[ \t]*(?:transit|aba))?|aba|rtn)" + _NUMBER_WORD,
    _digit_run(r"[ \t\-–—]"),
)
ACCOUNT_LABELLED = _labelled(
    r"(?:(?:bank|savings|checking|current)[ \t]*)?(?:acc[o0]unt|acct\.?|a/c)"
    + _NUMBER_WORD + r"(?:[ \t]*ending(?:[ \t]*(?:in|with))?)?",
    _digit_run(r"[ \t\-–—]"),
)
IBAN_LABELLED = _labelled(r"iban", r"[A-Z]{2}\d{2}(?:[ \t]?[A-Z0-9]{2,4}){3,8}")
PHONE_LABELLED = _labelled(
    r"(?:ph[o0]ne|telephone|tel\.?|mobile|m[o0]b\.|cell|fax|whatsapp|contact|call)"
    + _NUMBER_WORD,
    r"\+?[ \t]?\(?" + _digit_run(r"[ \t\-–—.()]"),
)

CARD_GENERIC = re.compile(r"(?<![\w.,-])\d(?:[ \t-]?\d){12,18}(?![\w-]|[.,]\d)")
SSN_GENERIC = re.compile(r"(?<![\w-])\d{3}[ \t]?[-–—][ \t]?\d{2}[ \t]?[-–—][ \t]?\d{4}(?![\w-])")
PHONE_GENERIC = re.compile(
    r"""(?<![\w.,-])(?:
        \+\d{1,3}(?:[ \t]?[-.–]?[ \t]?\(?\d{1,5}\)?){2,5}                  # +country ...
      | (?:1[ \t.-]?)?\([ \t]?\d{3}[ \t]?\)[ \t]?[-.]?[ \t]?\d{3}[ \t]?[-.–]?[ \t]?\d{4}  # (202) 555-0147
      | (?:1[ \t.-])?\d{3}(?P<sep>[ \t]?[-.–][ \t]?)\d{3}(?P=sep)\d{4}  # 202-555-0147
      | (?:1[ ])?[2-9]\d{2}[ ][2-9]\d{2}[ ]\d{4}  # spaces only: require a valid US shape
    )(?![\w-]|[.,]\d)""",
    re.VERBOSE,
)

# Payroll, ACH and similar references, including OCR's "lD" and "1D" for "ID".
_ID = r"(?:[i1l|][dD]\b|n[o0]\b\.?|num(?:ber)?\b\.?|#)"
ID_LABELLED = _labelled(
    rf"(?:ppd|indn)(?:[ \t]*{_ID})?"
    rf"|(?:ccd|web|co|orig|ind(?:ividual)?|emp(?:loyee)?|payroll|trace|trn|conf(?:irmation)?|"
    rf"transaction|customer|member)[ \t]*{_ID}"
    r"|trace",
    r"(?=[A-Za-z0-9*•\-]*\d)[A-Za-z0-9*•][A-Za-z0-9*•\-]{3,30}(?![.,]\d)",
)
# The person an ACH entry is for, e.g. "INDN:MORGAN,TAYLOR CO ID:...".
INDIVIDUAL_NAME = re.compile(
    r"(?P<label>(?<![^\W_])[i1|]NDN[ \t]*[:;]?[ \t]*)(?P<value>[^\W\d_](?:[^\W\d_]|[ ,.'’\-]){1,40}?)"
    r"(?=[ \t]+(?:CO|[i1|]D|PPD|WEB|CCD|SEC)\b|[ \t]*[\d\[:]|[ \t]*$)",
    re.IGNORECASE | re.MULTILINE,
)
# The last digits of a card or account.
CARD_SUFFIX = re.compile(
    r"(?P<label>(?<![^\W_])(?:c[a4]rd(?:[ \t]*#[ \t]*|[ \t]+)))(?P<value>\d{4})(?![\w/.,\-])",
    re.IGNORECASE,
)
MASKED_SUFFIX = re.compile(
    r"(?<![\w*•#])(?P<value>(?:[Xx*•#]{2,}[ \t\-]?)+\d{3,6}|[xX]\d{4})(?![\w])"
    r"|(?P<label>(?<![^\W_])ending(?:[ \t]+(?:in|with))?[ \t]+)(?P<value2>\d{4})(?![\w/.,\-])"
)
# Card numbers cut to their last digits, as statement rows print them.
CARD_REFERENCE = re.compile(
    r"(?P<label>(?<![^\W_])(?:crd|card|visa|master[ \t]?card|mc|amex)[ \t]*"
    r"(?:(?:no\.?|number|ending(?:[ \t]+(?:in|with))?)[ \t]*)?[#*:xX]{0,4}[ \t]*)"
    r"(?P<value>\d{4})(?![\w/.,\-])",
    re.IGNORECASE,
)
STAR_SUFFIX = re.compile(r"(?<![\w*])(?P<value>\*\d{4})(?![\w/.,\-])")
# Merchant phone numbers as card rows print them: 800-1234567.
MERCHANT_PHONE = re.compile(r"(?<![\w.,/\-])\d{3}-\d{7}(?![\w\-]|[.,]\d)")
# The start of a transaction row, and anything that looks like a row's amount.
ROW_START = re.compile(
    r"^[ \t]*(?:\d{4}[ \t]+)?(?:\d{1,2}[-/]\d{1,2}\b|\d{4}-\d{2}-\d{2}\b|"
    r"(?i:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?[ \t]+\d{1,2}\b)"
)
_ROW_AMOUNT = re.compile(r"\d\.\d{2}(?!\d)")
# The reference a payment service prints after the other party's name.
_REFERENCE_CODE = re.compile(r"(?<![\w\[])(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]{9,}(?![\w\]])")
# UPI handles have no top-level domain, so the email rule does not see them.
UPI_HANDLE = re.compile(r"(?<![\w.+-])[\w.\-]{2,}@(?:ok[a-z]+|ybl|ibl|axl|upi|paytm|apl)(?![\w.])", re.I)

# Words that introduce the other party of a payment. Person-to-person services
# name people, in any letter case; after other wording a capital is required.
_P2P_LEAD = re.compile(
    r"(?<![^\W_])(?:zelle|venmo|cash[ \t]?app|apple[ \t]cash|paypal|upi|imps|neft)"
    r"(?:[ \t]+(?:instant|money|payment|pmt|transfer|xfer|credit|debit|sent|received))*"
    r"(?:[ \t]+(?:to|from))?[ \t]*[:=/\-*]?[ \t]*",
    re.IGNORECASE,
)
_PARTY_LEAD = re.compile(
    r"(?<![^\W_])(?:(?:transfer|xfer|payment|pmt|paid|sent|received|wire|remittance)[ \t]+(?:to|from)"
    r"[ \t]*[:=/\-]?|(?:ben|bnf|beneficiary|originator|orig|b/o|payee|recipient|remitter|sender)[ \t]*[:=])"
    r"[ \t]*",
    re.IGNORECASE,
)
_PARTY_WORD = re.compile(r"[^\W\d_](?:[^\W\d_]|['’\-.])*,?(?![\w@])")
_PARTY_STOP = frozenset(
    "on ref conf confirmation for id the your my bill invoice rent loan mortgage insurance memo "
    "date be to from of made due is was will amount received sent instant money savings checking".split()
)
# What ends a name that is otherwise read through to the row's reference or amount.
_NAME_ENDS = frozenset("on ref conf confirmation for id memo date card".split())


# Any other long digit run. References and amounts are left alone.
LONG_NUMBER = re.compile(
    r"(?<![\d.,/\-])(?:\d{8,}|(?<![A-Za-z])[0-9OIlSB]{8,})(?![\d/\-]|[.,]\d)"
)
_REFERENCE_LABEL = re.compile(r"(?:ref(?:erence)?|inv(?:oice)?|claim)\b[^\d\n]{0,12}$", re.IGNORECASE)

_STREET = (
    r"(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Way|"
    r"Place|Pl|Terrace|Circle|Nagar|Marg)"
)
_UNIT = r"(?:Apt|Apartment|Suite|Unit|Flat|Floor|APT|SUITE|UNIT|FLAT)\.?"
# Unambiguous enough to accept in capitals anywhere (not DR, CT, PL or WAY).
_STREET_UPPER = r"(?:STREET|ST|ROAD|RD|AVENUE|AVE|LANE|LN|DRIVE|BOULEVARD|BLVD|COURT|PLACE|TERRACE|CIRCLE)"
_STATE_ZIP = r"(?:[A-Z]{2}[ \t]+\d{5}(?:-\d{4})?|\d{5}(?:-\d{4})?|\d{3}[ \t]?\d{3})"
STREET_ADDRESS = re.compile(
    rf"""(?<![\w.,-])(?:
        \d{{1,6}}[A-Za-z]?,?[ \t]+(?:[A-Z][\w'.]*[ \t]+){{1,4}}(?:{_STREET}|{_STREET_UPPER})\b\.?
      | [Pp]\.?[ \t]?[Oo]\.?[ \t]?[Bb][Oo][Xx][ \t]+\d+
    )
    (?:,?[ \t]*{_UNIT}[ \t]*\#?[ \t]*\w+)?
    (?:,[ \t]*[A-Z][A-Za-z'.]*(?:[ \t][A-Z][A-Za-z'.]*)*)*
    (?:,?[ \t]*{_STATE_ZIP}(?!\d))?""",
    re.VERBOSE,
)

_ADDRESS_LABEL = re.compile(
    r"(?<!email )(?<!e-mail )(?<!mail )(?<!ip )(?<!web )"
    r"(?<![^\W_])(?:(?:residential|home|mailing|billing|shipping|permanent|current|postal|street)[ \t]+)?"
    r"(?:address(?:[ \t]+line[ \t]*\d)?|residence)[ \t_|]*[:;=]"
    r"|\bresid(?:es|ing)[ \t]+at\b:?",
    re.IGNORECASE,
)
# Where an address stops when another field shares its line.
_ADDRESS_END = re.compile(
    r"[ \t]+(?=(?:total|amount|balance|date|ph[o0]ne|mobile|e-?mail|account|reference)\b[^,\n]{0,25}:)"
    r"|[ \t]*(?:\b(?:USD|INR|EUR|GBP)\b|[$₹€£])[ \t]?\d",
    re.IGNORECASE,
)
_ADDRESS_HINT = re.compile(
    rf"\b{_STREET}\b|\b{_UNIT}[ \t]*\w|\b[A-Z]{{2}}[ \t]+\d{{5}}\b|\b\d{{6}}\b|^[A-Z][a-z]+,"
)

_NAME_LABEL = re.compile(
    r"(?:(?<![^\W_])(?:(?:requester|requestor|customer|employee|applicant|claimant|client|approver|"
    r"beneficiary|payee|cardholder|account[ \t]*holder)(?:['’]s)?(?:[ \t]+(?:name|narne))?"
    r"|(?:full|contact)[ \t]+name|(?:approved|submitted|requested|prepared)[ \t]+by)"
    r"|^[ \t_|]*(?:name|narne))"
    r"[ \t_|]*[:;=][ \t_|]*\n?[ \t_|]*",
    re.IGNORECASE | re.MULTILINE,
)
_GREETING = re.compile(r"^[ \t]*(?:dear|hi|hello)[ \t]+(?=[^\n]{0,60}[,:])", re.IGNORECASE | re.MULTILINE)
_SIGN_OFF = re.compile(
    r"^[ \t]*(?:(?:kind |best |warm )?regards|sincerely|thanks|thank you)[ \t]*,[ \t]*\n+[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
_NAME_TOKEN = re.compile(r"(?:(?:Mr|Mrs|Ms|Mx|Dr)\.|[^\W\d_](?:[^\W\d_]|['’.-])*),?")
_NAME_PARTICLES = {"van", "von", "de", "del", "da", "der", "bin", "al", "la", "le"}
_NOT_NAMES = {
    "email", "e-mail", "phone", "mobile", "date", "account", "address", "reference", "id",
    "total", "amount", "bank", "department", "signature", "designation", "ssn", "routing",
    "sir", "madam", "team", "all", "everyone", "none", "na", "pending", "not", "the",
}


def _substitute(
    text: str, pattern: re.Pattern, category: str, counts: dict[str, int],
    accept: Callable[[str], int],
) -> str:
    """Replace the match (or its ``value`` group) with the category placeholder.

    ``accept`` returns how many characters of the candidate are sensitive; 0 rejects it.
    """

    def replace(match: re.Match) -> str:
        label = match.groupdict().get("label") or ""
        value = match.group("value") if "value" in match.re.groupindex else match[0]
        length = accept(value)
        if not length:
            return match[0]
        counts[category] += 1
        return label + PLACEHOLDERS[category] + value[length:]

    return pattern.sub(replace, text)


def _whole(value: str) -> int:
    return len(value)


def _number(minimum: int, maximum: int) -> Callable[[str], int]:
    """Accept a labelled number, cutting it before any date or amount that follows."""

    def accept(value: str) -> int:
        for protected in (_DATE, _AMOUNT):
            found = protected.search(value)
            if found:
                value = value[: found.start()]
        value = value.rstrip(" \t-–—.(")
        length = sum(bool(re.match(_D, char)) for char in value)
        real = sum(char.isdigit() for char in value)
        # A long labelled run may be mostly OCR confusions ("4lll llll llll llll").
        required = 1 if length >= 12 else min(4, minimum)
        return len(value) if minimum <= length <= maximum and real >= required else 0

    return accept


def _luhn(value: str) -> int:
    digits = [int(char) for char in value if char.isdigit()]
    total = sum(digits[-1::-2]) + sum(sum(divmod(2 * d, 10)) for d in digits[-2::-2])
    return len(value) if len(set(digits)) > 1 and total % 10 == 0 else 0


def _phone(value: str) -> int:
    digits = sum(char.isdigit() for char in value)
    return len(value) if 8 <= digits <= 15 and not _DATE.search(value) else 0


def _identifier(value: str) -> int:
    enough = sum(char.isdigit() or char in "Xx*•" for char in value) >= 4
    return len(value) if enough and not _DATE.search(value) else 0


def _redact_suffixes(text: str, counts: dict[str, int]) -> str:
    def replace(match: re.Match) -> str:
        counts["identifier"] += 1
        return (match["label"] or "") + PLACEHOLDERS["identifier"]

    return MASKED_SUFFIX.sub(replace, text)


def _redact_long_numbers(text: str, counts: dict[str, int], uncertain: list[str]) -> str:
    """Unlabelled long numbers are removed, and the document is flagged."""

    def replace(match: re.Match) -> str:
        if (sum(char.isdigit() for char in match[0]) < 6
                or _REFERENCE_LABEL.search(match.string[: match.start()].rsplit("\n", 1)[-1])):
            return match[0]
        counts["identifier"] += 1
        uncertain.append("An unlabelled long number was removed; check what it was.")
        return PLACEHOLDERS["identifier"]

    return LONG_NUMBER.sub(replace, text)


def _name_at(text: str, start: int) -> str:
    """The run of name-like words beginning at ``start`` (same line, at most 5)."""
    end, position, words = start, start, 0
    while words < 5:
        token = _NAME_TOKEN.match(text, position)
        if not token:
            break
        bare = token[0].rstrip(",.").lower()
        capitalised = token[0][0].isupper() or bare in _NAME_PARTICLES
        # An all-lowercase name is accepted only as the first words after a label.
        if bare in _NOT_NAMES or (not capitalised and not text[start:position].islower() and words):
            break
        if text[token.end() : token.end() + 1] == ":":  # the next field's label
            break
        end, words = token.end(), words + 1
        spacing = re.compile(r"[ \t]+").match(text, end)
        if not spacing:
            break
        position = spacing.end()
    return text[start:end].rstrip(",")


# --- Bank statement headers (name and address printed without labels) ------

# Where the header ends: the transaction table or the first dated row.
_HEADER_END = re.compile(
    r"^(?:date\b.*\b(?:description|details|particulars)|transaction (?:detail|history)|"
    r"daily (?:account )?(?:activity|balance)|\d{1,2}[-/.]\d{1,2}\b|\d{4}-\d{2}-\d{2}\b|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}\b.*\d\.\d{2}\b)",
    re.IGNORECASE,
)
_HEADER_LINES = 40
_NOT_PERSON_WORDS = frozenset(
    "bank banking statement account accounts summary balance balances period page checking savings "
    "credit debit card union trust financial branch customer service services date description report "
    "request reimbursement number currency national federal company ltd limited inc llc corp of the and "
    "for transactions transaction deposits deposit withdrawals withdrawal interest charges charge fees "
    "fee total totals opening closing beginning ending from to monthly member online mobile details "
    "activity information confidential current example daily average available annual percentage yield "
    "earned paid year your our we us you are here how is on in at or if a an not new this that with by "
    "call visit write contact questions help support center centre phone fax email web www com address "
    "po box street road avenue lane drive boulevard court suite apt apartment unit flat floor important "
    "notice continued electronic direct payment payments purchase purchases check checks cheque other "
    "items amount reference type premier preferred plus basic everyday business personal primary joint "
    "free advantage select classic gold platinum rewards cash routing swift iban fdic equal housing "
    "lender thank thanks welcome hours day days week mail attn department reporting errors please "
    "see reverse side enclosed statements payroll ppd id trace indn co web ccd ach atm pos transfer "
    "january february march april may june july august september october november december "
    "monday friday saturday sunday am pm".split()
)
_INSTITUTIONS = re.compile(
    r"\b(?:wells fargo|bank of america|j\.?p\.? ?morgan chase|chase bank|citi ?bank|capital one|hsbc|"
    r"barclays|state bank of \w+|hdfc bank|icici bank|axis bank|u\.?s\.? bank|pnc bank|truist|td bank)\b",
    re.IGNORECASE,
)
_INSTITUTION_SUFFIX = re.compile(
    r"[ \t]*(?:(?:national|federal|savings|community)[ \t]+)*"
    r"(?:bank|banking|credit union|trust|financial|bancorp|n\.a\.)(?![a-z])", re.IGNORECASE)
_CITY_LINE = re.compile(
    r"\b[A-Z][A-Za-z.'-]*(?:[ \t][A-Z][A-Za-z.'-]*){0,3},?[ \t]+"
    r"(?:[A-Z]{2}[ \t]+(?=[OIlSB]{0,4}\d)[0-9OIlSB]{5}(?:-\d{4})?|\d{3}[ \t]\d{3}|\d{6})(?![\w-])"
    r"|^(?:Flat|Apt\.?|Apartment|Unit|Suite|House|FLAT|APT\.?|APARTMENT|UNIT|SUITE)"
    r"[ \t]+(?:(?:No|NO)\.?[ \t]*)?#?\d+\w?\b.*$"
)
# Addresses printed in capitals inside a header, including DR, CT, PL and WAY.
_HEADER_STREET = re.compile(
    r"(?<![\w.,/-])\d{1,6}[A-Z]?[ \t]+(?:[A-Z][A-Z'.]*[ \t]+){1,4}(?:DR|CT|PL|WAY|HWY|PKWY)\b\.?"
    r"(?:[ \t]+(?:APT|UNIT|SUITE)\.?[ \t]*#?\w+)?"
)
_PERSON_WORD = re.compile(r"[A-Z](?:[A-Za-z'’-]+|\.)?,?$")


def is_bank_statement(text: str) -> bool:
    return bool(re.search(r"\bstatement\b", text, re.I) and re.search(r"\bbalance\b", text, re.I))


def _header_length(lines: list[str]) -> int:
    for index, line in enumerate(lines[:_HEADER_LINES]):
        if _HEADER_END.match(line.strip()):
            return index
    return min(len(lines), _HEADER_LINES)


def _person_runs(line: str) -> list[str]:
    """Runs of 2-4 capitalised words anywhere in a line that could be a person."""
    line = _INSTITUTIONS.sub(" | ", line)
    runs, words = [], []

    def close(end: int):
        if 2 <= len(words) <= 4 and sum(len(w[0].rstrip(".,")) > 1 for w in words) >= 2:
            run = line[words[0][1] : end].rstrip(",")
            after = line[end:]
            bank = len(words) <= 3 and _INSTITUTION_SUFFIX.match(after)
            # "go to the Help Desk": a title in a sentence, not a person. Names in
            # capitals are never exempted.
            titled = (
                re.search(r"\bthe[ \t]+$", line[: words[0][1]]) and not run.isupper()
                and len(re.findall(r"\b[a-z]{2,}\b", line)) >= 5
            )
            if not bank and not titled and not after.startswith(":"):
                runs.append(run)
        words.clear()

    end = 0
    for match in re.finditer(r"\S+", line):
        word = match[0]
        gap = line[end : match.start()]
        bare = word.rstrip(":,.").lower()
        if _PERSON_WORD.match(word) and bare not in _NOT_PERSON_WORDS:
            words.append((word, match.start()))
            end = match.end()
        else:
            if words:
                close(end + (word.startswith(":") and not gap.strip()))
            end = match.end()
    if words:
        close(end)
    return runs


def header_name_candidates(text: str) -> list[tuple[str, bool]]:
    """``(candidate, has_address_nearby)`` for name-like words in a statement header."""
    lines = [line for line in text.split("\n") if line.strip()]
    found = []
    for index, line in enumerate(lines[: _header_length(lines)]):
        nearby = [line, *lines[index + 1 : index + 4]]
        has_address = any(PLACEHOLDERS["address"] in item for item in nearby)
        found.extend((run, has_address) for run in _person_runs(line))
    return found


def _redact_header_addresses(text: str, counts: dict[str, int]) -> str:
    lines = text.split("\n")
    for index in range(_header_length(lines)):
        for pattern in (_HEADER_STREET, _CITY_LINE):
            lines[index], found = pattern.subn(PLACEHOLDERS["address"], lines[index])
            counts["address"] += found
    return "\n".join(lines)


def _variants(name: str) -> set[str]:
    """The name as found, and without its middle names or initials."""
    parts = name.split()
    if len(parts) >= 3 and "," not in name:
        return {name, f"{parts[0]} {parts[-1]}"}
    return {name}


def _redact_names(text: str, counts: dict[str, int], uncertain: list[str]) -> str:
    names = set()
    if is_bank_statement(text):
        candidates = header_name_candidates(text)
        confirmed = {name for name, has_address in candidates if has_address}
        # Capitals with no address to confirm them: remove, but have a person look.
        beside_service = {
            run for line in text.split("\n") if re.search(r"customer service", line, re.I)
            for run, _ in candidates if run in line
        }
        unconfirmed = ({name for name, _ in candidates if name.isupper()} | beside_service) - confirmed
        names.update(confirmed | unconfirmed)
    else:
        unconfirmed = set()
    labelled = set()
    for anchor in (_NAME_LABEL, _GREETING, _SIGN_OFF):
        for match in anchor.finditer(text):
            name = _name_at(text, match.end())
            if len(name) > 1 and name.lower() not in _NOT_NAMES:
                labelled.add(name)
    if unconfirmed - labelled:
        uncertain.append("A name in the statement header was removed without an address or label to confirm it.")
    names |= labelled
    if not names:
        return text
    # Redact every occurrence of a discovered name, longest first. A single
    # word is matched case-sensitively so that "Will" does not redact "will".
    for name in sorted({v for name in names for v in _variants(name)}, key=len, reverse=True):
        flags = re.IGNORECASE if " " in name else 0
        pattern = r"[ \t]+".join(
            re.escape(part[0]) + r"\.?" if len(part.rstrip(".")) == 1 else re.escape(part)
            for part in name.split())
        text, found = re.subn(
            rf"(?<![\w\[]){pattern}(?![\w\]])", PLACEHOLDERS["customer_name"], text, flags=flags
        )
        counts["customer_name"] += found
    return text


def _redact_labelled_addresses(text: str, counts: dict[str, int]) -> str:
    lines = text.split("\n")
    index = 0
    while index < len(lines):
        label = _ADDRESS_LABEL.search(lines[index])
        if not label:
            index += 1
            continue
        head, rest = lines[index][: label.end()], lines[index][label.end() :].strip()
        target = index
        if not rest:  # value is on a following line
            target = next((i for i in range(index + 1, len(lines)) if lines[i].strip()), index)
            head, rest = "", lines[target].strip() if target != index else ""
        end = _ADDRESS_END.search(rest)
        value, tail = (rest[: end.start()], rest[end.start() :]) if end else (rest, "")
        if not value or value.startswith("[") or (not head and ":" in value):
            index += 1
            continue
        lines[target] = f"{head} {PLACEHOLDERS['address']}{tail}".lstrip()
        counts["address"] += 1
        following = target + 1
        while (  # drop continuation lines: city, state, postcode
            not tail
            and following < len(lines)
            and following <= target + 3
            and ":" not in lines[following]
            and not _ADDRESS_END.search(lines[following])
            and _ADDRESS_HINT.search(lines[following].strip())
        ):
            del lines[following]
        index = target + 1
    return "\n".join(lines)


def _party_end(line: str, start: int, any_case: bool, whole: bool = False) -> int:
    """Where the name beginning at ``start`` ends, or ``start`` if there is none.

    ``whole`` is for a payment "to" or "from" someone on a transaction row: the
    name runs to the reference or amount, however many words it has.
    """
    if _INSTITUTIONS.match(line, start):
        return start
    end, position = start, start
    for number in range(10 if whole else 4):
        word = _PARTY_WORD.match(line, position)
        if not word:
            break
        bare = word[0].rstrip(",.").lower()
        stops = _NAME_ENDS if whole and number else _PARTY_STOP | _NOT_PERSON_WORDS
        if bare in stops:
            break
        if not any_case and not word[0][0].isupper():
            break
        end = word.end() - (word[0].endswith((",", ".")))
        position = word.end()
        while position < len(line) and line[position] in " \t":
            position += 1
    return end


def _is_row(line: str) -> bool:
    return bool(ROW_START.match(line) or _ROW_AMOUNT.search(line))


def _redact_payees(text: str, counts: dict[str, int], uncertain: list[str]) -> str:
    """Recipients are removed, and the document is still held for a person.

    A description can wrap, so a name may start, or continue, on the next line.
    """
    lines = text.split("\n")
    wrapped = 0  # further lines on which a payment row's name may continue

    def removed():
        counts["customer_name"] += 1
        uncertain.append("A payment recipient was removed; check the description.")

    for index, line in enumerate(lines):
        row = _is_row(line)
        if wrapped and line.strip() and not ROW_START.match(line):
            lead = re.match(r"[ \t]*(?:(?:to|from)\b[ \t]*)?", line, re.IGNORECASE)
            start = lead.end()
            end = _party_end(line, start, False, whole=True)
            # Only a line that is the name, perhaps with a reference or amount.
            if end - start > 1 and re.match(r"[ \t]*(?:$|\S*\d|\[)", line[end:]):
                line = line[:start] + PAYEE + line[end:]
                removed()
            wrapped -= 1
        else:
            wrapped = 0
        for pattern, p2p in ((_P2P_LEAD, True), (_PARTY_LEAD, False)):
            position = 0
            while found := pattern.search(line, position):
                start = found.end()
                directed = bool(re.search(r"\b(?:to|from)\b", found[0], re.IGNORECASE))
                end = _party_end(line, start, any_case=p2p and row, whole=p2p and row and directed)
                position = max(found.end(), found.start() + 1)
                if end - start > 1:
                    line = line[:start] + PAYEE + line[end:]
                    removed()
                    position = start + len(PAYEE)
                if p2p and row and not _ROW_AMOUNT.search(line[position:]):
                    wrapped = 2
        if PAYEE in line and _P2P_LEAD.search(line):
            head, mark, tail = line.partition(PAYEE)
            tail, found_codes = _REFERENCE_CODE.subn(PLACEHOLDERS["identifier"], tail)
            counts["identifier"] += found_codes
            line = head + mark + tail
        lines[index] = line
    return "\n".join(lines)


def redact_pii(text: str) -> RedactionResult:
    """Return ``text`` with PII replaced by placeholders, plus counts by category.

    Amounts, dates and balances are left intact. Running it again on its own
    output changes nothing.
    """
    counts = dict.fromkeys(PLACEHOLDERS, 0)
    uncertain: list[str] = []

    # Order matters: explicit labels win over shape-only guesses.
    for pattern, category, accept in (
        (EMAIL, "email", _whole),
        (UPI_HANDLE, "email", _whole),
        (MERCHANT_PHONE, "phone", _whole),
        (CARD_LABELLED, "credit_card", _number(4, 19)),
        (SSN_LABELLED, "ssn", _number(4, 9)),
        (ROUTING_LABELLED, "routing_number", _number(8, 9)),
        (IBAN_LABELLED, "bank_account", _whole),
        (ACCOUNT_LABELLED, "bank_account", _number(4, 20)),
        (ID_LABELLED, "identifier", _identifier),
        (INDIVIDUAL_NAME, "customer_name", _whole),
        (PHONE_LABELLED, "phone", _number(7, 15)),
        (CARD_GENERIC, "credit_card", _luhn),
        (SSN_GENERIC, "ssn", _whole),
        (PHONE_GENERIC, "phone", _phone),
    ):
        text = _substitute(text, pattern, category, counts, accept)

    for pattern in (CARD_SUFFIX, CARD_REFERENCE, STAR_SUFFIX):
        text = _substitute(text, pattern, "credit_card", counts, _whole)
    text = _redact_suffixes(text, counts)
    text = _redact_long_numbers(text, counts, uncertain)
    text = _redact_labelled_addresses(text, counts)
    text = _substitute(text, STREET_ADDRESS, "address", counts, _whole)
    if is_bank_statement(text):
        text = _redact_header_addresses(text, counts)
    text = _redact_names(text, counts, uncertain)
    text = _redact_payees(text, counts, uncertain)
    return RedactionResult(redacted_text=text, counts=counts, uncertain=uncertain)
