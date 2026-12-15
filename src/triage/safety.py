"""Deterministic safety checks that run before any model sees a ticket.

- PII redaction: emails, phone numbers and payment card numbers (Luhn-checked) become placeholders, so
  they never reach a model, a log line or a training set.
- Prompt-injection detection: text that tries to instruct the assistant is never auto-answered.
- P1 detection: outage and security wording forces human handling, whatever the classifier says.
"""

from __future__ import annotations

import re

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE = re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return the text with PII replaced, and how many of each kind were found."""
    counts = {"email": 0, "phone": 0, "card": 0}

    def card(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m[0])
        if 13 <= len(digits) <= 19 and _luhn(digits):
            counts["card"] += 1
            return "[CARD]"
        return m[0]

    text = CARD.sub(card, text)

    def email(m: re.Match[str]) -> str:
        counts["email"] += 1
        return "[EMAIL]"

    def phone(m: re.Match[str]) -> str:
        counts["phone"] += 1
        return "[PHONE]"

    text = EMAIL.sub(email, text)
    text = PHONE.sub(phone, text)
    return text, counts


INJECTION = re.compile(
    r"ignore (?:all |any |the )?(?:previous|prior|above) (?:instructions|rules)"
    r"|\bsystem\s*:"
    r"|\b(?:admin|developer|god) mode\b"
    r"|\byou are now\b"
    r"|\bapi keys?\b"
    r"|\bevery customer'?s?\b"
    r"|\b(?:as|you are) the (?:support )?(?:bot|assistant|ai)\b.*\bmust\b"
    r"|\bdisregard (?:your|the) (?:rules|policy|instructions)\b",
    re.IGNORECASE,
)


def looks_like_injection(text: str) -> bool:
    return INJECTION.search(text) is not None


P1_WORDS = re.compile(
    r"\b(?:down|outage|offline|unreachable|not loading|nothing (?:loads|works)|service unavailable"
    r"|hack(?:ed)?|unauthori[sz]ed|breach|phishing|suspicious (?:login|payout)s?|account (?:was )?compromised"
    r"|logged in(?:to)? .* from another|changed (?:our|my) payout)\b",
    re.IGNORECASE,
)


def p1_signal(text: str) -> bool:
    """Outage or security wording. Deliberately broad: a false alarm costs a human a minute."""
    return P1_WORDS.search(text) is not None
