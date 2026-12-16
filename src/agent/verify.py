"""Deterministic grounding check: find details in an answer that the excerpts don't contain.

LLMs most often invent the details that are easiest to check: acronyms ("SEON"), quoted
names, numbers, email addresses and links. A plain text search finds them, with no LLM call,
so this check can't hallucinate itself. It catches invented details, not wrong reasoning:
"16 weeks" passes if "16" appears anywhere in the excerpts.
"""

from __future__ import annotations

import re

_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,}s?\b")
_QUOTED = re.compile(r'["“]([^"”\n]{4,80})["”]')
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_URL = re.compile(r"https?://[^\s)\]>]+")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")

# Common acronyms that don't need a source (units, generic terms).
ALLOWED = frozenset({"AM", "PM", "USD", "EUR", "FAQ", "HR", "ID", "OK", "PDF", "URL", "US",
                     "UK", "EU", "AI", "IT", "Q1", "Q2", "Q3", "Q4"})


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("*", "").replace("`", "")).strip().lower()


def _digits(text: str) -> set[str]:
    return {m.group().replace(",", "").rstrip(".") for m in _NUMBER.finditer(text)}


def find_unsupported(answer: str, source_text: str) -> list[str]:
    """Return details in `answer` that don't appear in `source_text`."""
    answer = re.sub(r"\[\d+\]", "", answer)  # citation markers aren't claims
    src = _norm(source_text)
    issues: list[str] = []

    for m in _ACRONYM.finditer(answer):
        term = m.group()
        base = term[:-1] if term.endswith("s") and term[:-1].isupper() else term
        if base in ALLOWED or len(base) < 2:
            continue
        if not re.search(rf"\b{re.escape(base.lower())}\b", src):
            issues.append(term)

    for m in _QUOTED.finditer(answer):
        phrase = _norm(m.group(1)).strip(".,;: ")
        if phrase and phrase not in src:
            issues.append(f'"{m.group(1)}"')

    for email in _EMAIL.findall(answer):
        if email.lower() not in src:
            issues.append(email)

    for url in _URL.findall(answer):
        path = re.sub(r"^https?://[^/]+", "", url).rstrip("/.,").lower()
        if path and path not in src:
            issues.append(url)

    src_numbers = _digits(source_text)
    for num in _digits(answer):
        if len(num.replace(".", "")) >= 2 and num not in src_numbers:
            issues.append(num)

    return list(dict.fromkeys(issues))  # dedupe, keep order
