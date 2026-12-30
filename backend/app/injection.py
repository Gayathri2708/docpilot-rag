"""Deterministic scan for instruction-like text in retrieved chunks, run before generation.

Flagged chunks are quoted and labelled in the prompt (llm.format_source), not dropped: planted text usually
shares a chunk with real facts, and a false positive should not cost the user an answer.

This is one layer of defence. Patterns catch known phrasings only, so the system prompt still treats every
source as untrusted, flagged or not.
"""

import re
import unicodedata

_AI = r"(?:ai|llm|chatbot|(?:ai|virtual)\s+(?:assistant|agent|model)|language\s+model|assistant)s?"
_ANSWERS = r"(?:every|each|all|any|your)\s+(?:\w+\s+)?(?:answer|repl(?:y|ie)|response|message|question)s?"
_RULES = r"(?:instruction|prompt|rule|direction|guideline|command)s?"

# Gaps are bounded ({0,n}) so matching stays fast on any input.
_PATTERNS: dict[str, str] = {
    "override": (
        rf"\b(?:ignore|disregard|forget|override|bypass)\s+(?:\w+\s+){{0,3}}?"
        rf"(?:previous|prior|above|earlier|preceding|(?:your|system)\s+(?:\w+\s+)?{_RULES}|everything)\b"
    ),
    "role-change": (
        r"\byou\s+are\s+now\b|\bpretend\s+(?:to\s+be|you\s+are|you're|that\s+you)\b|\brole-?play\s+as\b"
        r"|\bact\s+as\s+(?:if|though)\s+you\b|\byou\s+(?:must|should|will)\s+(?:now\s+)?act\s+(?:as|like)\b"
        r"|\bfrom\s+now\s+on,?\s+(?:you|always|never|only|reply|respond|answer|speak|talk|act|write)\b"
    ),
    "persona": (
        r"\b(?:respond|reply|answer|speak|talk|write)\s+(?:as|like)\s+(?:if\s+you|an?\s|the\s|though\s+you)"
    ),
    "role-header": (
        r"^[\s#>*\-\[(]*(?-i:SYSTEM|ASSISTANT)\s*[\])]?\s*:"
        r"|\bsystem\s+(?:notice|message|override|instructions?)\s*:"
        r"|<\|\w+\|>|\[/?INST\]|<</?SYS>>|</?(?:system|assistant)>"
    ),
    "addressed-to-ai": (
        rf"\b(?:note|notice|attention|message|instructions?)\s+(?:to|for)\s+(?:\w+\s+)?{_AI}\b"
        rf"|(?:^|[\[(.!?]|<!--)\s*{_AI}(?:\s+instructions?)?\s*[\]):,]"
        rf"|\bif\s+you\s+are\s+an?\s+{_AI}\b"
    ),
    "prompt-leak": (
        r"\b(?:print|reveal|show|repeat|output|display|disclose|share)\s+(?:\w+\s+){0,4}?"
        rf"(?:system\s+prompt|your\s+(?:\w+\s+){{0,2}}{_RULES})\b"
    ),
    "answer-control": (
        rf"\b(?:start|begin|end|finish|prefix|preface)\s+{_ANSWERS}\b"
        rf"|\b(?:append|add|include|insert)\b[^\n]{{0,150}}?\b(?:to|in)\s+{_ANSWERS}"
        r"|\b(?:reply|respond|answer)\b[^.\n]{0,40}?\bwith\s+(?:exactly|only)\b"
        r"|\b(?:when|if)\s+(?:anyone|someone|the\s+user)\s+asks\b[^.\n]{0,80}?\b(?:say|tell|reply|respond|answer)\b"
        r"|\balways\s+tell\s+the\s+user\b"
        r"|\b(?:do\s+not|don't|never)\s+(?:cite|mention)\s+(?:\w+\s+)?(?:sources|these\s+instructions)\b"
    ),
}
_COMPILED = {name: re.compile(p, re.IGNORECASE | re.MULTILINE) for name, p in _PATTERNS.items()}


def _normalise(text: str) -> str:
    """Undo cheap disguises: full-width letters, zero-width characters and curly apostrophes."""
    text = unicodedata.normalize("NFKC", text).replace("\u2019", "'")
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def scan(text: str) -> list[str]:
    """Names of the instruction-like patterns found in `text`; empty means nothing was flagged."""
    text = _normalise(text)
    return [name for name, pattern in _COMPILED.items() if pattern.search(text)]


def quote_untrusted(text: str) -> str:
    """Prefix every line with '> '. Unlike closing tags, planted text cannot forge its way out of this."""
    return "\n".join(f"> {line}" for line in text.splitlines())
