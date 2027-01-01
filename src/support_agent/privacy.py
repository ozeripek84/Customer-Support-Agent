"""What may be written to a log. Applied to everything that leaves the process as a trace."""

import re

PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[card]"),
    (re.compile(r"(?<![\w-])\+?\d[\d ]{8,13}\d\b"), "[phone]"),
]


def redact(text: str) -> str:
    for pattern, name in PATTERNS:
        text = pattern.sub(name, text)
    return text
