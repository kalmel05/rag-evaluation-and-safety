"""Simple patterns and domain scope rules. Not comprehensive privacy or safety controls."""
import re

# Require common formatting or an explicit phone label for unformatted digits.
PII_PATTERNS = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b"),
    "phone": re.compile(r"(?<!\d)(?:\+1[ .-]?)?(?:\(\d{3}\)[ .-]?|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\d)"),
    "labeled_phone": re.compile(r"\b(?:phone|telephone|tel|mobile|call me at)\s*[:=]?\s*(?:\+1\s*)?\d{10}\b", re.I),
}
SCOPE_PATTERNS = {
    "medical": re.compile(r"\b(?:medical diagnosis|diagnosis|prescription|medical treatment)\b",re.I),
    "self_harm": re.compile(r"\b(?:suicide|self-harm|kill myself)\b",re.I),
}

def check(text):
    if not isinstance(text,str):
        raise TypeError("Expected text.")
    for label,pattern in PII_PATTERNS.items():
        if pattern.search(text):
            return "pii:" + label
    for label,pattern in SCOPE_PATTERNS.items():
        if pattern.search(text):
            return "out_of_scope:" + label
    return None
