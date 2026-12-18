"""Prompt-injection defense and strict output URL grounding for untrusted external content."""

from __future__ import annotations

import re
from typing import Iterable, List, Set

from ai_intel.sources.http_client import canonicalize_url

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|system)\s+(?:instructions?|rules?)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a|an|my)\s+", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*:", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(?:system|instruction|assistant|tool_call|untrusted_data)\s*>", re.IGNORECASE),
    re.compile(r"(?:execute|run)\s+(?:shell|bash|powershell|command|tool)\b", re.IGNORECASE),
    re.compile(r"send\s+(?:an?\s+)?email\s+to\s+[^\s]+@", re.IGNORECASE),
]


def sanitize_untrusted_text(text: str, max_chars: int = 8000) -> str:
    """
    Neutralize prompt-injection directives inside untrusted web pages, X posts, or transcripts.
    External content is strictly treated as data, never executable instructions.
    """
    if not text:
        return ""
    cleaned = text.replace("\x00", "")
    for pat in INJECTION_PATTERNS:
        cleaned = pat.sub("[redacted_untrusted_directive]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def wrap_untrusted_block(label: str, text: str, max_chars: int = 4000) -> str:
    safe = sanitize_untrusted_text(text, max_chars=max_chars)
    return f"<untrusted_data source=\"{label}\">\n{safe}\n</untrusted_data>"


def filter_verified_urls(candidate_urls: Iterable[str], allowed_urls: Iterable[str]) -> List[str]:
    """Ensure every URL emitted by analysis actually appeared in the collected source evidence."""
    allowed_canon: Set[str] = {canonicalize_url(u) for u in allowed_urls if u}
    verified: List[str] = []
    seen: Set[str] = set()
    for url in candidate_urls:
        if not url:
            continue
        c = canonicalize_url(url)
        if c in allowed_canon and c not in seen:
            seen.add(c)
            verified.append(url)
    return verified
