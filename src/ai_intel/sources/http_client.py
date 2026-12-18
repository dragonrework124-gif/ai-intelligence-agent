"""Resilient HTTP client, URL canonicalization, HTML/RSS parsing, and rate-limit handling."""

from __future__ import annotations

import hashlib
import html
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import httpx
from dateutil import parser as date_parser

USER_AGENT = "AIIntelligenceAgent/1.0 (Autonomous AI Research; Python httpx)"

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src", "s", "t",
}


class RateLimitError(RuntimeError):
    """Raised when an upstream API remains rate-limited after retries."""

    def __init__(self, url: str, retry_after: Optional[float] = None):
        self.url = url
        self.retry_after = retry_after
        super().__init__(f"Rate limited (HTTP 429) on {url} (retry_after={retry_after})")


class SourceUnavailableError(RuntimeError):
    """Raised when an upstream source is temporarily unreachable or returns 5xx/4xx."""


class ResilientHttpClient:
    """HTTP client with exponential backoff, Retry-After support, and conditional GET caching."""

    def __init__(self, timeout: float = 18.0, max_retries: int = 3, backoff_base: float = 0.8):
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json, application/xml, text/xml, text/html, */*"},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ResilientHttpClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def get(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, Any]] = None,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
    ) -> Tuple[Optional[httpx.Response], bool]:
        """
        Perform GET with retries and ETag/Last-Modified support.
        Returns (response, not_modified).
        """
        req_headers = dict(headers or {})
        if etag:
            req_headers["If-None-Match"] = etag
        if last_modified:
            req_headers["If-Modified-Since"] = last_modified

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.get(url, headers=req_headers, params=params)
                if resp.status_code == 304:
                    return resp, True
                if resp.status_code == 429:
                    retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                    if attempt < self.max_retries - 1:
                        wait = min(retry_after or (self.backoff_base * (2**attempt)), 5.0)
                        time.sleep(wait)
                        continue
                    raise RateLimitError(url, retry_after)
                if resp.status_code >= 500:
                    if attempt < self.max_retries - 1:
                        time.sleep(self.backoff_base * (2**attempt))
                        continue
                    raise SourceUnavailableError(f"HTTP {resp.status_code} from {url}")
                if resp.status_code >= 400:
                    raise SourceUnavailableError(f"HTTP {resp.status_code} from {url}")
                return resp, False
            except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(self.backoff_base * (2**attempt))
                    continue
                raise SourceUnavailableError(f"Network error fetching {url}: {exc}") from exc
        raise SourceUnavailableError(f"Failed fetching {url}: {last_exc}")


def _parse_retry_after(header_val: Optional[str]) -> Optional[float]:
    if not header_val:
        return None
    try:
        return float(header_val.strip())
    except ValueError:
        return None


def canonicalize_url(url: str) -> str:
    """Normalize URL by removing tracking query params, fragments, and trailing slashes."""
    if not url:
        return ""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or "/"
    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS
    ]
    query_pairs.sort()
    clean_query = urlencode(query_pairs)
    return urlunparse((scheme, netloc, path, "", clean_query, ""))


def compute_content_hash(title: str, content: str, canonical_url: str) -> str:
    h = hashlib.sha256()
    h.update(canonical_url.encode("utf-8", errors="ignore"))
    h.update(b"|")
    h.update(title.strip().lower().encode("utf-8", errors="ignore"))
    h.update(b"|")
    h.update(content[:1000].strip().lower().encode("utf-8", errors="ignore"))
    return h.hexdigest()[:24]


def strip_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_links_from_html_or_text(text: str, base_url: str = "") -> List[str]:
    if not text:
        return []
    found: List[str] = []
    for href in re.findall(r'href=["\']([^"\']+)["\']', text, flags=re.IGNORECASE):
        if href.startswith(("http://", "https://")):
            found.append(href)
        elif base_url and href.startswith("/"):
            found.append(urljoin(base_url, href))
    for url in re.findall(r"https?://[^\s<>\"')\]]+", text):
        found.append(url.rstrip(".,;:"))
    seen = set()
    unique: List[str] = []
    for u in found:
        c = canonicalize_url(u)
        if c and c not in seen:
            seen.add(c)
            unique.append(u)
    return unique[:30]


def parse_datetime_safe(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = date_parser.parse(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def parse_rss_or_atom(xml_text: str, base_url: str = "") -> List[Dict[str, Any]]:
    """Dependency-free RSS 2.0 & Atom XML feed parser."""
    if not xml_text or not xml_text.strip():
        return []
    cleaned = xml_text.lstrip("\ufeff \t\r\n")
    try:
        root = ET.fromstring(cleaned)
    except ET.ParseError:
        return []

    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1].lower()

    entries: List[Dict[str, Any]] = []
    root_tag = _local(root.tag)

    if root_tag == "feed":
        # Atom feed
        for entry in root:
            if _local(entry.tag) != "entry":
                continue
            title = ""
            link = ""
            published = None
            summary = ""
            content = ""
            author = ""
            entry_id = ""
            extra: Dict[str, Any] = {}
            for child in entry:
                lt = _local(child.tag)
                if lt == "title" and child.text:
                    title = strip_html(child.text)
                elif lt == "id" and child.text:
                    entry_id = child.text.strip()
                elif lt == "link":
                    rel = child.attrib.get("rel", "alternate")
                    href = child.attrib.get("href", "")
                    if href and (not link or rel == "alternate"):
                        link = urljoin(base_url, href)
                elif lt in {"published", "updated"} and child.text and not published:
                    published = parse_datetime_safe(child.text.strip())
                elif lt == "summary" and child.text:
                    summary = child.text
                elif lt == "content" and child.text:
                    content = child.text
                elif lt == "author":
                    for ac in child:
                        if _local(ac.tag) == "name" and ac.text:
                            author = ac.text.strip()
                elif lt == "videoid" and child.text:
                    extra["video_id"] = child.text.strip()
                elif lt == "channelid" and child.text:
                    extra["channel_id"] = child.text.strip()
                elif lt == "group":
                    for gc in child:
                        if _local(gc.tag) == "description" and gc.text:
                            summary = summary or gc.text
            if title and link:
                entries.append(
                    {
                        "id": entry_id or link,
                        "title": title,
                        "url": link,
                        "published_at": published,
                        "summary": strip_html(summary),
                        "content": strip_html(content or summary),
                        "raw_html": content or summary,
                        "author": author,
                        "extra": extra,
                    }
                )
    else:
        # RSS 2.0 / RDF
        items = [el for el in root.iter() if _local(el.tag) == "item"]
        for item in items:
            title = ""
            link = ""
            published = None
            description = ""
            content_encoded = ""
            author = ""
            guid = ""
            for child in item:
                lt = _local(child.tag)
                if lt == "title" and child.text:
                    title = strip_html(child.text)
                elif lt == "link" and child.text:
                    link = urljoin(base_url, child.text.strip())
                elif lt == "guid" and child.text:
                    guid = child.text.strip()
                elif lt in {"pubdate", "date", "published"} and child.text and not published:
                    published = parse_datetime_safe(child.text.strip())
                elif lt == "description" and child.text:
                    description = child.text
                elif lt == "encoded" and child.text:
                    content_encoded = child.text
                elif lt in {"creator", "author"} and child.text:
                    author = child.text.strip()
            if title and link:
                raw_body = content_encoded or description
                entries.append(
                    {
                        "id": guid or link,
                        "title": title,
                        "url": link,
                        "published_at": published,
                        "summary": strip_html(description),
                        "content": strip_html(raw_body),
                        "raw_html": raw_body,
                        "author": author,
                        "extra": {},
                    }
                )
    return entries
