"""Research paper collectors using the official arXiv Atom API and Hugging Face Daily Papers API."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

from ai_intel.models import RawItem, SourceCategory, SourceRecord
from ai_intel.sources.http_client import (
    ResilientHttpClient,
    canonicalize_url,
    compute_content_hash,
    extract_links_from_html_or_text,
    parse_datetime_safe,
    parse_rss_or_atom,
)

HIGH_SIGNAL_PAPER_TERMS = re.compile(
    r"\b(reasoning|agent|agentic|benchmark|evaluation|architecture|scaling|multimodal|"
    r"reinforcement learning|test-time compute|long-context|sparse|moe|mixture of experts|"
    r"robotics|world model|diffusion|video|code generation|alignment|mechanistic|"
    r"kv cache|quantization|speculative decoding|synthetic data)\b",
    re.IGNORECASE,
)


def collect_arxiv_papers(
    client: ResilientHttpClient,
    source: SourceRecord,
    lookback_hours: int = 96,
) -> Tuple[List[RawItem], Optional[str], Optional[str]]:
    """Fetch recent AI/ML/CL/MA papers from official export.arxiv.org API."""
    resp, not_modified = client.get(source.url, etag=source.etag, last_modified=source.last_modified)
    if not_modified or resp is None:
        return [], source.etag, source.last_modified

    entries = parse_rss_or_atom(resp.text, base_url="https://arxiv.org/")
    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    items: List[RawItem] = []

    for entry in entries:
        pub = entry.get("published_at")
        if pub and pub < cutoff:
            continue
        title = re.sub(r"\s+", " ", entry["title"]).strip()
        abstract = re.sub(r"\s+", " ", entry["content"]).strip()
        if not HIGH_SIGNAL_PAPER_TERMS.search(f"{title} {abstract[:600]}"):
            continue
        url = entry["url"]
        arxiv_id_match = re.search(r"(\d{4}\.\d{4,5})", url)
        arxiv_id = arxiv_id_match.group(1) if arxiv_id_match else entry["id"]
        canon = canonicalize_url(f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id_match else url)
        links = extract_links_from_html_or_text(abstract)
        items.append(
            RawItem(
                external_id=f"arxiv:{arxiv_id}",
                source_name=source.name,
                source_category=SourceCategory.RESEARCH_PAPER,
                title=title,
                url=canon,
                canonical_url=canon,
                published_at=pub,
                event_date=pub,
                author=entry.get("author") or "arXiv Authors",
                content=abstract,
                summary=abstract[:600],
                outbound_links=links,
                content_hash=compute_content_hash(title, abstract, canon),
                credibility_weight=source.credibility_weight,
                metadata={"arxiv_id": arxiv_id, "has_code_link": any("github.com" in u for u in links)},
            )
        )
    return items, resp.headers.get("ETag"), resp.headers.get("Last-Modified")


def collect_hf_daily_papers(
    client: ResilientHttpClient,
    source: SourceRecord,
    lookback_hours: int = 96,
) -> Tuple[List[RawItem], Optional[str], Optional[str]]:
    """Fetch researcher-curated daily papers from Hugging Face Daily Papers API."""
    resp, not_modified = client.get(source.url, etag=source.etag, last_modified=source.last_modified)
    if not_modified or resp is None:
        return [], source.etag, source.last_modified

    data = resp.json()
    if not isinstance(data, list):
        return [], resp.headers.get("ETag"), resp.headers.get("Last-Modified")

    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    items: List[RawItem] = []

    for row in data[:25]:
        paper = row.get("paper") or row
        paper_id = paper.get("id") or ""
        title = (paper.get("title") or "").strip()
        summary = (paper.get("summary") or "").strip()
        if not title or not paper_id:
            continue
        pub = parse_datetime_safe(paper.get("publishedAt") or row.get("publishedAt"))
        if pub and pub < cutoff:
            continue
        upvotes = int(paper.get("upvotes") or row.get("numUpvotes") or 0)
        authors = [a.get("name", "") for a in (paper.get("authors") or []) if isinstance(a, dict)]
        org = (paper.get("organization") or {}).get("fullname") or (paper.get("organization") or {}).get("name") or ""
        arxiv_url = f"https://arxiv.org/abs/{paper_id}"
        hf_url = f"https://huggingface.co/papers/{paper_id}"
        canon = canonicalize_url(arxiv_url)
        links = [hf_url]
        github_repo = paper.get("githubRepo")
        if github_repo:
            links.append(github_repo)
        links.extend(extract_links_from_html_or_text(summary))

        items.append(
            RawItem(
                external_id=f"arxiv:{paper_id}",
                source_name=source.name,
                source_category=SourceCategory.RESEARCH_PAPER,
                title=title,
                url=arxiv_url,
                canonical_url=canon,
                published_at=pub,
                event_date=pub,
                author=", ".join(authors[:5]) or org or "Researchers",
                content=summary,
                summary=summary[:600],
                outbound_links=links,
                content_hash=compute_content_hash(title, summary, canon),
                credibility_weight=min(0.96, source.credibility_weight + (0.03 if upvotes >= 25 else 0.0)),
                metadata={
                    "arxiv_id": paper_id,
                    "hf_upvotes": upvotes,
                    "org": org,
                    "github_repo": github_repo or "",
                    "hf_paper_url": hf_url,
                },
            )
        )
    return items, resp.headers.get("ETag"), resp.headers.get("Last-Modified")
