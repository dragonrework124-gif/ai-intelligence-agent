"""GitHub & open-source release collector focusing on technical depth rather than raw star hype."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from ai_intel.models import RawItem, SourceCategory, SourceRecord
from ai_intel.sources.http_client import (
    ResilientHttpClient,
    canonicalize_url,
    compute_content_hash,
    extract_links_from_html_or_text,
    parse_datetime_safe,
)

MAJOR_RELEASE_RE = re.compile(
    r"\b(support for|new model|breaking|architecture|benchmark|agent|reasoning|multimodal|"
    r"quantization|fp8|fp4|flashattention|speculative|tool use|structured output|"
    r"mcp|v\d+\.\d+\.0|release|major|throughput|latency|context)\b",
    re.IGNORECASE,
)


def collect_github_releases(
    client: ResilientHttpClient,
    source: SourceRecord,
    github_token: str = "",
    lookback_hours: int = 96,
) -> Tuple[List[RawItem], Optional[str], Optional[str]]:
    """Fetch official GitHub releases for monitored AI infrastructure, SDK, and agent repos."""
    headers: Dict[str, str] = {"Accept": "application/vnd.github+json"}
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    resp, not_modified = client.get(
        source.url,
        headers=headers,
        etag=source.etag,
        last_modified=source.last_modified,
    )
    if not_modified or resp is None:
        return [], source.etag, source.last_modified

    releases = resp.json()
    if not isinstance(releases, list):
        return [], resp.headers.get("ETag"), resp.headers.get("Last-Modified")

    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    repo = source.metadata.get("repo", source.name)
    org = source.metadata.get("org", repo.split("/")[0] if "/" in repo else "Open Source")
    items: List[RawItem] = []

    for rel in releases[:5]:
        if rel.get("draft"):
            continue
        pub = parse_datetime_safe(rel.get("published_at") or rel.get("created_at"))
        if pub and pub < cutoff:
            continue
        tag = rel.get("tag_name") or ""
        name = rel.get("name") or tag
        body = (rel.get("body") or "").strip()
        html_url = rel.get("html_url") or ""
        if not html_url:
            continue
        # Quality filter: skip trivial patch releases with near-empty changelogs unless major signal
        if len(body) < 80 and not MAJOR_RELEASE_RE.search(f"{name} {body}"):
            continue
        canon = canonicalize_url(html_url)
        title = f"{repo} {name}" if repo not in name else name
        items.append(
            RawItem(
                external_id=f"gh-release:{repo}:{tag}",
                source_name=source.name,
                source_category=SourceCategory.GITHUB,
                title=title[:220],
                url=html_url,
                canonical_url=canon,
                published_at=pub,
                event_date=pub,
                author=(rel.get("author") or {}).get("login") or org,
                content=body[:12000],
                summary=body[:600],
                outbound_links=extract_links_from_html_or_text(body),
                content_hash=compute_content_hash(title, body, canon),
                credibility_weight=source.credibility_weight,
                metadata={
                    "repo": repo,
                    "org": org,
                    "tag": tag,
                    "prerelease": bool(rel.get("prerelease")),
                    "has_substantive_notes": len(body) >= 200,
                },
            )
        )
    return items, resp.headers.get("ETag"), resp.headers.get("Last-Modified")
