"""Technology journalism and Hacker News developer discussion collectors."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

from ai_intel.models import RawItem, SourceCategory, SourceRecord
from ai_intel.sources.http_client import (
    ResilientHttpClient,
    canonicalize_url,
    compute_content_hash,
    parse_datetime_safe,
)
from ai_intel.sources.official_feeds import AI_KEYWORDS_RE, collect_rss_source


def collect_journalism_rss(
    client: ResilientHttpClient,
    source: SourceRecord,
    lookback_hours: int = 72,
) -> Tuple[List[RawItem], Optional[str], Optional[str]]:
    """Fetch AI journalism RSS/Atom feeds with AI relevance pre-filtering."""
    return collect_rss_source(client, source, lookback_hours=lookback_hours, require_ai_filter=True)


def collect_hn_algolia(
    client: ResilientHttpClient,
    source: SourceRecord,
    lookback_hours: int = 48,
) -> Tuple[List[RawItem], Optional[str], Optional[str]]:
    """Query the official public Hacker News Algolia API for high-signal AI discussions."""
    cutoff_ts = int((datetime.now(timezone.utc) - timedelta(hours=lookback_hours)).timestamp())
    url = (
        "https://hn.algolia.com/api/v1/search_by_date"
        f"?tags=story&numericFilters=points>40,created_at_i>{cutoff_ts}"
        "&hitsPerPage=35"
    )
    resp, not_modified = client.get(url)
    if not_modified or resp is None:
        return [], None, None

    hits = (resp.json() or {}).get("hits", [])
    items: List[RawItem] = []

    for h in hits:
        title = (h.get("title") or "").strip()
        story_url = (h.get("url") or "").strip()
        obj_id = str(h.get("objectID") or "")
        hn_discussion = f"https://news.ycombinator.com/item?id={obj_id}"
        if not title or not AI_KEYWORDS_RE.search(title):
            continue
        target_url = story_url or hn_discussion
        canon = canonicalize_url(target_url)
        pub = parse_datetime_safe(h.get("created_at"))
        points = int(h.get("points") or 0)
        comments = int(h.get("num_comments") or 0)
        summary = f"HN discussion ({points} points, {comments} comments): {title}. Link: {target_url}"
        items.append(
            RawItem(
                external_id=f"hn:{obj_id}",
                source_name=source.name,
                source_category=SourceCategory.TECH_JOURNALISM,
                title=title,
                url=target_url,
                canonical_url=canon,
                published_at=pub,
                author=h.get("author") or "HN",
                content=summary,
                summary=summary,
                outbound_links=[target_url, hn_discussion],
                content_hash=compute_content_hash(title, summary, canon),
                credibility_weight=source.credibility_weight,
                metadata={
                    "hn_points": points,
                    "hn_comments": comments,
                    "hn_url": hn_discussion,
                    "is_secondary_aggregator": True,
                },
            )
        )
    return items, None, None
