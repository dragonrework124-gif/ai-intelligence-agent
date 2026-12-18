"""X / Twitter Intelligence Module (Official API v2 with budget guard + compliant oEmbed + Bluesky complement)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from ai_intel.config import Settings
from ai_intel.db.storage import Database
from ai_intel.models import (
    ConfidenceLevel,
    RawItem,
    SourceCategory,
    SourceRecord,
    XPostIntelligence,
)
from ai_intel.sources.http_client import (
    ResilientHttpClient,
    canonicalize_url,
    compute_content_hash,
    parse_datetime_safe,
    strip_html,
)

# Official 2026 X API pay-per-use pricing (prepaid credits)
X_COST_PER_POST_READ_USD = 0.005
X_COST_PER_USER_LOOKUP_USD = 0.010

OFFICIAL_LAB_HANDLES = {
    "openai", "openaidevs", "anthropicai", "googledeepmind", "googleai",
    "aiatmeta", "xai", "deepseek_ai", "nvidiaai", "nvidia", "huggingface",
    "alibaba_qwen", "mistralai", "cohere", "lmsysorg", "artificialanlys",
}

PRIMARY_SOURCE_DOMAINS = {
    "openai.com", "anthropic.com", "deepmind.google", "blog.google", "ai.meta.com",
    "x.ai", "deepseek.com", "arxiv.org", "github.com", "huggingface.co",
    "nvidia.com", "microsoft.com", "mistral.ai", "qwenlm.github.io",
    "artificialanalysis.ai", "lmarena.ai",
}

X_STATUS_URL_RE = re.compile(r"https?://(?:www\.)?(?:x\.com|twitter\.com)/([A-Za-z0-9_]+)/status/(\d+)", re.IGNORECASE)
MENTION_RE = re.compile(r"@([A-Za-z0-9_]{2,20})")
TECH_DETAIL_RE = re.compile(
    r"\b(\d+(?:\.\d+)?[BMKT]\b|\d+(?:\.\d+)?%|\$\d+(?:\.\d+)?|"
    r"SWE-bench|GPQA|AIME|MMMU|LiveCodeBench|MMLU|HLE|Arena|Elo|"
    r"FP8|FP4|BF16|MoE|context|tokens/s|latency|weights|checkpoint|arXiv)\b",
    re.IGNORECASE,
)


def get_x_integration_status(settings: Settings, db: Database) -> Dict[str, Any]:
    """Return honest, real-time operational status and 2026 cost telemetry for X integration."""
    units_used, cost_usd = db.get_monthly_api_usage("x_api_v2")
    if not settings.x_bearer_token:
        return {
            "state": "awaiting_authorization",
            "mode": "zero_cost_oembed_and_open_social",
            "official_api_connected": False,
            "monthly_posts_read": units_used,
            "monthly_estimated_cost_usd": round(cost_usd, 4),
            "monthly_budget_usd": settings.x_monthly_budget_usd,
            "pricing_note": (
                "X API v2 Free tier is discontinued. Official self-serve access uses "
                "Pay-Per-Use prepaid credits ($0.005/post read, $5 per 1,000 posts). "
                "Set X_BEARER_TOKEN after funding prepaid credits to enable live X search."
            ),
        }
    budget_exhausted = cost_usd >= settings.x_monthly_budget_usd
    return {
        "state": "budget_capped" if budget_exhausted else "connected",
        "mode": "official_x_api_v2",
        "official_api_connected": True,
        "monthly_posts_read": units_used,
        "monthly_estimated_cost_usd": round(cost_usd, 4),
        "monthly_budget_usd": settings.x_monthly_budget_usd,
        "pricing_note": f"Pay-per-use active (${X_COST_PER_POST_READ_USD:.3f}/post). Hard cap: ${settings.x_monthly_budget_usd:.2f}/mo.",
    }


def analyze_x_post_payload(
    post_id: str,
    text: str,
    author_name: str,
    author_handle: str,
    published_at: Optional[datetime],
    url: str,
    outbound_urls: List[str],
    engagement: Optional[Dict[str, int]] = None,
    source_method: str = "x_api_v2",
) -> XPostIntelligence:
    """
    Analyze a single X post with strict attribution and primary-source verification rules.
    Never treats viral engagement as proof of accuracy.
    """
    handle_clean = author_handle.lstrip("@").strip()
    primary_url = None
    for link in outbound_urls:
        host = urlparse(link).netloc.lower().removeprefix("www.")
        if any(host == d or host.endswith("." + d) for d in PRIMARY_SOURCE_DOMAINS):
            primary_url = link
            break

    links_to_primary = primary_url is not None
    is_official_lab = handle_clean.lower() in OFFICIAL_LAB_HANDLES

    tech_matches = list(dict.fromkeys(m.group(0) for m in TECH_DETAIL_RE.finditer(text)))
    technical_details = (
        f"Extracted technical signals: {', '.join(tech_matches[:10])}."
        if tech_matches
        else "No quantitative metrics or benchmark numbers stated directly in post."
    )

    if is_official_lab and links_to_primary:
        verification = f"Official organization account (@{handle_clean}) linking directly to primary source."
        confidence = ConfidenceLevel.HIGH
    elif is_official_lab:
        verification = f"Direct statement by official organization account (@{handle_clean}); no external documentation link yet."
        confidence = ConfidenceLevel.MEDIUM
    elif links_to_primary:
        verification = f"Shared by @{handle_clean} with link to primary source ({primary_url}); verify claims against linked source."
        confidence = ConfidenceLevel.MEDIUM
    else:
        verification = f"Individual claim attributed to @{handle_clean} — unverified until independently confirmed."
        confidence = ConfidenceLevel.LOW

    return XPostIntelligence(
        post_id=post_id,
        author_name=author_name or f"@{handle_clean}",
        author_handle=f"@{handle_clean}",
        published_at=published_at,
        url=url,
        main_claim=re.sub(r"\s+", " ", text).strip()[:600],
        technical_details=technical_details,
        engagement=engagement or {},
        links_to_primary_source=links_to_primary,
        primary_source_url=primary_url,
        verification_status=verification,
        confidence=confidence,
        source_method=source_method,
    )


def collect_x_official_api(
    client: ResilientHttpClient,
    source: SourceRecord,
    settings: Settings,
    db: Database,
    lookback_hours: int = 36,
) -> Tuple[List[RawItem], List[XPostIntelligence]]:
    """
    Collect AI posts via the official X API v2 Recent Search endpoint.
    Enforces hard monthly dollar budget and per-run post caps.
    """
    if not settings.x_bearer_token:
        return [], []

    _, spent_usd = db.get_monthly_api_usage("x_api_v2")
    remaining_usd = settings.x_monthly_budget_usd - spent_usd
    if remaining_usd < X_COST_PER_POST_READ_USD * 10:
        db.log_event(
            "WARNING",
            "x_intelligence",
            f"X API monthly budget reached (${spent_usd:.2f} / ${settings.x_monthly_budget_usd:.2f}). Skipping live search.",
        )
        return [], []

    queries: List[str] = source.metadata.get("queries") or []
    if not queries:
        return [], []

    max_total_posts = min(
        settings.x_max_posts_per_run,
        int(remaining_usd / X_COST_PER_POST_READ_USD),
    )
    per_query_max = max(10, min(25, max_total_posts // max(1, len(queries))))
    start_time = (datetime.now(timezone.utc) - timedelta(hours=min(lookback_hours, 160))).strftime("%Y-%m-%dT%H:%M:%SZ")

    headers = {"Authorization": f"Bearer {settings.x_bearer_token}"}
    raw_items: List[RawItem] = []
    x_records: List[XPostIntelligence] = []
    discovered_handles = set(source.metadata.get("seed_accounts") or [])
    posts_read = 0

    for query in queries:
        if posts_read >= max_total_posts:
            break
        params = {
            "query": query,
            "max_results": min(per_query_max, max(10, max_total_posts - posts_read)),
            "start_time": start_time,
            "tweet.fields": "created_at,public_metrics,entities,author_id,referenced_tweets",
            "expansions": "author_id",
            "user.fields": "name,username,verified_type,public_metrics",
        }
        resp, _ = client.get("https://api.x.com/2/tweets/search/recent", headers=headers, params=params)
        if resp is None:
            continue
        payload = resp.json()
        tweets = payload.get("data") or []
        users_by_id = {u["id"]: u for u in (payload.get("includes") or {}).get("users") or []}

        posts_read += len(tweets)
        for tw in tweets:
            tid = str(tw["id"])
            text = tw.get("text") or ""
            user = users_by_id.get(tw.get("author_id"), {})
            username = user.get("username") or "unknown"
            name = user.get("name") or username
            pub = parse_datetime_safe(tw.get("created_at"))
            metrics = tw.get("public_metrics") or {}
            engagement = {
                "likes": int(metrics.get("like_count") or 0),
                "reposts": int(metrics.get("retweet_count") or 0),
                "replies": int(metrics.get("reply_count") or 0),
                "quotes": int(metrics.get("quote_count") or 0),
            }
            urls = [
                u.get("expanded_url") or u.get("url")
                for u in ((tw.get("entities") or {}).get("urls") or [])
                if (u.get("expanded_url") or u.get("url"))
            ]
            post_url = f"https://x.com/{username}/status/{tid}"
            rec = analyze_x_post_payload(
                post_id=tid,
                text=text,
                author_name=name,
                author_handle=username,
                published_at=pub,
                url=post_url,
                outbound_urls=urls,
                engagement=engagement,
                source_method="x_api_v2",
            )
            x_records.append(rec)
            db.upsert_x_post(rec)

            # Dynamic account discovery: record credible mentioned handles by official labs
            if username.lower() in OFFICIAL_LAB_HANDLES:
                for m in MENTION_RE.findall(text):
                    discovered_handles.add(m)

            canon = canonicalize_url(post_url)
            raw_items.append(
                RawItem(
                    external_id=f"x:{tid}",
                    source_name=f"X (@{username})",
                    source_category=SourceCategory.X_SOCIAL,
                    title=f"@{username} on X: {rec.main_claim[:110]}",
                    url=post_url,
                    canonical_url=canon,
                    published_at=pub,
                    author=f"{name} (@{username})",
                    content=f"{rec.main_claim}\n\n{rec.technical_details}\nVerification: {rec.verification_status}",
                    summary=rec.main_claim[:350],
                    outbound_links=urls,
                    content_hash=compute_content_hash(tid, text, canon),
                    credibility_weight=0.90 if username.lower() in OFFICIAL_LAB_HANDLES else 0.72,
                    metadata={
                        "x_post_id": tid,
                        "author_handle": f"@{username}",
                        "engagement": engagement,
                        "links_to_primary_source": rec.links_to_primary_source,
                        "primary_source_url": rec.primary_source_url,
                        "verification_status": rec.verification_status,
                    },
                )
            )

    if posts_read > 0:
        db.record_api_usage("x_api_v2", posts_read, posts_read * X_COST_PER_POST_READ_USD)
        # Persist dynamically discovered accounts back to source metadata
        if source.id is not None and len(discovered_handles) > len(source.metadata.get("seed_accounts") or []):
            source.metadata["discovered_accounts"] = sorted(discovered_handles)[:60]
            db.upsert_source(source)

    return raw_items, x_records


def enrich_x_urls_via_official_oembed(
    client: ResilientHttpClient,
    db: Database,
    candidate_urls: List[str],
    max_lookups: int = 8,
) -> List[XPostIntelligence]:
    """
    Compliant zero-cost enrichment: resolves public X post URLs referenced by official blogs/HN
    via X's official public oEmbed endpoint (https://publish.twitter.com/oembed).
    """
    results: List[XPostIntelligence] = []
    seen_ids = set()
    for url in candidate_urls:
        m = X_STATUS_URL_RE.search(url)
        if not m:
            continue
        handle, post_id = m.group(1), m.group(2)
        if post_id in seen_ids:
            continue
        seen_ids.add(post_id)
        try:
            resp, _ = client.get(
                "https://publish.twitter.com/oembed",
                params={"url": f"https://x.com/{handle}/status/{post_id}", "omit_script": "true"},
            )
            if not resp:
                continue
            data = resp.json()
            text = strip_html(data.get("html") or "")
            author_name = data.get("author_name") or handle
            rec = analyze_x_post_payload(
                post_id=post_id,
                text=text,
                author_name=author_name,
                author_handle=handle,
                published_at=None,
                url=f"https://x.com/{handle}/status/{post_id}",
                outbound_urls=[],
                engagement={},
                source_method="oembed_enrichment",
            )
            db.upsert_x_post(rec)
            results.append(rec)
        except Exception:
            continue
        if len(results) >= max_lookups:
            break
    return results


def collect_bluesky_open_social(
    client: ResilientHttpClient,
    source: SourceRecord,
    lookback_hours: int = 48,
) -> Tuple[List[RawItem], Optional[str], Optional[str]]:
    """
    Compliant, zero-cost open-social signal collector via Bluesky's official public AppView API.
    Clearly tagged as OPEN_SOCIAL (never disguised as X/Twitter).
    """
    queries = source.metadata.get("queries") or ["AI model benchmark release"]
    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    items: List[RawItem] = []

    for q in queries[:3]:
        resp, _ = client.get(
            source.url,
            params={"q": q, "sort": "top", "limit": 12},
        )
        if not resp:
            continue
        posts = (resp.json() or {}).get("posts") or []
        for p in posts:
            record = p.get("record") or {}
            text = (record.get("text") or "").strip()
            author = p.get("author") or {}
            handle = author.get("handle") or "unknown"
            display = author.get("displayName") or handle
            pub = parse_datetime_safe(record.get("createdAt") or p.get("indexedAt"))
            if pub and pub < cutoff:
                continue
            uri = p.get("uri") or ""
            rkey = uri.rsplit("/", 1)[-1] if "/" in uri else ""
            post_url = f"https://bsky.app/profile/{handle}/post/{rkey}" if rkey else "https://bsky.app"
            canon = canonicalize_url(post_url)
            likes = int(p.get("likeCount") or 0)
            reposts = int(p.get("repostCount") or 0)
            if likes < 5 and reposts < 2:
                continue
            links = re.findall(r"https?://[^\s<>\"')\]]+", text)
            items.append(
                RawItem(
                    external_id=f"bsky:{rkey or handle}",
                    source_name=f"Bluesky (@{handle})",
                    source_category=SourceCategory.OPEN_SOCIAL,
                    title=f"@{handle} (Bluesky): {text[:105]}",
                    url=post_url,
                    canonical_url=canon,
                    published_at=pub,
                    author=f"{display} (@{handle})",
                    content=text,
                    summary=text[:350],
                    outbound_links=links,
                    content_hash=compute_content_hash(rkey or handle, text, canon),
                    credibility_weight=source.credibility_weight,
                    metadata={
                        "platform": "bluesky",
                        "author_handle": handle,
                        "engagement": {"likes": likes, "reposts": reposts},
                    },
                )
            )
    return items, None, None
