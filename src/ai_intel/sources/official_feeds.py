"""Collectors for official AI lab blogs, model catalogs (OpenRouter, Hugging Face), and dynamic source discovery."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from ai_intel.db.storage import Database
from ai_intel.models import RawItem, SourceCategory, SourceRecord
from ai_intel.sources.http_client import (
    ResilientHttpClient,
    canonicalize_url,
    compute_content_hash,
    extract_links_from_html_or_text,
    parse_datetime_safe,
    parse_rss_or_atom,
    strip_html,
)

MAJOR_AI_DOMAINS = {
    "openai.com": "OpenAI",
    "anthropic.com": "Anthropic",
    "deepmind.google": "Google DeepMind",
    "blog.google": "Google",
    "ai.meta.com": "Meta AI",
    "x.ai": "xAI",
    "deepseek.com": "DeepSeek",
    "mistral.ai": "Mistral AI",
    "qwenlm.github.io": "Alibaba Qwen",
    "cohere.com": "Cohere",
    "nvidia.com": "NVIDIA",
    "microsoft.com": "Microsoft",
    "huggingface.co": "Hugging Face",
    "artificialanalysis.ai": "Artificial Analysis",
    "lmarena.ai": "LMArena",
}

AI_KEYWORDS_RE = re.compile(
    r"\b(ai|llm|model|agent|gpt|claude|gemini|llama|deepseek|qwen|grok|mistral|benchmark|"
    r"reasoning|multimodal|inference|transformer|robotics|chip|gpu|tpu|nvidia|openai|"
    r"anthropic|deepmind|alignment|fine-tun|diffusion|video generation|open[- ]weights|"
    r"context window|token|neural|agentic|mcp|rlhf)\b",
    re.IGNORECASE,
)


def collect_rss_source(
    client: ResilientHttpClient,
    source: SourceRecord,
    lookback_hours: int = 72,
    require_ai_filter: bool = False,
) -> Tuple[List[RawItem], Optional[str], Optional[str]]:
    """Fetch and parse an RSS/Atom feed into RawItems."""
    resp, not_modified = client.get(
        source.url,
        etag=source.etag,
        last_modified=source.last_modified,
    )
    if not_modified or resp is None:
        return [], source.etag, source.last_modified

    entries = parse_rss_or_atom(resp.text, base_url=source.url)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    items: List[RawItem] = []

    for entry in entries[:35]:
        pub = entry.get("published_at")
        if pub and pub < cutoff:
            continue
        title = entry["title"]
        content = entry["content"]
        if require_ai_filter and not AI_KEYWORDS_RE.search(f"{title} {content[:500]}"):
            continue
        canon = canonicalize_url(entry["url"])
        items.append(
            RawItem(
                external_id=str(entry["id"])[:200],
                source_name=source.name,
                source_category=source.category,
                title=title,
                url=entry["url"],
                canonical_url=canon,
                published_at=pub,
                author=entry.get("author") or source.metadata.get("org"),
                content=content,
                summary=entry["summary"] or content[:500],
                outbound_links=extract_links_from_html_or_text(entry.get("raw_html", ""), base_url=entry["url"]),
                content_hash=compute_content_hash(title, content, canon),
                credibility_weight=source.credibility_weight,
                metadata={"source_type": source.source_type, "org": source.metadata.get("org", "")},
            )
        )
    return items, resp.headers.get("ETag"), resp.headers.get("Last-Modified")


def collect_anthropic_html_news(
    client: ResilientHttpClient,
    source: SourceRecord,
) -> Tuple[List[RawItem], Optional[str], Optional[str]]:
    """Parse Anthropic's official news index HTML cleanly without brittle JS scraping."""
    resp, not_modified = client.get(source.url, etag=source.etag, last_modified=source.last_modified)
    if not_modified or resp is None:
        return [], source.etag, source.last_modified

    html_text = resp.text
    # Extract anchor links pointing to /news/<slug>
    pattern = re.compile(r'<a[^>]+href=["\'](/news/[a-z0-9\-]+)["\'][^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)
    seen = set()
    items: List[RawItem] = []
    for slug, inner in pattern.findall(html_text):
        full_url = urljoin("https://www.anthropic.com", slug)
        canon = canonicalize_url(full_url)
        if canon in seen:
            continue
        seen.add(canon)
        cleaned_inner = strip_html(inner)
        if len(cleaned_inner) < 10:
            continue
        # Extract date if present inside link block
        date_match = re.search(
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+20\d{2}\b",
            cleaned_inner,
        )
        pub_dt = parse_datetime_safe(date_match.group(0)) if date_match else None
        title = re.sub(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+20\d{2}\b", "", cleaned_inner).strip(" ·|-")
        if len(title) < 6:
            title = slug.split("/")[-1].replace("-", " ").title()
        items.append(
            RawItem(
                external_id=slug,
                source_name=source.name,
                source_category=SourceCategory.OFFICIAL,
                title=title[:220],
                url=full_url,
                canonical_url=canon,
                published_at=pub_dt,
                author="Anthropic",
                content=cleaned_inner,
                summary=cleaned_inner[:400],
                content_hash=compute_content_hash(title, cleaned_inner, canon),
                credibility_weight=source.credibility_weight,
                metadata={"org": "Anthropic", "source_type": "html_news"},
            )
        )
        if len(items) >= 15:
            break
    return items, resp.headers.get("ETag"), resp.headers.get("Last-Modified")


def collect_openrouter_models(
    client: ResilientHttpClient,
    source: SourceRecord,
    lookback_hours: int = 72,
) -> Tuple[List[RawItem], Optional[str], Optional[str]]:
    """
    Query OpenRouter's free public /api/v1/models endpoint to detect newly launched models,
    exact pricing per 1M tokens, context windows, and modality capabilities.
    """
    resp, not_modified = client.get(source.url, etag=source.etag, last_modified=source.last_modified)
    if not_modified or resp is None:
        return [], source.etag, source.last_modified

    payload = resp.json()
    models = payload.get("data", [])
    cutoff_ts = (datetime.now(timezone.utc) - timedelta(hours=lookback_hours)).timestamp()
    items: List[RawItem] = []

    for m in models:
        created = m.get("created") or 0
        if created < cutoff_ts:
            continue
        model_id = m.get("id", "")
        name = m.get("name", model_id)
        ctx = m.get("context_length")
        pricing = m.get("pricing") or {}
        prompt_p = _format_price_per_m(pricing.get("prompt"))
        completion_p = _format_price_per_m(pricing.get("completion"))
        arch = m.get("architecture") or {}
        modality = arch.get("modality") or ", ".join(arch.get("input_modalities", []))
        desc = m.get("description") or ""
        pub_dt = datetime.fromtimestamp(created, tz=timezone.utc)
        url = f"https://openrouter.ai/models/{model_id}"
        canon = canonicalize_url(url)
        org = model_id.split("/", 1)[0].replace("-", " ").title() if "/" in model_id else "Unknown"
        summary = (
            f"New API model listing: {name} ({model_id}). "
            f"Context window: {ctx:,} tokens. " if isinstance(ctx, int) else f"New API model listing: {name} ({model_id}). "
        )
        summary += f"Pricing: {prompt_p} input / {completion_p} output per 1M tokens. Modality: {modality or 'text'}."
        content = f"{summary}\n\n{desc}".strip()

        items.append(
            RawItem(
                external_id=f"openrouter:{model_id}",
                source_name=source.name,
                source_category=SourceCategory.MODEL_CATALOG,
                title=f"New Model API Release: {name}",
                url=url,
                canonical_url=canon,
                published_at=pub_dt,
                event_date=pub_dt,
                author=org,
                content=content,
                summary=summary,
                content_hash=compute_content_hash(name, summary, canon),
                credibility_weight=source.credibility_weight,
                metadata={
                    "org": org,
                    "model_id": model_id,
                    "model_name": name,
                    "context_length": ctx,
                    "pricing_prompt_per_m": prompt_p,
                    "pricing_completion_per_m": completion_p,
                    "modality": modality,
                    "is_model_catalog_launch": True,
                },
            )
        )
    return items, resp.headers.get("ETag"), resp.headers.get("Last-Modified")


def collect_hf_trending_models(
    client: ResilientHttpClient,
    source: SourceRecord,
    lookback_hours: int = 96,
) -> Tuple[List[RawItem], Optional[str], Optional[str]]:
    """Query Hugging Face official public API for newly trending open-weight models."""
    resp, not_modified = client.get(source.url, etag=source.etag, last_modified=source.last_modified)
    if not_modified or resp is None:
        return [], source.etag, source.last_modified

    models = resp.json()
    if not isinstance(models, list):
        return [], resp.headers.get("ETag"), resp.headers.get("Last-Modified")

    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    items: List[RawItem] = []
    for m in models[:25]:
        repo_id = m.get("id") or m.get("modelId")
        if not repo_id:
            continue
        created = parse_datetime_safe(m.get("createdAt") or m.get("lastModified"))
        if created and created < cutoff:
            continue
        likes = int(m.get("likes") or 0)
        downloads = int(m.get("downloads") or 0)
        pipeline_tag = m.get("pipeline_tag") or "model"
        tags = m.get("tags") or []
        org = repo_id.split("/", 1)[0] if "/" in repo_id else "Community"
        # Filter out low-signal personal fine-tunes unless high adoption or known org
        known_orgs = {
            "openai", "meta-llama", "google", "deepseek-ai", "qwen", "mistralai",
            "nvidia", "microsoft", "allenai", "huggingfaceh4", "black-forest-labs",
            "stabilityai", "xai-org", "ibm-granite", "cohereforai", "zai-org", "moonshotai",
        }
        if org.lower() not in known_orgs and likes < 40:
            continue
        url = f"https://huggingface.co/{repo_id}"
        canon = canonicalize_url(url)
        summary = (
            f"Open-weight model on Hugging Face: {repo_id} (task: {pipeline_tag}, "
            f"likes: {likes}, downloads: {downloads}). Tags: {', '.join(tags[:10])}."
        )
        items.append(
            RawItem(
                external_id=f"hf-model:{repo_id}",
                source_name=source.name,
                source_category=SourceCategory.MODEL_CATALOG,
                title=f"Open-Weight Model Release: {repo_id}",
                url=url,
                canonical_url=canon,
                published_at=created,
                event_date=created,
                author=org,
                content=summary,
                summary=summary,
                content_hash=compute_content_hash(repo_id, summary, canon),
                credibility_weight=0.95 if org.lower() in known_orgs else 0.80,
                metadata={
                    "org": org,
                    "model_name": repo_id,
                    "pipeline_tag": pipeline_tag,
                    "likes": likes,
                    "downloads": downloads,
                    "is_open_weights": True,
                },
            )
        )
    return items, resp.headers.get("ETag"), resp.headers.get("Last-Modified")


def discover_new_sources_from_items(db: Database, items: List[RawItem]) -> List[SourceRecord]:
    """
    Autonomous dynamic source discovery: inspects outbound links from high-signal items
    to register new official GitHub repos or YouTube channels automatically.
    """
    existing_urls = {s.url for s in db.list_sources(enabled_only=False)}
    discovered: List[SourceRecord] = []

    for item in items:
        if item.credibility_weight < 0.80:
            continue
        for link in item.outbound_links:
            parsed = urlparse(link)
            host = parsed.netloc.lower().removeprefix("www.")
            # Discover GitHub AI release pages
            if host == "github.com":
                parts = [p for p in parsed.path.strip("/").split("/") if p]
                if len(parts) >= 2 and parts[0].lower() in {
                    "openai", "anthropics", "google-deepmind", "meta-llama", "deepseek-ai",
                    "qwenlm", "mistralai", "xai-org", "nvidia", "huggingface", "vllm-project",
                }:
                    repo = f"{parts[0]}/{parts[1]}"
                    api_url = f"https://api.github.com/repos/{repo}/releases?per_page=5"
                    if api_url not in existing_urls:
                        existing_urls.add(api_url)
                        rec = SourceRecord(
                            name=f"GitHub (auto): {repo}",
                            url=api_url,
                            category=SourceCategory.GITHUB,
                            source_type="github_release",
                            credibility_weight=0.92,
                            auto_discovered=True,
                            metadata={"repo": repo, "discovered_from": item.url},
                        )
                        db.upsert_source(rec)
                        discovered.append(rec)
    return discovered


def _format_price_per_m(val: Optional[str]) -> str:
    if val is None:
        return "N/A"
    try:
        per_token = float(val)
        if per_token == 0:
            return "$0.00"
        return f"${per_token * 1_000_000:.2f}"
    except (ValueError, TypeError):
        return "N/A"
