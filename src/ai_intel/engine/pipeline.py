"""End-to-end autonomous research, verification, and analysis pipeline orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ai_intel.config import Settings
from ai_intel.db.storage import Database
from ai_intel.engine.analyzer import analyze_cluster
from ai_intel.engine.deduplicator import cluster_raw_items
from ai_intel.models import RawItem, SourceRecord, StoryCluster
from ai_intel.sources.arxiv_collector import collect_arxiv_papers, collect_hf_daily_papers
from ai_intel.sources.github_collector import collect_github_releases
from ai_intel.sources.http_client import RateLimitError, ResilientHttpClient, SourceUnavailableError
from ai_intel.sources.official_feeds import (
    collect_anthropic_html_news,
    collect_hf_trending_models,
    collect_openrouter_models,
    collect_rss_source,
    discover_new_sources_from_items,
)
from ai_intel.sources.registry import default_sources
from ai_intel.sources.tech_journalism import collect_hn_algolia, collect_journalism_rss
from ai_intel.sources.video_intelligence import collect_youtube_rss_videos
from ai_intel.sources.x_intelligence import (
    collect_bluesky_open_social,
    collect_x_official_api,
    enrich_x_urls_via_official_oembed,
)


@dataclass
class ResearchCycleSummary:
    run_id: int
    status: str
    sources_total: int = 0
    sources_succeeded: int = 0
    sources_failed: int = 0
    raw_items_discovered: int = 0
    raw_items_new: int = 0
    stories_processed: int = 0
    stories_with_material_updates: int = 0
    old_news_filtered: int = 0
    x_posts_collected: int = 0
    videos_analyzed: int = 0
    sources_auto_discovered: int = 0
    errors: List[Dict[str, str]] = field(default_factory=list)


def ensure_seed_sources(db: Database) -> int:
    """Seed the default source registry if empty or missing seed entries."""
    return db.seed_sources(default_sources())


def run_research_cycle(
    settings: Settings,
    db: Database,
    run_type: str = "research_cycle",
    include_video_transcripts: bool = True,
    use_llm: bool = True,
    http_client: Optional[ResilientHttpClient] = None,
    source_filter_types: Optional[List[str]] = None,
) -> ResearchCycleSummary:
    """
    Execute the complete autonomous research pipeline:
    Discovery -> Source Validation -> Content Extraction -> Sanitization ->
    Cross-Source Deduplication -> Verification -> Relevance Scoring -> Persistence.

    Resilient to individual source outages, HTTP 429 rate limits, and partial failures.
    """
    ensure_seed_sources(db)
    run_id = db.start_pipeline_run(run_type)
    summary = ResearchCycleSummary(run_id=run_id, status="running")

    sources = db.list_sources(enabled_only=True)
    if source_filter_types:
        sources = [s for s in sources if s.source_type in source_filter_types]
    summary.sources_total = len(sources)

    own_client = http_client is None
    client = http_client or ResilientHttpClient(timeout=12.0, max_retries=2, backoff_base=0.5)
    collected_items: List[RawItem] = []

    try:
        for src in sources:
            print(f"[discover] fetching: {src.name} ({src.source_type})", flush=True)
            try:
                items, x_count, vid_count, etag, last_mod = _collect_single_source(
                    client=client,
                    src=src,
                    settings=settings,
                    db=db,
                    include_video_transcripts=include_video_transcripts,
                )
                summary.sources_succeeded += 1
                summary.x_posts_collected += x_count
                summary.videos_analyzed += vid_count
                if src.id is not None:
                    db.record_source_fetch(src.id, success=True, etag=etag, last_modified=last_mod)

                for it in items:
                    item_id, is_new = db.save_raw_item(it)
                    it.id = item_id
                    collected_items.append(it)
                    summary.raw_items_discovered += 1
                    if is_new:
                        summary.raw_items_new += 1

            except RateLimitError as exc:
                summary.sources_failed += 1
                msg = f"Rate limit (429) on {src.name}: {exc}"
                summary.errors.append({"source": src.name, "error": msg})
                if src.id is not None:
                    db.record_source_fetch(src.id, success=False, error=msg)
                db.log_event("WARNING", "collector", msg, {"source_id": src.id, "retry_after": exc.retry_after})
            except SourceUnavailableError as exc:
                summary.sources_failed += 1
                msg = f"Source unavailable ({src.name}): {exc}"
                summary.errors.append({"source": src.name, "error": msg})
                if src.id is not None:
                    db.record_source_fetch(src.id, success=False, error=msg)
                db.log_event("WARNING", "collector", msg, {"source_id": src.id})
            except Exception as exc:
                summary.sources_failed += 1
                msg = f"Unexpected error on {src.name}: {type(exc).__name__}: {exc}"
                summary.errors.append({"source": src.name, "error": settings.redact_text(msg)})
                if src.id is not None:
                    db.record_source_fetch(src.id, success=False, error=msg)
                db.log_event("ERROR", "collector", msg, {"source_id": src.id})

        # Compliant zero-cost X oEmbed enrichment for any x.com links cited in collected sources
        outbound_x_urls = [u for it in collected_items for u in it.outbound_links if "x.com/" in u or "twitter.com/" in u]
        if outbound_x_urls:
            enriched_x = enrich_x_urls_via_official_oembed(client, db, outbound_x_urls, max_lookups=6)
            summary.x_posts_collected += len(enriched_x)

        # Autonomous dynamic source discovery
        auto_sources = discover_new_sources_from_items(db, collected_items)
        summary.sources_auto_discovered = len(auto_sources)

        # Combine newly collected items with recent DB window for cross-source deduplication
        print(f"[discover] finished {summary.sources_succeeded}/{summary.sources_total} sources ({summary.raw_items_discovered} items). Clustering...", flush=True)
        recent_items = db.get_recent_raw_items(hours=settings.lookback_hours, limit=350)
        by_key = {(it.canonical_url, it.content_hash): it for it in recent_items}
        for it in collected_items:
            by_key[(it.canonical_url, it.content_hash)] = it
        working_items = list(by_key.values())

        # Cluster -> Verify -> Score -> Analyze -> Persist
        # Two-pass design: fast deterministic pass on ALL clusters first, then cap Gemini
        # LLM synthesis to the top `max_llm_stories` highest-scoring stories so cloud runs
        # stay fast (~1-2 min) and respect Gemini API free-tier rate limits.
        clusters = cluster_raw_items(working_items)
        existing_rows = db.get_all_story_fingerprints(days=30)
        existing_fp_map = {row["fingerprint"]: row for row in existing_rows}

        print(f"[analyze] scoring {len(clusters)} clusters deterministically...", flush=True)
        prelim_stories = [
            (
                cl,
                analyze_cluster(
                    cluster=cl,
                    settings=settings,
                    existing_fingerprints=existing_fp_map,
                    use_llm=False,
                ),
            )
            for cl in clusters
        ]

        llm_budget = 10 if (use_llm and settings.is_gemini_configured()) else 0
        # Sort candidate indices for LLM synthesis by relevance score descending
        ranked_for_llm = sorted(
            (
                i
                for i, (_, st) in enumerate(prelim_stories)
                if not st.is_reposted_old_news and st.relevance_score >= 55.0
            ),
            key=lambda i: prelim_stories[i][1].relevance_score,
            reverse=True,
        )[:llm_budget]
        llm_indices = set(ranked_for_llm)
        if llm_indices:
            print(f"[analyze] running Gemini synthesis on top {len(llm_indices)} stories...", flush=True)

        llm_consecutive_failures = 0
        llm_done = 0
        for idx, (cl, story) in enumerate(prelim_stories):
            if idx in llm_indices and llm_consecutive_failures < 2:
                llm_done += 1
                print(f"[llm] {llm_done}/{len(llm_indices)}: {story.headline[:70]}", flush=True)
                enriched = analyze_cluster(
                    cluster=cl,
                    settings=settings,
                    existing_fingerprints=existing_fp_map,
                    use_llm=True,
                )
                # Circuit breaker: if Gemini failed/timed out (unchanged headline & text), track failures
                if enriched.what_happened == story.what_happened and enriched.why_it_matters == story.why_it_matters:
                    llm_consecutive_failures += 1
                    if llm_consecutive_failures >= 2:
                        print("[llm] circuit breaker tripped after 2 consecutive fallbacks — continuing deterministically", flush=True)
                else:
                    llm_consecutive_failures = 0
                story = enriched
            if story.is_reposted_old_news:
                summary.old_news_filtered += 1
            story_id, material_changed = db.upsert_story(story)
            story.id = story_id
            summary.stories_processed += 1
            if material_changed and not story.is_reposted_old_news:
                summary.stories_with_material_updates += 1
        print(f"[analyze] persisted {summary.stories_processed} stories ({summary.stories_with_material_updates} new/updated).", flush=True)

        summary.status = "completed" if summary.sources_succeeded > 0 or summary.sources_total == 0 else "failed"
        db.finish_pipeline_run(
            run_id=run_id,
            status=summary.status,
            items_discovered=summary.raw_items_discovered,
            stories_created=summary.stories_with_material_updates,
            sources_succeeded=summary.sources_succeeded,
            sources_failed=summary.sources_failed,
            error_summary="; ".join(e["error"] for e in summary.errors[:5]) if summary.errors else None,
            details={
                "raw_items_new": summary.raw_items_new,
                "stories_processed": summary.stories_processed,
                "old_news_filtered": summary.old_news_filtered,
                "x_posts_collected": summary.x_posts_collected,
                "videos_analyzed": summary.videos_analyzed,
                "sources_auto_discovered": summary.sources_auto_discovered,
            },
        )
        db.log_event(
            "INFO",
            "pipeline",
            f"Research cycle #{run_id} finished ({summary.status}): "
            f"{summary.raw_items_discovered} items, {summary.stories_processed} stories, "
            f"{summary.sources_succeeded}/{summary.sources_total} sources ok.",
        )
        return summary
    except Exception as exc:
        summary.status = "failed"
        err = f"Fatal pipeline error: {type(exc).__name__}: {exc}"
        db.finish_pipeline_run(
            run_id=run_id,
            status="failed",
            items_discovered=summary.raw_items_discovered,
            stories_created=summary.stories_with_material_updates,
            sources_succeeded=summary.sources_succeeded,
            sources_failed=summary.sources_failed,
            error_summary=err,
        )
        db.log_event("ERROR", "pipeline", err)
        raise
    finally:
        if own_client:
            client.close()


def _collect_single_source(
    client: ResilientHttpClient,
    src: SourceRecord,
    settings: Settings,
    db: Database,
    include_video_transcripts: bool,
) -> tuple[List[RawItem], int, int, Optional[str], Optional[str]]:
    stype = src.source_type
    lb = settings.lookback_hours

    if stype == "rss":
        if src.category.value == "tech_journalism":
            items, etag, lm = collect_journalism_rss(client, src, lookback_hours=max(lb, 72))
        else:
            items, etag, lm = collect_rss_source(client, src, lookback_hours=max(lb, 72))
        return items, 0, 0, etag, lm

    if stype == "html_news":
        items, etag, lm = collect_anthropic_html_news(client, src)
        return items, 0, 0, etag, lm

    if stype == "openrouter_api":
        items, etag, lm = collect_openrouter_models(client, src, lookback_hours=max(lb, 72))
        return items, 0, 0, etag, lm

    if stype == "hf_models_api":
        items, etag, lm = collect_hf_trending_models(client, src, lookback_hours=max(lb, 96))
        return items, 0, 0, etag, lm

    if stype == "arxiv":
        items, etag, lm = collect_arxiv_papers(client, src, lookback_hours=max(lb, 96))
        return items, 0, 0, etag, lm

    if stype == "hf_papers_api":
        items, etag, lm = collect_hf_daily_papers(client, src, lookback_hours=max(lb, 96))
        return items, 0, 0, etag, lm

    if stype == "github_release":
        items, etag, lm = collect_github_releases(
            client, src, github_token=settings.github_token, lookback_hours=max(lb, 96)
        )
        return items, 0, 0, etag, lm

    if stype == "hn_algolia":
        items, etag, lm = collect_hn_algolia(client, src, lookback_hours=max(lb, 48))
        return items, 0, 0, etag, lm

    if stype == "youtube_rss":
        items, vids, etag, lm = collect_youtube_rss_videos(
            client,
            src,
            settings=settings,
            db=db,
            lookback_hours=max(lb, 96),
            fetch_transcripts=include_video_transcripts,
        )
        return items, 0, len(vids), etag, lm

    if stype == "x_api_v2":
        items, x_recs = collect_x_official_api(client, src, settings=settings, db=db, lookback_hours=lb)
        return items, len(x_recs), 0, None, None

    if stype == "bsky_api":
        items, etag, lm = collect_bluesky_open_social(client, src, lookback_hours=max(lb, 48))
        return items, 0, 0, etag, lm

    return [], 0, 0, None, None
