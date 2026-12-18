"""Relational schema definitions compatible with SQLite and PostgreSQL."""

from __future__ import annotations

from typing import List


def get_schema_statements(dialect: str = "sqlite") -> List[str]:
    """Return DDL statements adapted for SQLite or PostgreSQL."""
    pk = "INTEGER PRIMARY KEY AUTOINCREMENT" if dialect == "sqlite" else "SERIAL PRIMARY KEY"
    ts_default = "CURRENT_TIMESTAMP"

    return [
        f"""
        CREATE TABLE IF NOT EXISTS sources (
            id {pk},
            name TEXT NOT NULL,
            url TEXT NOT NULL UNIQUE,
            category TEXT NOT NULL,
            source_type TEXT NOT NULL,
            credibility_weight REAL NOT NULL DEFAULT 0.8,
            enabled INTEGER NOT NULL DEFAULT 1,
            auto_discovered INTEGER NOT NULL DEFAULT 0,
            metadata_json TEXT NOT NULL DEFAULT '{{}}',
            etag TEXT,
            last_modified TEXT,
            last_fetched_at TEXT,
            last_success_at TEXT,
            consecutive_failures INTEGER NOT NULL DEFAULT 0,
            last_error TEXT,
            created_at TEXT NOT NULL DEFAULT {ts_default}
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS raw_items (
            id {pk},
            external_id TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_category TEXT NOT NULL,
            title TEXT NOT NULL,
            url TEXT NOT NULL,
            canonical_url TEXT NOT NULL,
            published_at TEXT,
            event_date TEXT,
            author TEXT,
            content TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            outbound_links_json TEXT NOT NULL DEFAULT '[]',
            content_hash TEXT NOT NULL,
            credibility_weight REAL NOT NULL DEFAULT 0.75,
            metadata_json TEXT NOT NULL DEFAULT '{{}}',
            discovered_at TEXT NOT NULL DEFAULT {ts_default},
            UNIQUE(canonical_url, content_hash)
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_raw_items_discovered_at ON raw_items(discovered_at)",
        "CREATE INDEX IF NOT EXISTS idx_raw_items_canonical_url ON raw_items(canonical_url)",
        f"""
        CREATE TABLE IF NOT EXISTS stories (
            id {pk},
            fingerprint TEXT NOT NULL UNIQUE,
            headline TEXT NOT NULL,
            category TEXT NOT NULL,
            is_model_watch INTEGER NOT NULL DEFAULT 0,
            published_at TEXT,
            event_date TEXT,
            is_reposted_old_news INTEGER NOT NULL DEFAULT 0,
            old_news_reason TEXT NOT NULL DEFAULT '',
            primary_source_name TEXT NOT NULL DEFAULT '',
            primary_source_url TEXT NOT NULL DEFAULT '',
            supporting_sources_json TEXT NOT NULL DEFAULT '[]',
            entities_json TEXT NOT NULL DEFAULT '[]',
            organizations_json TEXT NOT NULL DEFAULT '[]',
            what_happened TEXT NOT NULL DEFAULT '',
            why_it_matters TEXT NOT NULL DEFAULT '',
            industry_consequences TEXT NOT NULL DEFAULT '',
            technical_details TEXT NOT NULL DEFAULT '',
            verification_status TEXT NOT NULL DEFAULT 'Developing',
            confidence TEXT NOT NULL DEFAULT 'Medium confidence',
            uncertainty_notes TEXT NOT NULL DEFAULT '',
            score_breakdown_json TEXT NOT NULL DEFAULT '{{}}',
            relevance_score REAL NOT NULL DEFAULT 0.0,
            material_update_hash TEXT NOT NULL DEFAULT '',
            reported_in_model_watch_at TEXT,
            reported_in_briefing_at TEXT,
            last_reported_hash TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT {ts_default},
            updated_at TEXT NOT NULL DEFAULT {ts_default}
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_stories_relevance ON stories(relevance_score DESC)",
        "CREATE INDEX IF NOT EXISTS idx_stories_model_watch ON stories(is_model_watch, relevance_score DESC)",
        f"""
        CREATE TABLE IF NOT EXISTS model_releases (
            id {pk},
            story_id INTEGER,
            model_name TEXT NOT NULL,
            organization TEXT NOT NULL,
            announcement_date TEXT,
            release_date TEXT,
            status TEXT NOT NULL,
            capabilities_json TEXT NOT NULL DEFAULT '[]',
            comparisons TEXT NOT NULL DEFAULT '',
            availability_access TEXT NOT NULL DEFAULT '',
            pricing_context_changes TEXT NOT NULL DEFAULT '',
            why_it_matters TEXT NOT NULL DEFAULT '',
            confidence TEXT NOT NULL DEFAULT 'Medium confidence',
            uncertainty_notes TEXT NOT NULL DEFAULT '',
            source_links_json TEXT NOT NULL DEFAULT '[]',
            relevance_score REAL NOT NULL DEFAULT 0.0,
            created_at TEXT NOT NULL DEFAULT {ts_default},
            updated_at TEXT NOT NULL DEFAULT {ts_default},
            UNIQUE(model_name, organization)
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS benchmarks (
            id {pk},
            story_id INTEGER,
            model_name TEXT NOT NULL,
            model_version TEXT NOT NULL DEFAULT 'Unspecified version',
            benchmark_name TEXT NOT NULL,
            score TEXT NOT NULL,
            metric TEXT NOT NULL DEFAULT '',
            evaluation_date TEXT,
            methodology TEXT NOT NULL DEFAULT 'Not disclosed in source',
            source_type TEXT NOT NULL DEFAULT 'official_company',
            source_name TEXT NOT NULL DEFAULT '',
            source_url TEXT NOT NULL DEFAULT '',
            completeness_note TEXT NOT NULL DEFAULT '',
            comparable_group TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT {ts_default},
            UNIQUE(model_name, model_version, benchmark_name, source_url)
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS x_posts (
            id {pk},
            post_id TEXT NOT NULL UNIQUE,
            author_name TEXT NOT NULL,
            author_handle TEXT NOT NULL,
            published_at TEXT,
            url TEXT NOT NULL,
            main_claim TEXT NOT NULL,
            technical_details TEXT NOT NULL DEFAULT '',
            engagement_json TEXT NOT NULL DEFAULT '{{}}',
            links_to_primary_source INTEGER NOT NULL DEFAULT 0,
            primary_source_url TEXT,
            verification_status TEXT NOT NULL,
            confidence TEXT NOT NULL DEFAULT 'Low confidence',
            source_method TEXT NOT NULL DEFAULT 'x_api_v2',
            created_at TEXT NOT NULL DEFAULT {ts_default}
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS video_analyses (
            id {pk},
            video_id TEXT NOT NULL UNIQUE,
            platform TEXT NOT NULL DEFAULT 'youtube',
            title TEXT NOT NULL,
            channel TEXT NOT NULL,
            published_at TEXT,
            url TEXT NOT NULL,
            duration_seconds INTEGER,
            transcript_status TEXT NOT NULL DEFAULT 'unavailable',
            transcript_excerpt TEXT NOT NULL DEFAULT '',
            stated_in_video_json TEXT NOT NULL DEFAULT '[]',
            visible_in_demo_json TEXT NOT NULL DEFAULT '[]',
            agent_interpretation TEXT NOT NULL DEFAULT '',
            claims_needing_verification_json TEXT NOT NULL DEFAULT '[]',
            models_mentioned_json TEXT NOT NULL DEFAULT '[]',
            benchmarks_mentioned_json TEXT NOT NULL DEFAULT '[]',
            novelty_vs_existing TEXT NOT NULL DEFAULT '',
            why_it_matters TEXT NOT NULL DEFAULT '',
            technical_signal_score REAL NOT NULL DEFAULT 0.0,
            confidence TEXT NOT NULL DEFAULT 'Medium confidence',
            created_at TEXT NOT NULL DEFAULT {ts_default}
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS reports (
            id {pk},
            report_type TEXT NOT NULL,
            report_date_local TEXT NOT NULL,
            subject TEXT NOT NULL,
            html_body TEXT NOT NULL,
            text_body TEXT NOT NULL,
            item_count INTEGER NOT NULL DEFAULT 0,
            is_empty_report INTEGER NOT NULL DEFAULT 0,
            story_ids_json TEXT NOT NULL DEFAULT '[]',
            metadata_json TEXT NOT NULL DEFAULT '{{}}',
            generated_at TEXT NOT NULL DEFAULT {ts_default}
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_reports_type_date ON reports(report_type, report_date_local DESC)",
        f"""
        CREATE TABLE IF NOT EXISTS deliveries (
            id {pk},
            report_id INTEGER,
            recipient TEXT NOT NULL,
            channel TEXT NOT NULL DEFAULT 'gmail_api',
            status TEXT NOT NULL,
            gmail_message_id TEXT,
            error_message TEXT,
            idempotency_key TEXT NOT NULL,
            attempt_count INTEGER NOT NULL DEFAULT 1,
            delivered_at TEXT NOT NULL DEFAULT {ts_default}
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_deliveries_idem ON deliveries(idempotency_key, status)",
        f"""
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            id {pk},
            run_type TEXT NOT NULL,
            status TEXT NOT NULL,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            items_discovered INTEGER NOT NULL DEFAULT 0,
            stories_created INTEGER NOT NULL DEFAULT 0,
            sources_succeeded INTEGER NOT NULL DEFAULT 0,
            sources_failed INTEGER NOT NULL DEFAULT 0,
            report_id INTEGER,
            error_summary TEXT,
            details_json TEXT NOT NULL DEFAULT '{{}}'
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS system_logs (
            id {pk},
            level TEXT NOT NULL,
            component TEXT NOT NULL,
            message TEXT NOT NULL,
            context_json TEXT NOT NULL DEFAULT '{{}}',
            created_at TEXT NOT NULL DEFAULT {ts_default}
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS api_usage (
            id {pk},
            provider TEXT NOT NULL,
            month_key TEXT NOT NULL,
            units INTEGER NOT NULL DEFAULT 0,
            estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
            updated_at TEXT NOT NULL DEFAULT {ts_default},
            UNIQUE(provider, month_key)
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT {ts_default}
        )
        """,
    ]
