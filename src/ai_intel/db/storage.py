"""Unified persistent database layer supporting SQLite (local/container) and PostgreSQL (Neon/Supabase)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from ai_intel.config import Settings
from ai_intel.db.schema import get_schema_statements
from ai_intel.models import (
    BenchmarkResult,
    DeliveryResult,
    GeneratedReport,
    ModelWatchDiscovery,
    RawItem,
    ReportType,
    SourceCategory,
    SourceRecord,
    StoryCluster,
    VideoIntelligenceRecord,
    XPostIntelligence,
)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Pg8000DictCursor:
    """Thin DB-API wrapper giving pg8000 dict-like rows compatible with psycopg dict_row."""

    def __init__(self, raw_cur: Any):
        self._cur = raw_cur

    def execute(self, sql: str, params: Sequence[Any] = ()) -> "_Pg8000DictCursor":
        self._cur.execute(sql, tuple(params))
        return self

    def _to_dict(self, row: Any) -> Optional[Dict[str, Any]]:
        if row is None:
            return None
        cols = [d[0] for d in (self._cur.description or [])]
        return dict(zip(cols, row))

    def fetchone(self) -> Optional[Dict[str, Any]]:
        return self._to_dict(self._cur.fetchone())

    def fetchall(self) -> List[Dict[str, Any]]:
        cols = [d[0] for d in (self._cur.description or [])]
        return [dict(zip(cols, r)) for r in (self._cur.fetchall() or [])]


class _Pg8000ConnWrapper:
    def __init__(self, raw_conn: Any):
        self._conn = raw_conn

    def cursor(self) -> _Pg8000DictCursor:
        return _Pg8000DictCursor(self._conn.cursor())

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


def _connect_pg8000(database_url: str) -> _Pg8000ConnWrapper:
    try:
        import ssl
        from urllib.parse import parse_qs, unquote, urlparse
        import pg8000.dbapi  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL driver unavailable (psycopg DLL blocked or missing). "
            "Install pure-Python driver with: pip install pg8000"
        ) from exc

    parsed = urlparse(database_url)
    qs = parse_qs(parsed.query)
    sslmode = (qs.get("sslmode", ["require"])[0] or "require").lower()
    ssl_ctx = ssl.create_default_context() if sslmode != "disable" else None
    raw_conn = pg8000.dbapi.connect(
        user=unquote(parsed.username or ""),
        password=unquote(parsed.password or ""),
        host=parsed.hostname or "localhost",
        port=parsed.port or 5432,
        database=(parsed.path or "/postgres").lstrip("/") or "postgres",
        ssl_context=ssl_ctx,
    )
    return _Pg8000ConnWrapper(raw_conn)


def _normalize_postgres_url(url: str) -> str:
    """Clean Neon/PostgreSQL URLs for psycopg compatibility (strips unsupported channel_binding or extra trailing text)."""
    from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

    raw = (url or "").strip().strip('"').strip("'")
    if raw.startswith("DATABASE_URL="):
        raw = raw.split("=", 1)[1].strip().strip('"').strip("'")
    # If pasted twice back-to-back, keep only the first URI
    for scheme in ("postgresql://", "postgres://"):
        second = raw.find(scheme, len(scheme))
        if second != -1:
            raw = raw[:second].strip()
    parsed = urlparse(raw)
    clean_pairs = [
        (k, v.split("=")[0].strip() if "=" in v else v.strip())
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() != "channel_binding"
    ]
    if not any(k.lower() == "sslmode" for k, _ in clean_pairs) and "neon.tech" in (parsed.hostname or ""):
        clean_pairs.append(("sslmode", "require"))
    return urlunparse(parsed._replace(query=urlencode(clean_pairs)))


class Database:
    """Thread-safe, dual-dialect persistence layer (SQLite or PostgreSQL)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.database_url = settings.database_url
        self.dialect = "postgres" if self.database_url.startswith(("postgres://", "postgresql://")) else "sqlite"
        if self.dialect == "postgres":
            self.database_url = _normalize_postgres_url(self.database_url)
        self.sqlite_path = Path(settings.sqlite_path)
        if self.dialect == "sqlite":
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self) -> Iterator[Any]:
        if self.dialect == "postgres":
            try:
                import psycopg
                from psycopg.rows import dict_row
                conn = psycopg.connect(self.database_url, row_factory=dict_row)
            except ImportError:
                # Pure-Python fallback (e.g. Windows Application Control blocking libpq DLL)
                conn = _connect_pg8000(self.database_url)
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(str(self.sqlite_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _adapt_sql(self, sql: str) -> str:
        if self.dialect == "postgres":
            return sql.replace("?", "%s")
        return sql

    def _execute(self, conn: Any, sql: str, params: Sequence[Any] = ()) -> Any:
        cur = conn.cursor()
        cur.execute(self._adapt_sql(sql), tuple(params))
        return cur

    def _fetchone(self, conn: Any, sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
        row = self._execute(conn, sql, params).fetchone()
        return dict(row) if row is not None else None

    def _fetchall(self, conn: Any, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        rows = self._execute(conn, sql, params).fetchall()
        return [dict(r) for r in rows]

    def _insert_returning_id(self, conn: Any, sql: str, params: Sequence[Any] = ()) -> int:
        if self.dialect == "postgres":
            cur = self._execute(conn, f"{sql} RETURNING id", params)
            row = cur.fetchone()
            return int(row["id"])
        cur = self._execute(conn, sql, params)
        return int(cur.lastrowid)

    def init_db(self) -> None:
        with self.connect() as conn:
            for stmt in get_schema_statements(self.dialect):
                self._execute(conn, stmt)

    # ------------------------------------------------------------------
    # Sources Registry
    # ------------------------------------------------------------------
    def upsert_source(self, src: SourceRecord) -> int:
        with self.connect() as conn:
            existing = self._fetchone(conn, "SELECT id FROM sources WHERE url = ?", (src.url,))
            if existing:
                self._execute(
                    conn,
                    """
                    UPDATE sources
                    SET name = ?, category = ?, source_type = ?, credibility_weight = ?,
                        metadata_json = ?
                    WHERE id = ?
                    """,
                    (
                        src.name,
                        src.category.value,
                        src.source_type,
                        src.credibility_weight,
                        json.dumps(src.metadata),
                        existing["id"],
                    ),
                )
                return int(existing["id"])
            return self._insert_returning_id(
                conn,
                """
                INSERT INTO sources (
                    name, url, category, source_type, credibility_weight,
                    enabled, auto_discovered, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    src.name,
                    src.url,
                    src.category.value,
                    src.source_type,
                    src.credibility_weight,
                    1 if src.enabled else 0,
                    1 if src.auto_discovered else 0,
                    json.dumps(src.metadata),
                    _utc_now_iso(),
                ),
            )

    def seed_sources(self, sources: Iterable[SourceRecord]) -> int:
        count = 0
        now = _utc_now_iso()
        with self.connect() as conn:
            for src in sources:
                existing = self._fetchone(conn, "SELECT id FROM sources WHERE url = ?", (src.url,))
                if not existing:
                    self._insert_returning_id(
                        conn,
                        """
                        INSERT INTO sources (
                            name, url, category, source_type, credibility_weight,
                            enabled, auto_discovered, metadata_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            src.name,
                            src.url,
                            src.category.value,
                            src.source_type,
                            src.credibility_weight,
                            1 if src.enabled else 0,
                            1 if src.auto_discovered else 0,
                            json.dumps(src.metadata),
                            now,
                        ),
                    )
                    count += 1
        return count

    def list_sources(
        self,
        category: Optional[SourceCategory] = None,
        source_type: Optional[str] = None,
        enabled_only: bool = True,
    ) -> List[SourceRecord]:
        clauses = []
        params: List[Any] = []
        if enabled_only:
            clauses.append("enabled = 1")
        if category:
            clauses.append("category = ?")
            params.append(category.value)
        if source_type:
            clauses.append("source_type = ?")
            params.append(source_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as conn:
            rows = self._fetchall(conn, f"SELECT * FROM sources {where} ORDER BY credibility_weight DESC, id ASC", params)
        results: List[SourceRecord] = []
        for r in rows:
            results.append(
                SourceRecord(
                    id=r["id"],
                    name=r["name"],
                    url=r["url"],
                    category=SourceCategory(r["category"]),
                    source_type=r["source_type"],
                    credibility_weight=float(r["credibility_weight"]),
                    enabled=bool(r["enabled"]),
                    auto_discovered=bool(r["auto_discovered"]),
                    metadata=json.loads(r["metadata_json"] or "{}"),
                    etag=r["etag"],
                    last_modified=r["last_modified"],
                    last_fetched_at=datetime.fromisoformat(r["last_fetched_at"]) if r["last_fetched_at"] else None,
                    last_success_at=datetime.fromisoformat(r["last_success_at"]) if r["last_success_at"] else None,
                    consecutive_failures=int(r["consecutive_failures"] or 0),
                    last_error=r["last_error"],
                )
            )
        return results

    def record_source_fetch(
        self,
        source_id: int,
        success: bool,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        now = _utc_now_iso()
        with self.connect() as conn:
            if success:
                self._execute(
                    conn,
                    """
                    UPDATE sources
                    SET last_fetched_at = ?, last_success_at = ?, consecutive_failures = 0,
                        last_error = NULL, etag = COALESCE(?, etag), last_modified = COALESCE(?, last_modified)
                    WHERE id = ?
                    """,
                    (now, now, etag, last_modified, source_id),
                )
            else:
                safe_error = self.settings.redact_text(error or "Unknown fetch error")[:500]
                self._execute(
                    conn,
                    """
                    UPDATE sources
                    SET last_fetched_at = ?, consecutive_failures = consecutive_failures + 1,
                        last_error = ?
                    WHERE id = ?
                    """,
                    (now, safe_error, source_id),
                )

    def toggle_source(self, source_id: int, enabled: bool) -> None:
        with self.connect() as conn:
            self._execute(conn, "UPDATE sources SET enabled = ? WHERE id = ?", (1 if enabled else 0, source_id))

    # ------------------------------------------------------------------
    # Raw Items
    # ------------------------------------------------------------------
    def save_raw_item(self, item: RawItem) -> Tuple[int, bool]:
        """Insert a raw item if unseen; returns (id, is_new)."""
        with self.connect() as conn:
            existing = self._fetchone(
                conn,
                "SELECT id FROM raw_items WHERE canonical_url = ? AND content_hash = ?",
                (item.canonical_url, item.content_hash),
            )
            if existing:
                return int(existing["id"]), False
            item_id = self._insert_returning_id(
                conn,
                """
                INSERT INTO raw_items (
                    external_id, source_name, source_category, title, url, canonical_url,
                    published_at, event_date, author, content, summary, outbound_links_json,
                    content_hash, credibility_weight, metadata_json, discovered_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.external_id,
                    item.source_name,
                    item.source_category.value,
                    item.title,
                    item.url,
                    item.canonical_url,
                    _iso(item.published_at),
                    _iso(item.event_date),
                    item.author,
                    item.content[:25000],
                    item.summary[:4000],
                    json.dumps(item.outbound_links[:40]),
                    item.content_hash,
                    item.credibility_weight,
                    json.dumps(item.metadata),
                    _iso(item.discovered_at) or _utc_now_iso(),
                ),
            )
            return item_id, True

    def get_recent_raw_items(self, hours: int = 36, limit: int = 400) -> List[RawItem]:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        with self.connect() as conn:
            rows = self._fetchall(
                conn,
                "SELECT * FROM raw_items WHERE discovered_at >= ? ORDER BY discovered_at DESC LIMIT ?",
                (cutoff, limit),
            )
        items: List[RawItem] = []
        for r in rows:
            items.append(
                RawItem(
                    id=r["id"],
                    external_id=r["external_id"],
                    source_name=r["source_name"],
                    source_category=SourceCategory(r["source_category"]),
                    title=r["title"],
                    url=r["url"],
                    canonical_url=r["canonical_url"],
                    published_at=datetime.fromisoformat(r["published_at"]) if r["published_at"] else None,
                    event_date=datetime.fromisoformat(r["event_date"]) if r["event_date"] else None,
                    author=r["author"],
                    content=r["content"],
                    summary=r["summary"],
                    outbound_links=json.loads(r["outbound_links_json"] or "[]"),
                    content_hash=r["content_hash"],
                    credibility_weight=float(r["credibility_weight"]),
                    metadata=json.loads(r["metadata_json"] or "{}"),
                    discovered_at=datetime.fromisoformat(r["discovered_at"]) if r["discovered_at"] else None,
                )
            )
        return items

    # ------------------------------------------------------------------
    # Stories, Model Releases, Benchmarks
    # ------------------------------------------------------------------
    def upsert_story(self, story: StoryCluster) -> Tuple[int, bool]:
        """Insert or update a deduplicated story. Returns (story_id, has_material_change)."""
        now = _utc_now_iso()
        with self.connect() as conn:
            existing = self._fetchone(conn, "SELECT * FROM stories WHERE fingerprint = ?", (story.fingerprint,))
            if existing:
                old_hash = existing["last_reported_hash"] or existing["material_update_hash"]
                material_changed = bool(story.material_update_hash and story.material_update_hash != old_hash)
                # Merge supporting sources without duplicates
                prev_sources = json.loads(existing["supporting_sources_json"] or "[]")
                merged_by_url = {s.get("url"): s for s in prev_sources if s.get("url")}
                for s in story.supporting_sources:
                    if s.get("url"):
                        merged_by_url[s["url"]] = s
                merged_sources = list(merged_by_url.values())

                self._execute(
                    conn,
                    """
                    UPDATE stories
                    SET headline = ?, category = ?, is_model_watch = ?, published_at = COALESCE(?, published_at),
                        event_date = COALESCE(?, event_date), is_reposted_old_news = ?, old_news_reason = ?,
                        primary_source_name = ?, primary_source_url = ?, supporting_sources_json = ?,
                        entities_json = ?, organizations_json = ?, what_happened = ?, why_it_matters = ?,
                        industry_consequences = ?, technical_details = ?, verification_status = ?,
                        confidence = ?, uncertainty_notes = ?, score_breakdown_json = ?,
                        relevance_score = ?, material_update_hash = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        story.headline,
                        story.category,
                        1 if story.is_model_watch else 0,
                        _iso(story.published_at),
                        _iso(story.event_date),
                        1 if story.is_reposted_old_news else 0,
                        story.old_news_reason,
                        story.primary_source_name,
                        story.primary_source_url,
                        json.dumps(merged_sources),
                        json.dumps(story.entities),
                        json.dumps(story.organizations),
                        story.what_happened,
                        story.why_it_matters,
                        story.industry_consequences,
                        story.technical_details,
                        story.verification_status.value,
                        story.confidence.value,
                        story.uncertainty_notes,
                        story.score_breakdown.model_dump_json(),
                        story.relevance_score,
                        story.material_update_hash,
                        now,
                        existing["id"],
                    ),
                )
                story_id = int(existing["id"])
            else:
                material_changed = True
                story_id = self._insert_returning_id(
                    conn,
                    """
                    INSERT INTO stories (
                        fingerprint, headline, category, is_model_watch, published_at, event_date,
                        is_reposted_old_news, old_news_reason, primary_source_name, primary_source_url,
                        supporting_sources_json, entities_json, organizations_json, what_happened,
                        why_it_matters, industry_consequences, technical_details, verification_status,
                        confidence, uncertainty_notes, score_breakdown_json, relevance_score,
                        material_update_hash, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        story.fingerprint,
                        story.headline,
                        story.category,
                        1 if story.is_model_watch else 0,
                        _iso(story.published_at),
                        _iso(story.event_date),
                        1 if story.is_reposted_old_news else 0,
                        story.old_news_reason,
                        story.primary_source_name,
                        story.primary_source_url,
                        json.dumps(story.supporting_sources),
                        json.dumps(story.entities),
                        json.dumps(story.organizations),
                        story.what_happened,
                        story.why_it_matters,
                        story.industry_consequences,
                        story.technical_details,
                        story.verification_status.value,
                        story.confidence.value,
                        story.uncertainty_notes,
                        story.score_breakdown.model_dump_json(),
                        story.relevance_score,
                        story.material_update_hash,
                        now,
                        now,
                    ),
                )
        if story.model_discovery:
            story.model_discovery.story_id = story_id
            self.upsert_model_release(story.model_discovery)
        for bm in story.benchmarks:
            bm.story_id = story_id
            self.upsert_benchmark(bm)
        return story_id, material_changed

    def upsert_model_release(self, disc: ModelWatchDiscovery) -> int:
        now = _utc_now_iso()
        with self.connect() as conn:
            existing = self._fetchone(
                conn,
                "SELECT id FROM model_releases WHERE model_name = ? AND organization = ?",
                (disc.model_name, disc.organization),
            )
            if existing:
                self._execute(
                    conn,
                    """
                    UPDATE model_releases
                    SET story_id = COALESCE(?, story_id), announcement_date = COALESCE(?, announcement_date),
                        release_date = COALESCE(?, release_date), status = ?, capabilities_json = ?,
                        comparisons = ?, availability_access = ?, pricing_context_changes = ?,
                        why_it_matters = ?, confidence = ?, uncertainty_notes = ?,
                        source_links_json = ?, relevance_score = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        disc.story_id,
                        disc.announcement_date,
                        disc.release_date,
                        disc.status.value,
                        json.dumps(disc.capabilities),
                        disc.comparisons,
                        disc.availability_access,
                        disc.pricing_context_changes,
                        disc.why_it_matters,
                        disc.confidence.value,
                        disc.uncertainty_notes,
                        json.dumps(disc.source_links),
                        disc.relevance_score,
                        now,
                        existing["id"],
                    ),
                )
                return int(existing["id"])
            return self._insert_returning_id(
                conn,
                """
                INSERT INTO model_releases (
                    story_id, model_name, organization, announcement_date, release_date,
                    status, capabilities_json, comparisons, availability_access,
                    pricing_context_changes, why_it_matters, confidence, uncertainty_notes,
                    source_links_json, relevance_score, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    disc.story_id,
                    disc.model_name,
                    disc.organization,
                    disc.announcement_date,
                    disc.release_date,
                    disc.status.value,
                    json.dumps(disc.capabilities),
                    disc.comparisons,
                    disc.availability_access,
                    disc.pricing_context_changes,
                    disc.why_it_matters,
                    disc.confidence.value,
                    disc.uncertainty_notes,
                    json.dumps(disc.source_links),
                    disc.relevance_score,
                    now,
                    now,
                ),
            )

    def upsert_benchmark(self, bm: BenchmarkResult) -> int:
        with self.connect() as conn:
            existing = self._fetchone(
                conn,
                """
                SELECT id FROM benchmarks
                WHERE model_name = ? AND model_version = ? AND benchmark_name = ? AND source_url = ?
                """,
                (bm.model_name, bm.model_version, bm.benchmark_name, bm.source_url),
            )
            if existing:
                self._execute(
                    conn,
                    """
                    UPDATE benchmarks
                    SET score = ?, metric = ?, evaluation_date = COALESCE(?, evaluation_date),
                        methodology = ?, source_type = ?, completeness_note = ?, comparable_group = ?
                    WHERE id = ?
                    """,
                    (
                        bm.score,
                        bm.metric,
                        bm.evaluation_date,
                        bm.methodology,
                        bm.source_type,
                        bm.completeness_note,
                        bm.comparable_group,
                        existing["id"],
                    ),
                )
                return int(existing["id"])
            return self._insert_returning_id(
                conn,
                """
                INSERT INTO benchmarks (
                    story_id, model_name, model_version, benchmark_name, score, metric,
                    evaluation_date, methodology, source_type, source_name, source_url,
                    completeness_note, comparable_group, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bm.story_id,
                    bm.model_name,
                    bm.model_version,
                    bm.benchmark_name,
                    bm.score,
                    bm.metric,
                    bm.evaluation_date,
                    bm.methodology,
                    bm.source_type,
                    bm.source_name,
                    bm.source_url,
                    bm.completeness_note,
                    bm.comparable_group,
                    _utc_now_iso(),
                ),
            )

    def upsert_x_post(self, post: XPostIntelligence) -> int:
        with self.connect() as conn:
            existing = self._fetchone(conn, "SELECT id FROM x_posts WHERE post_id = ?", (post.post_id,))
            if existing:
                self._execute(
                    conn,
                    """
                    UPDATE x_posts
                    SET engagement_json = ?, verification_status = ?, confidence = ?,
                        links_to_primary_source = ?, primary_source_url = COALESCE(?, primary_source_url)
                    WHERE id = ?
                    """,
                    (
                        json.dumps(post.engagement),
                        post.verification_status,
                        post.confidence.value,
                        1 if post.links_to_primary_source else 0,
                        post.primary_source_url,
                        existing["id"],
                    ),
                )
                return int(existing["id"])
            return self._insert_returning_id(
                conn,
                """
                INSERT INTO x_posts (
                    post_id, author_name, author_handle, published_at, url, main_claim,
                    technical_details, engagement_json, links_to_primary_source,
                    primary_source_url, verification_status, confidence, source_method, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post.post_id,
                    post.author_name,
                    post.author_handle,
                    _iso(post.published_at),
                    post.url,
                    post.main_claim,
                    post.technical_details,
                    json.dumps(post.engagement),
                    1 if post.links_to_primary_source else 0,
                    post.primary_source_url,
                    post.verification_status,
                    post.confidence.value,
                    post.source_method,
                    _utc_now_iso(),
                ),
            )

    def upsert_video_analysis(self, video: VideoIntelligenceRecord) -> int:
        with self.connect() as conn:
            existing = self._fetchone(conn, "SELECT id FROM video_analyses WHERE video_id = ?", (video.video_id,))
            if existing:
                self._execute(
                    conn,
                    """
                    UPDATE video_analyses
                    SET transcript_status = ?, transcript_excerpt = ?, stated_in_video_json = ?,
                        visible_in_demo_json = ?, agent_interpretation = ?,
                        claims_needing_verification_json = ?, models_mentioned_json = ?,
                        benchmarks_mentioned_json = ?, novelty_vs_existing = ?, why_it_matters = ?,
                        technical_signal_score = ?, confidence = ?
                    WHERE id = ?
                    """,
                    (
                        video.transcript_status,
                        video.transcript_excerpt[:6000],
                        json.dumps(video.stated_in_video),
                        json.dumps(video.visible_in_demo),
                        video.agent_interpretation,
                        json.dumps(video.claims_needing_verification),
                        json.dumps(video.models_mentioned),
                        json.dumps(video.benchmarks_mentioned),
                        video.novelty_vs_existing,
                        video.why_it_matters,
                        video.technical_signal_score,
                        video.confidence.value,
                        existing["id"],
                    ),
                )
                return int(existing["id"])
            return self._insert_returning_id(
                conn,
                """
                INSERT INTO video_analyses (
                    video_id, platform, title, channel, published_at, url, duration_seconds,
                    transcript_status, transcript_excerpt, stated_in_video_json,
                    visible_in_demo_json, agent_interpretation, claims_needing_verification_json,
                    models_mentioned_json, benchmarks_mentioned_json, novelty_vs_existing,
                    why_it_matters, technical_signal_score, confidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video.video_id,
                    video.platform,
                    video.title,
                    video.channel,
                    _iso(video.published_at),
                    video.url,
                    video.duration_seconds,
                    video.transcript_status,
                    video.transcript_excerpt[:6000],
                    json.dumps(video.stated_in_video),
                    json.dumps(video.visible_in_demo),
                    video.agent_interpretation,
                    json.dumps(video.claims_needing_verification),
                    json.dumps(video.models_mentioned),
                    json.dumps(video.benchmarks_mentioned),
                    video.novelty_vs_existing,
                    video.why_it_matters,
                    video.technical_signal_score,
                    video.confidence.value,
                    _utc_now_iso(),
                ),
            )

    def get_unreported_stories(
        self,
        report_type: ReportType,
        min_score: float,
        limit: int = 15,
        lookback_hours: int = 48,
    ) -> List[Dict[str, Any]]:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=lookback_hours)).isoformat()
        reported_col = "reported_in_model_watch_at" if report_type == ReportType.MODEL_WATCH else "reported_in_briefing_at"
        model_filter = "AND is_model_watch = 1" if report_type == ReportType.MODEL_WATCH else ""
        with self.connect() as conn:
            return self._fetchall(
                conn,
                f"""
                SELECT * FROM stories
                WHERE is_reposted_old_news = 0
                  AND relevance_score >= ?
                  AND updated_at >= ?
                  {model_filter}
                  AND ({reported_col} IS NULL OR material_update_hash != last_reported_hash)
                ORDER BY relevance_score DESC, updated_at DESC
                LIMIT ?
                """,
                (min_score, cutoff, limit),
            )

    def mark_stories_reported(self, story_ids: Sequence[int], report_type: ReportType) -> None:
        if not story_ids:
            return
        now = _utc_now_iso()
        col = "reported_in_model_watch_at" if report_type == ReportType.MODEL_WATCH else "reported_in_briefing_at"
        with self.connect() as conn:
            for sid in story_ids:
                self._execute(
                    conn,
                    f"UPDATE stories SET {col} = ?, last_reported_hash = material_update_hash WHERE id = ?",
                    (now, sid),
                )

    def get_benchmarks_for_story(self, story_id: int) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            return self._fetchall(conn, "SELECT * FROM benchmarks WHERE story_id = ? ORDER BY id ASC", (story_id,))

    def get_model_release_for_story(self, story_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            return self._fetchone(conn, "SELECT * FROM model_releases WHERE story_id = ? ORDER BY id DESC LIMIT 1", (story_id,))

    def get_all_story_fingerprints(self, days: int = 30) -> List[Dict[str, Any]]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self.connect() as conn:
            return self._fetchall(
                conn,
                """
                SELECT id, fingerprint, headline, primary_source_url, entities_json,
                       published_at, event_date, reported_in_model_watch_at,
                       reported_in_briefing_at, material_update_hash, last_reported_hash
                FROM stories
                WHERE created_at >= ?
                """,
                (cutoff,),
            )

    # ------------------------------------------------------------------
    # Reports & Deliveries
    # ------------------------------------------------------------------
    def save_report(self, report: GeneratedReport) -> int:
        with self.connect() as conn:
            return self._insert_returning_id(
                conn,
                """
                INSERT INTO reports (
                    report_type, report_date_local, subject, html_body, text_body,
                    item_count, is_empty_report, story_ids_json, metadata_json, generated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.report_type.value,
                    report.report_date_local,
                    report.subject,
                    report.html_body,
                    report.text_body,
                    report.item_count,
                    1 if report.is_empty_report else 0,
                    json.dumps(report.story_ids),
                    json.dumps(report.metadata),
                    _iso(report.generated_at) or _utc_now_iso(),
                ),
            )

    def has_sent_delivery(self, idempotency_key: str) -> bool:
        with self.connect() as conn:
            row = self._fetchone(
                conn,
                "SELECT id FROM deliveries WHERE idempotency_key = ? AND status = 'sent' LIMIT 1",
                (idempotency_key,),
            )
            return row is not None

    def save_delivery(self, delivery: DeliveryResult) -> int:
        safe_err = self.settings.redact_text(delivery.error_message or "") if delivery.error_message else None
        with self.connect() as conn:
            return self._insert_returning_id(
                conn,
                """
                INSERT INTO deliveries (
                    report_id, recipient, channel, status, gmail_message_id,
                    error_message, idempotency_key, attempt_count, delivered_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    delivery.report_id,
                    delivery.recipient,
                    delivery.channel,
                    delivery.status,
                    delivery.gmail_message_id,
                    safe_err,
                    delivery.idempotency_key,
                    delivery.attempt_count,
                    _iso(delivery.delivered_at) or _utc_now_iso(),
                ),
            )

    # ------------------------------------------------------------------
    # Pipeline Runs, Logs, API Budget & Settings
    # ------------------------------------------------------------------
    def start_pipeline_run(self, run_type: str) -> int:
        with self.connect() as conn:
            return self._insert_returning_id(
                conn,
                "INSERT INTO pipeline_runs (run_type, status, started_at) VALUES (?, 'running', ?)",
                (run_type, _utc_now_iso()),
            )

    def finish_pipeline_run(
        self,
        run_id: int,
        status: str,
        items_discovered: int = 0,
        stories_created: int = 0,
        sources_succeeded: int = 0,
        sources_failed: int = 0,
        report_id: Optional[int] = None,
        error_summary: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        safe_err = self.settings.redact_text(error_summary or "") if error_summary else None
        with self.connect() as conn:
            self._execute(
                conn,
                """
                UPDATE pipeline_runs
                SET status = ?, finished_at = ?, items_discovered = ?, stories_created = ?,
                    sources_succeeded = ?, sources_failed = ?, report_id = ?,
                    error_summary = ?, details_json = ?
                WHERE id = ?
                """,
                (
                    status,
                    _utc_now_iso(),
                    items_discovered,
                    stories_created,
                    sources_succeeded,
                    sources_failed,
                    report_id,
                    safe_err,
                    json.dumps(details or {}),
                    run_id,
                ),
            )

    def log_event(self, level: str, component: str, message: str, context: Optional[Dict[str, Any]] = None) -> None:
        safe_msg = self.settings.redact_text(message)[:2000]
        safe_ctx = self.settings.redact_text(json.dumps(context or {}))
        with self.connect() as conn:
            self._execute(
                conn,
                "INSERT INTO system_logs (level, component, message, context_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (level.upper(), component, safe_msg, safe_ctx, _utc_now_iso()),
            )

    def get_monthly_api_usage(self, provider: str, month_key: Optional[str] = None) -> Tuple[int, float]:
        mk = month_key or datetime.now(timezone.utc).strftime("%Y-%m")
        with self.connect() as conn:
            row = self._fetchone(
                conn,
                "SELECT units, estimated_cost_usd FROM api_usage WHERE provider = ? AND month_key = ?",
                (provider, mk),
            )
            if not row:
                return 0, 0.0
            return int(row["units"]), float(row["estimated_cost_usd"])

    def record_api_usage(self, provider: str, units: int, estimated_cost_usd: float) -> None:
        mk = datetime.now(timezone.utc).strftime("%Y-%m")
        now = _utc_now_iso()
        with self.connect() as conn:
            existing = self._fetchone(
                conn,
                "SELECT id, units, estimated_cost_usd FROM api_usage WHERE provider = ? AND month_key = ?",
                (provider, mk),
            )
            if existing:
                self._execute(
                    conn,
                    "UPDATE api_usage SET units = ?, estimated_cost_usd = ?, updated_at = ? WHERE id = ?",
                    (int(existing["units"]) + units, float(existing["estimated_cost_usd"]) + estimated_cost_usd, now, existing["id"]),
                )
            else:
                self._execute(
                    conn,
                    "INSERT INTO api_usage (provider, month_key, units, estimated_cost_usd, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (provider, mk, units, estimated_cost_usd, now),
                )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.connect() as conn:
            row = self._fetchone(conn, "SELECT value_json FROM settings WHERE key = ?", (key,))
            if not row:
                return default
            return json.loads(row["value_json"])

    def set_setting(self, key: str, value: Any) -> None:
        now = _utc_now_iso()
        payload = json.dumps(value)
        with self.connect() as conn:
            existing = self._fetchone(conn, "SELECT key FROM settings WHERE key = ?", (key,))
            if existing:
                self._execute(conn, "UPDATE settings SET value_json = ?, updated_at = ? WHERE key = ?", (payload, now, key))
            else:
                self._execute(conn, "INSERT INTO settings (key, value_json, updated_at) VALUES (?, ?, ?)", (key, payload, now))

    # ------------------------------------------------------------------
    # Dashboard Queries (100% Real Data)
    # ------------------------------------------------------------------
    def get_dashboard_overview(self) -> Dict[str, Any]:
        with self.connect() as conn:
            last_run = self._fetchone(
                conn,
                "SELECT * FROM pipeline_runs ORDER BY id DESC LIMIT 1",
            )
            last_success = self._fetchone(
                conn,
                "SELECT * FROM pipeline_runs WHERE status = 'completed' ORDER BY id DESC LIMIT 1",
            )
            counts = {
                "sources_total": self._fetchone(conn, "SELECT COUNT(*) AS c FROM sources")["c"],
                "sources_enabled": self._fetchone(conn, "SELECT COUNT(*) AS c FROM sources WHERE enabled = 1")["c"],
                "sources_failing": self._fetchone(conn, "SELECT COUNT(*) AS c FROM sources WHERE consecutive_failures >= 3")["c"],
                "raw_items": self._fetchone(conn, "SELECT COUNT(*) AS c FROM raw_items")["c"],
                "stories": self._fetchone(conn, "SELECT COUNT(*) AS c FROM stories WHERE is_reposted_old_news = 0")["c"],
                "model_releases": self._fetchone(conn, "SELECT COUNT(*) AS c FROM model_releases")["c"],
                "benchmarks": self._fetchone(conn, "SELECT COUNT(*) AS c FROM benchmarks")["c"],
                "x_posts": self._fetchone(conn, "SELECT COUNT(*) AS c FROM x_posts")["c"],
                "video_analyses": self._fetchone(conn, "SELECT COUNT(*) AS c FROM video_analyses")["c"],
                "reports": self._fetchone(conn, "SELECT COUNT(*) AS c FROM reports")["c"],
                "deliveries_sent": self._fetchone(conn, "SELECT COUNT(*) AS c FROM deliveries WHERE status = 'sent'")["c"],
                "deliveries_failed": self._fetchone(conn, "SELECT COUNT(*) AS c FROM deliveries WHERE status = 'failed'")["c"],
            }
            recent_deliveries = self._fetchall(
                conn,
                """
                SELECT d.*, r.report_type, r.subject, r.report_date_local
                FROM deliveries d
                LEFT JOIN reports r ON r.id = d.report_id
                ORDER BY d.id DESC LIMIT 10
                """,
            )
            recent_logs = self._fetchall(conn, "SELECT * FROM system_logs ORDER BY id DESC LIMIT 25")
            recent_runs = self._fetchall(conn, "SELECT * FROM pipeline_runs ORDER BY id DESC LIMIT 10")
        return {
            "dialect": self.dialect,
            "last_run": last_run,
            "last_success": last_success,
            "counts": counts,
            "recent_deliveries": recent_deliveries,
            "recent_logs": recent_logs,
            "recent_runs": recent_runs,
        }

    def list_reports(self, report_type: Optional[str] = None, query: str = "", limit: int = 50) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if report_type:
            clauses.append("report_type = ?")
            params.append(report_type)
        if query:
            clauses.append("(subject LIKE ? OR text_body LIKE ?)")
            like = f"%{query}%"
            params.extend([like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self.connect() as conn:
            return self._fetchall(conn, f"SELECT * FROM reports {where} ORDER BY id DESC LIMIT ?", params)

    def get_report(self, report_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            return self._fetchone(conn, "SELECT * FROM reports WHERE id = ?", (report_id,))

    def list_library(self, section: str, query: str = "", limit: int = 60) -> List[Dict[str, Any]]:
        like = f"%{query}%"
        with self.connect() as conn:
            if section == "models":
                if query:
                    return self._fetchall(
                        conn,
                        "SELECT * FROM model_releases WHERE model_name LIKE ? OR organization LIKE ? OR why_it_matters LIKE ? ORDER BY relevance_score DESC, id DESC LIMIT ?",
                        (like, like, like, limit),
                    )
                return self._fetchall(conn, "SELECT * FROM model_releases ORDER BY relevance_score DESC, id DESC LIMIT ?", (limit,))
            if section == "benchmarks":
                if query:
                    return self._fetchall(
                        conn,
                        "SELECT * FROM benchmarks WHERE model_name LIKE ? OR benchmark_name LIKE ? ORDER BY id DESC LIMIT ?",
                        (like, like, limit),
                    )
                return self._fetchall(conn, "SELECT * FROM benchmarks ORDER BY id DESC LIMIT ?", (limit,))
            if section == "x_posts":
                if query:
                    return self._fetchall(
                        conn,
                        "SELECT * FROM x_posts WHERE author_handle LIKE ? OR main_claim LIKE ? ORDER BY id DESC LIMIT ?",
                        (like, like, limit),
                    )
                return self._fetchall(conn, "SELECT * FROM x_posts ORDER BY id DESC LIMIT ?", (limit,))
            if section == "videos":
                if query:
                    return self._fetchall(
                        conn,
                        "SELECT * FROM video_analyses WHERE title LIKE ? OR channel LIKE ? OR why_it_matters LIKE ? ORDER BY technical_signal_score DESC, id DESC LIMIT ?",
                        (like, like, like, limit),
                    )
                return self._fetchall(conn, "SELECT * FROM video_analyses ORDER BY technical_signal_score DESC, id DESC LIMIT ?", (limit,))
            if section == "papers":
                if query:
                    return self._fetchall(
                        conn,
                        "SELECT * FROM stories WHERE category = 'research' AND (headline LIKE ? OR technical_details LIKE ?) ORDER BY relevance_score DESC LIMIT ?",
                        (like, like, limit),
                    )
                return self._fetchall(conn, "SELECT * FROM stories WHERE category = 'research' ORDER BY relevance_score DESC, id DESC LIMIT ?", (limit,))
            if section == "repos":
                if query:
                    return self._fetchall(
                        conn,
                        "SELECT * FROM stories WHERE category = 'open_source' AND (headline LIKE ? OR technical_details LIKE ?) ORDER BY relevance_score DESC LIMIT ?",
                        (like, like, limit),
                    )
                return self._fetchall(conn, "SELECT * FROM stories WHERE category = 'open_source' ORDER BY relevance_score DESC, id DESC LIMIT ?", (limit,))
            if query:
                return self._fetchall(
                    conn,
                    "SELECT * FROM stories WHERE headline LIKE ? OR what_happened LIKE ? ORDER BY relevance_score DESC, id DESC LIMIT ?",
                    (like, like, limit),
                )
            return self._fetchall(conn, "SELECT * FROM stories ORDER BY relevance_score DESC, id DESC LIMIT ?", (limit,))
