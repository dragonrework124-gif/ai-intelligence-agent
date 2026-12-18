"""Flask operational web dashboard and authenticated Cloud Scheduler API."""

from __future__ import annotations

import hmac
import json
from typing import Any, Dict, Optional

from flask import Flask, jsonify, render_template, request

from ai_intel.config import Settings
from ai_intel.db.storage import Database
from ai_intel.delivery.gmail_client import (
    get_gmail_integration_status,
    send_report_email,
    send_test_email,
)
from ai_intel.engine.pipeline import ensure_seed_sources, run_research_cycle
from ai_intel.models import ReportType
from ai_intel.reports.generator import generate_daily_report
from ai_intel.sources.x_intelligence import get_x_integration_status


def _secure_compare(a: str, b: str) -> bool:
    if not a or not b:
        return False
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def create_app(settings: Optional[Settings] = None, db: Optional[Database] = None) -> Flask:
    cfg = settings or Settings.from_env()
    database = db or Database(cfg)
    ensure_seed_sources(database)

    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["JSON_SORT_KEYS"] = False

    @app.after_request
    def _security_headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    def _require_admin() -> Optional[Any]:
        if not cfg.admin_api_token:
            # Allow localhost-only manual actions when ADMIN_API_TOKEN is unset during local evaluation
            if request.remote_addr in {"127.0.0.1", "::1"}:
                return None
            return jsonify({"error": "ADMIN_API_TOKEN is required for remote administrative actions."}), 403
        provided = request.headers.get("X-Admin-Token") or request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if not _secure_compare(provided, cfg.admin_api_token):
            return jsonify({"error": "Unauthorized admin token."}), 401
        return None

    def _require_scheduler() -> Optional[Any]:
        if not cfg.scheduler_shared_secret:
            return jsonify({"error": "SCHEDULER_SHARED_SECRET is not configured."}), 503
        provided = request.headers.get("X-Scheduler-Secret") or request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if not _secure_compare(provided, cfg.scheduler_shared_secret):
            return jsonify({"error": "Unauthorized scheduler secret."}), 401
        return None

    def _build_integrations_payload() -> Dict[str, Any]:
        gmail = get_gmail_integration_status(cfg, database)
        x_int = get_x_integration_status(cfg, database)
        yt_sources = database.list_sources(source_type="youtube_rss", enabled_only=True)
        return {
            "gmail": gmail,
            "x_twitter": x_int,
            "video_engine": {
                "state": "connected",
                "channels_monitored": len(yt_sources),
                "youtube_api_key_configured": bool(cfg.youtube_api_key),
                "gemini_multimodal_fallback": cfg.is_gemini_configured() and cfg.enable_gemini_video_fallback,
                "detail": f"Official YouTube Atom RSS ({len(yt_sources)} channels, 0 quota) + authorized caption extraction.",
            },
            "gemini_llm": {
                "state": "connected" if cfg.is_gemini_configured() else "fallback_deterministic",
                "model": cfg.gemini_model,
                "configured": cfg.is_gemini_configured(),
                "detail": (
                    f"Active via google-genai SDK ({cfg.gemini_model})."
                    if cfg.is_gemini_configured()
                    else "GEMINI_API_KEY not set — operating with deterministic NLP verification and scoring."
                ),
            },
            "database": {
                "state": "connected",
                "dialect": database.dialect,
                "detail": "PostgreSQL persistent cloud database." if database.dialect == "postgres" else f"SQLite persistent storage ({database.sqlite_path.name}).",
            },
            "scheduler": {
                "state": "configured_ready",
                "timezone": cfg.timezone_name,
                "schedules": [
                    {"report": "Report A — Model Watch", "local_time": "07:00", "timezone": cfg.timezone_name},
                    {"report": "Report B — AI Intelligence Briefing", "local_time": "10:00", "timezone": cfg.timezone_name},
                ],
                "next_runs": cfg.next_scheduled_runs(),
                "scheduler_webhook_protected": bool(cfg.scheduler_shared_secret),
            },
        }

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/healthz")
    def healthz():
        overview = database.get_dashboard_overview()
        return jsonify(
            {
                "status": "ok",
                "dialect": database.dialect,
                "timezone": cfg.timezone_name,
                "local_time": cfg.now_local().isoformat(),
                "sources_enabled": overview["counts"]["sources_enabled"],
            }
        )

    @app.get("/api/overview")
    def api_overview():
        ov = database.get_dashboard_overview()
        local_now = cfg.now_local()
        counts = ov["counts"]
        failing = counts["sources_failing"]
        health = "healthy"
        if counts["sources_enabled"] == 0:
            health = "degraded"
        elif failing >= 3 or (ov["last_run"] and ov["last_run"]["status"] == "failed"):
            health = "degraded"
        return jsonify(
            {
                "system_health": health,
                "local_time": local_now.isoformat(),
                "timezone": cfg.timezone_name,
                "tz_abbr": local_now.tzname(),
                "is_dst": bool(local_now.dst() and local_now.dst().total_seconds() > 0),
                "next_scheduled_runs": cfg.next_scheduled_runs(),
                "counts": counts,
                "last_run": ov["last_run"],
                "last_success": ov["last_success"],
                "recent_deliveries": ov["recent_deliveries"],
                "recent_runs": ov["recent_runs"],
                "recent_logs": ov["recent_logs"],
                "integrations": _build_integrations_payload(),
            }
        )

    @app.get("/api/reports")
    def api_reports():
        rtype = request.args.get("type") or None
        q = (request.args.get("q") or "").strip()
        rows = database.list_reports(report_type=rtype, query=q, limit=50)
        # Strip heavy html_body in list view for fast rendering
        items = [
            {
                "id": r["id"],
                "report_type": r["report_type"],
                "report_date_local": r["report_date_local"],
                "subject": r["subject"],
                "item_count": r["item_count"],
                "is_empty_report": bool(r["is_empty_report"]),
                "generated_at": r["generated_at"],
                "excerpt": (r["text_body"] or "")[:240],
            }
            for r in rows
        ]
        return jsonify({"reports": items})

    @app.get("/api/reports/<int:report_id>")
    def api_report_detail(report_id: int):
        row = database.get_report(report_id)
        if not row:
            return jsonify({"error": "Report not found"}), 404
        return jsonify(row)

    @app.get("/api/library/<section>")
    def api_library(section: str):
        allowed = {"models", "benchmarks", "x_posts", "videos", "papers", "repos", "stories"}
        if section not in allowed:
            return jsonify({"error": f"Unknown library section: {section}"}), 400
        q = (request.args.get("q") or "").strip()
        rows = database.list_library(section=section, query=q, limit=60)
        return jsonify({"section": section, "items": rows})

    @app.get("/api/integrations")
    def api_integrations():
        return jsonify(_build_integrations_payload())

    @app.get("/api/sources")
    def api_sources():
        sources = database.list_sources(enabled_only=False)
        return jsonify({"sources": [s.model_dump(mode="json") for s in sources]})

    @app.post("/api/sources/<int:source_id>/toggle")
    def api_toggle_source(source_id: int):
        err = _require_admin()
        if err:
            return err
        body = request.get_json(silent=True) or {}
        enabled = bool(body.get("enabled", True))
        database.toggle_source(source_id, enabled)
        return jsonify({"status": "ok", "source_id": source_id, "enabled": enabled})

    @app.get("/api/settings")
    def api_get_settings():
        return jsonify(
            {
                "timezone": cfg.timezone_name,
                "recipient_email": cfg.recipient_email,
                "model_watch_schedule": "07:00",
                "briefing_schedule": "10:00",
                "model_watch_min_score": database.get_setting("model_watch_min_score", cfg.model_watch_min_score),
                "briefing_min_score": database.get_setting("briefing_min_score", cfg.briefing_min_score),
                "briefing_max_stories": database.get_setting("briefing_max_stories", cfg.briefing_max_stories),
                "lookback_hours": database.get_setting("lookback_hours", cfg.lookback_hours),
                "x_monthly_budget_usd": cfg.x_monthly_budget_usd,
                "gmail_authorized": cfg.gmail_authorized,
            }
        )

    @app.post("/api/settings")
    def api_update_settings():
        err = _require_admin()
        if err:
            return err
        body = request.get_json(silent=True) or {}
        for key, lo, hi in (
            ("model_watch_min_score", 20, 95),
            ("briefing_min_score", 20, 95),
            ("briefing_max_stories", 3, 15),
            ("lookback_hours", 12, 168),
        ):
            if key in body:
                val = max(lo, min(hi, int(body[key])))
                database.set_setting(key, val)
                setattr(cfg, key, val)
        database.log_event("INFO", "settings", "Operational thresholds updated via dashboard.")
        return api_get_settings()

    @app.post("/api/actions/run")
    def api_manual_action():
        err = _require_admin()
        if err:
            return err
        body = request.get_json(silent=True) or {}
        action = body.get("action")
        dry_run = bool(body.get("dry_run", True))

        if action == "discover":
            summary = run_research_cycle(
                settings=cfg,
                db=database,
                run_type="dashboard_manual_discover",
                include_video_transcripts=bool(body.get("include_video_transcripts", False)),
            )
            return jsonify({"action": action, "summary": summary.__dict__})

        if action in {"model_watch", "briefing"}:
            if body.get("discover_first", False):
                run_research_cycle(
                    settings=cfg,
                    db=database,
                    run_type=f"dashboard_{action}",
                    include_video_transcripts=False,
                )
            report = generate_daily_report(cfg, database, ReportType(action))
            delivery = send_report_email(cfg, database, report, dry_run=dry_run)
            return jsonify(
                {
                    "action": action,
                    "report_id": report.id,
                    "subject": report.subject,
                    "item_count": report.item_count,
                    "is_empty_report": report.is_empty_report,
                    "delivery_status": delivery.status,
                    "error": delivery.error_message,
                }
            )

        if action == "test_email":
            delivery = send_test_email(cfg, database, dry_run=dry_run)
            return jsonify({"action": action, "delivery": json.loads(delivery.model_dump_json())})

        return jsonify({"error": f"Unknown action: {action}"}), 400

    @app.post("/api/cron/<job_name>")
    def api_cloud_scheduler_webhook(job_name: str):
        """Authenticated webhook endpoint invoked by Google Cloud Scheduler (native Europe/Lisbon DST)."""
        err = _require_scheduler()
        if err:
            return err
        if job_name == "discover":
            summary = run_research_cycle(cfg, database, run_type="cron_discover")
            return jsonify({"status": summary.status, "summary": summary.__dict__})
        if job_name in {"model_watch", "briefing"}:
            run_research_cycle(cfg, database, run_type=f"cron_{job_name}")
            report = generate_daily_report(cfg, database, ReportType(job_name))
            delivery = send_report_email(cfg, database, report, dry_run=False)
            return jsonify(
                {
                    "report_id": report.id,
                    "subject": report.subject,
                    "item_count": report.item_count,
                    "is_empty_report": report.is_empty_report,
                    "delivery_status": delivery.status,
                    "gmail_message_id": delivery.gmail_message_id,
                    "error": delivery.error_message,
                }
            )
        return jsonify({"error": f"Unknown cron job: {job_name}"}), 404

    return app


# WSGI entry point for Gunicorn / Cloud Run (lazy so importing this module has no side effects)
_lazy_app: Optional[Flask] = None


def wsgi_app(environ, start_response):
    global _lazy_app
    if _lazy_app is None:
        _lazy_app = create_app()
    return _lazy_app(environ, start_response)
