"""Command-line interface for running research cycles, reports, Gmail auth, scheduler gates, and the dashboard."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from ai_intel.config import Settings, check_lisbon_schedule_gate
from ai_intel.db.storage import Database
from ai_intel.delivery.gmail_client import (
    get_gmail_integration_status,
    run_interactive_gmail_oauth,
    send_report_email,
    send_test_email,
)
from ai_intel.engine.pipeline import ensure_seed_sources, run_research_cycle
from ai_intel.models import ReportType
from ai_intel.reports.generator import generate_daily_report
from ai_intel.sources.x_intelligence import get_x_integration_status


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ai-intel",
        description="Autonomous AI Intelligence Agent — Research, Verification, Reporting & Delivery CLI",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Initialize database schema and seed default AI sources.")
    sub.add_parser("status", help="Show real system health, next Europe/Lisbon schedules, and integration statuses.")

    p_discover = sub.add_parser("discover", help="Run a full multi-source research, verification, and scoring cycle.")
    p_discover.add_argument("--no-video-transcripts", action="store_true", help="Skip transcript downloads for faster runs.")
    p_discover.add_argument("--no-llm", action="store_true", help="Run deterministic engine without Gemini API calls.")

    p_report = sub.add_parser("run-report", help="Run research (optional), generate a daily report, and deliver via Gmail.")
    p_report.add_argument("report_type", choices=["model_watch", "briefing"])
    p_report.add_argument("--skip-discover", action="store_true", help="Generate from existing DB items without fetching sources.")
    p_report.add_argument("--enforce-schedule-gate", action="store_true", help="Check Europe/Lisbon DST gate before executing (for UTC cron).")
    p_report.add_argument("--dry-run", action="store_true", help="Generate report and log dry-run delivery without sending email.")
    p_report.add_argument("--no-video-transcripts", action="store_true")
    p_report.add_argument("--no-llm", action="store_true")

    p_test_mail = sub.add_parser("send-test-email", help="Send a clearly labeled test email (requires GMAIL_AUTHORIZED=true).")
    p_test_mail.add_argument("--dry-run", action="store_true")

    p_auth = sub.add_parser("gmail-auth", help="Run interactive Desktop OAuth2 loopback flow (gmail.send scope only).")
    p_auth.add_argument("--port", type=int, default=8765)

    p_dash = sub.add_parser("dashboard", help="Launch the operational web dashboard and scheduler API server.")
    p_dash.add_argument("--host", default=None)
    p_dash.add_argument("--port", type=int, default=None)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()
    db = Database(settings)

    if args.command == "init-db":
        seeded = ensure_seed_sources(db)
        print(json.dumps({"status": "ok", "dialect": db.dialect, "sources_seeded": seeded}, indent=2))
        return 0

    if args.command == "status":
        ensure_seed_sources(db)
        overview = db.get_dashboard_overview()
        payload = {
            "timezone": settings.timezone_name,
            "local_time": settings.now_local().isoformat(),
            "next_scheduled_runs": settings.next_scheduled_runs(),
            "database": {"dialect": db.dialect, "counts": overview["counts"]},
            "integrations": {
                "gmail": get_gmail_integration_status(settings, db),
                "x_twitter": get_x_integration_status(settings, db),
                "gemini_llm": {
                    "configured": settings.is_gemini_configured(),
                    "model": settings.gemini_model,
                },
                "github": {"authenticated": bool(settings.github_token)},
            },
            "last_run": overview["last_run"],
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if args.command == "discover":
        summary = run_research_cycle(
            settings=settings,
            db=db,
            run_type="manual_discover",
            include_video_transcripts=not args.no_video_transcripts,
            use_llm=not args.no_llm,
        )
        print(json.dumps(summary.__dict__, indent=2, default=str))
        return 0 if summary.status == "completed" else 1

    if args.command == "run-report":
        if args.enforce_schedule_gate:
            allowed, reason = check_lisbon_schedule_gate(args.report_type, tz_name=settings.timezone_name)
            print(reason)
            if not allowed:
                db.log_event("INFO", "scheduler_gate", reason)
                return 0

        if not args.skip_discover:
            run_research_cycle(
                settings=settings,
                db=db,
                run_type=f"scheduled_{args.report_type}",
                include_video_transcripts=not args.no_video_transcripts,
                use_llm=not args.no_llm,
            )

        rtype = ReportType(args.report_type)
        report = generate_daily_report(settings=settings, db=db, report_type=rtype)
        delivery = send_report_email(settings=settings, db=db, report=report, dry_run=args.dry_run)
        print(
            json.dumps(
                {
                    "report_id": report.id,
                    "report_type": report.report_type.value,
                    "date_local": report.report_date_local,
                    "subject": report.subject,
                    "item_count": report.item_count,
                    "is_empty_report": report.is_empty_report,
                    "delivery_status": delivery.status,
                    "gmail_message_id": delivery.gmail_message_id,
                    "error": delivery.error_message,
                },
                indent=2,
            )
        )
        return 0 if delivery.status in {"sent", "dry_run", "skipped_duplicate", "awaiting_authorization"} else 1

    if args.command == "send-test-email":
        res = send_test_email(settings=settings, db=db, dry_run=args.dry_run)
        print(res.model_dump_json(indent=2))
        return 0 if res.status in {"sent", "dry_run", "awaiting_authorization"} else 1

    if args.command == "gmail-auth":
        if not settings.gmail_client_id or not settings.gmail_client_secret:
            print(
                "ERROR: Set GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET in .env first.\n"
                "Steps:\n"
                "  1. Google Cloud Console -> APIs & Services -> Enable 'Gmail API'\n"
                "  2. OAuth Consent Screen -> Publishing status = 'In Production' (prevents 7-day token expiry!)\n"
                "  3. Credentials -> Create OAuth Client ID -> Application type: Desktop app\n"
                "  4. Put GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET into .env and re-run `python -m ai_intel gmail-auth`.",
                file=sys.stderr,
            )
            return 1
        result = run_interactive_gmail_oauth(settings.gmail_client_id, settings.gmail_client_secret, port=args.port)
        print("\nSuccess! Add this line to your .env or Cloud Run / GitHub Secrets (NEVER commit it):")
        print(f"GMAIL_REFRESH_TOKEN={result['refresh_token']}")
        print("GMAIL_AUTHORIZED=true")
        return 0

    if args.command == "dashboard":
        from ai_intel.dashboard.app import create_app

        app = create_app(settings=settings, db=db)
        host = args.host or settings.dashboard_host
        port = args.port or settings.dashboard_port
        app.run(host=host, port=port, debug=False)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
