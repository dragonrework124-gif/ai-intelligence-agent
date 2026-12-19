"""Daily report generator for Report A (Model Watch) and Report B (AI Intelligence Briefing)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ai_intel.config import Settings
from ai_intel.db.storage import Database
from ai_intel.models import GeneratedReport, ReportType
from ai_intel.reports.renderer import (
    render_briefing_report,
    render_model_watch_empty,
    render_model_watch_report,
)
from ai_intel.reports.translator import format_date_pt, translate_to_pt_br


def format_report_date_english(local_dt: datetime) -> str:
    """Format date in Portuguese (pt-BR) as '19 de dezembro de 2026'."""
    return format_date_pt(local_dt.day, local_dt.month, local_dt.year)


def generate_daily_report(
    settings: Settings,
    db: Database,
    report_type: ReportType,
    utc_now: Optional[datetime] = None,
    mark_as_reported: bool = True,
) -> GeneratedReport:
    """Build, render, and persist Report A (Model Watch) or Report B (AI Intelligence Briefing)."""
    local_dt = settings.now_local(utc_now)
    date_iso = local_dt.strftime("%Y-%m-%d")
    date_display = format_report_date_english(local_dt)
    tz_label = f"Europe/Lisbon ({local_dt.tzname() or 'WET'})"

    if report_type == ReportType.MODEL_WATCH:
        subject = f"[AI MODEL WATCH] — {date_display}"
        rows = db.get_unreported_stories(
            report_type=ReportType.MODEL_WATCH,
            min_score=float(settings.model_watch_min_score),
            limit=12,
            lookback_hours=max(settings.lookback_hours, 48),
        )
        discoveries: List[Dict[str, Any]] = []
        story_ids: List[int] = []
        for row in rows:
            sid = int(row["id"])
            story_ids.append(sid)
            mr = db.get_model_release_for_story(sid)
            bms = db.get_benchmarks_for_story(sid)
            links = json.loads(row.get("supporting_sources_json") or "[]")
            if mr:
                discoveries.append(
                    {
                        "story_id": sid,
                        "model_name": mr["model_name"],
                        "organization": mr["organization"],
                        "announcement_date": mr.get("announcement_date"),
                        "release_date": mr.get("release_date"),
                        "status": mr["status"],
                        "capabilities": json.loads(mr.get("capabilities_json") or "[]"),
                        "benchmarks": bms,
                        "comparisons": translate_to_pt_br(mr.get("comparisons") or "Sem comparação equivalente na mesma metodologia."),
                        "availability_access": translate_to_pt_br(mr.get("availability_access") or "Veja a fonte original."),
                        "pricing_context_changes": translate_to_pt_br(mr.get("pricing_context_changes") or ""),
                        "why_it_matters": translate_to_pt_br(mr.get("why_it_matters") or row.get("why_it_matters") or ""),
                        "confidence": mr.get("confidence") or row.get("confidence"),
                        "uncertainty_notes": translate_to_pt_br(mr.get("uncertainty_notes") or row.get("uncertainty_notes") or ""),
                        "source_links": json.loads(mr.get("source_links_json") or "[]") or links,
                        "relevance_score": row["relevance_score"],
                    }
                )
            else:
                orgs = json.loads(row.get("organizations_json") or "[]")
                discoveries.append(
                    {
                        "story_id": sid,
                        "model_name": row["headline"],
                        "organization": orgs[0] if orgs else row["primary_source_name"],
                        "announcement_date": (row.get("published_at") or "")[:10] or None,
                        "release_date": (row.get("event_date") or "")[:10] or None,
                        "status": row["verification_status"],
                        "capabilities": [],
                        "benchmarks": bms,
                        "comparisons": "No directly comparable same-methodology benchmarks available yet.",
                        "availability_access": "Check original source link.",
                        "pricing_context_changes": "",
                        "why_it_matters": row["why_it_matters"],
                        "confidence": row["confidence"],
                        "uncertainty_notes": row["uncertainty_notes"],
                        "source_links": links,
                        "relevance_score": row["relevance_score"],
                    }
                )

        if not discoveries:
            html_body, text_body = render_model_watch_empty()
            is_empty = True
        else:
            html_body, text_body = render_model_watch_report(date_display, tz_label, discoveries)
            is_empty = False
    else:
        subject = f"[AI INTELLIGENCE] — {date_display}"
        rows = db.get_unreported_stories(
            report_type=ReportType.BRIEFING,
            min_score=float(settings.briefing_min_score),
            limit=settings.briefing_max_stories,
            lookback_hours=max(settings.lookback_hours, 48),
        )
        stories_payload: List[Dict[str, Any]] = []
        story_ids = []
        for row in rows:
            sid = int(row["id"])
            story_ids.append(sid)
            stories_payload.append(
                {
                    "story_id": sid,
                    "headline": translate_to_pt_br(row["headline"]),
                    "category": row["category"],
                    "published_date": (row.get("published_at") or "")[:10] or "Recente",
                    "primary_source_name": row["primary_source_name"],
                    "primary_source_url": row["primary_source_url"],
                    "supporting_sources": json.loads(row.get("supporting_sources_json") or "[]"),
                    "what_happened": translate_to_pt_br(row["what_happened"]),
                    "why_it_matters": translate_to_pt_br(row["why_it_matters"]),
                    "industry_consequences": translate_to_pt_br(row["industry_consequences"]),
                    "technical_details": translate_to_pt_br(row["technical_details"]),
                    "verification_status": row["verification_status"],
                    "confidence": row["confidence"],
                    "uncertainty_notes": translate_to_pt_br(row["uncertainty_notes"]),
                    "relevance_score": row["relevance_score"],
                }
            )
        html_body, text_body = render_briefing_report(date_display, tz_label, stories_payload)
        is_empty = len(stories_payload) == 0

    report = GeneratedReport(
        report_type=report_type,
        report_date_local=date_iso,
        subject=subject,
        html_body=html_body,
        text_body=text_body,
        item_count=len(story_ids),
        is_empty_report=is_empty,
        story_ids=story_ids,
        generated_at=datetime.now(timezone.utc),
        metadata={"timezone": settings.timezone_name, "tz_label": tz_label},
    )
    report.id = db.save_report(report)
    if mark_as_reported and story_ids:
        db.mark_stories_reported(story_ids, report_type)
    db.log_event(
        "INFO",
        "reports",
        f"Generated {report_type.value} report #{report.id} ({date_iso}): {report.item_count} item(s), empty={is_empty}.",
    )
    return report
