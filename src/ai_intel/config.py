"""Configuration, secret redaction, and Europe/Lisbon timezone management."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional
from zoneinfo import ZoneInfo

LISBON_TZ = ZoneInfo("Europe/Lisbon")
UTC_TZ = timezone.utc

SECRET_ENV_KEYS = {
    "GEMINI_API_KEY",
    "GMAIL_CLIENT_ID",
    "GMAIL_CLIENT_SECRET",
    "GMAIL_REFRESH_TOKEN",
    "X_BEARER_TOKEN",
    "YOUTUBE_API_KEY",
    "GITHUB_TOKEN",
    "DATABASE_URL",
    "ADMIN_API_TOKEN",
    "SCHEDULER_SHARED_SECRET",
}


def load_dotenv(env_path: Optional[Path] = None) -> None:
    """Load key=value pairs from .env without overriding already-set environment vars."""
    candidates = [env_path] if env_path else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    for path in candidates:
        if path and path.is_file():
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
            break


def _bool_env(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    val = os.getenv(name)
    if not val:
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    val = os.getenv(name)
    if not val:
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


@dataclass
class Settings:
    """Strongly typed runtime configuration for the AI Intelligence Agent."""

    timezone_name: str = "Europe/Lisbon"
    recipient_email: str = "bryanpetherson2013@gmail.com"
    log_level: str = "INFO"

    database_url: str = ""
    sqlite_path: str = "data/intelligence.db"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-hydrogen"
    gemini_fast_model: str = "gemini-3.5-flash-lite"
    llm_enabled: bool = True

    gmail_client_id: str = ""
    gmail_client_secret: str = ""
    gmail_refresh_token: str = ""
    gmail_sender_email: str = "bryanpetherson2013@gmail.com"
    gmail_authorized: bool = False

    x_bearer_token: str = ""
    x_max_posts_per_run: int = 40
    x_monthly_budget_usd: float = 5.0

    youtube_api_key: str = ""
    enable_gemini_video_fallback: bool = True

    github_token: str = ""

    admin_api_token: str = ""
    scheduler_shared_secret: str = ""
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8080

    model_watch_min_score: int = 62
    briefing_min_score: int = 55
    briefing_max_stories: int = 10
    lookback_hours: int = 36

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])

    @classmethod
    def from_env(cls, env_path: Optional[Path] = None) -> "Settings":
        load_dotenv(env_path)
        project_root = Path(__file__).resolve().parents[2]
        default_sqlite = str(project_root / "data" / "intelligence.db")
        sqlite_raw = os.getenv("SQLITE_PATH", "").strip()
        if sqlite_raw and not os.path.isabs(sqlite_raw):
            sqlite_path = str((project_root / sqlite_raw).resolve())
        elif sqlite_raw:
            sqlite_path = sqlite_raw
        else:
            sqlite_path = default_sqlite

        return cls(
            timezone_name=os.getenv("APP_TIMEZONE", "Europe/Lisbon").strip() or "Europe/Lisbon",
            recipient_email=os.getenv("RECIPIENT_EMAIL", "bryanpetherson2013@gmail.com").strip(),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
            database_url=os.getenv("DATABASE_URL", "").strip(),
            sqlite_path=sqlite_path,
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip(),
            gemini_fast_model=os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite").strip(),
            llm_enabled=_bool_env("LLM_ENABLED", True),
            gmail_client_id=os.getenv("GMAIL_CLIENT_ID", "").strip(),
            gmail_client_secret=os.getenv("GMAIL_CLIENT_SECRET", "").strip(),
            gmail_refresh_token=os.getenv("GMAIL_REFRESH_TOKEN", "").strip(),
            gmail_sender_email=os.getenv("GMAIL_SENDER_EMAIL", "bryanpetherson2013@gmail.com").strip(),
            gmail_authorized=_bool_env("GMAIL_AUTHORIZED", False),
            x_bearer_token=os.getenv("X_BEARER_TOKEN", "").strip(),
            x_max_posts_per_run=_int_env("X_MAX_POSTS_PER_RUN", 40),
            x_monthly_budget_usd=_float_env("X_MONTHLY_BUDGET_USD", 5.0),
            youtube_api_key=os.getenv("YOUTUBE_API_KEY", "").strip(),
            enable_gemini_video_fallback=_bool_env("ENABLE_GEMINI_VIDEO_FALLBACK", True),
            github_token=os.getenv("GITHUB_TOKEN", "").strip(),
            admin_api_token=os.getenv("ADMIN_API_TOKEN", "").strip(),
            scheduler_shared_secret=os.getenv("SCHEDULER_SHARED_SECRET", "").strip(),
            dashboard_host=os.getenv("DASHBOARD_HOST", "127.0.0.1").strip(),
            dashboard_port=_int_env("DASHBOARD_PORT", 8080),
            model_watch_min_score=_int_env("MODEL_WATCH_MIN_SCORE", 62),
            briefing_min_score=_int_env("BRIEFING_MIN_SCORE", 55),
            briefing_max_stories=_int_env("BRIEFING_MAX_STORIES", 10),
            lookback_hours=_int_env("LOOKBACK_HOURS", 36),
            project_root=project_root,
        )

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)

    def now_local(self, utc_now: Optional[datetime] = None) -> datetime:
        ref = utc_now or datetime.now(UTC_TZ)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=UTC_TZ)
        return ref.astimezone(self.tz)

    def next_scheduled_runs(self, utc_now: Optional[datetime] = None) -> Dict[str, Dict[str, str]]:
        """Compute exact next 07:00 (Model Watch) and 10:00 (Briefing) runs in Europe/Lisbon, DST-aware."""
        local_now = self.now_local(utc_now)
        results: Dict[str, Dict[str, str]] = {}
        for report_type, target_hour in (("model_watch", 7), ("briefing", 10)):
            candidate = local_now.replace(hour=target_hour, minute=0, second=0, microsecond=0)
            if candidate <= local_now:
                # Re-localize via calendar date + ZoneInfo to properly cross DST transition days!
                next_day = (local_now.date() + timedelta(days=1))
                candidate = datetime(
                    next_day.year,
                    next_day.month,
                    next_day.day,
                    target_hour,
                    0,
                    0,
                    tzinfo=self.tz,
                )
            utc_dt = candidate.astimezone(UTC_TZ)
            results[report_type] = {
                "local_iso": candidate.isoformat(),
                "utc_iso": utc_dt.isoformat(),
                "tz_abbr": candidate.tzname() or "WET",
                "utc_offset": candidate.strftime("%z"),
                "is_dst": "true" if bool(candidate.dst() and candidate.dst().total_seconds() > 0) else "false",
            }
        return results

    def redact_text(self, text: str) -> str:
        """Scrub any configured secret values or token-like strings from logs and errors."""
        if not text:
            return text
        redacted = text
        secret_values = [
            self.gemini_api_key,
            self.gmail_client_secret,
            self.gmail_refresh_token,
            self.x_bearer_token,
            self.youtube_api_key,
            self.github_token,
            self.admin_api_token,
            self.scheduler_shared_secret,
        ]
        for val in secret_values:
            if val and len(val) >= 6:
                redacted = redacted.replace(val, "[REDACTED]")
        # Redact credentials inside postgres URLs
        redacted = re.sub(r"(postgres(?:ql)?://[^:\s]+:)[^@\s]+(@)", r"\1[REDACTED]\2", redacted)
        # Redact Bearer tokens / API keys in headers
        redacted = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-~+/=]+", r"\1[REDACTED]", redacted, flags=re.IGNORECASE)
        redacted = re.sub(r"(AIza[0-9A-Za-z\-_]{20,})", "[REDACTED_API_KEY]", redacted)
        redacted = re.sub(r"(ghp_[0-9A-Za-z]{20,})", "[REDACTED_GH_TOKEN]", redacted)
        return redacted

    def is_gmail_configured(self) -> bool:
        return bool(self.gmail_client_id and self.gmail_client_secret and self.gmail_refresh_token)

    def is_gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.llm_enabled)

    def is_x_api_configured(self) -> bool:
        return bool(self.x_bearer_token)


def check_lisbon_schedule_gate(
    report_type: str,
    utc_now: Optional[datetime] = None,
    tolerance_minutes: int = 59,
    tz_name: str = "Europe/Lisbon",
) -> tuple[bool, str]:
    """
    DST-safe schedule gate for UTC-only cron runners (e.g., GitHub Actions).

    GitHub Actions triggers at both 06:00 & 07:00 UTC (for 07:00 Lisbon WET/WEST)
    and 09:00 & 10:00 UTC (for 10:00 Lisbon WET/WEST). Because GitHub cron runs
    can be delayed by up to ~45 minutes on busy hours, matching the target local
    hour handles late starts while still rejecting the wrong DST trigger.
    """
    target_hour = 7 if report_type == "model_watch" else 10
    tz = ZoneInfo(tz_name)
    ref = utc_now or datetime.now(UTC_TZ)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=UTC_TZ)
    local_dt = ref.astimezone(tz)
    target_dt = local_dt.replace(hour=target_hour, minute=0, second=0, microsecond=0)
    delta_minutes = abs((local_dt - target_dt).total_seconds()) / 60.0
    if local_dt.hour == target_hour and delta_minutes <= tolerance_minutes:
        return True, (
            f"Gate OPEN for {report_type}: Lisbon local time is "
            f"{local_dt.strftime('%Y-%m-%d %H:%M %Z')} (target {target_hour:02d}:00)."
        )
    return False, (
        f"Gate CLOSED for {report_type}: Lisbon local time is "
        f"{local_dt.strftime('%Y-%m-%d %H:%M %Z')} (target {target_hour:02d}:00, "
        f"delta={delta_minutes:.1f}m > {tolerance_minutes}m)."
    )
