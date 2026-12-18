"""Official Gmail API OAuth2 email delivery with minimum scope (gmail.send), retries, and safety gates."""

from __future__ import annotations

import base64
import http.server
import secrets
import time
import urllib.parse
import webbrowser
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Dict, Optional

import httpx

from ai_intel.config import Settings
from ai_intel.db.storage import Database
from ai_intel.models import DeliveryResult, GeneratedReport

# Minimum required scope: send-only (cannot read, search, modify, or delete user inbox)
GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GMAIL_SEND_ENDPOINT = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"


def get_gmail_integration_status(settings: Settings, db: Database) -> Dict[str, Any]:
    """Return accurate Gmail OAuth2 connection & authorization status."""
    configured = settings.is_gmail_configured()
    authorized = settings.gmail_authorized
    if not configured:
        state = "not_configured"
        detail = (
            "OAuth2 credentials missing (GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, GMAIL_REFRESH_TOKEN). "
            "Run `python -m ai_intel gmail-auth` after creating a Google Cloud Desktop OAuth client."
        )
    elif not authorized:
        state = "awaiting_authorization"
        detail = "OAuth2 credentials detected, but GMAIL_AUTHORIZED=false safety gate prevents sending real emails until explicitly approved."
    else:
        state = "connected"
        detail = f"Gmail API OAuth2 authorized (scope: gmail.send only) -> {settings.recipient_email}."
    return {
        "state": state,
        "configured": configured,
        "authorized": authorized,
        "recipient": settings.recipient_email,
        "scope": GMAIL_SEND_SCOPE,
        "detail": detail,
    }


def build_mime_message(
    sender: str,
    recipient: str,
    subject: str,
    html_body: str,
    text_body: str,
) -> str:
    """Build RFC 2822 multipart/alternative email encoded as base64url for Gmail API."""
    msg = MIMEMultipart("alternative")
    msg["To"] = recipient
    msg["From"] = sender
    msg["Subject"] = subject
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))
    raw_bytes = msg.as_bytes()
    return base64.urlsafe_b64encode(raw_bytes).decode("ascii")


def refresh_gmail_access_token(
    client_id: str,
    client_secret: str,
    refresh_token: str,
    http_client: Optional[httpx.Client] = None,
) -> str:
    """Exchange OAuth2 refresh token for a short-lived Gmail API access token."""
    own = http_client is None
    client = http_client or httpx.Client(timeout=15.0)
    try:
        resp = client.post(
            GOOGLE_TOKEN_URL,
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
        )
        if resp.status_code != 200:
            body_err = resp.text[:300]
            if "invalid_grant" in body_err:
                raise RuntimeError(
                    "Gmail OAuth2 refresh token rejected (invalid_grant). "
                    "Ensure Google Cloud OAuth Consent Screen Publishing Status is 'In Production' "
                    "(Testing mode tokens expire after 7 days), then re-run `python -m ai_intel gmail-auth`."
                )
            raise RuntimeError(f"Failed to refresh Gmail OAuth token (HTTP {resp.status_code}): {body_err}")
        token = resp.json().get("access_token")
        if not token:
            raise RuntimeError("OAuth token endpoint returned no access_token.")
        return str(token)
    finally:
        if own:
            client.close()


def send_report_email(
    settings: Settings,
    db: Database,
    report: GeneratedReport,
    dry_run: bool = False,
    allow_duplicate: bool = False,
    http_client: Optional[httpx.Client] = None,
) -> DeliveryResult:
    """
    Deliver a generated report via the official Gmail API.
    Enforces:
    - Idempotency (prevents duplicate sends for same report_type + local date + recipient)
    - Explicit authorization safety gate (never sends real mail unless GMAIL_AUTHORIZED=true)
    - Exponential backoff retry on transient Gmail API errors
    - Persistent audit logging in `deliveries`
    """
    recipient = settings.recipient_email
    idem_key = f"{report.report_type.value}:{report.report_date_local}:{recipient}"

    if not allow_duplicate and not dry_run and db.has_sent_delivery(idem_key):
        res = DeliveryResult(
            report_id=report.id,
            recipient=recipient,
            status="skipped_duplicate",
            idempotency_key=idem_key,
            error_message=f"Already delivered for key {idem_key}.",
            delivered_at=datetime.now(timezone.utc),
        )
        res.id = db.save_delivery(res)
        return res

    if dry_run:
        res = DeliveryResult(
            report_id=report.id,
            recipient=recipient,
            status="dry_run",
            idempotency_key=idem_key,
            delivered_at=datetime.now(timezone.utc),
        )
        res.id = db.save_delivery(res)
        db.log_event("INFO", "gmail", f"Dry-run delivery logged for report #{report.id} ({report.subject}).")
        return res

    if not settings.is_gmail_configured() or not settings.gmail_authorized:
        reason = (
            "Gmail OAuth2 credentials not configured."
            if not settings.is_gmail_configured()
            else "GMAIL_AUTHORIZED is false — awaiting explicit user authorization before sending real emails."
        )
        res = DeliveryResult(
            report_id=report.id,
            recipient=recipient,
            status="awaiting_authorization",
            idempotency_key=idem_key,
            error_message=reason,
            delivered_at=datetime.now(timezone.utc),
        )
        res.id = db.save_delivery(res)
        db.log_event("WARNING", "gmail", f"Delivery held for report #{report.id}: {reason}")
        return res

    raw_b64 = build_mime_message(
        sender=settings.gmail_sender_email or recipient,
        recipient=recipient,
        subject=report.subject,
        html_body=report.html_body,
        text_body=report.text_body,
    )

    own = http_client is None
    client = http_client or httpx.Client(timeout=20.0)
    last_error = ""
    attempts = 0
    try:
        access_token = refresh_gmail_access_token(
            settings.gmail_client_id,
            settings.gmail_client_secret,
            settings.gmail_refresh_token,
            http_client=client,
        )
        for attempt in range(1, 4):
            attempts = attempt
            resp = client.post(
                GMAIL_SEND_ENDPOINT,
                headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"},
                json={"raw": raw_b64},
            )
            if resp.status_code in (200, 202):
                msg_id = str(resp.json().get("id") or "")
                res = DeliveryResult(
                    report_id=report.id,
                    recipient=recipient,
                    status="sent",
                    gmail_message_id=msg_id,
                    idempotency_key=idem_key,
                    attempt_count=attempts,
                    delivered_at=datetime.now(timezone.utc),
                )
                res.id = db.save_delivery(res)
                db.log_event("INFO", "gmail", f"Delivered report #{report.id} via Gmail API (message_id={msg_id}).")
                return res
            last_error = f"Gmail API HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(1.0 * (2 ** (attempt - 1)))
                continue
            break
    except Exception as exc:
        last_error = f"{type(exc).__name__}: {exc}"
    finally:
        if own:
            client.close()

    res = DeliveryResult(
        report_id=report.id,
        recipient=recipient,
        status="failed",
        error_message=settings.redact_text(last_error),
        idempotency_key=idem_key,
        attempt_count=max(1, attempts),
        delivered_at=datetime.now(timezone.utc),
    )
    res.id = db.save_delivery(res)
    db.log_event("ERROR", "gmail", f"Failed to deliver report #{report.id}: {last_error}")
    return res


def send_test_email(settings: Settings, db: Database, dry_run: bool = False) -> DeliveryResult:
    """Send a clearly labeled test verification email (strictly gated by GMAIL_AUTHORIZED=true)."""
    local_dt = settings.now_local()
    date_iso = local_dt.strftime("%Y-%m-%d")
    ts = local_dt.strftime("%Y-%m-%d %H:%M %Z")
    subject = f"[AI INTELLIGENCE AGENT — TEST EMAIL] — {local_dt.day} {local_dt.strftime('%B %Y')}"
    text_body = (
        f"This is a clearly identified TEST email from your AI Intelligence Agent.\n"
        f"Timestamp: {ts}\n"
        f"Recipient: {settings.recipient_email}\n"
        f"OAuth Scope: {GMAIL_SEND_SCOPE} (send-only, minimum privilege)\n"
        f"Scheduled Reports:\n"
        f"  - Report A (Model Watch): 07:00 Europe/Lisbon\n"
        f"  - Report B (AI Intelligence Briefing): 10:00 Europe/Lisbon\n"
    )
    html_body = (
        "<!DOCTYPE html><html><body style='font-family:sans-serif;padding:24px;color:#111827;'>"
        "<div style='max-width:560px;border:1px solid #d1d5db;border-radius:10px;padding:20px;'>"
        "<div style='font-size:12px;font-weight:700;color:#1967d2;text-transform:uppercase;'>Verification Test</div>"
        "<h2 style='margin:8px 0;'>AI Intelligence Agent — Gmail Delivery Verified</h2>"
        f"<p><strong>Local Timestamp:</strong> {ts}</p>"
        f"<p><strong>OAuth Scope:</strong> <code>{GMAIL_SEND_SCOPE}</code> (send-only)</p>"
        "<p>Scheduled daily deliveries: <strong>07:00</strong> (Model Watch) and <strong>10:00</strong> (AI Intelligence Briefing) in <strong>Europe/Lisbon</strong> (DST-aware).</p>"
        "</div></body></html>"
    )
    report = GeneratedReport(
        report_type="model_watch",  # type: ignore[arg-type]
        report_date_local=f"test-{date_iso}",
        subject=subject,
        html_body=html_body,
        text_body=text_body,
        item_count=0,
        is_empty_report=False,
        metadata={"is_test_email": True},
    )
    report.id = db.save_report(report)
    return send_report_email(settings, db, report, dry_run=dry_run, allow_duplicate=True)


def run_interactive_gmail_oauth(client_id: str, client_secret: str, port: int = 8765) -> Dict[str, str]:
    """
    Interactive Desktop OAuth2 loopback flow to obtain a long-lived refresh token
    with ONLY the gmail.send scope. Never handles the user's password.
    """
    redirect_uri = f"http://127.0.0.1:{port}/callback"
    state = secrets.token_urlsafe(24)
    captured: Dict[str, str] = {}

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if qs.get("state", [""])[0] != state:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"Invalid OAuth state parameter.")
                return
            if "code" in qs:
                captured["code"] = qs["code"][0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"<h2>Authorization received.</h2><p>You may close this tab and return to your terminal.</p>")
            else:
                captured["error"] = qs.get("error", ["unknown_error"])[0]
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"Authorization declined or failed.")

        def log_message(self, format: str, *args: Any) -> None:
            return

    auth_params = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": GMAIL_SEND_SCOPE,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
    )
    auth_url = f"{GOOGLE_AUTH_URL}?{auth_params}"
    print("\nOpen this URL in your browser to authorize Gmail send-only access:\n")
    print(auth_url)
    print("\nWaiting for OAuth callback on", redirect_uri, "...")
    try:
        webbrowser.open(auth_url)
    except Exception:
        pass

    server = http.server.HTTPServer(("127.0.0.1", port), _CallbackHandler)
    server.timeout = 180
    server.handle_request()
    server.server_close()

    if "code" not in captured:
        raise RuntimeError(f"Gmail OAuth flow failed: {captured.get('error', 'timed out')}")

    resp = httpx.post(
        GOOGLE_TOKEN_URL,
        data={
            "code": captured["code"],
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=20.0,
    )
    resp.raise_for_status()
    tokens = resp.json()
    if not tokens.get("refresh_token"):
        raise RuntimeError("Google did not return a refresh_token. Revoke prior grant and retry with prompt=consent.")
    return {
        "refresh_token": str(tokens["refresh_token"]),
        "scope": str(tokens.get("scope", GMAIL_SEND_SCOPE)),
    }
