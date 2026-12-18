# AI Intelligence Agent

Standalone autonomous AI research, monitoring, verification, and daily reporting platform — completely separated from any other workspace project.

## Capabilities
- **Two Daily Automated Reports (`Europe/Lisbon`, automatic WET/WEST Daylight Saving Time)**:
  - **07:00 — Report A (`[AI MODEL WATCH]`)**: Exclusively AI model releases, confirmed upcoming launches, pricing/context changes, and rigorous benchmark evaluations (official vs. independent clearly separated). When no genuine developments qualify, outputs strictly: `Nada de interessante agora.`
  - **10:00 — Report B (`[AI INTELLIGENCE]`)**: High-signal AI ecosystem briefing (5–10 curated stories covering research papers, agents, robotics, chips/infrastructure, open-source releases, policy/security, technical videos, and X/open-social signals).
- **Multi-Source Research Engine**:
  - Official AI lab blogs (OpenAI, Anthropic, Google DeepMind, Google AI, Hugging Face, Microsoft Research, NVIDIA, Meta Engineering)
  - Live Model Catalogs (OpenRouter Models API for new API launches/pricing/context windows, Hugging Face Trending Models)
  - Research Papers (arXiv Atom API + Hugging Face Daily Papers)
  - Open Source (GitHub Releases with technical-substance filtering + dynamic repo discovery)
  - Technology Journalism & Developer Discussions (MIT Tech Review, Ars Technica, TechCrunch, Simon Willison, Hacker News Algolia)
  - **X / Twitter Intelligence**: Official X API v2 client with strict 2026 Pay-Per-Use budget capping (`$0.005/post`), dynamic account discovery, compliant public oEmbed enrichment, and clearly labeled Bluesky open-social complement.
  - **Video Intelligence Engine**: Official YouTube Atom RSS (0 quota), authorized public caption/transcript retrieval, optional official Gemini native YouTube URL multimodal fallback, and strict epistemic separation (`stated_in_video` vs. `visible_in_demo` vs. `agent_interpretation` vs. `claims_needing_verification`).
- **Intelligence & Verification Brain**:
  - Prompt-injection sanitization (treats all external data as untrusted)
  - Cross-source event clustering & deduplication across blogs, X, YouTube, arXiv, GitHub, and journalism
  - Reposted old-news detection (`published_at` vs. `event_date`)
  - Rigorous benchmark verification (flags omitted versions/methodologies, separates official vs. independent)
  - Persistent SQLite (local/Docker) or PostgreSQL (Neon/Supabase cloud) database
- **Secure Gmail Delivery**: Official Gmail API OAuth2 with send-only minimum scope (`https://www.googleapis.com/auth/gmail.send`), idempotency keys, retries, and explicit `GMAIL_AUTHORIZED=true` safety gate.
- **Operational Web Dashboard**: Real database telemetry, report archive & HTML reader, Intelligence Library, source health, and admin-protected manual execution.

## Quick Start (Local)
```powershell
cd c:\Users\bryan\Downloads\ai-intelligence-agent
copy .env.example .env
pip install --no-deps -e .
python -m ai_intel init-db
python -m ai_intel status
python -m ai_intel discover
python -m ai_intel run-report model_watch --skip-discover --dry-run
python -m ai_intel run-report briefing --skip-discover --dry-run
python -m ai_intel dashboard
```

## Gmail OAuth2 Authorization (One-Time Setup)
1. In Google Cloud Console, enable **Gmail API**.
2. Open **APIs & Services -> OAuth consent screen** and set Publishing Status to **In Production** (Testing mode expires refresh tokens every 7 days).
3. Create an **OAuth Client ID** of type **Desktop app**.
4. Add `GMAIL_CLIENT_ID` and `GMAIL_CLIENT_SECRET` to `.env` and run:
   ```powershell
   python -m ai_intel gmail-auth
   ```
5. Store the returned `GMAIL_REFRESH_TOKEN` and set `GMAIL_AUTHORIZED=true` in `.env` or Cloud Secrets, then verify with:
   ```powershell
   python -m ai_intel send-test-email
   ```

## Cloud Deployment (24/7 Independent of PC)
- **Recommended ($0/mo Free Tier)**: Google Cloud Run (Always Free) + Google Cloud Scheduler (3 free jobs/month, native `timeZone: "Europe/Lisbon"`) + Neon Serverless PostgreSQL (1 GB free) + Gemini API (`gemini-4-hydrogen` free tier). See `deploy/cloud_run_deploy.ps1`.
- **Alternative ($0/mo on Public Repo)**: GitHub Actions workflows in `.github/workflows/model_watch.yml` and `.github/workflows/ai_briefing.yml` with built-in `--enforce-schedule-gate` DST guard. *(Note: GitHub Free accounts restrict cron schedules on private repos; use a public repo with encrypted GitHub Secrets, GitHub Pro, or Cloud Run + Cloud Scheduler for private deployments.)*
