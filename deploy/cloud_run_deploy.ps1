# PowerShell deployment script for Google Cloud Run (Always Free) + Cloud Scheduler (3 free jobs, native Europe/Lisbon DST)
# Prerequisites: gcloud CLI authenticated (`gcloud auth login`), billing enabled (stays in Always Free tier)
param(
    [Parameter(Mandatory=$true)][string]$ProjectId,
    [string]$Region = "europe-west1",
    [string]$ServiceName = "ai-intelligence-agent"
)

$ErrorActionPreference = "Stop"

Write-Host "1. Enabling required Google Cloud APIs..." -ForegroundColor Cyan
gcloud services enable run.googleapis.com cloudscheduler.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com --project $ProjectId

Write-Host "2. Deploying container to Cloud Run (scales to zero, Always Free tier)..." -ForegroundColor Cyan
gcloud run deploy $ServiceName `
    --source . `
    --project $ProjectId `
    --region $Region `
    --platform managed `
    --allow-unauthenticated `
    --memory 512Mi `
    --cpu 1 `
    --timeout 300 `
    --max-instances 2 `
    --set-env-vars "APP_TIMEZONE=Europe/Lisbon,RECIPIENT_EMAIL=bryanpetherson2013@gmail.com"

$ServiceUrl = gcloud run services describe $ServiceName --project $ProjectId --region $Region --format "value(status.url)"
Write-Host "Cloud Run URL: $ServiceUrl" -ForegroundColor Green

Write-Host ""
Write-Host "3. Next: Attach secrets (DATABASE_URL, GEMINI_API_KEY, GMAIL_*, SCHEDULER_SHARED_SECRET, ADMIN_API_TOKEN) in Cloud Run Console or Secret Manager." -ForegroundColor Yellow
Write-Host "4. Then create the two native Europe/Lisbon Cloud Scheduler jobs (automatic DST handling!):" -ForegroundColor Yellow
Write-Host ""
Write-Host "gcloud scheduler jobs create http ai-model-watch-daily --project $ProjectId --location $Region --schedule '0 7 * * *' --time-zone 'Europe/Lisbon' --uri '$ServiceUrl/api/cron/model_watch' --http-method POST --headers 'X-Scheduler-Secret=YOUR_SCHEDULER_SECRET' --attempt-deadline 300s"
Write-Host ""
Write-Host "gcloud scheduler jobs create http ai-briefing-daily --project $ProjectId --location $Region --schedule '0 10 * * *' --time-zone 'Europe/Lisbon' --uri '$ServiceUrl/api/cron/briefing' --http-method POST --headers 'X-Scheduler-Secret=YOUR_SCHEDULER_SECRET' --attempt-deadline 300s"
