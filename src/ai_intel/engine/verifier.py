"""Verification engine: old-news detection, rigorous benchmark extraction, and confidence classification."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from dateutil import parser as date_parser

from ai_intel.engine.deduplicator import RawCluster
from ai_intel.models import (
    BenchmarkResult,
    ConfidenceLevel,
    ModelStatus,
    RawItem,
    SourceCategory,
    StoryVerificationStatus,
)

# Gap allowing any char except sentence breaks; decimal points inside numbers (e.g. "v3.0") are permitted.
_GAP = r"(?:[^.\n]|(?<=\d)\.(?=\d))"
_PCT_BENCHMARKS = [
    ("SWE-bench Verified", r"SWE-bench\s+Verified"),
    ("SWE-bench", r"SWE-bench(?!\s+Verified)"),
    ("GPQA Diamond", r"GPQA\s+Diamond"),
    ("GPQA", r"GPQA(?!\s+Diamond)"),
    ("AIME 2026", r"AIME\s*2026"),
    ("AIME 2025", r"AIME\s*2025"),
    ("AIME", r"AIME(?!\s*202[56])"),
    ("MMMU", r"\bMMMU\b"),
    ("MMLU-Pro", r"MMLU-Pro"),
    ("LiveCodeBench", r"LiveCodeBench"),
    ("Humanity's Last Exam", r"(?:Humanity'?s\s+Last\s+Exam|\bHLE\b)"),
    ("ARC-AGI-2", r"ARC-AGI-2"),
    ("ARC-AGI", r"ARC-AGI(?!-2)"),
    ("Terminal-Bench", r"Terminal-Bench"),
    ("OSWorld", r"OSWorld"),
]
_NUM_PCT = r"(\d{1,3}(?:\.\d+)?)\s*(%)"
BENCHMARK_PATTERNS = []
for _name, _rx in _PCT_BENCHMARKS:
    # Forward: "<benchmark> ... 78.5%"
    BENCHMARK_PATTERNS.append((_name, re.compile(_rx + _GAP + r"{0,60}?" + _NUM_PCT, re.IGNORECASE)))
    # Reverse: "78.5% on <benchmark>"
    BENCHMARK_PATTERNS.append((_name, re.compile(_NUM_PCT + _GAP + r"{0,30}?" + _rx, re.IGNORECASE)))
BENCHMARK_PATTERNS.append(
    ("LMArena Elo", re.compile(r"(?:LMArena|Chatbot\s+Arena)" + _GAP + r"{0,55}?(\d{3,4})\s*(Elo|points)?", re.IGNORECASE))
)

_BENCHMARK_PATTERNS_END = None
# (Legacy flat list removed; BENCHMARK_PATTERNS above supports both forward and reverse order.)
if False:
    _LEGACY_BENCHMARK_PATTERNS = [
    ("SWE-bench Verified", re.compile(r"SWE-bench\s+Verified[^.\n]{0,60}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("SWE-bench", re.compile(r"SWE-bench(?!\s+Verified)[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("GPQA Diamond", re.compile(r"GPQA\s+Diamond[^.\n]{0,55}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("GPQA", re.compile(r"GPQA(?!\s+Diamond)[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("AIME 2026", re.compile(r"AIME\s*2026[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("AIME 2025", re.compile(r"AIME\s*2025[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("AIME", re.compile(r"AIME(?!\s*202[56])[^.\n]{0,45}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("MMMU", re.compile(r"\bMMMU\b[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("MMLU-Pro", re.compile(r"MMLU-Pro[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("LiveCodeBench", re.compile(r"LiveCodeBench[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("Humanity's Last Exam", re.compile(r"(?:Humanity'?s\s+Last\s+Exam|\bHLE\b)[^.\n]{0,55}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("ARC-AGI-2", re.compile(r"ARC-AGI-2[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("ARC-AGI", re.compile(r"ARC-AGI(?!-2)[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("Terminal-Bench", re.compile(r"Terminal-Bench[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("OSWorld", re.compile(r"OSWorld[^.\n]{0,50}?(\d{1,3}(?:\.\d+)?)\s*(%)", re.IGNORECASE)),
    ("LMArena Elo", re.compile(r"(?:LMArena|Chatbot\s+Arena)[^.\n]{0,55}?(\d{3,4})\s*(Elo|points)?", re.IGNORECASE)),
]

METHODOLOGY_HINTS_RE = re.compile(
    r"(pass@\d+|zero[- ]shot|few[- ]shot|\d+-shot|high\s+reasoning\s+effort|medium\s+reasoning|"
    r"with\s+tools|without\s+tools|scaffold|agentless|majority@\d+|cons@\d+|CoT|chain[- ]of[- ]thought|"
    r"verified\s+split|500\s+tasks|blind\s+human\s+preference)",
    re.IGNORECASE,
)

INDEPENDENT_EVAL_DOMAINS = (
    "artificialanalysis.ai",
    "lmarena.ai",
    "lmsys.org",
    "livebench.ai",
    "vals.ai",
    "epoch.ai",
    "arcprize.org",
    "swebench.com",
    "seal.scale.com",
    "metr.org",
)

OLD_DATE_PHRASE_RE = re.compile(
    r"(?:originally\s+(?:released|published|announced)|launched\s+in|released\s+in|from|back\s+in)\s+"
    r"((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
    r"Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(?:\d{1,2},?\s+)?20\d{2}|202[0-5])",
    re.IGNORECASE,
)

FRESH_UPDATE_RE = re.compile(
    r"\b(new\s+version|v\d+\.\d+|updated\s+weights|price\s+cut|now\s+generally\s+available|ga\s+release|"
    r"context\s+window\s+(?:increased|expanded)|new\s+benchmark|open[- ]sourced\s+today)\b",
    re.IGNORECASE,
)

UPCOMING_RE = re.compile(
    r"\b(upcoming|coming\s+(?:soon|next|this\s+(?:week|month|quarter))|will\s+(?:launch|release|ship)|"
    r"confirmed\s+(?:for|to\s+launch)|roadmap|sneak\s+peek|early\s+preview\s+planned|"
    r"scheduled\s+to\s+(?:launch|release)|pre-announcement|teaser)\b",
    re.IGNORECASE,
)

RUMOR_RE = re.compile(
    r"\b(rumor|rumored|rumoured|leak|leaked|allegedly|unconfirmed|reportedly|speculation|"
    r"insider\s+claims?|spotted\s+in\s+code|unverified)\b",
    re.IGNORECASE,
)

ANNOUNCED_RE = re.compile(
    r"\b(announc(?:ed|es|ing)|unveil(?:ed|s)|introduc(?:ed|es|ing)|preview|waitlist)\b",
    re.IGNORECASE,
)

RELEASED_RE = re.compile(
    r"\b(released|now\s+available|available\s+(?:today|now)|ships|shipping|open[- ]weights|"
    r"api\s+access|weights\s+on\s+hugging\s*face|new\s+model\s+api\s+release|live\s+today)\b",
    re.IGNORECASE,
)

MODEL_WATCH_SIGNALS_RE = re.compile(
    r"\b(new\s+model|model\s+(?:release|launch|update|version|preview|card)|benchmark|evaluation|"
    r"context\s+window|pricing|per\s+1m\s+tokens|api\s+access|open[- ]weights|reasoning\s+model|"
    r"coding\s+model|multimodal\s+model|image\s+generation|video\s+generation|swe-bench|gpqa|"
    r"lmarena|artificial\s+analysis|gpt-\d|claude\s+\d|gemini\s+\d|llama\s+\d|deepseek-|qwen\s*\d|grok[-\s]\d)\b",
    re.IGNORECASE,
)


def detect_old_news(cluster: RawCluster, now_utc: Optional[datetime] = None) -> Tuple[bool, Optional[datetime], str]:
    """
    Distinguish publication date from actual event date and detect old stories reposted as new.
    Returns (is_reposted_old_news, extracted_event_date, reason).
    """
    ref_now = now_utc or datetime.now(timezone.utc)
    primary = cluster.primary_item
    pub_dates = [it.published_at for it in cluster.items if it.published_at]
    earliest_pub = min(pub_dates) if pub_dates else None
    latest_pub = max(pub_dates) if pub_dates else ref_now

    # 1. Check explicit event_date already attached to an item
    event_dates = [it.event_date for it in cluster.items if it.event_date]
    extracted_event_date = min(event_dates) if event_dates else earliest_pub

    # 2. Scan text for explicit historical release/event date phrases
    combined = " ".join(f"{it.title}. {it.summary} {it.content[:1200]}" for it in cluster.items)
    for match in OLD_DATE_PHRASE_RE.finditer(combined):
        date_str = match.group(1)
        try:
            parsed = date_parser.parse(date_str, default=datetime(2020, 1, 15, tzinfo=timezone.utc))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            if parsed < ref_now - timedelta(days=21):
                if extracted_event_date is None or parsed < extracted_event_date:
                    extracted_event_date = parsed
        except Exception:
            continue

    # 3. Check if arXiv ID prefix (YYMM) indicates an old paper being reposted
    for aid in cluster.arxiv_ids:
        if len(aid) >= 4 and aid[:4].isdigit():
            yr = 2000 + int(aid[:2])
            mo = int(aid[2:4])
            if 1 <= mo <= 12:
                arxiv_approx = datetime(yr, mo, 15, tzinfo=timezone.utc)
                if arxiv_approx < ref_now - timedelta(days=45):
                    if extracted_event_date is None or arxiv_approx < extracted_event_date:
                        extracted_event_date = arxiv_approx

    # 4. Evaluate staleness: event occurred > 14 days before publication without a genuine fresh update
    if extracted_event_date and (latest_pub - extracted_event_date) > timedelta(days=14):
        if not FRESH_UPDATE_RE.search(primary.title):
            reason = (
                f"Event date ({extracted_event_date.strftime('%Y-%m-%d')}) is "
                f"{(latest_pub - extracted_event_date).days} days older than repost date "
                f"({latest_pub.strftime('%Y-%m-%d')}) with no new release or material update."
            )
            return True, extracted_event_date, reason

    # Also reject items whose own event_date is > 21 days old relative to now
    if extracted_event_date and (ref_now - extracted_event_date) > timedelta(days=21):
        if not FRESH_UPDATE_RE.search(primary.title):
            reason = f"Underlying event ({extracted_event_date.strftime('%Y-%m-%d')}) is older than 21 days."
            return True, extracted_event_date, reason

    return False, extracted_event_date, ""


def extract_rigorous_benchmarks(cluster: RawCluster, primary_model_name: str) -> List[BenchmarkResult]:
    """
    Extract benchmark claims strictly from source evidence without ever inventing scores.
    Distinguishes official company claims from independent evaluations and flags missing metadata.
    """
    results: List[BenchmarkResult] = []
    seen = set()

    for item in cluster.items:
        text = f"{item.title}\n{item.summary}\n{item.content[:6000]}"
        is_independent = (
            item.source_category == SourceCategory.BENCHMARK
            or any(d in item.url.lower() for d in INDEPENDENT_EVAL_DOMAINS)
            or bool(re.search(r"\bindependent\s+(?:eval|evaluation|benchmark|testing)\b", text, re.IGNORECASE))
        )
        source_type = "independent_evaluation" if is_independent else "official_company"
        eval_date = item.published_at.strftime("%Y-%m-%d") if item.published_at else None

        # Detect model version string if present (e.g., 2026-12-01, v2.5, preview)
        ver_match = re.search(
            r"\b(v\d+(?:\.\d+)+|20\d{2}-\d{2}-\d{2}|preview-\d+|snapshot\s+[\w\-]+)\b",
            text,
            re.IGNORECASE,
        )
        model_version = ver_match.group(1) if ver_match else "Version/snapshot not explicitly specified"

        matched_names = set()
        for bm_name, pat in BENCHMARK_PATTERNS:
            if bm_name in matched_names:
                continue
            m = pat.search(text)
            if not m:
                continue
            matched_names.add(bm_name)
            val = m.group(1)
            unit = (m.group(2) or "").strip()
            score_str = f"{val}{unit}" if unit == "%" else f"{val} {unit}".strip()

            # Check local window around the match for methodology info
            start = max(0, m.start() - 120)
            end = min(len(text), m.end() + 180)
            window = text[start:end]
            meth_matches = list(dict.fromkeys(hm.group(0) for hm in METHODOLOGY_HINTS_RE.finditer(window)))
            if meth_matches:
                methodology = "; ".join(meth_matches)
            else:
                methodology = "Methodology not disclosed in source"

            completeness_issues = []
            if model_version.startswith("Version/snapshot"):
                completeness_issues.append("exact model snapshot/version omitted")
            if methodology.startswith("Methodology not disclosed"):
                completeness_issues.append("prompting/harness methodology omitted")
            if not eval_date:
                completeness_issues.append("evaluation date unspecified")
            completeness_note = (
                "Incomplete benchmark metadata (" + ", ".join(completeness_issues) + "); do not treat as apples-to-apples."
                if completeness_issues
                else "Benchmark metadata (version, date, methodology) documented in source."
            )

            key = (primary_model_name.lower(), bm_name.lower(), score_str, source_type)
            if key in seen:
                continue
            seen.add(key)

            results.append(
                BenchmarkResult(
                    model_name=primary_model_name,
                    model_version=model_version,
                    benchmark_name=bm_name,
                    score=score_str,
                    metric=unit or "score",
                    evaluation_date=eval_date,
                    methodology=methodology,
                    source_type=source_type,
                    source_name=item.source_name,
                    source_url=item.url,
                    completeness_note=completeness_note,
                    comparable_group=f"{bm_name.lower()}::{methodology.lower()}",
                )
            )
    return results


def classify_verification_and_status(
    cluster: RawCluster,
    benchmarks: List[BenchmarkResult],
) -> Tuple[StoryVerificationStatus, ConfidenceLevel, ModelStatus, str]:
    """
    Determine verification status, confidence level, model lifecycle status, and explicit uncertainty notes.
    """
    categories = {it.source_category for it in cluster.items}
    has_official = bool(categories & {SourceCategory.OFFICIAL, SourceCategory.MODEL_CATALOG, SourceCategory.GITHUB})
    has_paper = SourceCategory.RESEARCH_PAPER in categories
    has_independent_eval = any(b.source_type == "independent_evaluation" for b in benchmarks)
    distinct_sources = len({it.source_name for it in cluster.items})

    combined = " ".join(f"{it.title}. {it.summary[:500]}" for it in cluster.items)
    is_rumor = bool(RUMOR_RE.search(combined)) and not has_official
    is_upcoming = bool(UPCOMING_RE.search(combined))
    is_released = bool(RELEASED_RE.search(combined)) or SourceCategory.MODEL_CATALOG in categories
    is_announced = bool(ANNOUNCED_RE.search(combined))

    # Model status
    if is_rumor:
        model_status = ModelStatus.RUMORED
    elif has_independent_eval and not is_upcoming and not (has_official and is_released):
        model_status = ModelStatus.INDEPENDENTLY_EVALUATED
    elif is_upcoming and (has_official or distinct_sources >= 2):
        model_status = ModelStatus.CONFIRMED_UPCOMING
    elif is_released and (has_official or distinct_sources >= 2):
        model_status = ModelStatus.RELEASED
    elif is_announced and has_official:
        model_status = ModelStatus.OFFICIALLY_ANNOUNCED
    elif has_independent_eval:
        model_status = ModelStatus.INDEPENDENTLY_EVALUATED
    elif is_upcoming:
        model_status = ModelStatus.RUMORED
    else:
        model_status = ModelStatus.OFFICIALLY_ANNOUNCED if has_official else ModelStatus.RUMORED

    # Verification status & Confidence
    uncertainty_parts: List[str] = []
    if is_rumor:
        ver_status = StoryVerificationStatus.SPECULATIVE
        confidence = ConfidenceLevel.LOW
        uncertainty_parts.append("Based on unconfirmed reports or leaks without official primary confirmation.")
    elif has_official and (distinct_sources >= 2 or has_independent_eval or has_paper):
        ver_status = StoryVerificationStatus.CONFIRMED
        confidence = ConfidenceLevel.HIGH
    elif has_official or has_paper:
        ver_status = StoryVerificationStatus.CONFIRMED
        confidence = ConfidenceLevel.HIGH
        if benchmarks and not has_independent_eval:
            uncertainty_parts.append("Benchmarks are self-reported by the releasing organization; independent evaluations pending.")
    elif distinct_sources >= 2 and any(it.credibility_weight >= 0.80 for it in cluster.items):
        ver_status = StoryVerificationStatus.DEVELOPING
        confidence = ConfidenceLevel.MEDIUM
        uncertainty_parts.append("Corroborated across multiple secondary sources, but primary official documentation was not directly captured.")
    else:
        ver_status = StoryVerificationStatus.DEVELOPING if not is_rumor else StoryVerificationStatus.SPECULATIVE
        confidence = ConfidenceLevel.LOW
        uncertainty_parts.append("Single secondary or social source; treat claims as attributed to the author until independently verified.")

    if any("Incomplete benchmark metadata" in b.completeness_note for b in benchmarks):
        uncertainty_parts.append("Some benchmark entries omit exact evaluation harness or model snapshot version.")

    return ver_status, confidence, model_status, " ".join(uncertainty_parts)


def is_model_watch_relevant(cluster: RawCluster, benchmarks: List[BenchmarkResult]) -> bool:
    """Strictly determine whether a cluster belongs in Report A (Model Watch)."""
    if SourceCategory.MODEL_CATALOG in {it.source_category for it in cluster.items}:
        return True
    if benchmarks:
        return True
    combined = " ".join(f"{it.title} {it.summary[:500]}" for it in cluster.items)
    if cluster.entities and MODEL_WATCH_SIGNALS_RE.search(combined):
        return True
    if re.search(
        r"\b(new\s+(?:foundation|reasoning|frontier|open[- ]weight|multimodal|coding|video|image)\s+model|"
        r"model\s+(?:launch|release|update|deprecation|pricing)|independent\s+model\s+evaluation|"
        r"confirmed\s+upcoming\s+model)\b",
        combined,
        re.IGNORECASE,
    ):
        return True
    return False
