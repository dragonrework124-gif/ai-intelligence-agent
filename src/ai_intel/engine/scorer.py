"""Transparent multi-factor relevance scoring engine."""

from __future__ import annotations

import re
from typing import List

from ai_intel.engine.deduplicator import RawCluster
from ai_intel.models import BenchmarkResult, ConfidenceLevel, ScoreBreakdown, SourceCategory

TECHNICAL_BREAKTHROUGH_RE = re.compile(
    r"\b(architecture|reasoning|breakthrough|state[- ]of[- ]the[- ]art|sota|benchmark|eval|"
    r"open[- ]weights|quantization|fp4|fp8|context\s+window|test[- ]time\s+compute|"
    r"reinforcement\s+learning|agentic|tool\s+use|computer\s+use|world\s+model|"
    r"robotics|chip|tpu|gpu|blackwell|inference\s+speed|pricing|api\s+access)\b",
    re.IGNORECASE,
)

INDUSTRY_IMPACT_RE = re.compile(
    r"\b(openai|anthropic|deepmind|google|meta|xai|deepseek|microsoft|nvidia|alibaba|qwen|"
    r"mistral|acquisition|billion|regulation|eu\s+ai\s+act|security|vulnerability|"
    r"partnership|datacenter|open[- ]source|standard|mcp)\b",
    re.IGNORECASE,
)

PRACTICAL_RE = re.compile(
    r"\b(available|api|sdk|python|github|weights|pricing|per\s+1m\s+tokens|latency|throughput|"
    r"download|self[- ]host|local|open\s+license|apache\s+2\.0|mit\s+license|cli|changelog)\b",
    re.IGNORECASE,
)

FLUFF_RE = re.compile(
    r"\b(top\s+\d+\s+prompts|you\s+won't\s+believe|mind[- ]blown|shocking|sponsored|"
    r"webinar\s+registration|newsletter\s+issue|podcast\s+episode\s+#\d+\s+recap)\b",
    re.IGNORECASE,
)


def score_story_cluster(
    cluster: RawCluster,
    benchmarks: List[BenchmarkResult],
    confidence: ConfidenceLevel,
    is_model_watch: bool,
    is_reposted_old_news: bool,
    already_known_without_update: bool = False,
) -> ScoreBreakdown:
    """
    Score a story cluster on a 0-100 scale across six explicit intelligence dimensions.
    """
    primary = cluster.primary_item
    combined = " ".join(f"{it.title} {it.summary[:500]}" for it in cluster.items)

    # 1. Technical importance (0-25)
    tech_hits = len(TECHNICAL_BREAKTHROUGH_RE.findall(combined))
    technical_importance = min(25.0, 6.0 + tech_hits * 3.0 + (6.0 if benchmarks else 0.0))

    # 2. Novelty (0-20)
    novelty = 16.0 if not already_known_without_update else 4.0
    if any(it.metadata.get("is_model_catalog_launch") or it.metadata.get("is_open_weights") for it in cluster.items):
        novelty = min(20.0, novelty + 4.0)
    if any(it.source_category == SourceCategory.RESEARCH_PAPER for it in cluster.items):
        novelty = min(20.0, novelty + 2.0)

    # 3. Source credibility (0-20)
    max_cred = max(it.credibility_weight for it in cluster.items)
    corroboration_bonus = min(4.0, (len({it.source_name for it in cluster.items}) - 1) * 2.0)
    source_credibility = min(20.0, max_cred * 17.0 + corroboration_bonus)

    # 4. Industry impact (0-15)
    impact_hits = len(INDUSTRY_IMPACT_RE.findall(combined))
    org_bonus = min(6.0, len(cluster.organizations) * 3.0)
    industry_impact = min(15.0, 3.0 + impact_hits * 2.0 + org_bonus)

    # 5. Practical implications (0-10)
    prac_hits = len(PRACTICAL_RE.findall(combined))
    practical_implications = min(10.0, 2.0 + prac_hits * 2.0)

    # 6. AI & Model relevance (0-10)
    ai_relevance = 10.0 if is_model_watch else (8.0 if cluster.entities or cluster.organizations else 6.0)

    # Penalties
    penalties = 0.0
    if is_reposted_old_news:
        penalties += 50.0
    if already_known_without_update:
        penalties += 35.0
    if confidence == ConfidenceLevel.LOW:
        penalties += 12.0
    if FLUFF_RE.search(primary.title):
        penalties += 18.0
    if primary.source_category == SourceCategory.VIDEO and primary.metadata.get("transcript_status") == "unavailable":
        penalties += 14.0

    raw_total = (
        technical_importance
        + novelty
        + source_credibility
        + industry_impact
        + practical_implications
        + ai_relevance
        - penalties
    )
    total = round(max(0.0, min(100.0, raw_total)), 1)

    return ScoreBreakdown(
        technical_importance=round(technical_importance, 1),
        novelty=round(novelty, 1),
        source_credibility=round(source_credibility, 1),
        industry_impact=round(industry_impact, 1),
        practical_implications=round(practical_implications, 1),
        ai_relevance=round(ai_relevance, 1),
        penalties=round(penalties, 1),
        total=total,
    )
