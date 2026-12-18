"""Core Pydantic domain models for the AI Intelligence Agent."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SourceCategory(str, Enum):
    OFFICIAL = "official"
    MODEL_CATALOG = "model_catalog"
    RESEARCH_PAPER = "research_paper"
    GITHUB = "github"
    TECH_JOURNALISM = "tech_journalism"
    X_SOCIAL = "x_social"
    OPEN_SOCIAL = "open_social"
    VIDEO = "video"
    BENCHMARK = "benchmark"


class ConfidenceLevel(str, Enum):
    HIGH = "High confidence"
    MEDIUM = "Medium confidence"
    LOW = "Low confidence"


class ModelStatus(str, Enum):
    RELEASED = "Released"
    OFFICIALLY_ANNOUNCED = "Officially announced"
    CONFIRMED_UPCOMING = "Confirmed upcoming"
    RUMORED = "Rumored"
    INDEPENDENTLY_EVALUATED = "Independently evaluated"


class StoryVerificationStatus(str, Enum):
    CONFIRMED = "Confirmed"
    DEVELOPING = "Developing"
    SPECULATIVE = "Speculative"


class ReportType(str, Enum):
    MODEL_WATCH = "model_watch"
    BRIEFING = "briefing"


class SourceRecord(BaseModel):
    id: Optional[int] = None
    name: str
    url: str
    category: SourceCategory
    source_type: str  # rss, atom, github_release, arxiv, hf_api, openrouter_api, x_account, youtube_channel, bsky
    credibility_weight: float = Field(default=0.8, ge=0.0, le=1.0)
    enabled: bool = True
    auto_discovered: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)
    etag: Optional[str] = None
    last_modified: Optional[str] = None
    last_fetched_at: Optional[datetime] = None
    last_success_at: Optional[datetime] = None
    consecutive_failures: int = 0
    last_error: Optional[str] = None


class RawItem(BaseModel):
    id: Optional[int] = None
    external_id: str
    source_name: str
    source_category: SourceCategory
    title: str
    url: str
    canonical_url: str
    published_at: Optional[datetime] = None
    event_date: Optional[datetime] = None
    author: Optional[str] = None
    content: str = ""
    summary: str = ""
    outbound_links: List[str] = Field(default_factory=list)
    content_hash: str = ""
    credibility_weight: float = 0.75
    metadata: Dict[str, Any] = Field(default_factory=dict)
    discovered_at: Optional[datetime] = None


class BenchmarkResult(BaseModel):
    id: Optional[int] = None
    story_id: Optional[int] = None
    model_name: str
    model_version: str = "Unspecified version"
    benchmark_name: str
    score: str
    metric: str = ""
    evaluation_date: Optional[str] = None
    methodology: str = "Not disclosed in source"
    source_type: str = "official_company"  # official_company | independent_evaluation
    source_name: str = ""
    source_url: str = ""
    completeness_note: str = ""
    comparable_group: str = ""


class ModelWatchDiscovery(BaseModel):
    id: Optional[int] = None
    story_id: Optional[int] = None
    model_name: str
    organization: str
    announcement_date: Optional[str] = None
    release_date: Optional[str] = None
    status: ModelStatus = ModelStatus.RELEASED
    capabilities: List[str] = Field(default_factory=list)
    benchmarks: List[BenchmarkResult] = Field(default_factory=list)
    comparisons: str = "No directly comparable same-methodology benchmarks available yet."
    availability_access: str = "Details not yet disclosed."
    pricing_context_changes: str = ""
    why_it_matters: str = ""
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    uncertainty_notes: str = ""
    source_links: List[Dict[str, str]] = Field(default_factory=list)
    relevance_score: float = 0.0
    is_material_update: bool = False


class XPostIntelligence(BaseModel):
    id: Optional[int] = None
    post_id: str
    author_name: str
    author_handle: str
    published_at: Optional[datetime] = None
    url: str
    main_claim: str
    technical_details: str = ""
    engagement: Dict[str, int] = Field(default_factory=dict)
    links_to_primary_source: bool = False
    primary_source_url: Optional[str] = None
    verification_status: str = "Attributed to author — awaiting independent confirmation"
    confidence: ConfidenceLevel = ConfidenceLevel.LOW
    source_method: str = "x_api_v2"  # x_api_v2 | oembed_enrichment | open_social_bsky


class VideoIntelligenceRecord(BaseModel):
    id: Optional[int] = None
    video_id: str
    platform: str = "youtube"
    title: str
    channel: str
    published_at: Optional[datetime] = None
    url: str
    duration_seconds: Optional[int] = None
    transcript_status: str = "unavailable"  # available | gemini_multimodal | unavailable
    transcript_excerpt: str = ""
    stated_in_video: List[str] = Field(default_factory=list)
    visible_in_demo: List[str] = Field(default_factory=list)
    agent_interpretation: str = ""
    claims_needing_verification: List[str] = Field(default_factory=list)
    models_mentioned: List[str] = Field(default_factory=list)
    benchmarks_mentioned: List[str] = Field(default_factory=list)
    novelty_vs_existing: str = ""
    why_it_matters: str = ""
    technical_signal_score: float = 0.0
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM


class ScoreBreakdown(BaseModel):
    technical_importance: float = 0.0
    novelty: float = 0.0
    source_credibility: float = 0.0
    industry_impact: float = 0.0
    practical_implications: float = 0.0
    ai_relevance: float = 0.0
    penalties: float = 0.0
    total: float = 0.0


class StoryCluster(BaseModel):
    id: Optional[int] = None
    fingerprint: str
    headline: str
    category: str = "ecosystem"  # model | benchmark | research | agent | product | hardware | policy | open_source | video | x_signal | ecosystem
    is_model_watch: bool = False
    published_at: Optional[datetime] = None
    event_date: Optional[datetime] = None
    is_reposted_old_news: bool = False
    old_news_reason: str = ""
    primary_source_name: str = ""
    primary_source_url: str = ""
    supporting_sources: List[Dict[str, str]] = Field(default_factory=list)
    entities: List[str] = Field(default_factory=list)
    organizations: List[str] = Field(default_factory=list)
    what_happened: str = ""
    why_it_matters: str = ""
    industry_consequences: str = ""
    technical_details: str = ""
    verification_status: StoryVerificationStatus = StoryVerificationStatus.DEVELOPING
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    uncertainty_notes: str = ""
    score_breakdown: ScoreBreakdown = Field(default_factory=ScoreBreakdown)
    relevance_score: float = 0.0
    model_discovery: Optional[ModelWatchDiscovery] = None
    benchmarks: List[BenchmarkResult] = Field(default_factory=list)
    material_update_hash: str = ""
    raw_item_ids: List[int] = Field(default_factory=list)


class GeneratedReport(BaseModel):
    id: Optional[int] = None
    report_type: ReportType
    report_date_local: str  # YYYY-MM-DD in Europe/Lisbon
    subject: str
    html_body: str
    text_body: str
    item_count: int = 0
    is_empty_report: bool = False
    story_ids: List[int] = Field(default_factory=list)
    generated_at: Optional[datetime] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DeliveryResult(BaseModel):
    id: Optional[int] = None
    report_id: Optional[int] = None
    recipient: str
    channel: str = "gmail_api"
    status: str  # sent | failed | dry_run | awaiting_authorization | skipped_duplicate
    gmail_message_id: Optional[str] = None
    error_message: Optional[str] = None
    idempotency_key: str = ""
    attempt_count: int = 1
    delivered_at: Optional[datetime] = None
