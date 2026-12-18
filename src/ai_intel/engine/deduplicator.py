"""Cross-source event clustering, deduplication, and material-change fingerprinting."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Set

from ai_intel.models import RawItem, SourceCategory
from ai_intel.sources.http_client import canonicalize_url

CATEGORY_PRIORITY = {
    SourceCategory.OFFICIAL: 100,
    SourceCategory.MODEL_CATALOG: 92,
    SourceCategory.RESEARCH_PAPER: 88,
    SourceCategory.BENCHMARK: 86,
    SourceCategory.GITHUB: 84,
    SourceCategory.VIDEO: 72,
    SourceCategory.TECH_JOURNALISM: 60,
    SourceCategory.X_SOCIAL: 55,
    SourceCategory.OPEN_SOCIAL: 45,
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "its", "it",
    "new", "ai", "model", "models", "release", "releases", "released", "announces",
    "announced", "introducing", "launch", "launches", "launched", "video", "report",
    "how", "why", "what", "about", "into", "over", "after", "more", "than", "now",
}

MODEL_ENTITY_RE = re.compile(
    r"\b(gpt-\d[\w.\-]*|o[134](?:-mini|-pro)?|claude\s+\d[\w.\-]*|claude\s+(?:opus|sonnet|haiku)\s*[\d.]*|"
    r"gemini\s+\d[\w.\-]*|llama\s+\d[\w.\-]*|deepseek-[a-z0-9.\-]+|qwen\s*\d[\w.\-]*|"
    r"grok[-\s]\d[\w.\-]*|mistral[\s\-][\w.\-]+|gemma\s*\d[\w.\-]*|"
    r"veo\s*\d[\w.\-]*|sora\s*\d?[\w.\-]*|genie\s*\d[\w.\-]*|lyria\s*\d[\w.\-]*|"
    r"nemotron[\s\-][\w.\-]*|phi-\d[\w.\-]*|command\s+[ar][\w.\-]*)\b",
    re.IGNORECASE,
)

ORG_PATTERNS = {
    "OpenAI": re.compile(r"\bopenai\b|\bgpt-\d|\bo[134]-|\bsora\b", re.IGNORECASE),
    "Anthropic": re.compile(r"\banthropic\b|\bclaude\b", re.IGNORECASE),
    "Google DeepMind": re.compile(r"\bdeepmind\b|\bgoogle\b|\bgemini\b|\bgemma\b|\bveo\b|\bgenie\b|\blyria\b", re.IGNORECASE),
    "Meta AI": re.compile(r"\bmeta\s*ai\b|\bmeta\b|\bllama\s*\d", re.IGNORECASE),
    "xAI": re.compile(r"\bxai\b|\bgrok\b", re.IGNORECASE),
    "DeepSeek": re.compile(r"\bdeepseek\b", re.IGNORECASE),
    "Microsoft": re.compile(r"\bmicrosoft\b|\bphi-\d", re.IGNORECASE),
    "NVIDIA": re.compile(r"\bnvidia\b|\bnemotron\b|\bblackwell\b|\brubin\b|\bcuda\b", re.IGNORECASE),
    "Alibaba Qwen": re.compile(r"\balibaba\b|\bqwen\b", re.IGNORECASE),
    "Mistral AI": re.compile(r"\bmistral\b|\bpixtral\b|\bcodestral\b", re.IGNORECASE),
    "Hugging Face": re.compile(r"\bhugging\s*face\b|\bhuggingface\b", re.IGNORECASE),
}

ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})\b")


@dataclass
class RawCluster:
    items: List[RawItem] = field(default_factory=list)
    entities: Set[str] = field(default_factory=set)
    organizations: Set[str] = field(default_factory=set)
    canonical_urls: Set[str] = field(default_factory=set)
    arxiv_ids: Set[str] = field(default_factory=set)
    tokens: Set[str] = field(default_factory=set)

    @property
    def primary_item(self) -> RawItem:
        return max(
            self.items,
            key=lambda it: (
                CATEGORY_PRIORITY.get(it.source_category, 50),
                it.credibility_weight,
                len(it.content),
            ),
        )


def extract_entities(text: str) -> Set[str]:
    found = set()
    for m in MODEL_ENTITY_RE.finditer(text or ""):
        norm = re.sub(r"\s+", " ", m.group(0).strip().lower())
        found.add(norm)
    return found


def extract_organizations(text: str) -> Set[str]:
    orgs = set()
    for org, pat in ORG_PATTERNS.items():
        if pat.search(text or ""):
            orgs.add(org)
    return orgs


def tokenize_title(title: str) -> Set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9.\-]{1,}", (title or "").lower())
    return {w for w in words if w not in STOPWORDS and len(w) >= 2}


def _extract_arxiv_ids(item: RawItem) -> Set[str]:
    ids = set()
    if item.metadata.get("arxiv_id"):
        ids.add(str(item.metadata["arxiv_id"]))
    for s in [item.url, item.title, *item.outbound_links]:
        for m in ARXIV_ID_RE.findall(s or ""):
            ids.add(m)
    return ids


def cluster_raw_items(items: List[RawItem]) -> List[RawCluster]:
    """
    Merge coverage of the same underlying event across official blogs, X, YouTube,
    arXiv, GitHub, and tech journalism into unified clusters.
    """
    # Sort so primary sources seed clusters first
    ordered = sorted(
        items,
        key=lambda it: (
            -CATEGORY_PRIORITY.get(it.source_category, 50),
            -it.credibility_weight,
        ),
    )

    clusters: List[RawCluster] = []

    for item in ordered:
        text_probe = f"{item.title} {item.summary[:400]}"
        item_entities = extract_entities(text_probe)
        item_orgs = extract_organizations(text_probe)
        if item.metadata.get("org"):
            item_orgs.add(str(item.metadata["org"]))
        item_tokens = tokenize_title(item.title)
        item_urls = {item.canonical_url} | {canonicalize_url(u) for u in item.outbound_links if u}
        item_urls.discard("")
        item_arxiv = _extract_arxiv_ids(item)

        matched_cluster = None
        best_sim = 0.0

        for cl in clusters:
            # 1. Exact canonical URL or outbound primary-source link overlap
            if item_urls & cl.canonical_urls:
                matched_cluster = cl
                best_sim = 1.0
                break
            # 2. Shared arXiv paper ID
            if item_arxiv and (item_arxiv & cl.arxiv_ids):
                matched_cluster = cl
                best_sim = 1.0
                break
            # 3. Title token Jaccard similarity
            union = item_tokens | cl.tokens
            jaccard = len(item_tokens & cl.tokens) / len(union) if union else 0.0
            # 4. Shared specific model entity + overlapping topic tokens or org
            shared_entities = item_entities & cl.entities
            shared_orgs = item_orgs & cl.organizations

            is_same_model_event = bool(shared_entities) and (
                jaccard >= 0.20
                or bool(shared_orgs and len(item_tokens & cl.tokens) >= 1)
                or len(shared_entities) >= 1 and any(
                    k in (item.title + " " + cl.primary_item.title).lower()
                    for k in ("launch", "release", "announc", "benchmark", "eval", "pricing", "preview", "upcoming")
                )
            )
            if jaccard >= 0.42 or is_same_model_event:
                score = jaccard + (0.35 if shared_entities else 0.0)
                if score > best_sim:
                    best_sim = score
                    matched_cluster = cl

        if matched_cluster is not None:
            matched_cluster.items.append(item)
            matched_cluster.entities |= item_entities
            matched_cluster.organizations |= item_orgs
            matched_cluster.canonical_urls |= item_urls
            matched_cluster.arxiv_ids |= item_arxiv
            matched_cluster.tokens |= item_tokens
        else:
            clusters.append(
                RawCluster(
                    items=[item],
                    entities=item_entities,
                    organizations=item_orgs,
                    canonical_urls=item_urls,
                    arxiv_ids=item_arxiv,
                    tokens=item_tokens,
                )
            )

    return clusters


def compute_story_fingerprint(primary_url: str, entities: List[str], headline: str, arxiv_ids: Set[str]) -> str:
    """Stable identifier for an underlying AI story across runs."""
    h = hashlib.sha256()
    if arxiv_ids:
        h.update(f"arxiv:{sorted(arxiv_ids)[0]}".encode("utf-8"))
    elif entities:
        # Combine sorted model entities + top non-stopword stem tokens
        top_tokens = sorted(tokenize_title(headline))[:5]
        h.update(("ent:" + "|".join(sorted(entities)[:3]) + "::" + "|".join(top_tokens)).encode("utf-8"))
    else:
        canon = canonicalize_url(primary_url)
        top_tokens = sorted(tokenize_title(headline))[:6]
        h.update((canon + "::" + "|".join(top_tokens)).encode("utf-8"))
    return h.hexdigest()[:24]


def compute_material_update_hash(
    status: str,
    benchmark_signatures: List[str],
    pricing_or_access: str,
    technical_summary: str,
) -> str:
    """
    Hash representing materially important facts of a story.
    If a previously reported story only gets re-tweeted or re-summarized without changing
    status, benchmarks, pricing, or access, this hash stays identical so we avoid duplicate noise.
    """
    h = hashlib.sha256()
    h.update(status.strip().lower().encode("utf-8"))
    h.update(b"|")
    h.update("|".join(sorted(b.strip().lower() for b in benchmark_signatures)).encode("utf-8"))
    h.update(b"|")
    h.update(pricing_or_access.strip().lower()[:160].encode("utf-8"))
    h.update(b"|")
    h.update(technical_summary.strip().lower()[:200].encode("utf-8"))
    return h.hexdigest()[:20]
