"""Lightweight, zero-key Portuguese (pt-BR) translation helpers for report rendering."""

from __future__ import annotations

import re
from typing import Dict

import httpx

_PORTUGUESE_STOPWORDS = re.compile(
    r"\b(que|para|com|não|uma|como|mais|dos|das|por|sobre|pela|pelo|está|foram|será|pode|"
    r"entre|após|também|nos|nas|isso|essa|esse|ao|aos|à|às|em|de|do|da|os|as|um)\b",
    re.IGNORECASE,
)
_ENGLISH_STOPWORDS = re.compile(
    r"\b(the|and|for|with|that|this|from|are|was|were|have|has|will|can|into|which|their|"
    r"however|while|study|paper|method|methods|using|based|new|model|models|training|results)\b",
    re.IGNORECASE,
)

STATUS_PT: Dict[str, str] = {
    "confirmed": "Confirmado",
    "developing": "Em desenvolvimento",
    "speculative": "Especulativo",
    "released": "Lançado",
    "officially announced": "Anunciado oficialmente",
    "confirmed upcoming": "Confirmado (em breve)",
    "rumored": "Rumor",
    "independently evaluated": "Avaliado independentemente",
    "high confidence": "Alta confiança",
    "medium confidence": "Confiança média",
    "low confidence": "Baixa confiança",
}

CATEGORY_PT: Dict[str, str] = {
    "model": "MODELO",
    "benchmark": "BENCHMARK",
    "research": "PESQUISA",
    "agent": "AGENTES",
    "product": "PRODUTO",
    "hardware": "CHIPS / INFRA",
    "robotics": "ROBÓTICA",
    "policy": "REGULAÇÃO / SEGURANÇA",
    "open_source": "OPEN SOURCE",
    "industry": "INDÚSTRIA",
    "video": "VÍDEO",
    "x_signal": "SINAL DO X",
    "ecosystem": "ECOSSISTEMA",
}

MONTHS_PT: Dict[int, str] = {
    1: "janeiro", 2: "fevereiro", 3: "março", 4: "abril",
    5: "maio", 6: "junho", 7: "julho", 8: "agosto",
    9: "setembro", 10: "outubro", 11: "novembro", 12: "dezembro",
}

_CACHE: Dict[str, str] = {}


def translate_label_pt(label: str) -> str:
    if not label:
        return label
    return STATUS_PT.get(label.strip().lower(), label)


def translate_category_pt(cat: str) -> str:
    if not cat:
        return "ECOSSISTEMA"
    key = cat.strip().lower()
    return CATEGORY_PT.get(key, key.replace("_", " ").upper())


def format_date_pt(day: int, month: int, year: int) -> str:
    return f"{day} de {MONTHS_PT.get(month, str(month))} de {year}"


def looks_english(text: str) -> bool:
    """Heuristic check: returns True when text looks predominantly English."""
    if not text or len(text.strip()) < 12:
        return False
    en_hits = len(_ENGLISH_STOPWORDS.findall(text))
    pt_hits = len(_PORTUGUESE_STOPWORDS.findall(text))
    return en_hits >= 2 and en_hits > pt_hits


def translate_to_pt_br(text: str, timeout: float = 6.0) -> str:
    """
    Translate English report copy to Brazilian Portuguese using the zero-key
    public Google Translate endpoint. Fails gracefully by returning original text.
    Never called during unit tests when network is unavailable.
    """
    cleaned = (text or "").strip()
    if not cleaned or not looks_english(cleaned):
        return text
    if cleaned in _CACHE:
        return _CACHE[cleaned]
    # Keep payload concise and fast
    sample = cleaned[:1800]
    try:
        resp = httpx.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": "pt-BR", "dt": "t", "q": sample},
            timeout=timeout,
            headers={"User-Agent": "AIIntelligenceAgent/1.0"},
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and data and isinstance(data[0], list):
                translated = "".join(part[0] for part in data[0] if part and isinstance(part[0], str)).strip()
                if translated:
                    _CACHE[cleaned] = translated
                    return translated
    except Exception:
        pass
    return text
