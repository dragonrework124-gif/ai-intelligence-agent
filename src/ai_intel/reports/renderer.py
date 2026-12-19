"""HTML and plain-text email renderers for Model Watch and AI Intelligence Briefing."""

from __future__ import annotations

import html
from typing import Any, Dict, List

from ai_intel.reports.translator import translate_category_pt, translate_label_pt


EMPTY_MODEL_WATCH_TEXT = "Nada de interessante agora."


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _badge_style(label: str) -> str:
    low = (label or "").lower()
    if any(k in low for k in ("high", "released", "confirmed", "independent")):
        return "background:#e6f4ea;color:#137333;border:1px solid #ceead6;"
    if any(k in low for k in ("medium", "announced", "upcoming", "developing", "official")):
        return "background:#e8f0fe;color:#1967d2;border:1px solid #d2e3fc;"
    return "background:#fef7e0;color:#b06000;border:1px solid #feefc3;"


def render_model_watch_empty() -> tuple[str, str]:
    """
    Exact empty-report behavior required by specification:
    Must contain strictly 'Nada de interessante agora.' with no invented filler.
    """
    text_body = EMPTY_MODEL_WATCH_TEXT
    html_body = (
        "<!DOCTYPE html><html lang='pt'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'></head>"
        "<body style='margin:0;padding:24px;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;"
        "background:#ffffff;color:#111827;font-size:15px;line-height:1.5;'>"
        f"<p style='margin:0;'>{EMPTY_MODEL_WATCH_TEXT}</p>"
        "</body></html>"
    )
    return html_body, text_body


def render_model_watch_report(
    date_display: str,
    tz_label: str,
    discoveries: List[Dict[str, Any]],
) -> tuple[str, str]:
    """Render Report A — MODEL WATCH (07:00 Europe/Lisbon) in responsive HTML + plain text."""
    if not discoveries:
        return render_model_watch_empty()

    # Plain-text version
    text_lines = [
        f"AI MODEL WATCH — {date_display} (07:00 {tz_label})",
        "=" * 64,
        f"{len(discoveries)} atualização(ões) verificada(s) de modelos de IA.",
        "",
    ]
    for idx, d in enumerate(discoveries, start=1):
        text_lines.append(f"{idx}. {d['model_name']} — {d['organization']}")
        text_lines.append(f"   Status: {d['status']} | Confiança: {d['confidence']} | Relevância: {d['relevance_score']}/100")
        text_lines.append(f"   Data do anúncio/publicação: {d.get('announcement_date') or 'Não divulgada'}")
        if d.get("release_date"):
            text_lines.append(f"   Data de lançamento: {d['release_date']}")
        if d.get("capabilities"):
            text_lines.append(f"   Principais capacidades: {', '.join(d['capabilities'])}")
        if d.get("pricing_context_changes"):
            text_lines.append(f"   Preços e contexto: {d['pricing_context_changes']}")
        text_lines.append(f"   Disponibilidade e acesso: {d.get('availability_access') or 'Não divulgado'}")
        if d.get("benchmarks"):
            text_lines.append("   Benchmarks:")
            for bm in d["benchmarks"]:
                src_tag = "Independente" if bm.get("source_type") == "independent_evaluation" else "Oficial da Empresa"
                text_lines.append(
                    f"     - {bm['benchmark_name']}: {bm['score']} [{src_tag} | versão: {bm.get('model_version')} | "
                    f"data: {bm.get('evaluation_date') or 'N/A'} | metodologia: {bm.get('methodology')}]"
                )
                if bm.get("completeness_note"):
                    text_lines.append(f"       Obs: {bm['completeness_note']}")
        text_lines.append(f"   Comparações: {d.get('comparisons') or 'Sem comparação equivalente na mesma metodologia.'}")
        text_lines.append(f"   Por que importa: {d.get('why_it_matters')}")
        if d.get("uncertainty_notes"):
            text_lines.append(f"   Verificação / Limitações: {d['uncertainty_notes']}")
        text_lines.append("   Fontes originais:")
        for s in d.get("source_links") or []:
            text_lines.append(f"     - {s.get('name', 'Fonte')}: {s.get('url')}")
        text_lines.append("")
    text_body = "\n".join(text_lines).strip()

    # Responsive HTML version
    cards_html: List[str] = []
    for idx, d in enumerate(discoveries, start=1):
        caps_html = "".join(
            f"<li style='margin:3px 0;color:#374151;'>{_esc(c)}</li>"
            for c in (d.get("capabilities") or [])
        )
        bm_html = ""
        if d.get("benchmarks"):
            rows = []
            for bm in d["benchmarks"]:
                is_ind = bm.get("source_type") == "independent_evaluation"
                stype_label = "Independent Eval" if is_ind else "Official Company"
                rows.append(
                    "<tr>"
                    f"<td style='padding:8px;border-bottom:1px solid #e5e7eb;font-weight:600;'>{_esc(bm['benchmark_name'])}</td>"
                    f"<td style='padding:8px;border-bottom:1px solid #e5e7eb;font-weight:700;color:#111827;'>{_esc(bm['score'])}</td>"
                    f"<td style='padding:8px;border-bottom:1px solid #e5e7eb;font-size:12px;'>{_esc(bm.get('model_version'))}</td>"
                    f"<td style='padding:8px;border-bottom:1px solid #e5e7eb;font-size:12px;'><span style='padding:2px 6px;border-radius:4px;{_badge_style(stype_label)}'>{stype_label}</span></td>"
                    f"<td style='padding:8px;border-bottom:1px solid #e5e7eb;font-size:12px;color:#4b5563;'>{_esc(bm.get('methodology'))}</td>"
                    "</tr>"
                )
            notes = "; ".join(dict.fromkeys(bm.get("completeness_note", "") for bm in d["benchmarks"] if bm.get("completeness_note")))
            bm_html = (
                "<div style='margin:14px 0;'>"
                "<div style='font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:#6b7280;margin-bottom:6px;'>Evidências de Benchmark</div>"
                "<table role='presentation' width='100%' cellpadding='0' cellspacing='0' style='border-collapse:collapse;font-size:13px;border:1px solid #e5e7eb;'>"
                "<thead><tr style='background:#f9fafb;text-align:left;'>"
                "<th style='padding:8px;border-bottom:1px solid #e5e7eb;'>Benchmark</th>"
                "<th style='padding:8px;border-bottom:1px solid #e5e7eb;'>Nota</th>"
                "<th style='padding:8px;border-bottom:1px solid #e5e7eb;'>Versão</th>"
                "<th style='padding:8px;border-bottom:1px solid #e5e7eb;'>Tipo de Fonte</th>"
                "<th style='padding:8px;border-bottom:1px solid #e5e7eb;'>Metodologia</th>"
                "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
                + (f"<div style='font-size:12px;color:#6b7280;margin-top:6px;'>{_esc(notes)}</div>" if notes else "")
                + "</div>"
            )

        links_html = " &middot; ".join(
            f"<a href='{_esc(s.get('url'))}' style='color:#1d4ed8;text-decoration:underline;'>{_esc(s.get('name') or 'Fonte original')}</a>"
            for s in (d.get("source_links") or [])
        )
        release_line = f" &middot; <strong>Lançamento:</strong> {_esc(d['release_date'])}" if d.get("release_date") else ""
        pricing_block = (
            f"<p style='margin:8px 0;font-size:14px;'><strong>Preços e Janela de Contexto:</strong> {_esc(d['pricing_context_changes'])}</p>"
            if d.get("pricing_context_changes")
            else ""
        )
        uncertainty_block = (
            f"<div style='margin-top:10px;padding:10px 12px;background:#fffbeb;border-left:3px solid #d97706;font-size:13px;color:#78350f;'>"
            f"<strong>Verificação e Limitações:</strong> {_esc(d['uncertainty_notes'])}</div>"
            if d.get("uncertainty_notes")
            else ""
        )

        cards_html.append(
            "<div style='border:1px solid #e5e7eb;border-radius:10px;padding:20px;margin-bottom:18px;background:#ffffff;'>"
            f"<div style='font-size:12px;color:#6b7280;margin-bottom:6px;'>MODELO #{idx} &middot; {_esc(d['organization'])}</div>"
            f"<h2 style='margin:0 0 10px 0;font-size:19px;line-height:1.3;color:#111827;'>{_esc(d['model_name'])}</h2>"
            "<div style='margin-bottom:12px;'>"
            f"<span style='display:inline-block;padding:3px 9px;border-radius:999px;font-size:12px;font-weight:600;margin-right:6px;{_badge_style(d['status'])}'>{_esc(translate_label_pt(d['status']))}</span>"
            f"<span style='display:inline-block;padding:3px 9px;border-radius:999px;font-size:12px;font-weight:600;margin-right:6px;{_badge_style(d['confidence'])}'>{_esc(translate_label_pt(d['confidence']))}</span>"
            f"<span style='display:inline-block;padding:3px 9px;border-radius:999px;font-size:12px;font-weight:600;background:#f3f4f6;color:#374151;'>Nota {d['relevance_score']}/100</span>"
            "</div>"
            f"<p style='margin:6px 0;font-size:13px;color:#4b5563;'><strong>Anunciado/Publicado:</strong> {_esc(d.get('announcement_date') or 'Não divulgado')}{release_line}</p>"
            f"<p style='margin:10px 0;font-size:14px;line-height:1.6;color:#1f2937;'><strong>Por que importa:</strong> {_esc(d.get('why_it_matters'))}</p>"
            + (f"<div style='margin:10px 0;'><strong style='font-size:14px;'>Principais capacidades:</strong><ul style='margin:6px 0 0 18px;padding:0;font-size:14px;'>{caps_html}</ul></div>" if caps_html else "")
            + bm_html
            + f"<p style='margin:8px 0;font-size:14px;color:#374151;'><strong>Comparações:</strong> {_esc(d.get('comparisons'))}</p>"
            + pricing_block
            + f"<p style='margin:8px 0;font-size:14px;color:#374151;'><strong>Disponibilidade e Acesso:</strong> {_esc(d.get('availability_access'))}</p>"
            + uncertainty_block
            + f"<div style='margin-top:14px;padding-top:10px;border-top:1px solid #f3f4f6;font-size:13px;'><strong>Fontes:</strong> {links_html}</div>"
            + "</div>"
        )

    html_body = _wrap_email_shell(
        kicker="RELATÓRIO A — MODEL WATCH",
        title=f"AI Model Watch — {date_display}",
        subtitle=f"07:00 {tz_label} &middot; {len(discoveries)} atualização(ões) verificada(s) de modelos",
        body_html="".join(cards_html),
        footer_note="Relatório autônomo de inteligência. Benchmarks oficiais de empresas são separados de avaliações independentes.",
    )
    return html_body, text_body


def render_briefing_report(
    date_display: str,
    tz_label: str,
    stories: List[Dict[str, Any]],
) -> tuple[str, str]:
    """Render Report B — AI INTELLIGENCE BRIEFING (10:00 Europe/Lisbon) in HTML + plain text."""
    if not stories:
        text_body = (
            f"AI INTELLIGENCE BRIEFING — {date_display} (10:00 {tz_label})\n"
            "No newly verified high-signal AI ecosystem developments met the quality threshold today."
        )
        html_body = _wrap_email_shell(
            kicker="REPORT B — AI INTELLIGENCE BRIEFING",
            title=f"AI Intelligence Briefing — {date_display}",
            subtitle=f"10:00 {tz_label} &middot; Quiet day",
            body_html=(
                "<div style='border:1px solid #e5e7eb;border-radius:10px;padding:20px;background:#ffffff;'>"
                "<p style='margin:0;font-size:15px;color:#374151;'>No newly verified high-signal AI ecosystem developments met the quality threshold today. No filler stories were generated.</p>"
                "</div>"
            ),
            footer_note="Prioritizing signal quality over volume.",
        )
        return html_body, text_body

    # Plain-text version
    text_lines = [
        f"AI INTELLIGENCE BRIEFING — {date_display} (10:00 {tz_label})",
        "=" * 64,
        f"{len(stories)} high-signal AI ecosystem development(s).",
        "",
    ]
    for idx, st in enumerate(stories, start=1):
        text_lines.append(f"{idx}. [{st['category'].upper()}] {st['headline']}")
        text_lines.append(
            f"   Date: {st.get('published_date') or 'N/A'} | Status: {st['verification_status']} | "
            f"Confidence: {st['confidence']} | Score: {st['relevance_score']}/100"
        )
        text_lines.append(f"   Primary Source: {st['primary_source_name']} ({st['primary_source_url']})")
        text_lines.append(f"   What Happened: {st['what_happened']}")
        text_lines.append(f"   Why It Matters: {st['why_it_matters']}")
        text_lines.append(f"   Industry Consequences: {st['industry_consequences']}")
        text_lines.append(f"   Technical Details: {st['technical_details']}")
        if st.get("uncertainty_notes"):
            text_lines.append(f"   Verification Notes: {st['uncertainty_notes']}")
        if len(st.get("supporting_sources") or []) > 1:
            text_lines.append("   Additional Corroborating Sources:")
            for s in st["supporting_sources"][1:5]:
                text_lines.append(f"     - {s.get('name')}: {s.get('url')}")
        text_lines.append("")
    text_body = "\n".join(text_lines).strip()

    # HTML version
    cards_html: List[str] = []
    for idx, st in enumerate(stories, start=1):
        sources_html = " &middot; ".join(
            f"<a href='{_esc(s.get('url'))}' style='color:#1d4ed8;text-decoration:underline;'>{_esc(s.get('name'))}</a>"
            for s in (st.get("supporting_sources") or [{"name": st["primary_source_name"], "url": st["primary_source_url"]}])
        )
        unc_html = (
            f"<p style='margin:10px 0 0 0;padding:8px 10px;background:#fffbeb;border-left:3px solid #d97706;font-size:12.5px;color:#78350f;'>"
            f"<strong>Verification Note:</strong> {_esc(st['uncertainty_notes'])}</p>"
            if st.get("uncertainty_notes")
            else ""
        )
        cards_html.append(
            "<div style='border:1px solid #e5e7eb;border-radius:10px;padding:20px;margin-bottom:16px;background:#ffffff;'>"
            f"<div style='font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:#6b7280;margin-bottom:6px;'>"
            f"NOTÍCIA {idx} &middot; {_esc(translate_category_pt(st['category']))} &middot; {_esc(st.get('published_date') or 'Recente')}</div>"
            f"<h2 style='margin:0 0 10px 0;font-size:18px;line-height:1.35;color:#111827;'>"
            f"<a href='{_esc(st['primary_source_url'])}' style='color:#111827;text-decoration:none;'>{_esc(st['headline'])}</a></h2>"
            "<div style='margin-bottom:12px;'>"
            f"<span style='display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;margin-right:6px;{_badge_style(st['verification_status'])}'>{_esc(translate_label_pt(st['verification_status']))}</span>"
            f"<span style='display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;margin-right:6px;{_badge_style(st['confidence'])}'>{_esc(translate_label_pt(st['confidence']))}</span>"
            f"<span style='display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;background:#f3f4f6;color:#374151;'>Relevância {st['relevance_score']}/100</span>"
            "</div>"
            f"<p style='margin:8px 0;font-size:14px;line-height:1.6;color:#1f2937;'><strong>O que aconteceu:</strong> {_esc(st['what_happened'])}</p>"
            f"<p style='margin:8px 0;font-size:14px;line-height:1.6;color:#1f2937;'><strong>Por que importa:</strong> {_esc(st['why_it_matters'])}</p>"
            f"<p style='margin:8px 0;font-size:14px;line-height:1.6;color:#374151;'><strong>Consequências para a indústria:</strong> {_esc(st['industry_consequences'])}</p>"
            f"<p style='margin:8px 0;font-size:13.5px;line-height:1.55;color:#4b5563;'><strong>Detalhes técnicos:</strong> {_esc(st['technical_details'])}</p>"
            + unc_html
            + f"<div style='margin-top:12px;padding-top:10px;border-top:1px solid #f3f4f6;font-size:13px;'><strong>Fontes:</strong> {sources_html}</div>"
            + "</div>"
        )

    html_body = _wrap_email_shell(
        kicker="RELATÓRIO B — AI INTELLIGENCE BRIEFING",
        title=f"AI Intelligence Briefing — {date_display}",
        subtitle=f"10:00 {tz_label} &middot; {len(stories)} notícia(s) selecionada(s) do ecossistema de IA",
        body_html="".join(cards_html),
        footer_note="Deduplicado entre laboratórios oficiais, arXiv, GitHub, jornalismo de tecnologia, X/redes abertas e vídeos técnicos.",
    )
    return html_body, text_body


def _wrap_email_shell(kicker: str, title: str, subtitle: str, body_html: str, footer_note: str) -> str:
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{_esc(title)}</title></head>"
        "<body style='margin:0;padding:0;background:#f3f4f6;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#111827;'>"
        "<table role='presentation' width='100%' cellpadding='0' cellspacing='0' style='background:#f3f4f6;padding:24px 12px;'>"
        "<tr><td align='center'>"
        "<table role='presentation' width='100%' cellpadding='0' cellspacing='0' style='max-width:680px;'>"
        "<tr><td style='background:#0f172a;color:#f8fafc;padding:24px 26px;border-radius:12px 12px 0 0;'>"
        f"<div style='font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:#94a3b8;font-weight:700;'>{_esc(kicker)}</div>"
        f"<h1 style='margin:6px 0 6px 0;font-size:24px;line-height:1.25;color:#ffffff;'>{_esc(title)}</h1>"
        f"<div style='font-size:13px;color:#cbd5e1;'>{subtitle}</div>"
        "</td></tr>"
        f"<tr><td style='background:#f8fafc;padding:20px;border-radius:0 0 12px 12px;border:1px solid #e2e8f0;border-top:none;'>{body_html}"
        f"<div style='margin-top:16px;font-size:12px;color:#64748b;text-align:center;line-height:1.5;'>{_esc(footer_note)}</div>"
        "</td></tr></table></td></tr></table></body></html>"
    )
