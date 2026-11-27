"""Markdown, IEEE Conference Two-Column PDF, LaTeX (.tex), and BibTeX (.bib) report generation."""
from __future__ import annotations

import io
import re
from typing import Any
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _format_ieee_author_name(name: str) -> str:
    """Format 'First Middle Last' into IEEE 'F. M. Last' without fabricating parts."""
    cleaned = " ".join((name or "").split()).strip(" ,")
    if not cleaned:
        return ""
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        if len(parts) >= 2:
            surname = parts[0]
            given = " ".join(parts[1:]).split()
            initials = " ".join(f"{g[0]}." for g in given if g)
            return f"{initials} {surname}".strip()
    tokens = cleaned.split()
    if len(tokens) == 1:
        return tokens[0]
    initials = " ".join(f"{t[0]}." if not t.endswith(".") else t for t in tokens[:-1] if t)
    return f"{initials} {tokens[-1]}".strip()


def _format_ieee_authors(authors: list[str] | None) -> str:
    formatted = [_format_ieee_author_name(a) for a in (authors or []) if a and a.strip()]
    formatted = [a for a in formatted if a]
    if not formatted:
        return "Author(s) unavailable"
    if len(formatted) == 1:
        return formatted[0]
    if len(formatted) == 2:
        return f"{formatted[0]} and {formatted[1]}"
    if len(formatted) <= 6:
        return ", ".join(formatted[:-1]) + f", and {formatted[-1]}"
    return f"{formatted[0]} et al."


def _extract_keywords(query: str, papers: list[dict[str, Any]], max_keywords: int = 6) -> list[str]:
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "into", "using", "based",
        "about", "what", "how", "are", "does", "can", "across", "their", "study", "paper",
        "papers", "research", "analysis", "system", "systems", "approach", "approaches",
        "search", "find", "verify", "bibliography", "review",
    }
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", query or "")
    keywords: list[str] = []
    seen: set[str] = set()
    for w in words:
        low = w.lower()
        if low in stop or low in seen:
            continue
        seen.add(low)
        keywords.append(w if w.isupper() else w.capitalize())
        if len(keywords) >= max_keywords:
            break
    if len(keywords) < 3:
        for p in papers[:4]:
            for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{3,}", p.get("title") or ""):
                low = w.lower()
                if low not in stop and low not in seen:
                    seen.add(low)
                    keywords.append(w if w.isupper() else w.capitalize())
                    if len(keywords) >= max_keywords:
                        break
            if len(keywords) >= max_keywords:
                break
    return keywords or ["Literature Review", "Citation Verification"]


def _format_ieee_reference_plain(c: dict[str, Any]) -> str:
    """Format a verified citation into strict IEEE reference style without fabricating missing fields."""
    authors_str = _format_ieee_authors(c.get("authors"))
    title = (c.get("title") or "Untitled").strip().rstrip(".")
    venue = (c.get("venue") or "").strip()
    year = c.get("year")
    doi = (c.get("doi") or "").strip()
    arxiv_id = (c.get("arxiv_id") or "").strip()
    if not arxiv_id and c.get("source") == "arxiv" and c.get("external_id"):
        arxiv_id = str(c["external_id"]).strip()
    url = (c.get("url") or "").strip()
    is_pr = c.get("is_peer_reviewed")
    pub_tag = "Peer-Reviewed" if is_pr is True else "Preprint" if is_pr is False else None

    parts = [f'{authors_str}, "{title},"']
    if venue:
        parts.append(f"{venue},")
    elif arxiv_id:
        parts.append(f"arXiv preprint arXiv:{arxiv_id},")
    elif c.get("document_id"):
        parts.append("Uploaded Source Document,")
    if year:
        parts.append(f"{year}.")
    else:
        parts[-1] = parts[-1].rstrip(",") + ", n.d."

    if doi:
        parts.append(f"doi: {doi}.")
    elif arxiv_id and "arXiv:" not in " ".join(parts):
        parts.append(f"arXiv:{arxiv_id}.")
    if c.get("page_number"):
        parts.append(f"p. {c['page_number']}.")
    if pub_tag:
        parts.append(f"[{pub_tag}]")
    if url and (not doi or doi not in url):
        parts.append(f"Available: {url}")
    return " ".join(parts)


def build_markdown_report(
    query: str,
    research_mode: str,
    executive_summary: str,
    final_answer: str,
    structured_findings: dict,
    citations: list[dict],
    papers: list[dict],
    verification_status: str,
) -> str:
    lines = [
        "# OmniAgent Research Report",
        "",
        f"**Query:** {query}",
        f"**Mode:** {research_mode} | **Verification:** {verification_status}",
        "",
        "## Executive Summary",
        executive_summary or "No summary generated.",
        "",
        "## Detailed Synthesis",
        final_answer or "No answer generated.",
        "",
    ]

    key_findings = structured_findings.get("key_findings") or []
    if key_findings:
        lines.append("## Key Findings")
        for f in key_findings:
            lines.append(f"- {f}")
        lines.append("")

    comparison = structured_findings.get("comparison") or []
    if comparison:
        lines.append("## Cross-Paper Comparison")
        lines.append("| Source | Methodology | Key Results | Limitations |")
        lines.append("| --- | --- | --- | --- |")
        for row in comparison:
            src = str(row.get("source", "")).replace("|", "/")
            meth = str(row.get("methodology", "")).replace("|", "/")
            res = str(row.get("results", "")).replace("|", "/")
            lim = str(row.get("limitations", "")).replace("|", "/")
            lines.append(f"| {src} | {meth} | {res} | {lim} |")
        lines.append("")

    gaps = structured_findings.get("research_gaps") or []
    if gaps:
        lines.append("## Research Gaps & Future Directions")
        for g in gaps:
            lines.append(f"- {g}")
        lines.append("")

    limitations = structured_findings.get("limitations") or []
    if limitations:
        lines.append("## Evidence & Study Limitations")
        for l in limitations:
            lines.append(f"- {l}")
        lines.append("")

    unsupported = structured_findings.get("unsupported_claims") or []
    if unsupported:
        lines.append("## Flagged Unsupported or Unverified Claims")
        for u in unsupported:
            lines.append(f"- {u}")
        lines.append("")

    if citations:
        lines.append("## Citations")
        for c in citations:
            authors = ", ".join((c.get("authors") or [])[:3]) or "Author(s) unavailable"
            yr = c.get("year") or "n.d."
            pg = f"p. {c['page_number']}" if c.get("page_number") else "Abstract/Metadata (not page-verified)"
            badge = "Page-Verified" if c.get("verified") and c.get("page_number") else "Metadata/Unverified Page"
            ident = ""
            if c.get("doi"):
                ident = f" — DOI: {c['doi']}"
            elif c.get("arxiv_id"):
                ident = f" — arXiv:{c['arxiv_id']}"
            elif c.get("source") == "arxiv" and c.get("external_id"):
                ident = f" — arXiv:{c['external_id']}"
            url = f" ({c['url']})" if c.get("url") else ""
            lines.append(f"- [{c['number']}] {c.get('title', 'Untitled')} — {authors} — {yr} — {pg}{ident} [{badge}]{url}")
        lines.append("")

    if papers:
        lines.append("## Discovered Sources")
        for p in papers:
            authors = ", ".join((p.get("authors") or [])[:3]) or "Author(s) unavailable"
            lvl = p.get("content_level") or "metadata"
            pr = p.get("is_peer_reviewed")
            pr_label = "Peer-Reviewed" if pr is True else "Preprint" if pr is False else (p.get("publication_type") or "Unknown Type")
            val_lbl = p.get("validation_status")
            val_part = f", {val_lbl}" if val_lbl else ""
            venue_part = f", {p['venue']}" if p.get("venue") else ""
            id_part = f" — DOI: {p['doi']}" if p.get("doi") else (f" — arXiv:{p['arxiv_id']}" if p.get("arxiv_id") else "")
            url_part = f" ({p['paper_url']})" if p.get("paper_url") else ""
            lines.append(
                f"- **{p.get('title')}** ({p.get('publication_year') or 'n.d.'}{venue_part}, {pr_label}, {p.get('source')}, {lvl}{val_part}) — {authors}{id_part}{url_part}"
            )
        lines.append("")

    return "\n".join(lines)


def build_pdf_report(markdown_text: str, title: str = "OmniAgent Research Report") -> bytes:
    """Backward-compatible single-column PDF builder from raw Markdown."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=title,
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, spaceAfter=10)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13, spaceAfter=5)
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=14)

    story = []
    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 4))
            continue
        safe = escape(line)
        if line.startswith("# "):
            story.append(Paragraph(escape(line[2:].strip()), h1))
        elif line.startswith("## "):
            story.append(Paragraph(escape(line[3:].strip()), h2))
        elif line.startswith("- "):
            story.append(Paragraph(f"&bull; {escape(line[2:].strip())}", bullet))
        else:
            story.append(Paragraph(safe, body))

    doc.build(story)
    return buf.getvalue()


def _build_provenance_figure(citations: list[dict[str, Any]], papers: list[dict[str, Any]], width: float) -> Drawing:
    """Generate an authentic vector bar chart of source provenance counts for IEEE Fig. 1."""
    peer_reviewed = sum(1 for p in papers if p.get("is_peer_reviewed") is True)
    preprints = sum(1 for p in papers if p.get("is_peer_reviewed") is False)
    other_pub = sum(1 for p in papers if p.get("is_peer_reviewed") is None)
    uploaded_docs = len({c.get("document_id") for c in citations if c.get("document_id")})
    verified_cites = len(citations)

    labels = ["Peer-Reviewed", "Preprints", "Other / Unk.", "Uploaded Docs", "Cited Refs"]
    values = [peer_reviewed, preprints, other_pub, uploaded_docs, verified_cites]
    max_val = max(values) if any(values) else 1

    height = 112
    d = Drawing(width, height)
    d.add(
        String(
            width / 2.0,
            height - 11,
            "Verified Corpus Composition (Source Counts)",
            fontName="Times-Bold",
            fontSize=8,
            textAnchor="middle",
            fillColor=colors.HexColor("#111827"),
        )
    )

    bc = HorizontalBarChart()
    bc.x = 76
    bc.y = 14
    bc.width = max(120, width - 92)
    bc.height = height - 34
    bc.data = [values]
    bc.categoryAxis.categoryNames = labels
    bc.categoryAxis.labels.fontName = "Times-Roman"
    bc.categoryAxis.labels.fontSize = 7.5
    bc.valueAxis.valueMin = 0
    bc.valueAxis.valueMax = max(2, max_val + 1)
    bc.valueAxis.valueStep = max(1, (max_val + 1) // 4 or 1)
    bc.valueAxis.labels.fontName = "Times-Roman"
    bc.valueAxis.labels.fontSize = 7
    bc.bars[0].fillColor = colors.HexColor("#1e3a8a")
    bc.bars[0].strokeColor = colors.HexColor("#0f172a")
    bc.bars[0].strokeWidth = 0.4
    d.add(bc)
    return d


def build_ieee_pdf(
    query: str,
    research_mode: str,
    executive_summary: str,
    final_answer: str,
    structured_findings: dict[str, Any],
    citations: list[dict[str, Any]],
    papers: list[dict[str, Any]],
    verification_status: str,
    title: str | None = None,
    author_name: str = "OmniAgent Research Automation System",
) -> bytes:
    """
    Build an official IEEE Conference two-column formatted PDF using ReportLab BaseDocTemplate.
    Strictly preserves verified citations and never fabricates experimental metrics or references.
    """
    buf = io.BytesIO()
    page_w, page_h = LETTER  # 8.5 x 11 in
    left_m = 0.625 * inch
    right_m = 0.625 * inch
    top_m = 0.75 * inch
    bottom_m = 0.90 * inch
    gutter = 0.25 * inch
    usable_w = page_w - left_m - right_m  # 7.25 in
    col_w = (usable_w - gutter) / 2.0     # 3.50 in
    banner_h = 1.65 * inch
    p1_col_h = page_h - top_m - bottom_m - banner_h - 0.10 * inch
    p2_col_h = page_h - top_m - bottom_m

    paper_title = (title or query or "Verified Literature Synthesis").strip()
    if len(paper_title) > 170:
        paper_title = paper_title[:167].rsplit(" ", 1)[0] + "..."

    def _draw_page_chrome(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Times-Roman", 8)
        canvas.setFillColor(colors.HexColor("#475569"))
        if doc_obj.page > 1:
            short_hdr = paper_title[:75] + ("..." if len(paper_title) > 75 else "")
            canvas.drawCentredString(page_w / 2.0, page_h - 0.48 * inch, short_hdr)
        canvas.drawCentredString(page_w / 2.0, 0.50 * inch, f"{doc_obj.page}")
        canvas.restoreState()

    doc = BaseDocTemplate(
        buf,
        pagesize=LETTER,
        leftMargin=left_m,
        rightMargin=right_m,
        topMargin=top_m,
        bottomMargin=bottom_m,
        title=paper_title,
        author=author_name,
    )

    frame_banner = Frame(
        left_m,
        page_h - top_m - banner_h,
        usable_w,
        banner_h,
        id="title_banner",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=4,
    )
    frame_p1_left = Frame(
        left_m,
        bottom_m,
        col_w,
        p1_col_h,
        id="p1_left",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    frame_p1_right = Frame(
        left_m + col_w + gutter,
        bottom_m,
        col_w,
        p1_col_h,
        id="p1_right",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    frame_p2_left = Frame(
        left_m,
        bottom_m,
        col_w,
        p2_col_h,
        id="p2_left",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    frame_p2_right = Frame(
        left_m + col_w + gutter,
        bottom_m,
        col_w,
        p2_col_h,
        id="p2_right",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )

    doc.addPageTemplates(
        [
            PageTemplate(
                id="FirstPage",
                frames=[frame_banner, frame_p1_left, frame_p1_right],
                onPage=_draw_page_chrome,
            ),
            PageTemplate(
                id="TwoColumn",
                frames=[frame_p2_left, frame_p2_right],
                onPage=_draw_page_chrome,
            ),
        ]
    )

    # Official IEEE Typography Styles
    title_size = 18 if len(paper_title) <= 85 else 15 if len(paper_title) <= 130 else 13
    st_title = ParagraphStyle(
        "IEEETitle",
        fontName="Times-Roman",
        fontSize=title_size,
        leading=title_size + 3,
        alignment=TA_CENTER,
        spaceAfter=6,
        textColor=colors.black,
    )
    st_author = ParagraphStyle(
        "IEEEAuthor",
        fontName="Times-Roman",
        fontSize=10.5,
        leading=13,
        alignment=TA_CENTER,
        spaceAfter=2,
        textColor=colors.black,
    )
    st_affil = ParagraphStyle(
        "IEEEAffil",
        fontName="Times-Italic",
        fontSize=9,
        leading=11,
        alignment=TA_CENTER,
        spaceAfter=4,
        textColor=colors.HexColor("#334155"),
    )
    st_abstract = ParagraphStyle(
        "IEEEAbstract",
        fontName="Times-Bold",
        fontSize=8.8,
        leading=10.6,
        alignment=TA_JUSTIFY,
        spaceAfter=5,
    )
    st_keywords = ParagraphStyle(
        "IEEEKeywords",
        fontName="Times-Bold",
        fontSize=8.8,
        leading=10.6,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    )
    st_sec = ParagraphStyle(
        "IEEESection",
        fontName="Times-Roman",
        fontSize=10,
        leading=12,
        alignment=TA_CENTER,
        spaceBefore=9,
        spaceAfter=4,
        keepWithNext=True,
    )
    st_subsec = ParagraphStyle(
        "IEEESubsection",
        fontName="Times-Italic",
        fontSize=9.5,
        leading=11.5,
        alignment=TA_LEFT,
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True,
    )
    st_body = ParagraphStyle(
        "IEEEBody",
        fontName="Times-Roman",
        fontSize=9.5,
        leading=11.3,
        alignment=TA_JUSTIFY,
        firstLineIndent=10,
        spaceAfter=3.5,
    )
    st_body_noindent = ParagraphStyle(
        "IEEEBodyNoIndent",
        parent=st_body,
        firstLineIndent=0,
    )
    st_bullet = ParagraphStyle(
        "IEEEBullet",
        fontName="Times-Roman",
        fontSize=9.0,
        leading=10.8,
        alignment=TA_JUSTIFY,
        leftIndent=11,
        firstLineIndent=-7,
        spaceAfter=2.5,
    )
    st_eq = ParagraphStyle(
        "IEEEEquation",
        fontName="Times-Italic",
        fontSize=8.8,
        leading=11,
        alignment=TA_CENTER,
        spaceBefore=4,
        spaceAfter=4,
    )
    st_caption = ParagraphStyle(
        "IEEECaption",
        fontName="Times-Roman",
        fontSize=8.2,
        leading=9.8,
        alignment=TA_CENTER,
        spaceBefore=4,
        spaceAfter=3,
        keepWithNext=True,
    )
    st_fig_caption = ParagraphStyle(
        "IEEEFigCaption",
        fontName="Times-Roman",
        fontSize=8.2,
        leading=9.8,
        alignment=TA_LEFT,
        spaceBefore=3,
        spaceAfter=6,
    )
    st_cell = ParagraphStyle(
        "IEEECell",
        fontName="Times-Roman",
        fontSize=7.4,
        leading=8.8,
        alignment=TA_LEFT,
    )
    st_cell_hdr = ParagraphStyle(
        "IEEECellHdr",
        fontName="Times-Bold",
        fontSize=7.5,
        leading=8.8,
        alignment=TA_LEFT,
    )
    st_notice = ParagraphStyle(
        "IEEENotice",
        fontName="Times-Italic",
        fontSize=8.6,
        leading=10.4,
        alignment=TA_JUSTIFY,
        leftIndent=6,
        rightIndent=6,
        spaceBefore=4,
        spaceAfter=6,
        backColor=colors.HexColor("#f8fafc"),
        borderColor=colors.HexColor("#94a3b8"),
        borderWidth=0.5,
        borderPadding=5,
    )
    st_ref = ParagraphStyle(
        "IEEERef",
        fontName="Times-Roman",
        fontSize=8.0,
        leading=9.6,
        alignment=TA_JUSTIFY,
        leftIndent=16,
        firstLineIndent=-16,
        spaceAfter=2.5,
    )

    story: list[Any] = [NextPageTemplate("TwoColumn")]

    # --- Full-Width Title Banner (Page 1 Top Frame) ---
    story.append(Paragraph(escape(paper_title), st_title))
    story.append(Paragraph(escape(author_name), st_author))
    story.append(
        Paragraph(
            escape(
                f"Multi-Agent Academic Synthesis Pipeline ({research_mode.title()} Mode) "
                f"| Citation Verification: {verification_status.replace('_', ' ').title()}"
            ),
            st_affil,
        )
    )
    story.append(
        Paragraph(
            escape(
                f"Grounded Sources: {len(citations)} Verified Citation(s) | "
                f"Approved Academic Records: {len(papers)}"
            ),
            st_affil,
        )
    )
    story.append(FrameBreak())

    # --- Abstract & Index Terms (Left Column Start) ---
    abstract_text = (executive_summary or final_answer or "No executive summary generated.").strip()
    story.append(
        Paragraph(
            f"<i>Abstract</i>&mdash;{escape(abstract_text)}",
            st_abstract,
        )
    )
    keywords = _extract_keywords(query, papers)
    story.append(
        Paragraph(
            f"<i>Index&nbsp;Terms</i>&mdash;{escape(', '.join(keywords))}.",
            st_keywords,
        )
    )

    # --- Section I: Introduction ---
    story.append(Paragraph("I. INTRODUCTION", st_sec))
    peer_ct = sum(1 for p in papers if p.get("is_peer_reviewed") is True)
    preprint_ct = sum(1 for p in papers if p.get("is_peer_reviewed") is False)
    intro_p = (
        f'This research manuscript addresses the question: "{query}". '
        f"To uphold strict academic provenance, OmniAgent executed a seven-agent research workflow "
        f"combining multi-provider scholarly discovery (arXiv, Crossref, OpenAlex, and Semantic Scholar), "
        f"semantic retrieval, cross-source critical analysis, grounded synthesis, and deterministic citation verification. "
        f"The approved corpus comprises {len(papers)} academic record(s) ({peer_ct} peer-reviewed publication(s) and "
        f"{preprint_ct} preprint(s)) alongside {len(citations)} verified reference citation(s)."
    )
    story.append(Paragraph(escape(intro_p), st_body))

    # --- Section II: Literature Synthesis ---
    story.append(Paragraph("II. SYNTHESIS OF VERIFIED LITERATURE", st_sec))
    ans_paragraphs = [p.strip() for p in re.split(r"\n{2,}", (final_answer or "").strip()) if p.strip()]
    if not ans_paragraphs:
        ans_paragraphs = ["No synthesized literature narrative was generated for this session."]
    for para in ans_paragraphs:
        story.append(Paragraph(escape(para), st_body))

    key_findings = structured_findings.get("key_findings") or []
    if key_findings:
        story.append(Paragraph("A. Key Verified Findings", st_subsec))
        for item in key_findings:
            story.append(Paragraph(f"&bull;&nbsp;{escape(str(item))}", st_bullet))

    common_concl = structured_findings.get("common_conclusions") or []
    conflicts = structured_findings.get("conflicting_findings") or []
    if common_concl or conflicts:
        story.append(Paragraph("B. Consensus and Divergent Evidence", st_subsec))
        for item in common_concl:
            story.append(Paragraph(f"&bull;&nbsp;<i>Consensus:</i> {escape(str(item))}", st_bullet))
        for item in conflicts:
            story.append(Paragraph(f"&bull;&nbsp;<i>Conflict:</i> {escape(str(item))}", st_bullet))

    # --- Section III: Methodology & Provenance ---
    story.append(Paragraph("III. METHODOLOGY AND PROVENANCE VERIFICATION", st_sec))
    meth_p = (
        "Candidate publications are deduplicated across providers using canonical DOI, arXiv identifier, "
        "and normalized title matching, followed by metadata validation that rejects placeholder authors, "
        "malformed or fake DOI patterns, and untraceable records. Approved records are ranked via a "
        "composite relevance score S(q, d) combining semantic similarity, lexical overlap, recency, "
        "citation impact, and verified publication signals:"
    )
    story.append(Paragraph(escape(meth_p), st_body))

    eq_table = Table(
        [
            [
                Paragraph(
                    "<i>S(q, d) = 0.46&middot;sim<sub>cos</sub>(q, d) + 0.18&middot;O<sub>title</sub> "
                    "+ 0.10&middot;O<sub>body</sub> + 0.06&middot;R + 0.06&middot;C + B<sub>meta</sub></i>",
                    st_eq,
                ),
                Paragraph("(1)", ParagraphStyle("EqNum", fontName="Times-Roman", fontSize=8.8, alignment=TA_LEFT)),
            ]
        ],
        colWidths=[col_w - 22, 22],
    )
    eq_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(eq_table)
    story.append(
        Paragraph(
            escape(
                "where sim_cos(q, d) denotes embedding cosine similarity, O_title and O_body denote "
                "query-term overlap ratios, R is normalized recency, C is scaled citation impact, and "
                "B_meta accounts for full-text/abstract availability and peer-review status. Fig. 1 summarizes "
                "the verified source breakdown for this session."
            ),
            st_body_noindent,
        )
    )

    story.append(_build_provenance_figure(citations, papers, width=col_w))
    story.append(
        Paragraph(
            "Fig. 1. Distribution of approved literature records (peer-reviewed vs. preprints), "
            "uploaded documents, and verified cited references in this manuscript.",
            st_fig_caption,
        )
    )

    # --- Section IV: Comparative Analysis & Experimental Status ---
    story.append(Paragraph("IV. COMPARATIVE ANALYSIS AND EVALUATION STATUS", st_sec))
    comparison = structured_findings.get("comparison") or []
    if comparison:
        story.append(Paragraph("TABLE I<br/>COMPARATIVE SUMMARY OF ANALYZED SOURCES", st_caption))
        tbl_data = [
            [
                Paragraph("Source", st_cell_hdr),
                Paragraph("Methodology", st_cell_hdr),
                Paragraph("Reported Results", st_cell_hdr),
                Paragraph("Limitations", st_cell_hdr),
            ]
        ]
        for row in comparison[:10]:
            tbl_data.append(
                [
                    Paragraph(escape(str(row.get("source", ""))[:120]), st_cell),
                    Paragraph(escape(str(row.get("methodology", ""))[:180]), st_cell),
                    Paragraph(escape(str(row.get("results", "Not reported in retrieved excerpt"))[:180]), st_cell),
                    Paragraph(escape(str(row.get("limitations", ""))[:150]), st_cell),
                ]
            )
        comp_table = Table(
            tbl_data,
            colWidths=[col_w * 0.21, col_w * 0.27, col_w * 0.27, col_w * 0.25],
            repeatRows=1,
        )
        comp_table.setStyle(
            TableStyle(
                [
                    ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.black),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                ]
            )
        )
        story.append(comp_table)
        story.append(Spacer(1, 5))

    story.append(
        Paragraph(
            "<b>Experimental Results Pending:</b> This automated synthesis reports strictly verifiable "
            "findings from the cited literature and uploaded documents. No independent laboratory benchmarks "
            "were executed during manuscript generation; empirical evaluation results remain pending and "
            "no synthetic metrics have been fabricated.",
            st_notice,
        )
    )

    # --- Section V: Research Gaps, Limitations & Audit ---
    story.append(Paragraph("V. RESEARCH GAPS AND LIMITATIONS", st_sec))
    gaps = structured_findings.get("research_gaps") or []
    limitations = structured_findings.get("limitations") or []
    unsupported = structured_findings.get("unsupported_claims") or []

    if gaps:
        story.append(Paragraph("A. Open Research Gaps", st_subsec))
        for g in gaps:
            story.append(Paragraph(f"&bull;&nbsp;{escape(str(g))}", st_bullet))
    if limitations:
        story.append(Paragraph("B. Methodological and Evidence Limitations", st_subsec))
        for lim in limitations:
            story.append(Paragraph(f"&bull;&nbsp;{escape(str(lim))}", st_bullet))
    if unsupported:
        story.append(Paragraph("C. Verification Audit Flags", st_subsec))
        for u in unsupported:
            story.append(Paragraph(f"&bull;&nbsp;{escape(str(u))}", st_bullet))
    if not (gaps or limitations or unsupported):
        story.append(
            Paragraph(
                "No additional methodological limitations were flagged beyond the scope of the retrieved excerpts.",
                st_body,
            )
        )

    # --- Section VI: Conclusion ---
    story.append(Paragraph("VI. CONCLUSION", st_sec))
    concl_p = (
        f"This paper presented a citation-audited synthesis for \"{query}\" grounded in {len(citations)} "
        f"verified reference(s). Every claim is traceable to retrieved source evidence, peer-reviewed studies "
        f"are explicitly distinguished from preprints, and empirical experiments remain clearly marked as pending "
        f"future benchmark execution."
    )
    story.append(Paragraph(escape(concl_p), st_body))

    # --- References (IEEE Numbered Bibliography) ---
    story.append(Paragraph("REFERENCES", st_sec))
    if citations:
        for c in sorted(citations, key=lambda x: x.get("number", 0)):
            ref_str = _format_ieee_reference_plain(c)
            story.append(Paragraph(f"[{c['number']}] {escape(ref_str)}", st_ref))
    else:
        story.append(Paragraph("No verified references were recorded for this session.", st_ref))

    doc.build(story)
    return buf.getvalue()


def _latex_escape(text: str) -> str:
    """Escape LaTeX special characters safely."""
    if not text:
        return ""
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def _latex_text_with_cites(text: str, valid_numbers: set[int]) -> str:
    """Escape text for LaTeX and convert [n] markers into IEEE \\cite{refN} commands."""
    parts = re.split(r"(\[\d+\])", text or "")
    out: list[str] = []
    for part in parts:
        m = re.match(r"^\[(\d+)\]$", part)
        if m:
            num = int(m.group(1))
            if num in valid_numbers:
                out.append(f"\\cite{{ref{num}}}")
            continue
        out.append(_latex_escape(part))
    return "".join(out)


def build_ieee_latex(
    query: str,
    research_mode: str,
    executive_summary: str,
    final_answer: str,
    structured_findings: dict[str, Any],
    citations: list[dict[str, Any]],
    papers: list[dict[str, Any]],
    verification_status: str,
    title: str | None = None,
    author_name: str = "OmniAgent Research Automation System",
) -> str:
    """Generate editable official IEEEtran conference LaTeX (.tex) source."""
    paper_title = (title or query or "Verified Literature Synthesis").strip()
    valid_nums = {int(c["number"]) for c in citations if c.get("number") is not None}
    keywords = _extract_keywords(query, papers)
    peer_ct = sum(1 for p in papers if p.get("is_peer_reviewed") is True)
    preprint_ct = sum(1 for p in papers if p.get("is_peer_reviewed") is False)

    lines = [
        r"\documentclass[conference]{IEEEtran}",
        r"\IEEEoverridecommandlockouts",
        r"\usepackage{cite}",
        r"\usepackage{amsmath,amssymb,amsfonts}",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs}",
        r"\usepackage{url}",
        r"\usepackage[hidelinks]{hyperref}",
        "",
        r"\begin{document}",
        "",
        f"\\title{{{_latex_escape(paper_title)}}}",
        "",
        r"\author{\IEEEauthorblockN{" + _latex_escape(author_name) + r"}",
        r"\IEEEauthorblockA{\textit{OmniAgent Verified Multi-Agent Research Pipeline} \\",
        f"Mode: {_latex_escape(research_mode.title())} $\\mid$ Verification: {_latex_escape(verification_status.replace('_', ' ').title())}}}}}",
        "",
        r"\maketitle",
        "",
        r"\begin{abstract}",
        _latex_text_with_cites(executive_summary or final_answer or "No summary generated.", valid_nums),
        r"\end{abstract}",
        "",
        r"\begin{IEEEkeywords}",
        ", ".join(_latex_escape(k) for k in keywords),
        r"\end{IEEEkeywords}",
        "",
        r"\section{Introduction}",
        _latex_escape(
            f'This paper synthesizes verified scholarly evidence addressing: "{query}". '
            f"The OmniAgent seven-agent workflow analyzed {len(papers)} approved academic record(s) "
            f"({peer_ct} peer-reviewed and {preprint_ct} preprint(s)) and audited {len(citations)} grounded citation(s)."
        ),
        "",
        r"\section{Synthesis of Verified Literature}",
    ]

    for para in [p.strip() for p in re.split(r"\n{2,}", (final_answer or "").strip()) if p.strip()]:
        lines.append(_latex_text_with_cites(para, valid_nums))
        lines.append("")

    key_findings = structured_findings.get("key_findings") or []
    if key_findings:
        lines.append(r"\subsection{Key Verified Findings}")
        lines.append(r"\begin{itemize}")
        for item in key_findings:
            lines.append(f"  \\item {_latex_text_with_cites(str(item), valid_nums)}")
        lines.append(r"\end{itemize}")
        lines.append("")

    lines.extend(
        [
            r"\section{Methodology and Provenance Verification}",
            r"Candidate papers from arXiv, Crossref, OpenAlex, and Semantic Scholar are deduplicated via canonical DOI, "
            r"arXiv identifier, and normalized title, validated against metadata hygiene rules, and ranked via:",
            r"\begin{equation}",
            r"S(q, d) = 0.46\,\mathrm{sim}_{\cos}(q, d) + 0.18\,O_{\mathrm{title}} + 0.10\,O_{\mathrm{body}} + 0.06\,R + 0.06\,C + B_{\mathrm{meta}}",
            r"\end{equation}",
            "",
            r"\section{Comparative Analysis and Evaluation Status}",
        ]
    )

    comparison = structured_findings.get("comparison") or []
    if comparison:
        lines.extend(
            [
                r"\begin{table}[t]",
                r"\centering",
                r"\caption{Comparative Summary of Analyzed Sources}",
                r"\label{tab:comparison}",
                r"\begin{tabular}{p{1.6cm}p{2.1cm}p{2.1cm}p{1.9cm}}",
                r"\toprule",
                r"\textbf{Source} & \textbf{Methodology} & \textbf{Results} & \textbf{Limitations} \\",
                r"\midrule",
            ]
        )
        for row in comparison[:10]:
            s = _latex_text_with_cites(str(row.get("source", ""))[:100], valid_nums)
            m = _latex_text_with_cites(str(row.get("methodology", ""))[:140], valid_nums)
            r_txt = _latex_text_with_cites(str(row.get("results", "Not reported"))[:140], valid_nums)
            l_txt = _latex_text_with_cites(str(row.get("limitations", ""))[:120], valid_nums)
            lines.append(f"{s} & {m} & {r_txt} & {l_txt} \\\\")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    lines.extend(
        [
            r"\noindent\textit{Experimental Results Pending:} This manuscript reports verified literature findings only. "
            r"No synthetic benchmark measurements have been fabricated; empirical experiments remain pending.",
            "",
            r"\section{Research Gaps and Limitations}",
        ]
    )

    gaps = structured_findings.get("research_gaps") or []
    limitations = structured_findings.get("limitations") or []
    if gaps:
        lines.append(r"\subsection{Open Research Gaps}")
        lines.append(r"\begin{itemize}")
        for g in gaps:
            lines.append(f"  \\item {_latex_text_with_cites(str(g), valid_nums)}")
        lines.append(r"\end{itemize}")
    if limitations:
        lines.append(r"\subsection{Evidence Limitations}")
        lines.append(r"\begin{itemize}")
        for lim in limitations:
            lines.append(f"  \\item {_latex_text_with_cites(str(lim), valid_nums)}")
        lines.append(r"\end{itemize}")

    lines.extend(
        [
            "",
            r"\section{Conclusion}",
            _latex_escape(
                f'This manuscript presented an audited literature synthesis for "{query}" backed by '
                f"{len(citations)} verified reference(s), distinguishing peer-reviewed records from preprints "
                f"and explicitly marking empirical evaluation results as pending."
            ),
            "",
            r"\begin{thebibliography}{99}",
        ]
    )

    for c in sorted(citations, key=lambda x: x.get("number", 0)):
        num = c.get("number", 0)
        authors_str = _latex_escape(_format_ieee_authors(c.get("authors")))
        title_str = _latex_escape((c.get("title") or "Untitled").strip().rstrip("."))
        venue_str = _latex_escape((c.get("venue") or "").strip())
        year = c.get("year")
        doi = (c.get("doi") or "").strip()
        arxiv_id = (c.get("arxiv_id") or "").strip()
        if not arxiv_id and c.get("source") == "arxiv" and c.get("external_id"):
            arxiv_id = str(c["external_id"]).strip()
        url = (c.get("url") or "").strip()

        entry = f"\\bibitem{{ref{num}}} {authors_str}, ``{title_str},''"
        if venue_str:
            entry += f" \\textit{{{venue_str}}},"
        elif arxiv_id:
            entry += f" \\textit{{arXiv preprint arXiv:{_latex_escape(arxiv_id)}}},"
        if year:
            entry += f" {year}."
        else:
            entry += " n.d."
        if doi:
            entry += f" doi: \\url{{https://doi.org/{doi}}}."
        elif url:
            entry += f" Available: \\url{{{url}}}"
        lines.append(entry)

    lines.extend([r"\end{thebibliography}", "", r"\end{document}", ""])
    return "\n".join(lines)


def build_ieee_bibtex(citations: list[dict[str, Any]]) -> str:
    """Generate authentic BibTeX (.bib) entries matching \\cite{refN} without fabricating missing fields."""
    entries: list[str] = []
    for c in sorted(citations, key=lambda x: x.get("number", 0)):
        num = c.get("number", 0)
        pub_type = (c.get("publication_type") or "").lower()
        arxiv_id = (c.get("arxiv_id") or "").strip()
        if not arxiv_id and c.get("source") == "arxiv" and c.get("external_id"):
            arxiv_id = str(c["external_id"]).strip()

        if pub_type == "conference_paper":
            btype = "inproceedings"
        elif pub_type == "journal_article":
            btype = "article"
        else:
            btype = "misc"

        fields: list[tuple[str, str]] = []
        authors = [a.strip() for a in (c.get("authors") or []) if a and a.strip()]
        if authors:
            fields.append(("author", " and ".join(authors)))
        fields.append(("title", f"{{{ (c.get('title') or 'Untitled').strip() }}}"))
        if c.get("venue"):
            venue_key = "booktitle" if btype == "inproceedings" else "journal" if btype == "article" else "howpublished"
            fields.append((venue_key, str(c["venue"]).strip()))
        if c.get("year"):
            fields.append(("year", str(c["year"])))
        if c.get("doi"):
            fields.append(("doi", str(c["doi"]).strip()))
        if arxiv_id:
            fields.append(("eprint", arxiv_id))
            fields.append(("archivePrefix", "arXiv"))
        if c.get("url"):
            fields.append(("url", str(c["url"]).strip()))

        block = [f"@{btype}{{ref{num},"]
        for k, v in fields:
            safe_v = v.replace('"', "'")
            block.append(f"  {k} = {{{safe_v}}},")
        block.append("}")
        entries.append("\n".join(block))

    return "\n\n".join(entries) + ("\n" if entries else "")
