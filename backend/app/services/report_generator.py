"""Markdown and PDF report generation using ReportLab."""
import io
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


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
        f"# OmniAgent Research Report",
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
            authors = ", ".join((c.get("authors") or [])[:3]) or "Unknown Author"
            yr = c.get("year") or "n.d."
            pg = f"p. {c['page_number']}" if c.get("page_number") else "Abstract/Metadata (not page-verified)"
            badge = "Page-Verified" if c.get("verified") and c.get("page_number") else "Metadata/Unverified Page"
            ident = ""
            if c.get("doi"):
                ident = f" — DOI: {c['doi']}"
            elif c.get("source") == "arxiv" and c.get("external_id"):
                ident = f" — arXiv:{c['external_id']}"
            url = f" ({c['url']})" if c.get("url") else ""
            lines.append(f"- [{c['number']}] {c.get('title', 'Untitled')} — {authors} — {yr} — {pg}{ident} [{badge}]{url}")
        lines.append("")

    if papers:
        lines.append("## Discovered Sources")
        for p in papers:
            authors = ", ".join((p.get("authors") or [])[:3]) or "Unknown"
            lvl = p.get("content_level") or "metadata"
            lines.append(
                f"- **{p.get('title')}** ({p.get('publication_year') or 'n.d.'}, {p.get('source')}, {lvl}) — {authors}"
            )
        lines.append("")

    return "\n".join(lines)


def build_pdf_report(markdown_text: str, title: str = "OmniAgent Research Report") -> bytes:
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
