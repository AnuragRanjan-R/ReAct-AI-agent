from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, PageBreak


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=26,
            spaceAfter=12,
        ),
        "section": ParagraphStyle(
            "section",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            spaceBefore=10,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=12,
            spaceAfter=4,
        ),
        "meta": ParagraphStyle(
            "meta",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=10,
            textColor="#555555",
            spaceAfter=8,
        ),
    }


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )


def _extract_sections(text_report: str) -> list[tuple[str, list[str]]]:
    section_order = [
        "Summary:",
        "Key Findings:",
        "Source Comparison:",
        "Recommended Answer:",
        "Confidence:",
        "Limitations:",
        "Sources:",
    ]

    lines = [line.rstrip() for line in text_report.splitlines()]
    sections: list[tuple[str, list[str]]] = []
    current_title = "Overview"
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_title, current_lines
        if current_lines:
            sections.append((current_title, current_lines))
        current_lines = []

    for line in lines:
        if line in section_order:
            flush()
            current_title = line[:-1]
            continue
        if line.startswith("Research Report:"):
            if not sections and not current_lines:
                current_title = "Overview"
            current_lines.append(line)
            continue
        if line.startswith("Generated:") or line.startswith("Sources reviewed:"):
            current_lines.append(line)
            continue
        current_lines.append(line)

    flush()
    return sections


def _build_story(text_report: str, structured: dict[str, Any] | None) -> list[Any]:
    styles = _styles()
    story: list[Any] = []

    query = structured.get("query") if structured else None
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    story.append(Paragraph(_escape(query or "Research Report"), styles["title"]))
    story.append(Paragraph(f"Generated {generated_at}", styles["meta"]))

    sections = _extract_sections(text_report)
    if sections:
        story.append(Paragraph("Overview", styles["section"]))

    body_block_count = 0
    for title, lines in sections:
        if title != "Overview":
            story.append(Paragraph(_escape(title), styles["section"]))

        for line in lines:
            text = line.strip()
            if not text:
                story.append(Spacer(1, 4))
                continue

            if text.startswith("-"):
                story.append(Paragraph(_escape("• " + text[1:].strip()), styles["body"]))
            elif text[0].isdigit() and "." in text[:4]:
                story.append(Paragraph(_escape(text), styles["body"]))
            else:
                story.append(Paragraph(_escape(text), styles["body"]))

        story.append(Spacer(1, 6))
        body_block_count += 1

        # Keep the PDF readable by breaking after a few dense blocks.
        if body_block_count == 3:
            story.append(PageBreak())
            body_block_count = 0

    # If the report is still small, keep it compact; otherwise the page break above splits it.
    return story


def create_pdf(path: Path | str, text_report: str, structured: dict[str, Any] | None = None) -> None:
    path = Path(path)
    doc = SimpleDocTemplate(
        str(path),
        pagesize=LETTER,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title=(structured or {}).get("query", "Research Report"),
        author="Copilot",
    )
    story = _build_story(text_report, structured)
    doc.build(story)
