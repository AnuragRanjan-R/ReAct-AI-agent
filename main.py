import argparse
import os
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain import hub
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from tavily import TavilyClient
import pdf_design

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
)

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
REPORT_DIR = Path("reports")
MAX_SEARCH_RESULTS = 5
MAX_SOURCES_TO_ANALYZE = 4
MAX_EXCERPT_CHARS = 4500


class SearchHit(BaseModel):
    source_id: int
    title: str
    url: str
    search_preview: str = ""


class SourceRecord(BaseModel):
    source_id: int
    title: str
    url: str
    search_preview: str = ""
    scraped_excerpt: str = ""
    scrape_status: str = "ok"


class EvidencePoint(BaseModel):
    claim: str
    source_ids: list[int] = Field(default_factory=list)
    rationale: str


class ResearchReport(BaseModel):
    query: str
    summary: str
    key_findings: list[EvidencePoint]
    agreements: list[str]
    differences: list[str]
    recommended_answer: str
    confidence: str
    limitations: list[str]


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return slug or "research-report"


def clean_text(value: str) -> str:
    value = value.replace("\r", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def search_sources(query: str, max_results: int = MAX_SEARCH_RESULTS) -> list[SearchHit]:
    results = tavily.search(query=query, max_results=max_results)
    hits: list[SearchHit] = []
    seen_urls: set[str] = set()

    for result in results.get("results", []):
        url = result.get("url", "").strip()
        if not url or url in seen_urls:
            continue

        seen_urls.add(url)
        hits.append(
            SearchHit(
                source_id=len(hits) + 1,
                title=result.get("title", "Untitled"),
                url=url,
                search_preview=clean_text(result.get("content", "")),
            )
        )

    return hits


def scrape_page(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    text = clean_text(text)
    return text[:15000]


def gather_sources(query: str) -> list[SourceRecord]:
    hits = search_sources(query)
    records: list[SourceRecord] = []

    for hit in hits[:MAX_SOURCES_TO_ANALYZE]:
        try:
            scraped_text = scrape_page(hit.url)
            status = "ok"
        except Exception as exc:  # pragma: no cover - network dependent
            scraped_text = hit.search_preview
            status = f"fallback: {exc.__class__.__name__}"

        records.append(
            SourceRecord(
                source_id=hit.source_id,
                title=hit.title,
                url=hit.url,
                search_preview=hit.search_preview,
                scraped_excerpt=scraped_text[:MAX_EXCERPT_CHARS],
                scrape_status=status,
            )
        )

    return records


def build_report_chain(use_react_prompt: bool = False) -> tuple[ChatPromptTemplate, PydanticOutputParser]:
    parser = PydanticOutputParser(pydantic_object=ResearchReport)

    if use_react_prompt:
        try:
            react_prompt = hub.pull("hwchase17/react")
            # If hub.pull returns a ChatPromptTemplate or compatible prompt, use it.
            return react_prompt, parser
        except Exception:
            # fallback to default prompt if hub.pull not available or incompatible
            pass

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a research analyst. Compare multiple sources, extract facts, and write a concise evidence-based report. "
                "Use only the provided source excerpts. Every factual claim must be grounded in the source IDs given. "
                "If sources disagree, say exactly where they differ. Do not invent facts.\n\n{format_instructions}",
            ),
            (
                "user",
                "Research query: {query}\n\nSources:\n{sources_block}",
            ),
        ]
    )
    return prompt, parser


def compare_sources(query: str, sources: list[SourceRecord], use_react_prompt: bool = False) -> ResearchReport:
    prompt, parser = build_report_chain(use_react_prompt)
    sources_block = []

    for source in sources:
        sources_block.append(
            f"""[{source.source_id}] {source.title}
URL: {source.url}
Scrape status: {source.scrape_status}
Search preview: {source.search_preview}
Scraped excerpt: {source.scraped_excerpt}
"""
        )

    chain = prompt | llm | parser
    return chain.invoke(
        {
            "query": query,
            "sources_block": "\n".join(sources_block),
            "format_instructions": parser.get_format_instructions(),
        }
    )


def render_citation_list(source_ids: list[int]) -> str:
    unique_ids = sorted(set(source_ids))
    if not unique_ids:
        return "[uncited]"
    return "[" + ", ".join(str(source_id) for source_id in unique_ids) + "]"


def render_text_report(report: ResearchReport, sources: list[SourceRecord]) -> str:
    source_map = {source.source_id: source for source in sources}
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        f"Research Report: {report.query}",
        f"Generated: {generated_at}",
        f"Sources reviewed: {len(sources)}",
        "",
        "Summary:",
        report.summary,
        "",
        "Key Findings:",
    ]

    for index, finding in enumerate(report.key_findings, start=1):
        lines.extend(
            [
                f"{index}. {finding.claim} {render_citation_list(finding.source_ids)}",
                f"   - Rationale: {finding.rationale}",
            ]
        )

    lines.extend(
        [
            "",
            "Source Comparison:",
            "Agreements:",
        ]
    )

    if report.agreements:
        for item in report.agreements:
            lines.append(f"- {item}")
    else:
        lines.append("- No clear agreements identified.")

    lines.extend(["", "Differences:"])

    if report.differences:
        for item in report.differences:
            lines.append(f"- {item}")
    else:
        lines.append("- No major conflicts identified.")

    lines.extend(
        [
            "",
            "Recommended Answer:",
            report.recommended_answer,
            "",
            "Confidence:",
            report.confidence,
            "",
            "Limitations:",
        ]
    )

    if report.limitations:
        for item in report.limitations:
            lines.append(f"- {item}")
    else:
        lines.append("- No explicit limitations noted.")

    lines.extend(["", "Sources:"])

    for source in sources:
        lines.append(f"{source.source_id}. [{source.title}]({source.url})")
        lines.append(f"   - Scrape status: {source_map[source.source_id].scrape_status}")

    return "\n".join(lines)


def text_to_pdf_lines(text_report: str) -> list[str]:
    pdf_lines: list[str] = []

    for raw_line in text_report.splitlines():
        line = clean_text(raw_line)
        if not line:
            pdf_lines.append("")
            continue

        wrapped = textwrap.wrap(
            line,
            width=92,
            break_long_words=False,
            break_on_hyphens=False,
        )
        pdf_lines.extend(wrapped or [""])

    return pdf_lines


def build_pdf_bytes(lines: list[str]) -> bytes:
    page_width = 612
    page_height = 792
    left_margin = 50
    top_margin = 740
    lines_per_page = 45

    pages: list[list[str]] = []
    current_page: list[str] = []

    for line in lines:
        if len(current_page) >= lines_per_page:
            pages.append(current_page)
            current_page = []
        current_page.append(line)

    if current_page or not pages:
        pages.append(current_page)

    def escape_pdf_text(value: str) -> str:
        return value.replace("\\", "\\\\").replace("(", r"\(").replace(")", r"\)")

    object_bodies: dict[int, bytes] = {}
    content_numbers: list[int] = []
    page_numbers: list[int] = []

    catalog_number = 1
    pages_number = 2
    font_number = 3

    for index, page_lines in enumerate(pages):
        content_number = 4 + index * 2
        page_number = 5 + index * 2
        content_numbers.append(content_number)
        page_numbers.append(page_number)

        content_parts = ["BT", "/F1 11 Tf", "14 TL", f"{left_margin} {top_margin} Td"]
        for line_index, line in enumerate(page_lines):
            content_parts.append(f"({escape_pdf_text(line)}) Tj")
            if line_index < len(page_lines) - 1:
                content_parts.append("T*")
        content_parts.append("ET")
        content_stream = "\n".join(content_parts).encode("latin-1", errors="replace")
        object_bodies[content_number] = (
            f"{content_number} 0 obj\n<< /Length {len(content_stream)} >>\nstream\n".encode("latin-1")
            + content_stream
            + b"\nendstream\nendobj\n"
        )

    kids_reference = " ".join(f"{page_number} 0 R" for page_number in page_numbers)
    object_bodies[catalog_number] = (
        f"{catalog_number} 0 obj\n<< /Type /Catalog /Pages {pages_number} 0 R >>\nendobj\n".encode("latin-1")
    )
    object_bodies[pages_number] = (
        f"{pages_number} 0 obj\n<< /Type /Pages /Kids [ {kids_reference} ] /Count {len(page_numbers)} >>\nendobj\n".encode(
            "latin-1"
        )
    )
    object_bodies[font_number] = (
        f"{font_number} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode("latin-1")
    )

    for index, page_number in enumerate(page_numbers):
        content_number = content_numbers[index]
        object_bodies[page_number] = (
            f"{page_number} 0 obj\n<< /Type /Page /Parent {pages_number} 0 R /MediaBox [0 0 {page_width} {page_height}] "
            f"/Resources << /Font << /F1 {font_number} 0 R >> >> /Contents {content_number} 0 R >>\nendobj\n".encode(
                "latin-1"
            )
        )

    pdf = bytearray()
    pdf.extend(b"%PDF-1.4\n")
    offsets: list[int] = [0]

    max_object_number = max(object_bodies)
    for object_number in range(1, max_object_number + 1):
        offsets.append(len(pdf))
        pdf.extend(object_bodies[object_number])

    xref_start = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")

    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        (
            "trailer\n"
            f"<< /Size {len(offsets)} /Root {catalog_number} 0 R >>\n"
            f"startxref\n{xref_start}\n"
            "%%EOF\n"
        ).encode("latin-1")
    )

    return bytes(pdf)


def export_reports(query: str, text_report: str, structured_report: ResearchReport) -> tuple[Path, Path]:
    REPORT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    stem = f"{stamp}_{slugify(query)}"

    json_path = REPORT_DIR / f"{stem}.json"
    pdf_path = REPORT_DIR / f"{stem}.pdf"

    json_path.write_text(structured_report.model_dump_json(indent=2), encoding="utf-8")

    # Prefer the styled PDF renderer; fall back to the basic builder on error.
    try:
        pdf_design.create_pdf(pdf_path, text_report, structured_report.model_dump())
    except Exception:
        pdf_bytes = build_pdf_bytes(text_to_pdf_lines(text_report))
        pdf_path.write_bytes(pdf_bytes)

    return json_path, pdf_path


def run_research_workflow(query: str, use_react_prompt: bool = False) -> dict[str, object]:
    sources = gather_sources(query)
    if not sources:
        raise RuntimeError("No sources were found for the query")

    structured_report = compare_sources(query, sources, use_react_prompt)
    text_report = render_text_report(structured_report, sources)
    json_path, pdf_path = export_reports(query, text_report, structured_report)

    return {
        "query": query,
        "structured_report": structured_report.model_dump(),
        "json_path": str(json_path),
        "pdf_path": str(pdf_path),
        "text_report": text_report,
        "sources": [source.model_dump() for source in sources],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-page research workflow with citations and PDF export")
    parser.add_argument("query", nargs="?", help="Research query to investigate")
    parser.add_argument(
        "--use-react-prompt",
        action="store_true",
        dest="use_react_prompt",
        help="Use the hwchase17/react prompt from the LangChain hub when available",
    )
    return parser.parse_args()


def get_query_from_user(args: argparse.Namespace) -> str:
    if args.query:
        return args.query.strip()

    query = input("Enter what you want to search about: ").strip()
    if not query:
        raise ValueError("Search query cannot be empty")
    return query


def main() -> None:
    args = parse_args()
    query = get_query_from_user(args)
    result = run_research_workflow(query, use_react_prompt=bool(getattr(args, "use_react_prompt", False)))

    print("\n========================")
    print(result["text_report"])
    print("\n========================")
    print(f"Structured output: {result['json_path']}")
    print(f"PDF export: {result['pdf_path']}")


if __name__ == "__main__":
    main()
