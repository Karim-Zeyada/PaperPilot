"""Local PDF and raw text ingestion utilities (strictly local, no external arXiv fetching)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from paperpilot.schemas import PaperDocument, SectionBlock, SentenceSpan

_ABBREVIATIONS = (
    "et al.",
    "e.g.",
    "i.e.",
    "Fig.",
    "Figs.",
    "Eq.",
    "Eqs.",
    "Tab.",
    "Sec.",
    "Dr.",
    "Prof.",
    "vs.",
    "No.",
    "Vol.",
    "al.",
    "cf.",
    "resp.",
    "approx.",
)

_STOP_HEADINGS = {"references", "bibliography", "reference"}

_HEADING_PATTERN = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+)?"
    r"(abstract|introduction|background|related\s+work|literature\s+review|"
    r"method(?:s|ology)?|proposed\s+(?:method|approach|framework)|approach|model|architecture|"
    r"experiment(?:s|\s+setup)?|experimental\s+setup|evaluation|materials\s+and\s+methods|"
    r"result(?:s)?|results\s+and\s+discussion|discussion|analysis|"
    r"conclusion(?:s)?|limitations|acknowledg(?:e)?ments?|references|bibliography)\s*:?\s*$",
    re.IGNORECASE,
)


def _make_paper_id(seed_text: str) -> str:
    """Create a deterministic short identifier for a paper."""
    return hashlib.sha1(seed_text.encode("utf-8", errors="ignore")).hexdigest()[:12]


def clean_extracted_text(text: str) -> str:
    """Normalize line-break hyphenation and extraneous whitespace while preserving paragraphs."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words hyphenated across line breaks (e.g., "trans-\nformer" -> "transformer").
    normalized = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", normalized)
    # Collapse single newlines inside paragraphs while preserving blank-line paragraph breaks.
    paragraphs = re.split(r"\n\s*\n", normalized)
    cleaned_paragraphs: list[str] = []
    for para in paragraphs:
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in para.splitlines()]
        joined = " ".join(line for line in lines if line)
        if joined:
            cleaned_paragraphs.append(joined)
    return "\n\n".join(cleaned_paragraphs)


def _protect_tokens(text: str) -> str:
    """Temporarily replace periods inside academic abbreviations and decimals with a sentinel."""
    sentinel = "\u2063"
    protected = text
    for abbr in _ABBREVIATIONS:
        escaped = re.escape(abbr)
        replacement = abbr.replace(".", sentinel)
        protected = re.sub(rf"(?i)\b{escaped}", replacement, protected)
    # Protect decimal numbers such as 94.2 or 0.05 and initials such as A. Vaswani.
    protected = re.sub(r"(\d)\.(\d)", rf"\1{sentinel}\2", protected)
    protected = re.sub(r"\b([A-Z])\.(\s+[A-Z][a-z]+)", rf"\1{sentinel}\2", protected)
    return protected


def split_academic_sentences(text: str) -> list[str]:
    """Split scientific prose into sentences without breaking on abbreviations or decimals."""
    cleaned = clean_extracted_text(text)
    if not cleaned:
        return []

    sentences: list[str] = []
    for paragraph in cleaned.split("\n\n"):
        protected = _protect_tokens(paragraph)
        raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])", protected)
        for part in raw_parts:
            restored = part.replace("\u2063", ".").strip()
            if restored:
                sentences.append(restored)
    return sentences


def _normalize_heading_title(raw_heading: str) -> str:
    """Strip numbering prefixes and normalize casing for detected section headings."""
    stripped = re.sub(r"^\s*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+)", "", raw_heading).strip()
    stripped = stripped.rstrip(":").strip()
    return stripped.title()


def detect_sections(pages: list[tuple[int, str]]) -> list[SectionBlock]:
    """Detect academic sections across (page_num, page_text) tuples, stopping before References."""
    if not pages:
        return []

    sections: list[SectionBlock] = []
    current_title = "Body"
    current_lines: list[str] = []
    page_start = pages[0][0]
    page_end = pages[0][0]
    stopped_at_refs = False

    for page_num, page_text in pages:
        if stopped_at_refs:
            break
        normalized = page_text.replace("\r\n", "\n").replace("\r", "\n")
        normalized = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", normalized)

        for raw_line in normalized.splitlines():
            line = re.sub(r"[ \t]+", " ", raw_line).strip()
            if not line:
                if current_lines and current_lines[-1] != "":
                    current_lines.append("")
                continue

            match = _HEADING_PATTERN.match(line)
            if match:
                heading_key = match.group(1).lower().strip()
                if heading_key in _STOP_HEADINGS:
                    stopped_at_refs = True
                    break

                body_text = clean_extracted_text("\n".join(current_lines))
                if body_text:
                    sections.append(
                        SectionBlock(
                            title=current_title,
                            text=body_text,
                            page_start=page_start,
                            page_end=page_end,
                        )
                    )
                current_title = _normalize_heading_title(line)
                current_lines = []
                page_start = page_num
                page_end = page_num
                continue

            current_lines.append(line)
            page_end = page_num

    trailing_text = clean_extracted_text("\n".join(current_lines))
    if trailing_text:
        sections.append(
            SectionBlock(
                title=current_title,
                text=trailing_text,
                page_start=page_start,
                page_end=page_end,
            )
        )

    return sections


def _build_sentences_from_sections(paper_id: str, sections: list[SectionBlock]) -> list[SentenceSpan]:
    """Flatten section blocks into indexed SentenceSpan objects."""
    spans: list[SentenceSpan] = []
    running_idx = 0
    for sec in sections:
        for sent_text in split_academic_sentences(sec.text):
            spans.append(
                SentenceSpan(
                    sentence_id=f"{paper_id}_s{running_idx:04d}",
                    paper_id=paper_id,
                    section=sec.title,
                    page=sec.page_start,
                    index=running_idx,
                    text=sent_text,
                )
            )
            running_idx += 1
    return spans


def ingest_text(
    text: str,
    title: str = "Untitled Paper",
    paper_id: str | None = None,
    source_filename: str = "pasted_text.txt",
) -> PaperDocument:
    """Ingest raw scientific text or an abstract into a normalized PaperDocument."""
    pid = paper_id or _make_paper_id(f"{title}::{text[:200]}")
    sections = detect_sections([(1, text)])
    if not sections:
        cleaned = clean_extracted_text(text)
        if cleaned:
            sections = [SectionBlock(title="Abstract", text=cleaned, page_start=1, page_end=1)]
    sentences = _build_sentences_from_sections(pid, sections)
    full_text = "\n\n".join(f"## {sec.title}\n{sec.text}" for sec in sections)
    return PaperDocument(
        paper_id=pid,
        title=title.strip() or "Untitled Paper",
        source_filename=source_filename,
        sections=sections,
        sentences=sentences,
        full_text=full_text,
    )


def _infer_pdf_title(metadata_title: str | None, first_page_text: str, fallback_stem: str) -> str:
    """Pick the cleanest available title from PDF metadata or opening lines."""
    if metadata_title:
        cleaned_meta = re.sub(r"\s+", " ", metadata_title).strip()
        if len(cleaned_meta) >= 6 and not cleaned_meta.lower().startswith("microsoft word"):
            return cleaned_meta

    for line in first_page_text.splitlines():
        candidate = re.sub(r"\s+", " ", line).strip()
        if 8 <= len(candidate) <= 180 and not _HEADING_PATTERN.match(candidate):
            return candidate
    return fallback_stem


def ingest_pdf(pdf_path: str | Path, paper_id: str | None = None) -> PaperDocument:
    """Extract text from a local PDF file using PyMuPDF and build a PaperDocument."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"Local PDF not found: {path}")

    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError(
            "PyMuPDF ('pymupdf') is required for local PDF ingestion. "
            "Install it with `pip install pymupdf` or run scripts/setup_existing_venv.ps1 -InstallMissing."
        ) from exc

    pages: list[tuple[int, str]] = []
    meta_title: str | None = None
    with fitz.open(str(path)) as doc:
        meta_title = (doc.metadata or {}).get("title")
        for idx, page in enumerate(doc, start=1):
            blocks = page.get_text("blocks")
            # Sort top-to-bottom, left-to-right to keep reading order clean.
            ordered_blocks = sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))
            page_text = "\n".join(str(b[4]).strip() for b in ordered_blocks if len(b) > 4 and str(b[4]).strip())
            pages.append((idx, page_text))

    first_page_text = pages[0][1] if pages else ""
    title = _infer_pdf_title(meta_title, first_page_text, path.stem)
    pid = paper_id or _make_paper_id(f"{path.name}::{title}")
    sections = detect_sections(pages)
    sentences = _build_sentences_from_sections(pid, sections)
    full_text = "\n\n".join(f"## {sec.title}\n{sec.text}" for sec in sections)

    return PaperDocument(
        paper_id=pid,
        title=title,
        source_filename=path.name,
        sections=sections,
        sentences=sentences,
        full_text=full_text,
    )
