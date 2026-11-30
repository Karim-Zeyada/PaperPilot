"""Canonical dataclasses shared across notebooks, backend services, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class SectionBlock:
    """Represents a logical section detected within a scientific paper."""

    title: str
    text: str
    page_start: int
    page_end: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize section block to dictionary."""
        return asdict(self)


@dataclass(slots=True)
class SentenceSpan:
    """Represents a single sentence along with optional discourse role annotations."""

    sentence_id: str
    paper_id: str
    section: str
    page: int
    index: int
    text: str
    discourse_role: str | None = None
    discourse_confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize sentence span to dictionary."""
        return asdict(self)


@dataclass(slots=True)
class EntitySpan:
    """Represents a SciERC scientific named entity span."""

    text: str
    label: str
    start_char: int
    end_char: int
    start_token: int | None = None
    end_token: int | None = None
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize entity span to dictionary."""
        return asdict(self)


@dataclass(slots=True)
class PaperDocument:
    """Normalized representation of an ingested local PDF or pasted text paper."""

    paper_id: str
    title: str
    source_filename: str
    sections: list[SectionBlock] = field(default_factory=list)
    sentences: list[SentenceSpan] = field(default_factory=list)
    full_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize paper document to dictionary."""
        return asdict(self)


@dataclass(slots=True)
class PaperCard:
    """Structured extraction summary built from Dual SciBERT annotations."""

    paper_id: str
    title: str
    tasks: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    other_terms: list[str] = field(default_factory=list)
    discourse_counts: dict[str, int] = field(default_factory=dict)
    key_findings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize paper card to dictionary."""
        return asdict(self)


@dataclass(slots=True)
class RetrievedChunk:
    """Discourse-aware passage chunk used for BM25, ChromaDB, and Cross-Encoder reranking."""

    chunk_id: str
    paper_id: str
    paper_title: str
    section: str
    page: int
    text: str
    dominant_role: str
    roles: list[str] = field(default_factory=list)
    score: float = 0.0
    bm25_rank: int | None = None
    dense_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize retrieved chunk to dictionary."""
        return asdict(self)


@dataclass(slots=True)
class Citation:
    """Grounded citation linking an answer claim back to a specific paper passage."""

    paper_id: str
    paper_title: str
    section: str
    page: int
    dominant_role: str
    snippet: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize citation to dictionary."""
        return asdict(self)


@dataclass(slots=True)
class RAGResponse:
    """Final multi-paper RAG output with provenance and citation coverage."""

    question: str
    answer: str
    provider: str
    citations: list[Citation] = field(default_factory=list)
    citation_coverage: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize RAG response to dictionary."""
        return asdict(self)
