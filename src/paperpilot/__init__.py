"""PaperPilot core package for scientific paper parsing, NLP models, and hybrid RAG."""

from paperpilot.schemas import (
    Citation,
    EntitySpan,
    PaperCard,
    PaperDocument,
    RAGResponse,
    RetrievedChunk,
    SectionBlock,
    SentenceSpan,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Citation",
    "EntitySpan",
    "PaperCard",
    "PaperDocument",
    "RAGResponse",
    "RetrievedChunk",
    "SectionBlock",
    "SentenceSpan",
]
