"""Data ingestion and dataset parsing utilities for PaperPilot."""

from paperpilot.data.datasets import (
    DISCOURSE_ID2LABEL,
    DISCOURSE_LABEL2ID,
    DISCOURSE_LABELS,
    SCIERC_BIO_TAGS,
    SCIERC_ENTITY_TYPES,
    SCIERC_ID2TAG,
    SCIERC_TAG2ID,
    build_unified_discourse_splits,
    load_csabstruct_dataset,
    load_pubmed_rct_dataset,
    load_scierc_dataset,
    normalize_discourse_label,
    parse_csabstruct_jsonl,
    parse_pubmed_rct_lines,
    scierc_doc_to_bio_sentences,
)
from paperpilot.data.ingestion import (
    clean_extracted_text,
    detect_sections,
    ingest_pdf,
    ingest_text,
    split_academic_sentences,
)

__all__ = [
    "DISCOURSE_ID2LABEL",
    "DISCOURSE_LABEL2ID",
    "DISCOURSE_LABELS",
    "SCIERC_BIO_TAGS",
    "SCIERC_ENTITY_TYPES",
    "SCIERC_ID2TAG",
    "SCIERC_TAG2ID",
    "build_unified_discourse_splits",
    "clean_extracted_text",
    "detect_sections",
    "ingest_pdf",
    "ingest_text",
    "load_csabstruct_dataset",
    "load_pubmed_rct_dataset",
    "load_scierc_dataset",
    "normalize_discourse_label",
    "parse_csabstruct_jsonl",
    "parse_pubmed_rct_lines",
    "scierc_doc_to_bio_sentences",
    "split_academic_sentences",
]
