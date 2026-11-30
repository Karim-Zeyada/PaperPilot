"""Discourse-aware hybrid RAG retrieval, evaluation metrics, and pluggable answer generation."""

from paperpilot.rag.generator import (
    GroundedAnswerGenerator,
    build_rag_prompt,
    compute_citation_coverage,
)
from paperpilot.rag.retriever import (
    HybridPaperRetriever,
    SimpleBM25Index,
    build_discourse_chunks,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    reciprocal_rank_fusion,
)

__all__ = [
    "GroundedAnswerGenerator",
    "HybridPaperRetriever",
    "SimpleBM25Index",
    "build_discourse_chunks",
    "build_rag_prompt",
    "compute_citation_coverage",
    "compute_mrr",
    "compute_ndcg_at_k",
    "compute_recall_at_k",
    "reciprocal_rank_fusion",
]
