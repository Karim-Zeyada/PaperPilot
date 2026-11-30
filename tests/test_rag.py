"""Unit tests for discourse-aware chunking, BM25, RRF, metrics, and offline RAG synthesis."""

import unittest

from paperpilot.data.ingestion import ingest_text
from paperpilot.models.discourse import HeuristicDiscourseFallback
from paperpilot.rag.generator import GroundedAnswerGenerator, compute_citation_coverage
from paperpilot.rag.retriever import (
    HybridPaperRetriever,
    build_discourse_chunks,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    reciprocal_rank_fusion,
)
from paperpilot.schemas import Citation


class RagPipelineTests(unittest.TestCase):
    def test_discourse_chunks_and_bm25_role_filtering(self) -> None:
        doc1 = ingest_text(
            "Abstract\nSciBERT is pretrained on 1.14M papers.\n\n"
            "Method\nWe use a 31k scivocab WordPiece tokenizer.\n\n"
            "Results\nSciBERT achieves 67.57 F1 on SciERC.",
            title="SciBERT Paper",
            paper_id="p_scibert",
        )
        doc2 = ingest_text(
            "Method\nWe combine BM25 with Reciprocal Rank Fusion and Cross-Encoder reranking.\n\n"
            "Results\nHybrid RRF improves MRR@5 on PubMed 20k RCT.",
            title="Hybrid RAG Paper",
            paper_id="p_rag",
        )
        fallback = HeuristicDiscourseFallback()
        fallback.annotate_document(doc1)
        fallback.annotate_document(doc2)

        chunks = build_discourse_chunks(doc1, max_chars=250) + build_discourse_chunks(doc2, max_chars=250)
        retriever = HybridPaperRetriever(persist_dir=None, use_dense=False, use_reranker=False)
        retriever.add_chunks(chunks)

        hits = retriever.search("What WordPiece vocabulary does SciBERT use?", top_k=3, mode="bm25")
        self.assertTrue(len(hits) >= 1)
        self.assertEqual(hits[0].paper_id, "p_scibert")

        method_only = retriever.search(
            "SciBERT",
            top_k=5,
            mode="bm25",
            discourse_roles=["METHOD"],
        )
        self.assertTrue(all("METHOD" in c.roles or c.dominant_role == "METHOD" for c in method_only))

    def test_rrf_and_ir_metrics(self) -> None:
        fused = reciprocal_rank_fusion(
            bm25_ids=["c2", "c1", "c3"],
            dense_ids=["c1", "c3", "c2"],
            k=60,
            alpha=0.5,
        )
        self.assertEqual(fused[0][0], "c1")

        retrieved = ["c2", "c1", "c4"]
        relevant = {"c1", "c3"}
        self.assertAlmostEqual(compute_recall_at_k(retrieved, relevant, k=3), 0.5)
        self.assertAlmostEqual(compute_mrr(retrieved, relevant, k=3), 0.5)
        self.assertGreater(compute_ndcg_at_k(retrieved, relevant, k=3), 0.0)

    def test_grounded_generator_extractive_fallback_and_citation_coverage(self) -> None:
        doc = ingest_text(
            "Results\nSciBERT reaches 67.57 F1 on SciERC.",
            title="SciBERT Paper",
            paper_id="p_scibert",
        )
        HeuristicDiscourseFallback().annotate_document(doc)
        chunks = build_discourse_chunks(doc)
        chunks[0].score = 0.91

        gen = GroundedAnswerGenerator(provider="extractive")
        resp = gen.generate("What F1 does SciBERT reach?", chunks)
        self.assertEqual(resp.provider, "extractive")
        self.assertIn("[SciBERT Paper, p.1,", resp.answer)
        self.assertAlmostEqual(resp.citation_coverage, 1.0)

        manual_cov = compute_citation_coverage(
            "SciBERT reaches 67.57 F1 [SciBERT Paper, p.1, RESULT]. Uncited claim here.",
            [Citation("p_scibert", "SciBERT Paper", "Results", 1, "RESULT", "...", 0.9)],
        )
        self.assertAlmostEqual(manual_cov, 0.5)


if __name__ == "__main__":
    unittest.main()
