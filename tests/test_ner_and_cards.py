"""Unit tests for BIO entity decoding, PaperCard extraction, and comparison matrices."""

import unittest

from paperpilot.data.ingestion import ingest_text
from paperpilot.models.discourse import HeuristicDiscourseFallback
from paperpilot.models.ner import (
    build_comparison_matrix,
    decode_bio_entities,
    extract_paper_card,
)
from paperpilot.schemas import EntitySpan


class NerAndCardTests(unittest.TestCase):
    def test_decode_bio_entities_handles_multi_token_and_orphan_i_tags(self) -> None:
        tokens = ["SciBERT", "on", "neural", "machine", "translation", "beats", "F1"]
        tags = ["B-Method", "O", "B-Task", "I-Task", "I-Task", "O", "I-Metric"]
        confs = [0.95, 0.99, 0.90, 0.92, 0.94, 0.99, 0.88]

        entities = decode_bio_entities(tokens, tags, confs)
        self.assertEqual(len(entities), 3)
        self.assertEqual((entities[0].text, entities[0].label), ("SciBERT", "Method"))
        self.assertEqual((entities[1].text, entities[1].label), ("neural machine translation", "Task"))
        self.assertEqual((entities[2].text, entities[2].label), ("F1", "Metric"))
        self.assertAlmostEqual(entities[1].confidence or 0.0, 0.92, places=4)

    def test_extract_paper_card_and_comparison_matrix(self) -> None:
        doc = ingest_text(
            "We propose a novel reranker for scientific QA. "
            "We evaluate BM25 and SciBERT on SciERC. "
            "Our pipeline outperforms BERT-base by 4.2 F1.",
            title="Reranker Paper",
            paper_id="p1",
        )
        HeuristicDiscourseFallback().annotate_document(doc)
        entities = [
            EntitySpan("scientific QA", "Task", 0, 13),
            EntitySpan("SciBERT", "Method", 0, 7),
            EntitySpan("SciBERT", "Method", 0, 7),
            EntitySpan("SciERC", "Material", 0, 6),
            EntitySpan("F1", "Metric", 0, 2),
        ]
        card = extract_paper_card(doc, entities)
        self.assertEqual(card.methods, ["SciBERT"])
        self.assertEqual(card.datasets, ["SciERC"])
        self.assertEqual(card.metrics, ["F1"])
        self.assertTrue(len(card.key_findings) >= 1)

        matrix = build_comparison_matrix([card])
        self.assertEqual(len(matrix), 1)
        self.assertEqual(matrix[0]["Paper"], "Reranker Paper")
        self.assertIn("SciBERT", matrix[0]["Methods"])


if __name__ == "__main__":
    unittest.main()
