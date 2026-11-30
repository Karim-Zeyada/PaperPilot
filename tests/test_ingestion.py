"""Unit tests for local PDF/text ingestion and academic sentence splitting."""

import unittest

from paperpilot.data.ingestion import (
    clean_extracted_text,
    detect_sections,
    ingest_text,
    split_academic_sentences,
)


class IngestionTests(unittest.TestCase):
    def test_clean_extracted_text_rejoins_hyphenated_linebreaks(self) -> None:
        raw = "Scien-\ntific trans-\nformers improve\n\nNew paragraph   here."
        cleaned = clean_extracted_text(raw)
        self.assertEqual(cleaned, "Scientific transformers improve\n\nNew paragraph here.")

    def test_split_academic_sentences_protects_abbreviations_and_decimals(self) -> None:
        text = (
            "Vaswani et al. introduced the Transformer, e.g., in Fig. 1 and Eq. 2. "
            "It achieved 94.2 F1 (p < 0.05) on WMT14. "
            "Dr. Smith confirmed these gains."
        )
        sents = split_academic_sentences(text)
        self.assertEqual(len(sents), 3)
        self.assertTrue(sents[0].startswith("Vaswani et al."))
        self.assertIn("94.2", sents[1])
        self.assertTrue(sents[2].startswith("Dr. Smith"))

    def test_detect_sections_stops_before_references(self) -> None:
        pages = [
            (
                1,
                "Abstract\nWe propose PaperPilot.\n\n1. Introduction\nBackground text here.\n",
            ),
            (
                2,
                "2. Methods\nWe train SciBERT.\n\nReferences\n[1] Beltagy et al. 2019.\n",
            ),
        ]
        sections = detect_sections(pages)
        titles = [s.title for s in sections]
        self.assertEqual(titles, ["Abstract", "Introduction", "Methods"])
        joined = " ".join(s.text for s in sections)
        self.assertNotIn("Beltagy", joined)

    def test_ingest_text_builds_document_with_sentence_spans(self) -> None:
        raw = "Abstract\nWe evaluate SciBERT. It achieves 67.57 F1.\n\nConclusion\nDomain pretraining helps."
        doc = ingest_text(raw, title="SciBERT Study", paper_id="p_test")
        self.assertEqual(doc.paper_id, "p_test")
        self.assertEqual(doc.title, "SciBERT Study")
        self.assertEqual([s.title for s in doc.sections], ["Abstract", "Conclusion"])
        self.assertEqual(len(doc.sentences), 3)
        self.assertEqual(doc.sentences[2].section, "Conclusion")


if __name__ == "__main__":
    unittest.main()
