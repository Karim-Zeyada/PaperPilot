"""Unit tests for CSAbstruct, PubMed 20k RCT, and SciERC dataset parsers."""

import json
import unittest

from paperpilot.data.datasets import (
    DISCOURSE_LABELS,
    normalize_discourse_label,
    parse_csabstruct_jsonl,
    parse_pubmed_rct_lines,
    scierc_doc_to_bio_sentences,
)


class DatasetParserTests(unittest.TestCase):
    def test_normalize_discourse_label_unifies_taxonomies(self) -> None:
        self.assertEqual(normalize_discourse_label("background"), "BACKGROUND")
        self.assertEqual(normalize_discourse_label("OBJECTIVE"), "OBJECTIVE")
        self.assertEqual(normalize_discourse_label("methods"), "METHOD")
        self.assertEqual(normalize_discourse_label("RESULTS"), "RESULT")
        self.assertEqual(normalize_discourse_label("other"), "CONCLUSION_OTHER")
        self.assertEqual(normalize_discourse_label("CONCLUSIONS"), "CONCLUSION_OTHER")
        with self.assertRaises(ValueError):
            normalize_discourse_label("unknown_role")

    def test_parse_csabstruct_jsonl(self) -> None:
        sample = json.dumps(
            {
                "abstract_id": "cs_42",
                "sentences": ["First sentence.", "Second sentence."],
                "labels": ["background", "other"],
            }
        )
        rows = parse_csabstruct_jsonl([sample])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["domain"], "cs")
        self.assertEqual(rows[0]["label"], "BACKGROUND")
        self.assertEqual(rows[1]["label"], "CONCLUSION_OTHER")
        self.assertIn(rows[1]["label"], DISCOURSE_LABELS)

    def test_parse_pubmed_rct_lines(self) -> None:
        lines = [
            "###12345",
            "BACKGROUND\tMedical context sentence.",
            "METHODS\tWe conducted a randomized trial.",
            "CONCLUSIONS\tTreatment was effective.",
            "",
        ]
        rows = parse_pubmed_rct_lines(lines)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["doc_id"], "12345")
        self.assertEqual(rows[1]["label"], "METHOD")
        self.assertEqual(rows[2]["label"], "CONCLUSION_OTHER")
        self.assertEqual(rows[2]["domain"], "biomedical")

    def test_scierc_cumulative_offsets_and_longest_span_resolution(self) -> None:
        # Sentence 0 has 4 tokens (offsets 0..3); Sentence 1 starts at cumulative offset 4.
        # In Sentence 1, [4, 6, "Task"] ("neural machine translation") overlaps [5, 6, "Task"] ("machine translation").
        doc = {
            "doc_key": "doc_1",
            "sentences": [
                ["We", "use", "SciBERT", "."],
                ["Neural", "machine", "translation", "improves", "BLEU", "."],
            ],
            "ner": [
                [[2, 2, "Method"]],
                [[4, 6, "Task"], [5, 6, "Task"], [8, 8, "Metric"]],
            ],
        }
        bio_sents, stats = scierc_doc_to_bio_sentences(doc)
        self.assertEqual(len(bio_sents), 2)
        self.assertEqual(bio_sents[0]["ner_tags"], ["O", "O", "B-Method", "O"])
        self.assertEqual(
            bio_sents[1]["ner_tags"],
            ["B-Task", "I-Task", "I-Task", "O", "B-Metric", "O"],
        )
        self.assertEqual(stats["total_spans"], 4)
        self.assertEqual(stats["kept_spans"], 3)
        self.assertEqual(stats["dropped_nested_spans"], 1)


if __name__ == "__main__":
    unittest.main()
