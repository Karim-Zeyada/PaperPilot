"""Model inference wrappers and structured paper extraction utilities."""

from paperpilot.models.discourse import DiscourseClassifier, HeuristicDiscourseFallback
from paperpilot.models.ner import (
    ScientificNERExtractor,
    build_comparison_matrix,
    decode_bio_entities,
    extract_paper_card,
)

__all__ = [
    "DiscourseClassifier",
    "HeuristicDiscourseFallback",
    "ScientificNERExtractor",
    "build_comparison_matrix",
    "decode_bio_entities",
    "extract_paper_card",
]
