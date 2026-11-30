"""Scientific NER decoding, SciBERT NER inference, and PaperCard aggregation."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from paperpilot.data.datasets import DISCOURSE_LABELS, SCIERC_ID2TAG
from paperpilot.schemas import EntitySpan, PaperCard, PaperDocument


def decode_bio_entities(
    tokens: list[str],
    tags: list[str],
    confidences: list[float] | None = None,
) -> list[EntitySpan]:
    """Decode token-level BIO tags into EntitySpan objects, handling orphan I- tags safely."""
    if not tokens or len(tokens) != len(tags):
        return []

    # Reconstruct character offsets by joining tokens with single spaces.
    char_starts: list[int] = []
    char_ends: list[int] = []
    cursor = 0
    for tok in tokens:
        char_starts.append(cursor)
        cursor += len(tok)
        char_ends.append(cursor)
        cursor += 1  # separating space

    entities: list[EntitySpan] = []
    active_label: str | None = None
    start_tok: int | None = None
    span_tokens: list[str] = []
    span_confs: list[float] = []

    def _flush(end_tok: int) -> None:
        nonlocal active_label, start_tok, span_tokens, span_confs
        if active_label is not None and start_tok is not None and span_tokens:
            avg_conf = sum(span_confs) / len(span_confs) if span_confs else None
            entities.append(
                EntitySpan(
                    text=" ".join(span_tokens),
                    label=active_label,
                    start_char=char_starts[start_tok],
                    end_char=char_ends[end_tok],
                    start_token=start_tok,
                    end_token=end_tok,
                    confidence=avg_conf,
                )
            )
        active_label = None
        start_tok = None
        span_tokens = []
        span_confs = []

    for idx, (tok, tag) in enumerate(zip(tokens, tags)):
        conf = confidences[idx] if confidences is not None and idx < len(confidences) else None
        if tag == "O" or "-" not in tag:
            if active_label is not None:
                _flush(idx - 1)
            continue

        prefix, etype = tag.split("-", 1)
        if prefix == "B":
            if active_label is not None:
                _flush(idx - 1)
            active_label = etype
            start_tok = idx
            span_tokens = [tok]
            span_confs = [conf] if conf is not None else []
        elif prefix == "I":
            if active_label == etype:
                span_tokens.append(tok)
                if conf is not None:
                    span_confs.append(conf)
            else:
                # Orphan I-X or mismatched entity type starts a clean new span.
                if active_label is not None:
                    _flush(idx - 1)
                active_label = etype
                start_tok = idx
                span_tokens = [tok]
                span_confs = [conf] if conf is not None else []
        else:
            if active_label is not None:
                _flush(idx - 1)

    if active_label is not None:
        _flush(len(tokens) - 1)

    return entities


class ScientificNERExtractor:
    """Inference wrapper for fine-tuned SciBERT token classification on SciERC."""

    def __init__(self, model_dir: str | Path, device: str | None = None, max_length: int = 384) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"NER model directory not found: {self.model_dir}")

        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForTokenClassification.from_pretrained(str(self.model_dir)).to(self.device)
        self.model.eval()

    @staticmethod
    def tokenize_words(text: str) -> list[str]:
        """Whitespace + punctuation tokenizer matching SciERC word granularity."""
        return re.findall(r"\w+|[^\w\s]", text)

    def predict_sentence_entities(self, sentence_text: str) -> list[EntitySpan]:
        """Run word-aligned token classification on a single sentence and decode BIO spans."""
        words = self.tokenize_words(sentence_text)
        if not words:
            return []

        encoded = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        word_ids = encoded.word_ids(batch_index=0)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        id2label = getattr(self.model.config, "id2label", None) or SCIERC_ID2TAG
        with self.torch.no_grad():
            logits = self.model(**encoded).logits[0]
            probs = self.torch.softmax(logits, dim=-1)
            confs, pred_ids = self.torch.max(probs, dim=-1)

        word_tags: list[str] = ["O"] * len(words)
        word_confs: list[float] = [0.0] * len(words)
        seen_words: set[int] = set()
        for sub_idx, w_idx in enumerate(word_ids):
            if w_idx is None or w_idx in seen_words:
                continue
            seen_words.add(w_idx)
            pid = int(pred_ids[sub_idx].item())
            word_tags[w_idx] = str(id2label.get(pid) or id2label.get(str(pid)) or "O")
            word_confs[w_idx] = float(confs[sub_idx].item())

        return decode_bio_entities(words, word_tags, word_confs)

    def extract_document_entities(self, doc: PaperDocument) -> list[EntitySpan]:
        """Extract all scientific entities across every sentence in a PaperDocument."""
        all_entities: list[EntitySpan] = []
        for sent in doc.sentences:
            all_entities.extend(self.predict_sentence_entities(sent.text))
        return all_entities


def _top_unique_terms(entities: list[EntitySpan], target_label: str, limit: int = 8) -> list[str]:
    """Return top deduplicated entity strings (case-insensitive) ordered by frequency."""
    counts: Counter[str] = Counter()
    canonical_display: dict[str, str] = {}
    for ent in entities:
        if ent.label != target_label:
            continue
        cleaned = re.sub(r"\s+", " ", ent.text).strip(" .,:;")
        if len(cleaned) < 2:
            continue
        key = cleaned.lower()
        counts[key] += 1
        if key not in canonical_display or len(cleaned) > len(canonical_display[key]):
            canonical_display[key] = cleaned

    return [canonical_display[key] for key, _ in counts.most_common(limit)]


def extract_paper_card(
    doc: PaperDocument,
    entities: list[EntitySpan],
    max_terms_per_category: int = 8,
    max_findings: int = 3,
) -> PaperCard:
    """Aggregate extracted SciERC entities and Discourse roles into a structured PaperCard."""
    role_counts: dict[str, int] = {role: 0 for role in DISCOURSE_LABELS}
    result_sentences: list[tuple[float, str]] = []
    conclusion_sentences: list[tuple[float, str]] = []

    for sent in doc.sentences:
        role = sent.discourse_role
        if role in role_counts:
            role_counts[role] += 1
        conf = sent.discourse_confidence if sent.discourse_confidence is not None else 0.5
        if role == "RESULT":
            result_sentences.append((conf, sent.text))
        elif role == "CONCLUSION_OTHER":
            conclusion_sentences.append((conf, sent.text))

    result_sentences.sort(key=lambda item: -item[0])
    conclusion_sentences.sort(key=lambda item: -item[0])
    combined_findings = [text for _, text in result_sentences] + [text for _, text in conclusion_sentences]
    if not combined_findings and doc.sentences:
        combined_findings = [s.text for s in doc.sentences[:max_findings]]

    other_terms = _top_unique_terms(entities, "OtherScientificTerm", limit=max_terms_per_category)
    if len(other_terms) < max_terms_per_category:
        generics = _top_unique_terms(entities, "Generic", limit=max_terms_per_category - len(other_terms))
        existing_lower = {t.lower() for t in other_terms}
        for term in generics:
            if term.lower() not in existing_lower:
                other_terms.append(term)

    return PaperCard(
        paper_id=doc.paper_id,
        title=doc.title,
        tasks=_top_unique_terms(entities, "Task", limit=max_terms_per_category),
        methods=_top_unique_terms(entities, "Method", limit=max_terms_per_category),
        datasets=_top_unique_terms(entities, "Material", limit=max_terms_per_category),
        metrics=_top_unique_terms(entities, "Metric", limit=max_terms_per_category),
        other_terms=other_terms,
        discourse_counts=role_counts,
        key_findings=combined_findings[:max_findings],
    )


def build_comparison_matrix(cards: list[PaperCard]) -> list[dict[str, str]]:
    """Build multi-paper comparison table rows from structured PaperCard objects."""
    rows: list[dict[str, str]] = []
    for card in cards:
        rows.append(
            {
                "Paper": card.title,
                "Tasks": ", ".join(card.tasks[:4]) or "—",
                "Methods": ", ".join(card.methods[:5]) or "—",
                "Datasets": ", ".join(card.datasets[:4]) or "—",
                "Metrics": ", ".join(card.metrics[:4]) or "—",
                "Key Result": card.key_findings[0] if card.key_findings else "—",
            }
        )
    return rows
