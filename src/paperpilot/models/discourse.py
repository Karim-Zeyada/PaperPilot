"""Discourse classification wrappers for fine-tuned SciBERT and heuristic fallback."""

from __future__ import annotations

from pathlib import Path

from paperpilot.data.datasets import DISCOURSE_ID2LABEL, DISCOURSE_LABELS
from paperpilot.schemas import PaperDocument


class HeuristicDiscourseFallback:
    """Lightweight keyword/section fallback when a trained SciBERT checkpoint is unavailable."""

    _SECTION_HINTS = {
        "abstract": "BACKGROUND",
        "introduction": "BACKGROUND",
        "background": "BACKGROUND",
        "related work": "BACKGROUND",
        "method": "METHOD",
        "methods": "METHOD",
        "methodology": "METHOD",
        "approach": "METHOD",
        "experiments": "METHOD",
        "experimental setup": "METHOD",
        "result": "RESULT",
        "results": "RESULT",
        "evaluation": "RESULT",
        "discussion": "CONCLUSION_OTHER",
        "conclusion": "CONCLUSION_OTHER",
        "conclusions": "CONCLUSION_OTHER",
        "limitations": "CONCLUSION_OTHER",
    }

    def predict_sentence(self, text: str, section: str = "") -> tuple[str, float]:
        """Assign an approximate discourse role from academic cue phrases and section title."""
        lowered = text.lower()
        if any(cue in lowered for cue in ("we propose", "this paper presents", "our goal", "we aim", "we investigate")):
            return "OBJECTIVE", 0.72
        if any(cue in lowered for cue in ("we train", "fine-tuned", "architecture", "algorithm", "pipeline", "dataset", "we evaluate")):
            return "METHOD", 0.70
        if any(cue in lowered for cue in ("outperforms", "achieves", "f1", "accuracy", "table ", "fig.", "demonstrate that", "significant")):
            return "RESULT", 0.70
        if any(cue in lowered for cue in ("in conclusion", "we conclude", "future work", "limitation", "these findings suggest")):
            return "CONCLUSION_OTHER", 0.68

        sec_key = section.strip().lower()
        if sec_key in self._SECTION_HINTS:
            return self._SECTION_HINTS[sec_key], 0.55
        return "BACKGROUND", 0.50

    def annotate_document(self, doc: PaperDocument) -> PaperDocument:
        """Populate discourse_role and discourse_confidence on all sentences in-place."""
        for sent in doc.sentences:
            role, conf = self.predict_sentence(sent.text, sent.section)
            sent.discourse_role = role
            sent.discourse_confidence = conf
        return doc


class DiscourseClassifier:
    """Inference wrapper for fine-tuned SciBERT scientific sentence discourse classification."""

    def __init__(self, model_dir: str | Path, device: str | None = None, max_length: int = 256) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Discourse model directory not found: {self.model_dir}")

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir)).to(self.device)
        self.model.eval()

    def predict_sentences(self, texts: list[str], batch_size: int = 32) -> list[tuple[str, float]]:
        """Predict canonical discourse role and confidence for a batch of sentences."""
        if not texts:
            return []

        results: list[tuple[str, float]] = []
        id2label = getattr(self.model.config, "id2label", None) or DISCOURSE_ID2LABEL
        with self.torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**encoded).logits
                probs = self.torch.softmax(logits, dim=-1)
                confs, preds = self.torch.max(probs, dim=-1)
                for pred_id, conf in zip(preds.tolist(), confs.tolist()):
                    label = id2label.get(pred_id) or id2label.get(str(pred_id)) or DISCOURSE_LABELS[pred_id]
                    results.append((str(label), float(conf)))
        return results

    def annotate_document(self, doc: PaperDocument, batch_size: int = 32) -> PaperDocument:
        """Annotate every SentenceSpan in a PaperDocument with discourse roles."""
        if not doc.sentences:
            return doc
        preds = self.predict_sentences([s.text for s in doc.sentences], batch_size=batch_size)
        for sent, (role, conf) in zip(doc.sentences, preds):
            sent.discourse_role = role
            sent.discourse_confidence = conf
        return doc
