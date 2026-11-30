"""Dataset parsers and resilient loaders for CSAbstruct, PubMed 20k RCT, and SciERC."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Iterable

DISCOURSE_LABELS: list[str] = [
    "BACKGROUND",
    "OBJECTIVE",
    "METHOD",
    "RESULT",
    "CONCLUSION_OTHER",
]
DISCOURSE_LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(DISCOURSE_LABELS)}
DISCOURSE_ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(DISCOURSE_LABELS)}

_RAW_TO_CANONICAL_DISCOURSE: dict[str, str] = {
    "background": "BACKGROUND",
    "bac": "BACKGROUND",
    "objective": "OBJECTIVE",
    "objectives": "OBJECTIVE",
    "obj": "OBJECTIVE",
    "method": "METHOD",
    "methods": "METHOD",
    "met": "METHOD",
    "result": "RESULT",
    "results": "RESULT",
    "res": "RESULT",
    "conclusion": "CONCLUSION_OTHER",
    "conclusions": "CONCLUSION_OTHER",
    "con": "CONCLUSION_OTHER",
    "other": "CONCLUSION_OTHER",
    "conclusion_other": "CONCLUSION_OTHER",
}

SCIERC_ENTITY_TYPES: list[str] = [
    "Task",
    "Method",
    "Metric",
    "Material",
    "Generic",
    "OtherScientificTerm",
]
SCIERC_BIO_TAGS: list[str] = ["O"] + [
    f"{prefix}-{etype}" for etype in SCIERC_ENTITY_TYPES for prefix in ("B", "I")
]
SCIERC_TAG2ID: dict[str, int] = {tag: idx for idx, tag in enumerate(SCIERC_BIO_TAGS)}
SCIERC_ID2TAG: dict[int, str] = {idx: tag for idx, tag in enumerate(SCIERC_BIO_TAGS)}

_CSABSTRUCT_URLS = {
    "train": "https://raw.githubusercontent.com/allenai/sequential_sentence_classification/master/data/CSAbstruct/train.jsonl",
    "validation": "https://raw.githubusercontent.com/allenai/sequential_sentence_classification/master/data/CSAbstruct/dev.jsonl",
    "test": "https://raw.githubusercontent.com/allenai/sequential_sentence_classification/master/data/CSAbstruct/test.jsonl",
}

_PUBMED_20K_URLS = {
    "train": "https://raw.githubusercontent.com/Franck-Dernoncourt/PubMed-200k-RCT/master/PubMed_20k_RCT_numbers_replaced_with_at_sign/train.txt",
    "validation": "https://raw.githubusercontent.com/Franck-Dernoncourt/PubMed-200k-RCT/master/PubMed_20k_RCT_numbers_replaced_with_at_sign/dev.txt",
    "test": "https://raw.githubusercontent.com/Franck-Dernoncourt/PubMed-200k-RCT/master/PubMed_20k_RCT_numbers_replaced_with_at_sign/test.txt",
}


def normalize_discourse_label(raw_label: str) -> str:
    """Map CSAbstruct or PubMed RCT label strings into the canonical 5-class taxonomy."""
    key = str(raw_label).strip().lower()
    if key not in _RAW_TO_CANONICAL_DISCOURSE:
        raise ValueError(f"Unknown discourse label: {raw_label!r}")
    return _RAW_TO_CANONICAL_DISCOURSE[key]


def parse_csabstruct_jsonl(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Parse AllenAI CSAbstruct JSONL lines into flat canonical sentence records."""
    records: list[dict[str, Any]] = []
    for line_idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        item = json.loads(stripped)
        doc_id = str(item.get("abstract_id") or item.get("doc_id") or f"cs_{line_idx}")
        sentences = item.get("sentences", [])
        labels = item.get("labels", [])
        for sent_idx, (sent, raw_label) in enumerate(zip(sentences, labels)):
            canonical = normalize_discourse_label(raw_label)
            records.append(
                {
                    "doc_id": doc_id,
                    "sent_idx": sent_idx,
                    "text": str(sent).strip(),
                    "label": canonical,
                    "label_id": DISCOURSE_LABEL2ID[canonical],
                    "domain": "cs",
                }
            )
    return records


def parse_pubmed_rct_lines(lines: Iterable[str], max_records: int | None = None) -> list[dict[str, Any]]:
    """Parse PubMed 20k RCT text lines (`###pmid` + `LABEL\\tsentence`) into canonical records."""
    records: list[dict[str, Any]] = []
    current_doc_id = "pubmed_0"
    sent_idx = 0

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            sent_idx = 0
            continue
        if line.startswith("###"):
            current_doc_id = line[3:].strip() or current_doc_id
            sent_idx = 0
            continue
        if "\t" not in line:
            continue
        raw_label, sent_text = line.split("\t", 1)
        canonical = normalize_discourse_label(raw_label)
        records.append(
            {
                "doc_id": current_doc_id,
                "sent_idx": sent_idx,
                "text": sent_text.strip(),
                "label": canonical,
                "label_id": DISCOURSE_LABEL2ID[canonical],
                "domain": "biomedical",
            }
        )
        sent_idx += 1
        if max_records is not None and len(records) >= max_records:
            break
    return records


def _extract_span_tuple(span: Any) -> tuple[int, int, str]:
    """Normalize a SciERC span from `[start, end, type]` or `{'start', 'end', 'type'}`."""
    if isinstance(span, dict):
        return int(span["start"]), int(span["end"]), str(span.get("type") or span.get("label"))
    return int(span[0]), int(span[1]), str(span[2])


def scierc_doc_to_bio_sentences(doc: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Convert a SciERC document with cumulative offsets and nested spans into sentence BIO records.

    Resolves nested/overlapping spans deterministically using longest-span-first priority.
    """
    sentences: list[list[str]] = doc.get("sentences", [])
    raw_ner = doc.get("ner", [])
    doc_key = str(doc.get("doc_key") or doc.get("id") or "scierc_doc")

    # Detect whether spans are sentence-local (some HF mirrors) or document-cumulative (official SciERC).
    all_raw_spans = [_extract_span_tuple(s) for sent_spans in raw_ner for s in sent_spans]
    is_doc_cumulative = False
    offset = 0
    for idx, tokens in enumerate(sentences):
        sent_spans = raw_ner[idx] if idx < len(raw_ner) else []
        for span in sent_spans:
            s, e, _ = _extract_span_tuple(span)
            if idx > 0 and (s >= len(tokens) or e >= len(tokens)):
                is_doc_cumulative = True
                break
        if is_doc_cumulative:
            break
        offset += len(tokens)

    total_spans = len(all_raw_spans)
    kept_spans = 0
    dropped_nested_spans = 0
    bio_sentences: list[dict[str, Any]] = []

    running_offset = 0
    for sent_idx, tokens in enumerate(sentences):
        sent_len = len(tokens)
        sent_spans_raw = raw_ner[sent_idx] if sent_idx < len(raw_ner) else []

        local_spans: list[tuple[int, int, str]] = []
        for span in sent_spans_raw:
            s, e, etype = _extract_span_tuple(span)
            if is_doc_cumulative:
                local_s = s - running_offset
                local_e = e - running_offset
            else:
                local_s = s
                local_e = e
            if 0 <= local_s <= local_e < sent_len and etype in SCIERC_ENTITY_TYPES:
                local_spans.append((local_s, local_e, etype))
            else:
                dropped_nested_spans += 1

        # Longest-span-first priority (tie-break by earlier start index).
        local_spans.sort(key=lambda item: (-(item[1] - item[0] + 1), item[0]))

        tags = ["O"] * sent_len
        occupied = [False] * sent_len
        for local_s, local_e, etype in local_spans:
            if any(occupied[pos] for pos in range(local_s, local_e + 1)):
                dropped_nested_spans += 1
                continue
            for pos in range(local_s, local_e + 1):
                occupied[pos] = True
                tags[pos] = f"B-{etype}" if pos == local_s else f"I-{etype}"
            kept_spans += 1

        bio_sentences.append(
            {
                "doc_key": doc_key,
                "sent_idx": sent_idx,
                "tokens": list(tokens),
                "ner_tags": tags,
                "ner_tag_ids": [SCIERC_TAG2ID[t] for t in tags],
            }
        )
        running_offset += sent_len

    stats = {
        "total_spans": total_spans,
        "kept_spans": kept_spans,
        "dropped_nested_spans": dropped_nested_spans,
    }
    return bio_sentences, stats


def _download_if_missing(url: str, dest_path: Path) -> Path:
    """Download a raw dataset file locally if not already cached."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if not dest_path.exists():
        urllib.request.urlretrieve(url, str(dest_path))
    return dest_path


def load_csabstruct_dataset(cache_dir: str | Path = "data/raw/csabstruct") -> dict[str, list[dict[str, Any]]]:
    """Load CSAbstruct splits from local cache, Hugging Face Hub, or official AllenAI JSONL."""
    cache = Path(cache_dir)
    splits: dict[str, list[dict[str, Any]]] = {}

    local_ready = all((cache / f"{split}.jsonl").exists() for split in _CSABSTRUCT_URLS)
    if local_ready:
        for split in _CSABSTRUCT_URLS:
            with (cache / f"{split}.jsonl").open("r", encoding="utf-8") as fh:
                splits[split] = parse_csabstruct_jsonl(fh)
        return splits

    try:
        from datasets import load_dataset

        hf_ds = load_dataset("allenai/csabstruct")
        for split_name in ("train", "validation", "test"):
            if split_name not in hf_ds:
                continue
            ds_split = hf_ds[split_name]
            labels_feat = ds_split.features.get("labels")
            label_feat = ds_split.features.get("label")
            seq_label_feat = getattr(labels_feat, "feature", None)

            rows: list[dict[str, Any]] = []
            for row_idx, item in enumerate(ds_split):
                if "sentences" in item and "labels" in item:
                    doc_id = str(item.get("abstract_id") or f"cs_{row_idx}")
                    for s_idx, (s_text, r_lbl) in enumerate(zip(item["sentences"], item["labels"])):
                        if isinstance(r_lbl, int) and seq_label_feat is not None and hasattr(seq_label_feat, "int2str"):
                            r_lbl = seq_label_feat.int2str(r_lbl)
                        canon = normalize_discourse_label(str(r_lbl))
                        rows.append(
                            {
                                "doc_id": doc_id,
                                "sent_idx": s_idx,
                                "text": str(s_text).strip(),
                                "label": canon,
                                "label_id": DISCOURSE_LABEL2ID[canon],
                                "domain": "cs",
                            }
                        )
                elif "text" in item and "label" in item:
                    r_lbl = item["label"]
                    if isinstance(r_lbl, int) and label_feat is not None and hasattr(label_feat, "int2str"):
                        r_lbl = label_feat.int2str(r_lbl)
                    canon = normalize_discourse_label(str(r_lbl))
                    rows.append(
                        {
                            "doc_id": str(item.get("abstract_id") or f"cs_{row_idx}"),
                            "sent_idx": int(item.get("sentence_id", row_idx)),
                            "text": str(item["text"]).strip(),
                            "label": canon,
                            "label_id": DISCOURSE_LABEL2ID[canon],
                            "domain": "cs",
                        }
                    )
            splits[split_name] = rows
        if splits:
            return splits
    except Exception:
        pass

    for split, url in _CSABSTRUCT_URLS.items():
        local_file = _download_if_missing(url, cache / f"{split}.jsonl")
        with local_file.open("r", encoding="utf-8") as fh:
            splits[split] = parse_csabstruct_jsonl(fh)
    return splits


def load_pubmed_rct_dataset(
    cache_dir: str | Path = "data/raw/pubmed_20k_rct",
    max_train: int | None = None,
    max_eval: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load PubMed 20k RCT splits from local cache, Hugging Face Hub, or official raw files."""
    cache = Path(cache_dir)
    splits: dict[str, list[dict[str, Any]]] = {}
    limits = {"train": max_train, "validation": max_eval, "test": max_eval}

    local_ready = all((cache / f"{split}.txt").exists() for split in _PUBMED_20K_URLS)
    if local_ready:
        for split, limit in limits.items():
            with (cache / f"{split}.txt").open("r", encoding="utf-8") as fh:
                splits[split] = parse_pubmed_rct_lines(fh, max_records=limit)
        return splits

    try:
        from datasets import load_dataset

        hf_ds = load_dataset("OxAISH-AL-LLM/pubmed_20k_rct")
        for split_name in ("train", "validation", "test"):
            if split_name not in hf_ds:
                continue
            limit = limits[split_name]
            rows: list[dict[str, Any]] = []
            for row_idx, item in enumerate(hf_ds[split_name]):
                raw_lbl = item.get("label")
                if isinstance(raw_lbl, int) and hasattr(hf_ds[split_name].features["label"], "int2str"):
                    raw_lbl = hf_ds[split_name].features["label"].int2str(raw_lbl)
                canon = normalize_discourse_label(str(raw_lbl))
                rows.append(
                    {
                        "doc_id": str(item.get("abstract_id") or f"pm_{row_idx}"),
                        "sent_idx": int(item.get("sentence_number", row_idx)),
                        "text": str(item["text"]).strip(),
                        "label": canon,
                        "label_id": DISCOURSE_LABEL2ID[canon],
                        "domain": "biomedical",
                    }
                )
                if limit is not None and len(rows) >= limit:
                    break
            splits[split_name] = rows
        if splits:
            return splits
    except Exception:
        pass

    for split, url in _PUBMED_20K_URLS.items():
        local_file = _download_if_missing(url, cache / f"{split}.txt")
        with local_file.open("r", encoding="utf-8") as fh:
            splits[split] = parse_pubmed_rct_lines(fh, max_records=limits[split])
    return splits


def build_unified_discourse_splits(
    cs_splits: dict[str, list[dict[str, Any]]],
    pubmed_splits: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Merge CSAbstruct and PubMed 20k RCT splits under the canonical 5-class taxonomy."""
    unified: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train", "validation", "test"):
        unified[split_name] = list(cs_splits.get(split_name, [])) + list(pubmed_splits.get(split_name, []))
    return unified


def load_scierc_dataset(
    cache_dir: str | Path = "data/raw/scierc",
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, int]]]:
    """Load SciERC splits and convert documents to BIO-tagged sentences with overlap stats."""
    cache = Path(cache_dir)
    splits: dict[str, list[dict[str, Any]]] = {}
    stats_by_split: dict[str, dict[str, int]] = {}

    def _convert_docs(docs: Iterable[dict[str, Any]], split_name: str) -> None:
        all_sents: list[dict[str, Any]] = []
        agg = {"total_spans": 0, "kept_spans": 0, "dropped_nested_spans": 0}
        for doc in docs:
            sents, st = scierc_doc_to_bio_sentences(doc)
            all_sents.extend(sents)
            for k in agg:
                agg[k] += st[k]
        splits[split_name] = all_sents
        stats_by_split[split_name] = agg

    local_ready = all((cache / f"{split}.json").exists() or (cache / f"{split}.jsonl").exists() for split in ("train", "dev", "test"))
    if local_ready:
        for local_name, out_name in (("train", "train"), ("dev", "validation"), ("test", "test")):
            path = cache / f"{local_name}.jsonl"
            if not path.exists():
                path = cache / f"{local_name}.json"
            with path.open("r", encoding="utf-8") as fh:
                docs = [json.loads(line) for line in fh if line.strip()]
            _convert_docs(docs, out_name)
        return splits, stats_by_split

    last_err: Exception | None = None
    try:
        from huggingface_hub import hf_hub_download

        for repo_id in ("zj88zj/SCIERC", "sthoran/scierc_processed_data"):
            try:
                splits.clear()
                stats_by_split.clear()
                for local_name, out_name in (("train", "train"), ("dev", "validation"), ("test", "test")):
                    json_path = Path(
                        hf_hub_download(repo_id=repo_id, filename=f"{local_name}.json", repo_type="dataset")
                    )
                    with json_path.open("r", encoding="utf-8") as fh:
                        docs = [json.loads(line) for line in fh if line.strip()]
                    _convert_docs(docs, out_name)
                if splits:
                    return splits, stats_by_split
            except Exception as err:
                last_err = err
    except Exception as err:
        last_err = err

    raise RuntimeError(
        "Could not load SciERC from local cache (`data/raw/scierc/*.jsonl`) or Hugging Face Hub."
    ) from last_err
