# PaperPilot Project Memory (`docs/MEMORY.md`)

## Architectural Decisions
1. **Dual SciBERT + Hybrid RAG Synergy**: Instead of treating classification, NER, and RAG as isolated tasks, `SciBERT` Discourse predictions tag every RAG chunk with `dominant_role` for role-filtered retrieval, while `SciBERT` SciERC NER populates structured `PaperCard`s and multi-paper comparison tables.
2. **Local PDF + Text Ingestion Only**: External arXiv fetching was explicitly excluded by team scope. `ingest_pdf` uses PyMuPDF locally and stops before `References` / `Bibliography` so bibliographic entries never pollute entity extraction or RAG retrieval.
3. **Reuse Existing `venv` In-Place**: Windows virtual environments hardcode absolute paths in `Scripts/*.exe` and `pyvenv.cfg`; copying/moving them breaks tooling. `scripts/setup_existing_venv.ps1` binds `src/paperpilot` in editable mode (`--no-deps`) and registers an `ipykernel` against the existing environment.
4. **Zero-Crash Pluggable LLM**: `GroundedAnswerGenerator` defaults to Gemini free tier (`gemini-2.5-flash`) with Groq and Ollama options, plus a deterministic `extractive` fallback whenever API keys or network access are missing.

## Documented Technical Pitfalls & Solutions
1. **SciERC Document-Level Offsets & Nested Spans**:
   - Raw `SciERC` JSONL stores entity spans `[start, end, type]` using **cumulative document-level token offsets** across all sentences in an abstract, and contains nested/overlapping spans (e.g., `[neural] [machine translation]` inside `[neural machine translation]`).
   - `scierc_doc_to_bio_sentences()` in `src/paperpilot/data/datasets.py` automatically detects document-level vs sentence-local coordinates and resolves overlaps deterministically using **longest-span-first**, returning exact `dropped_nested_spans` counts for error analysis in Notebook 02.
2. **CSAbstruct vs PubMed 20k RCT Label Alignment**:
   - `CSAbstruct` uses `background`, `objective`, `method`, `result`, `other`, whereas `PubMed 20k RCT` uses `BACKGROUND`, `OBJECTIVE`, `METHODS`, `RESULTS`, `CONCLUSIONS`.
   - `normalize_discourse_label()` maps both into the canonical 5-class schema (`BACKGROUND`, `OBJECTIVE`, `METHOD`, `RESULT`, `CONCLUSION_OTHER`).
3. **Hugging Face `datasets>=4.0` Loading Script Deprecation**:
   - Modern `datasets` versions deprecate script-based dataset loaders. `src/paperpilot/data/datasets.py` checks local `data/raw/` caches first, tries standard HF Hub Parquet/JSON datasets, and falls back to downloading official raw JSONL/TXT files directly from AllenAI / PubMed-200k-RCT repositories.
4. **RTX 2060 (6 GB VRAM) Training Budget**:
   - Fine-tuning `allenai/scibert_scivocab_uncased` must use `fp16=True` (when CUDA is available), `per_device_train_batch_size=16`, `gradient_accumulation_steps=2`, and `max_length` capped at `256` (sentences) / `384` (NER abstracts).
5. **Existing CV `venv` NumPy 1.26.4 Pin vs. `pyarrow` / `datasets`**:
   - `pyarrow>=24` requires `numpy>=2.0`, whereas `D:\Computer Vision\.venv` pins `numpy==1.26.4` for `mediapipe`. Pinning `pyarrow==19.0.1` and `datasets==3.6.0` resolves compatibility cleanly without touching `numpy` or `torch==2.6.0+cu124`.
6. **Hugging Face Dataset Schema Notes**:
   - `OxAISH-AL-LLM/pubmed_20k_rct` uses 3-letter `ClassLabel` names (`bac`, `obj`, `met`, `res`, `con`) and `allenai/csabstruct` uses integer `Sequence(ClassLabel)`.
   - `zj88zj/SCIERC` hosts the raw 500-abstract SciERC JSONL splits (`train.json`, `dev.json`, `test.json`); loading them via `huggingface_hub.hf_hub_download` avoids PyArrow's heterogeneous list error on `[start, end, "EntityType"]`.

## Phase 1 Verified Benchmark Results (RTX 2060 6 GB)
- **Notebook 01 (`01_discourse_scibert.ipynb` — Unified CSAbstruct + PubMed 20k RCT, 23,333 train / 4,349 test)**:
  - TF-IDF + LogisticRegression Baseline: Macro-F1 `0.6450` (Accuracy `0.7149`)
  - Fine-Tuned `SciBERT`: Macro-F1 `0.7567` (+11.17 pts) | CS test Macro-F1 `0.7479` (Acc `0.7591`) | Biomedical test Weighted-F1 `0.8759` (Acc `0.8577`, Macro-F1 `0.6859` due to 0 `OBJECTIVE` support in the sampled 3,000-row slice)
  - Saved checkpoint: `models/discourse_scibert/` (`model.safetensors`, ~440 MB)
- **Notebook 02 (`02_scientific_ner_scibert.ipynb` — SciERC BIO NER, 1,861 train / 551 test sentences)**:
  - Nested spans resolved via longest-span-first: Train `5,537 / 5,598` kept (`61` dropped), Val `804 / 811` kept (`7` dropped), Test `1,665 / 1,685` kept (`20` dropped)
  - `bert-base-uncased` Baseline: Span Micro-F1 `0.5591`
  - Fine-Tuned `SciBERT`: Span Micro-F1 `0.6097` (+5.06 pts; `Generic` `0.7182`, `Method` `0.7066`, `Task` `0.5828`, `Material` `0.5619`, `Metric` `0.5466`, `OtherScientificTerm` `0.5268`)
  - Saved checkpoint: `models/ner_scibert/` (`model.safetensors`, ~437 MB)
- **Notebook 03 (`03_hybrid_rag_eval.ipynb` — 4-Paper Sample Corpus, 17 Discourse-Tagged Chunks)**:
  - `bm25`: Recall@3 `0.6367`, Recall@5 `0.9111`, MRR@5 `1.0000`, NDCG@5 `1.0000`
  - `dense` (`bge-small-en-v1.5`): Recall@3 `0.4367`, Recall@5 `0.5989`, MRR@5 `0.8400`, NDCG@5 `0.7021`
  - `hybrid` (RRF): Recall@3 `0.5367`, Recall@5 `0.6989`, MRR@5 `1.0000`, NDCG@5 `0.8358`
  - `hybrid_rerank` (RRF + `ms-marco-MiniLM-L-6-v2`): Recall@3 `0.5367`, Recall@5 `0.7889`, MRR@5 `1.0000`, NDCG@5 `0.8893`
  - Grounded Synthesis (`extractive` fallback): `100.0%` citation coverage
