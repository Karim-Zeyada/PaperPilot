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
