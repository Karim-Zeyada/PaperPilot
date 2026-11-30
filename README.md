# PaperPilot — Scientific Paper Copilot

**PaperPilot** is an end-to-end English scientific literature analysis and multi-paper research assistant built for our NLP course project (4-member team). It combines **Dual Fine-Tuned `SciBERT` Models** with **Discourse-Aware Hybrid RAG** and a **FastAPI + Next.js** research workbench GUI.

## Core Architecture
1. **Local PDF & Text Ingestion** (`src/paperpilot/data/ingestion.py`): Parses local research PDFs (PyMuPDF) and pasted text, de-hyphenates line breaks, splits academic sentences safely around citations (`et al.`, `Fig.`, `Eq.`), detects structural sections, and stops before `References`.
2. **Fine-Tuned SciBERT #1 — Multi-Domain Discourse Classifier** (`notebooks/01_discourse_scibert.ipynb`): Classifies every sentence into 5 canonical roles (`BACKGROUND`, `OBJECTIVE`, `METHOD`, `RESULT`, `CONCLUSION_OTHER`) trained across **CSAbstruct** (CS/AI) and **PubMed 20k RCT** (Biomedical), compared against a TF-IDF + Logistic Regression baseline.
3. **Fine-Tuned SciBERT #2 — Scientific NER & Paper Cards** (`notebooks/02_scientific_ner_scibert.ipynb`): Extracts 6 `SciERC` entity types (`Task`, `Method`, `Metric`, `Material`, `Generic`, `OtherScientificTerm`) in BIO format, compared against `bert-base-uncased` with `seqeval` span F1, and aggregates structured **Paper Cards** + multi-paper comparison matrices.
4. **Discourse-Aware Hybrid RAG & Pluggable Synthesis** (`notebooks/03_hybrid_rag_eval.ipynb`): Indexes overlapping sentence windows into **ChromaDB** (`BAAI/bge-small-en-v1.5`) + **BM25**, fuses rankings with **Reciprocal Rank Fusion (RRF)**, reranks with a Cross-Encoder (`ms-marco-MiniLM-L-6-v2`), supports filtering by discourse role, and generates cited answers via Gemini / Groq / Ollama (with an offline extractive fallback).

---

## Team Workflow (4 Members)
- **Phase 1 (Current — All 4 Members Co-Own NLP Notebooks)**:
  - Run and analyze [`01_discourse_scibert.ipynb`](file:///d:/NLP_Project/notebooks/01_discourse_scibert.ipynb)
  - Run and analyze [`02_scientific_ner_scibert.ipynb`](file:///d:/NLP_Project/notebooks/02_scientific_ner_scibert.ipynb)
  - Run and evaluate [`03_hybrid_rag_eval.ipynb`](file:///d:/NLP_Project/notebooks/03_hybrid_rag_eval.ipynb)
- **Phase 2 (Pair-Split Integration)**:
  - **Pair A (2 members)**: FastAPI REST backend wrapping `paperpilot` checkpoints and ChromaDB (`backend/`).
  - **Pair B (2 members)**: Next.js + Tailwind Research Workbench GUI implementing [`DESIGN.md`](file:///d:/NLP_Project/DESIGN.md) (`frontend/`).

---

## Reusing an Existing Python `venv` (Zero PyTorch Re-Downloads)
On Windows, copying or moving a `venv` folder breaks `Scripts/*.exe` launchers and `pyvenv.cfg` because paths are hardcoded. Instead, reuse your existing `venv` **in-place** and register it as a Jupyter kernel:

```powershell
# 1. Inspect existing venv, install editable src/paperpilot, and register Jupyter kernel
.\scripts\setup_existing_venv.ps1 -VenvPath "D:\path\to\your\existing\venv"

# 2. Optional: install any missing lightweight packages (pymupdf, chromadb, rank-bm25, etc.)
.\scripts\setup_existing_venv.ps1 -VenvPath "D:\path\to\your\existing\venv" -InstallMissing
```

If you prefer a fresh environment using `uv` (which hardlinks shared packages across projects):
```powershell
uv venv
uv pip install -e ".[nlp,rag,notebooks,dev]"
```

## Hardware Compatibility (RTX 2060 6 GB & Colab/Kaggle)
All training notebooks auto-detect CUDA and enable `fp16=True` with `batch_size=16` and `gradient_accumulation_steps=2` so fine-tuning `SciBERT` fits comfortably inside **6 GB VRAM** locally as well as free T4/P100 GPUs on Colab or Kaggle.

## Running Unit Tests
```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```
