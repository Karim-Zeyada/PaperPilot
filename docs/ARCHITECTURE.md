# PaperPilot System Architecture

## End-to-End Pipeline

```mermaid
flowchart LR
    PDF["Local PDF / Pasted Text"] --> ING["Ingestion (PyMuPDF + Academic Splitter)"]
    ING --> DOC["PaperDocument (Sections + Sentences)"]
    DOC --> DISC["SciBERT #1: Discourse Classifier (5 Roles)"]
    DOC --> NER["SciBERT #2: Scientific NER (6 SciERC Types)"]
    DISC --> CARD["Structured PaperCard & Comparison Matrix"]
    NER --> CARD
    DISC --> CHUNK["Discourse-Tagged Overlapping Chunks"]
    CHUNK --> BM25["BM25 Lexical Index"]
    CHUNK --> CHROMA["ChromaDB (bge-small-en-v1.5)"]
    BM25 --> RRF["Reciprocal Rank Fusion (RRF)"]
    CHROMA --> RRF
    RRF --> RERANK["Cross-Encoder Reranker"]
    RERANK --> LLM["Pluggable LLM (Gemini / Groq / Ollama / Extractive)"]
    CARD --> API["FastAPI REST Backend (Phase 2)"]
    LLM --> API
    API --> UI["Next.js Research Workbench (Phase 2)"]
```

## Canonical Schemas (`src/paperpilot/schemas.py`)

| Schema | Role | Key Fields |
|---|---|---|
| `SectionBlock` | Structural paper segment | `title`, `text`, `page_start`, `page_end` |
| `SentenceSpan` | Sentence unit + Discourse prediction | `sentence_id`, `paper_id`, `section`, `page`, `index`, `text`, `discourse_role`, `discourse_confidence` |
| `EntitySpan` | Extracted `SciERC` entity | `text`, `label`, `start_char`, `end_char`, `start_token`, `end_token`, `confidence` |
| `PaperDocument` | Ingested paper container | `paper_id`, `title`, `source_filename`, `sections`, `sentences`, `full_text` |
| `PaperCard` | Structured extraction summary | `paper_id`, `title`, `tasks`, `methods`, `datasets`, `metrics`, `other_terms`, `discourse_counts`, `key_findings` |
| `RetrievedChunk` | Discourse-tagged RAG chunk | `chunk_id`, `paper_id`, `paper_title`, `section`, `page`, `text`, `dominant_role`, `roles`, `score` |
| `Citation` | Grounded source reference | `paper_id`, `paper_title`, `section`, `page`, `dominant_role`, `snippet`, `score` |
| `RAGResponse` | Synthesized answer + provenance | `question`, `answer`, `provider`, `citations`, `citation_coverage` |

## Canonical Label Taxonomies

### 1. Unified Discourse Schema (5 Classes)
Unifies `CSAbstruct` and `PubMed 20k RCT`:
- `BACKGROUND` (from `background` / `BACKGROUND`)
- `OBJECTIVE` (from `objective` / `OBJECTIVE`)
- `METHOD` (from `method` / `methods` / `METHODS`)
- `RESULT` (from `result` / `results` / `RESULTS`)
- `CONCLUSION_OTHER` (from `other` in `CSAbstruct` and `CONCLUSIONS` in `PubMed 20k RCT`)

### 2. Scientific NER Schema (SciERC — 6 Entity Types, 13 BIO Tags)
- `Task`, `Method`, `Metric`, `Material`, `Generic`, `OtherScientificTerm`
- Encoded as `O`, `B-<Type>`, `I-<Type>`

## Phase 2 FastAPI Contract Preview

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Reports loaded checkpoints, vector store count, and active LLM provider |
| `POST` | `/api/papers/upload` | Accepts local PDF (`multipart/form-data`) or raw text JSON, runs ingestion + Dual SciBERT + RAG indexing, returns `PaperDocument` + `PaperCard` |
| `GET` | `/api/papers` | Lists indexed papers and their `PaperCard` summaries |
| `GET` | `/api/papers/{paper_id}` | Returns full annotated `PaperDocument` (sections, discourse-tagged sentences, entity highlights) |
| `POST` | `/api/papers/compare` | Given `paper_ids`, returns comparison matrix rows |
| `POST` | `/api/rag/query` | Runs Hybrid RRF + Cross-Encoder retrieval (with optional `discourse_roles` and `paper_ids` filters) and returns `RAGResponse` |
