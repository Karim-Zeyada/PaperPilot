# PaperPilot — Project Conventions & Guardrails (`AGENTS.md`)

## Scope & Constraints
- **English scientific literature** across CS/AI/NLP (`CSAbstruct`, `SciERC`) and Biomedical (`PubMed 20k RCT`).
- **Local PDF upload + pasted text only**: Do NOT add external arXiv, Semantic Scholar, or remote URL scraping.
- **Reuse existing `venv` in-place**: Never instruct or script copying/moving a Windows `venv` directory. Use `scripts/setup_existing_venv.ps1` to bind editable `src/paperpilot` and register an `ipykernel`.
- **Single source of truth (`src/paperpilot`)**: Both Phase 1 notebooks and the Phase 2 FastAPI backend must import schemas, ingestion, dataset parsers, inference wrappers, and RAG retrieval/generation from `src/paperpilot/`. Do not duplicate core logic inside notebooks or backend routes.
- **Lazy heavy-ML imports**: Core modules in `src/paperpilot` must keep `torch`, `transformers`, `datasets`, `fitz`, `chromadb`, `sentence_transformers`, and `google.genai` imported lazily inside functions/classes so unit tests and schema utilities run cleanly without GPU dependencies.
- **No crash on missing API keys**: `GroundedAnswerGenerator` must gracefully fall back to `extractive` mode if `GEMINI_API_KEY` / `GROQ_API_KEY` / Ollama are unavailable.
- **Phase 2 Frontend**: Must strictly adhere to [`DESIGN.md`](file:///d:/NLP_Project/DESIGN.md) and the Phase 2 REST API contract in [`docs/ARCHITECTURE.md`](file:///d:/NLP_Project/docs/ARCHITECTURE.md).
