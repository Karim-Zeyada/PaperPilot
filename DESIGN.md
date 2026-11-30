# PaperPilot Design System (`DESIGN.md`) — Phase 2 Research Workbench

> Aesthetic Direction: **Editorial Academic Workbench** — crisp warm-paper surfaces, high-contrast ink typography, and restrained semantic color coding strictly reserved for NLP discourse roles and `SciERC` entity spans. Zero generic dark-mode neon or AI-slop purple gradients.

## 1. Color Palette (WCAG AA Accessible)

### Surfaces & Ink
- `--bg-canvas`: `#FAF8F4` (Warm alabaster page background)
- `--bg-surface`: `#FFFFFF` (Reading pane & table cards)
- `--bg-subtle`: `#F2EFE9` (Sidebar, filter rails, code/snippet wells)
- `--border-hairline`: `#E2DDD3` (1px structural dividers)
- `--text-primary`: `#181A1F` (Deep charcoal ink)
- `--text-secondary`: `#525866` (Metadata, captions, page numbers)
- `--accent-primary`: `#1D4ED8` (Scholarly cobalt — primary CTAs, active tabs, citation links)

### Discourse Role Highlight Tokens (5 Classes)
| Role | Pill Background | Text / Left Accent |
|---|---|---|
| `BACKGROUND` | `#EEF2F6` | `#334155` |
| `OBJECTIVE` | `#FEF3C7` | `#92400E` |
| `METHOD` | `#DBEAFE` | `#1E40AF` |
| `RESULT` | `#DCFCE7` | `#166534` |
| `CONCLUSION_OTHER` | `#F3E8FF` | `#6B21A8` |

### SciERC Entity Underline / Tag Tokens (6 Types)
| Entity Type | Background Tint | Underline / Text |
|---|---|---|
| `Task` | `#FFE4E6` | `#9F1239` |
| `Method` | `#E0F2FE` | `#075985` |
| `Metric` | `#ECFCCB` | `#3F6212` |
| `Material` (Datasets/Corpora) | `#FEF9C3` | `#854D0E` |
| `Generic` | `#F1F5F9` | `#475569` |
| `OtherScientificTerm` | `#FFEDD5` | `#9A3412` |

## 2. Typography
- **Paper Titles & Section Headings**: `Newsreader` or `Source Serif 4` (editorial academic authority)
- **UI Controls, Body & Chat**: `Inter` (`14px–16px`, `line-height: 1.65` in the Paper Reader)
- **Metrics, Token Scores, Page Citations**: `JetBrains Mono` (`tabular-nums`)

## 3. Workbench Layout (3-Zone Split)
1. **Left Rail (`260px`) — Paper Library & Upload**: Drag-and-drop local PDF upload + paste-abstract modal, paper selection checkboxes, and quick Discourse Role filters.
2. **Center Workspace (Flexible) — Tabbed Reader & Matrix**:
   - **Annotated Reader View**: Full extracted sections with toggleable left-gutter Discourse Role color bars and inline clickable `SciERC` entity highlights + top **Paper Card** summary strip.
   - **Multi-Paper Comparison Matrix**: Side-by-side table comparing `Tasks`, `Methods`, `Datasets (Material)`, `Metrics`, and `Key Result` across selected papers.
3. **Right Drawer (`420px`) — Cited RAG Copilot**: Question input, discourse-role filter chips (`All`, `METHOD`, `RESULT`, `BACKGROUND`), retrieval mode selector (`Hybrid + Rerank`, `BM25`, `Dense`), streamed/formatted answer with clickable inline `[Paper, p.X, ROLE]` citations that scroll the Center Reader directly to the cited passage.

## 4. Anti-Slop Guardrails
- Never stack nested cards inside cards — use `1px solid #E2DDD3` dividers and generous `24px` whitespace.
- Never show raw confidence floats everywhere; reveal exact SciBERT confidence & BIO span details cleanly on hover/popover.
- Always surface citation coverage (`X%` of answer sentences cited) and active LLM provider badge (`Gemini`, `Groq`, `Ollama`, or `Extractive Fallback`).
