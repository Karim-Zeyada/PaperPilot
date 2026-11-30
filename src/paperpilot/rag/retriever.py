"""Discourse-aware chunking, BM25 + ChromaDB hybrid retrieval, RRF, and Cross-Encoder reranking."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from paperpilot.schemas import PaperDocument, RetrievedChunk


def _infer_role_from_section(section_title: str) -> str:
    """Fallback discourse role when sentences have not yet been classified."""
    sec = section_title.strip().lower()
    if any(k in sec for k in ("method", "approach", "model", "architecture", "experiment")):
        return "METHOD"
    if any(k in sec for k in ("result", "evaluation")):
        return "RESULT"
    if any(k in sec for k in ("conclusion", "discussion", "limitation")):
        return "CONCLUSION_OTHER"
    if "objective" in sec:
        return "OBJECTIVE"
    return "BACKGROUND"


def build_discourse_chunks(
    doc: PaperDocument,
    max_chars: int = 900,
    overlap_sentences: int = 1,
) -> list[RetrievedChunk]:
    """Group sentences within each section into overlapping chunks tagged with dominant_role."""
    if not doc.sentences:
        return []

    # Group contiguous sentences by section so chunks never straddle section boundaries.
    groups: list[list[Any]] = []
    for sent in doc.sentences:
        if not groups or groups[-1][0].section != sent.section:
            groups.append([sent])
        else:
            groups[-1].append(sent)

    chunks: list[RetrievedChunk] = []
    chunk_idx = 0
    for group in groups:
        i = 0
        while i < len(group):
            window: list[Any] = []
            char_len = 0
            j = i
            while j < len(group):
                candidate_text = group[j].text
                added_len = len(candidate_text) + (1 if window else 0)
                if window and char_len + added_len > max_chars:
                    break
                window.append(group[j])
                char_len += added_len
                j += 1

            roles = [
                s.discourse_role or _infer_role_from_section(s.section)
                for s in window
            ]
            dominant_role = Counter(roles).most_common(1)[0][0]
            unique_roles = list(dict.fromkeys(roles))

            chunks.append(
                RetrievedChunk(
                    chunk_id=f"{doc.paper_id}_c{chunk_idx:04d}",
                    paper_id=doc.paper_id,
                    paper_title=doc.title,
                    section=window[0].section,
                    page=window[0].page,
                    text=" ".join(s.text for s in window),
                    dominant_role=dominant_role,
                    roles=unique_roles,
                    score=0.0,
                )
            )
            chunk_idx += 1
            if j >= len(group):
                break
            step = max(1, len(window) - overlap_sentences)
            i += step

    return chunks


def reciprocal_rank_fusion(
    bm25_ids: list[str],
    dense_ids: list[str],
    k: int = 60,
    alpha: float = 0.5,
) -> list[tuple[str, float]]:
    """Fuse lexical (BM25) and dense ranked lists via weighted Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + alpha / (k + rank)
    for rank, cid in enumerate(bm25_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + (1.0 - alpha) / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def compute_recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute Recall@k (fraction of relevant documents found in top-k)."""
    if not relevant_ids or k <= 0:
        return 0.0
    hits = sum(1 for cid in retrieved_ids[:k] if cid in relevant_ids)
    return hits / len(relevant_ids)


def compute_mrr(retrieved_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    """Compute Mean Reciprocal Rank for a single query up to rank k."""
    if not relevant_ids or k <= 0:
        return 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute binary-relevance NDCG@k."""
    if not relevant_ids or k <= 0:
        return 0.0
    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


class SimpleBM25Index:
    """Pure-Python BM25 Okapi index so lexical retrieval works identically without C extensions."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.doc_tokens: list[list[str]] = []
        self.doc_tf: list[Counter[str]] = []
        self.df: Counter[str] = Counter()
        self.avg_dl: float = 0.0

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Lowercase alphanumeric tokenization for scientific keyword matching."""
        return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())

    def add_chunks(self, chunks: list[RetrievedChunk]) -> None:
        """Index or append RetrievedChunk items into the BM25 corpus."""
        for chunk in chunks:
            tokens = self.tokenize(f"{chunk.paper_title} {chunk.section} {chunk.text}")
            self.doc_ids.append(chunk.chunk_id)
            self.doc_tokens.append(tokens)
            tf = Counter(tokens)
            self.doc_tf.append(tf)
            for term in tf:
                self.df[term] += 1

        total_len = sum(len(toks) for toks in self.doc_tokens)
        self.avg_dl = total_len / len(self.doc_tokens) if self.doc_tokens else 0.0

    def score_all(self, query: str, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        """Score all (or filtered) indexed chunks against the query."""
        if not self.doc_ids:
            return []
        q_tokens = self.tokenize(query)
        n_docs = len(self.doc_ids)
        scored: list[tuple[str, float]] = []

        for idx, cid in enumerate(self.doc_ids):
            if allowed_ids is not None and cid not in allowed_ids:
                continue
            dl = len(self.doc_tokens[idx]) or 1
            tf_map = self.doc_tf[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf_map.get(term, 0)
                if freq == 0:
                    continue
                df = self.df.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / (self.avg_dl or 1.0)))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            scored.append((cid, score))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored


class HybridPaperRetriever:
    """Combines BM25, persistent ChromaDB dense search, RRF fusion, and Cross-Encoder reranking."""

    def __init__(
        self,
        persist_dir: str | Path | None = "data/chroma_db",
        collection_name: str = "paperpilot_chunks",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        use_dense: bool = True,
        use_reranker: bool = True,
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir is not None else None
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self.reranker_model_name = reranker_model
        self.use_dense = use_dense
        self.use_reranker = use_reranker

        self.chunks_by_id: dict[str, RetrievedChunk] = {}
        self.bm25 = SimpleBM25Index()
        self._embedder: Any = None
        self._reranker: Any = None
        self._collection: Any = None

    def _ensure_dense_backend(self) -> None:
        """Lazily initialize sentence-transformer embedder and ChromaDB collection."""
        if self._collection is not None:
            return
        import chromadb
        from sentence_transformers import SentenceTransformer

        self._embedder = SentenceTransformer(self.embedding_model_name)
        if self.persist_dir is not None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.persist_dir))
        else:
            client = chromadb.EphemeralClient()
        self._collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _ensure_reranker(self) -> None:
        """Lazily load Cross-Encoder reranker."""
        if self._reranker is not None:
            return
        from sentence_transformers import CrossEncoder

        self._reranker = CrossEncoder(self.reranker_model_name)

    def add_chunks(self, chunks: list[RetrievedChunk]) -> None:
        """Index discourse-tagged chunks into both BM25 and (optionally) ChromaDB."""
        if not chunks:
            return
        for chunk in chunks:
            self.chunks_by_id[chunk.chunk_id] = chunk
        self.bm25.add_chunks(chunks)

        if self.use_dense:
            self._ensure_dense_backend()
            texts = [c.text for c in chunks]
            embeddings = self._embedder.encode(texts, normalize_embeddings=True).tolist()
            metadatas = [
                {
                    "paper_id": c.paper_id,
                    "paper_title": c.paper_title,
                    "section": c.section,
                    "page": int(c.page),
                    "dominant_role": c.dominant_role,
                }
                for c in chunks
            ]
            self._collection.upsert(
                ids=[c.chunk_id for c in chunks],
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

    def _filter_allowed_ids(
        self,
        discourse_roles: list[str] | None = None,
        paper_ids: list[str] | None = None,
    ) -> set[str] | None:
        """Return matching chunk IDs when role or paper filters are active."""
        if not discourse_roles and not paper_ids:
            return None
        role_set = {r.upper() for r in discourse_roles} if discourse_roles else None
        paper_set = set(paper_ids) if paper_ids else None

        allowed: set[str] = set()
        for cid, chunk in self.chunks_by_id.items():
            if paper_set is not None and chunk.paper_id not in paper_set:
                continue
            if role_set is not None:
                chunk_roles = {chunk.dominant_role.upper(), *(r.upper() for r in chunk.roles)}
                if not (chunk_roles & role_set):
                    continue
            allowed.add(cid)
        return allowed

    def _dense_search(
        self,
        query: str,
        n_results: int,
        discourse_roles: list[str] | None = None,
        paper_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Query ChromaDB with optional metadata filters."""
        if not self.use_dense or not self.chunks_by_id:
            return []
        self._ensure_dense_backend()
        q_emb = self._embedder.encode([query], normalize_embeddings=True).tolist()

        clauses: list[dict[str, Any]] = []
        if discourse_roles:
            clauses.append({"dominant_role": {"$in": [r.upper() for r in discourse_roles]}})
        if paper_ids:
            clauses.append({"paper_id": {"$in": list(paper_ids)}})

        where: dict[str, Any] | None = None
        if len(clauses) == 1:
            where = clauses[0]
        elif len(clauses) > 1:
            where = {"$and": clauses}

        res = self._collection.query(
            query_embeddings=q_emb,
            n_results=min(n_results, len(self.chunks_by_id)),
            where=where,
        )
        ids = res.get("ids", [[]])[0]
        distances = res.get("distances", [[]])[0]
        return [(cid, 1.0 - float(dist)) for cid, dist in zip(ids, distances)]

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
        discourse_roles: list[str] | None = None,
        paper_ids: list[str] | None = None,
        candidate_k: int = 20,
        rrf_alpha: float = 0.5,
    ) -> list[RetrievedChunk]:
        """Search chunks in one of four ablation modes: bm25, dense, hybrid, hybrid_rerank."""
        valid_modes = {"bm25", "dense", "hybrid", "hybrid_rerank"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported retrieval mode {mode!r}; expected one of {sorted(valid_modes)}")

        allowed_ids = self._filter_allowed_ids(discourse_roles=discourse_roles, paper_ids=paper_ids)
        if allowed_ids is not None and len(allowed_ids) == 0:
            return []

        bm25_ranked = self.bm25.score_all(query, allowed_ids=allowed_ids)[:candidate_k]
        bm25_rank_map = {cid: idx for idx, (cid, _) in enumerate(bm25_ranked, start=1)}

        dense_ranked: list[tuple[str, float]] = []
        if mode in {"dense", "hybrid", "hybrid_rerank"} and self.use_dense:
            dense_ranked = self._dense_search(
                query,
                n_results=candidate_k,
                discourse_roles=discourse_roles,
                paper_ids=paper_ids,
            )
        dense_rank_map = {cid: idx for idx, (cid, _) in enumerate(dense_ranked, start=1)}

        if mode == "bm25":
            selected = bm25_ranked[:top_k]
        elif mode == "dense":
            selected = dense_ranked[:top_k] if dense_ranked else bm25_ranked[:top_k]
        else:
            fused = reciprocal_rank_fusion(
                bm25_ids=[cid for cid, _ in bm25_ranked],
                dense_ids=[cid for cid, _ in dense_ranked],
                alpha=rrf_alpha,
            )
            if mode == "hybrid_rerank" and self.use_reranker and fused:
                self._ensure_reranker()
                pool_ids = [cid for cid, _ in fused[:candidate_k] if cid in self.chunks_by_id]
                pairs = [[query, self.chunks_by_id[cid].text] for cid in pool_ids]
                ce_scores = self._reranker.predict(pairs)
                selected = sorted(
                    [(cid, float(sc)) for cid, sc in zip(pool_ids, ce_scores)],
                    key=lambda item: (-item[1], item[0]),
                )[:top_k]
            else:
                selected = fused[:top_k]

        results: list[RetrievedChunk] = []
        for cid, score in selected:
            base = self.chunks_by_id.get(cid)
            if base is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=base.chunk_id,
                    paper_id=base.paper_id,
                    paper_title=base.paper_title,
                    section=base.section,
                    page=base.page,
                    text=base.text,
                    dominant_role=base.dominant_role,
                    roles=list(base.roles),
                    score=float(score),
                    bm25_rank=bm25_rank_map.get(cid),
                    dense_rank=dense_rank_map.get(cid),
                )
            )
        return results
