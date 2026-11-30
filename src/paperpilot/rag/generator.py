"""Grounded multi-paper answer generation with Gemini, Groq, Ollama, and extractive fallback."""

from __future__ import annotations

import os
import re
from typing import Any

from paperpilot.data.ingestion import split_academic_sentences
from paperpilot.schemas import Citation, RAGResponse, RetrievedChunk


def build_rag_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Build a citation-grounded prompt from retrieved discourse-tagged paper chunks."""
    context_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        cite_tag = f"[{chunk.paper_title}, p.{chunk.page}, {chunk.dominant_role}]"
        context_blocks.append(
            f"Source {idx} {cite_tag} (Section: {chunk.section}):\n{chunk.text}"
        )
    context_str = "\n\n".join(context_blocks) if context_blocks else "No retrieved evidence."
    return (
        "You are PaperPilot, a rigorous scientific literature assistant.\n"
        "Answer the user's question ONLY using the provided Sources below.\n"
        "Cite every factual claim inline using the exact bracket format `[Paper Title, p.X, ROLE]`.\n"
        "If the sources do not contain enough evidence to answer part of the question, state that clearly.\n\n"
        f"Question: {question}\n\n"
        f"Sources:\n{context_str}\n\n"
        "Grounded Answer:"
    )


def compute_citation_coverage(answer: str, citations: list[Citation]) -> float:
    """Compute the fraction of answer sentences that contain an explicit inline citation."""
    raw_sentences = split_academic_sentences(answer.strip())
    bracket_only = re.compile(r"^\s*\[[^\]]+\]\s*[.!?]?\s*$")
    sentences: list[str] = []
    for sent in raw_sentences:
        if bracket_only.match(sent) and sentences:
            sentences[-1] = f"{sentences[-1]} {sent}"
        elif len(sent.strip()) > 3:
            sentences.append(sent.strip())
    if not sentences:
        return 0.0

    paper_titles = {c.paper_title.lower() for c in citations if c.paper_title}
    bracket_pattern = re.compile(r"\[[^\]]+,\s*p\.\d+[^\]]*\]")

    cited = 0
    for sent in sentences:
        if bracket_pattern.search(sent):
            cited += 1
            continue
        lowered = sent.lower()
        if any(title in lowered for title in paper_titles):
            cited += 1
    return cited / len(sentences)


def _chunks_to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    """Convert RetrievedChunk objects into clean Citation entries."""
    return [
        Citation(
            paper_id=c.paper_id,
            paper_title=c.paper_title,
            section=c.section,
            page=c.page,
            dominant_role=c.dominant_role,
            snippet=c.text[:260].rstrip() + ("..." if len(c.text) > 260 else ""),
            score=c.score,
        )
        for c in chunks
    ]


class GroundedAnswerGenerator:
    """Pluggable LLM synthesis client with automatic zero-crash extractive fallback."""

    def __init__(
        self,
        provider: str | None = None,
        gemini_model: str | None = None,
        groq_model: str | None = None,
        ollama_model: str | None = None,
        ollama_base_url: str | None = None,
    ) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
        self.gemini_model = gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.groq_model = groq_model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.ollama_model = ollama_model or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        self.ollama_base_url = (ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")

    def _call_gemini(self, prompt: str) -> str:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=self.gemini_model, contents=prompt)
        return (response.text or "").strip()

    def _call_groq(self, prompt: str) -> str:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")
        import httpx

        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": self.groq_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()

    def _call_ollama(self, prompt: str) -> str:
        import httpx

        resp = httpx.post(
            f"{self.ollama_base_url}/api/generate",
            json={"model": self.ollama_model, "prompt": prompt, "stream": False},
            timeout=60.0,
        )
        resp.raise_for_status()
        return str(resp.json().get("response", "")).strip()

    @staticmethod
    def _extractive_synthesis(question: str, chunks: list[RetrievedChunk]) -> str:
        """Deterministic offline synthesis formatting top evidence sentences with citations."""
        if not chunks:
            return f"No relevant evidence was found in the indexed papers for: '{question}'."

        lines: list[str] = []
        for chunk in chunks[:3]:
            first_sentence = split_academic_sentences(chunk.text.strip())[0].rstrip(".!?")
            cite = f"[{chunk.paper_title}, p.{chunk.page}, {chunk.dominant_role}]"
            lines.append(f"{first_sentence} {cite}.")
        return " ".join(lines)

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> RAGResponse:
        """Synthesize a cited answer from retrieved chunks, falling back gracefully if offline."""
        citations = _chunks_to_citations(chunks)
        prompt = build_rag_prompt(question, chunks)

        active_provider = self.provider
        answer = ""
        if self.provider == "extractive":
            answer = self._extractive_synthesis(question, chunks)
        else:
            try:
                if self.provider == "gemini":
                    answer = self._call_gemini(prompt)
                elif self.provider == "groq":
                    answer = self._call_groq(prompt)
                elif self.provider == "ollama":
                    answer = self._call_ollama(prompt)
                else:
                    raise ValueError(f"Unknown provider: {self.provider}")
            except Exception:
                active_provider = "extractive (fallback)"
                answer = self._extractive_synthesis(question, chunks)

        if not answer:
            active_provider = "extractive (fallback)"
            answer = self._extractive_synthesis(question, chunks)

        coverage = compute_citation_coverage(answer, citations)
        return RAGResponse(
            question=question,
            answer=answer,
            provider=active_provider,
            citations=citations,
            citation_coverage=coverage,
        )
