"""Unit tests for DocumentRetriever using an offline fake embedder."""

import math

from chunking import Chunk
from retriever import DocumentRetriever


class FakeKeywordEmbedder:
    """Deterministic 3D embedder for offline testing (no HuggingFace download).

    Maps texts into orthogonal dimensions based on simple domain keywords:
      dim 0 -> reinforcement learning terms
      dim 1 -> cooking terms
      dim 2 -> fallback dimension
    """

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            rl_score = float(
                sum(w in lower for w in ("bellman", "reward", "policy", "q-learning"))
            )
            cook_score = float(
                sum(w in lower for w in ("pasta", "recipe", "oven", "garlic"))
            )
            fallback = 1.0 if (rl_score == 0.0 and cook_score == 0.0) else 0.0

            norm = math.sqrt(rl_score**2 + cook_score**2 + fallback**2)
            vectors.append([rl_score / norm, cook_score / norm, fallback / norm])
        return vectors


def _build_sample_retriever() -> DocumentRetriever:
    retriever = DocumentRetriever(embedder=FakeKeywordEmbedder())
    chunks = [
        Chunk(
            text="The Bellman equation decomposes the value function into immediate reward and future value.",
            source_file="rl_notes.pdf",
            page=4,
            chunk_id="rl_notes.pdf::p4::c1",
        ),
        Chunk(
            text="Q-learning updates action values using an off-policy temporal difference target.",
            source_file="rl_notes.pdf",
            page=9,
            chunk_id="rl_notes.pdf::p9::c1",
        ),
    ]
    retriever.index_chunks(chunks)
    return retriever


def test_retrieve_returns_empty_when_below_threshold() -> None:
    retriever = _build_sample_retriever()
  
    results = retriever.retrieve(
        "How long do I bake garlic pasta in the oven?",
        top_k=4,
        threshold=0.30,
    )
    assert results == []


def test_retrieve_returns_ranked_chunks_above_threshold() -> None:
    retriever = _build_sample_retriever()
    results = retriever.retrieve(
        "Explain the Bellman reward equation",
        top_k=4,
        threshold=0.30,
    )
    assert len(results) == 2
    assert results[0].score >= 0.99
    assert {r.page for r in results} == {4, 9}