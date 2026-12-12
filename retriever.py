"""
Local embeddings (sentence-transformers) and in-memory ChromaDB vector store.

Uses cosine similarity with a lightweight keyword-overlap ranking boost and
near-duplicate filtering so repeated PDF blocks don't crowd out the real answer.
"""

from dataclasses import dataclass
import re
from typing import Protocol
import uuid

import chromadb
from sentence_transformers import SentenceTransformer

from chunking import Chunk

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 4
SIMILARITY_THRESHOLD = 0.30  # below this cosine similarity, treat as "not in doc"
DEDUP_OVERLAP_THRESHOLD = 0.55  
KEYWORD_BOOST_WEIGHT = 0.30  # ranking boost for exact query-term matches (hybrid feel)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
        "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
        "this", "to", "what", "when", "where", "which", "who", "why", "with",
    }
)


class Embedder(Protocol):
    """Minimal interface for text embedders (easy to mock in unit tests)."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of strings into normalized float vectors."""
        ...


class SentenceTransformerEmbedder:
    """Local sentence-transformers wrapper using normalized embeddings."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into L2-normalized vectors for cosine similarity."""
        if not texts:
            return []
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its cosine similarity score (0.0 to 1.0)."""

    text: str
    source_file: str
    page: int
    chunk_id: str
    score: float


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens for overlap and keyword matching."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _keyword_match_ratio(query_terms: set[str], chunk_text: str) -> float:
    """Return fraction of meaningful query terms present in chunk_text."""
    if not query_terms:
        return 0.0
    chunk_terms = _tokenize(chunk_text)
    return len(query_terms & chunk_terms) / len(query_terms)


def _is_near_duplicate(candidate_text: str, selected: list[RetrievedChunk]) -> bool:
    """Return True if candidate shares too many words with an already-selected chunk."""
    cand_words = _tokenize(candidate_text)
    if not cand_words:
        return True
    for item in selected:
        sel_words = _tokenize(item.text)
        union = cand_words | sel_words
        if union and (len(cand_words & sel_words) / len(union)) >= DEDUP_OVERLAP_THRESHOLD:
            return True
    return False


class DocumentRetriever:
    """In-memory ChromaDB retriever scoped to a single uploaded document."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._client = chromadb.EphemeralClient()
        # Unique collection name guarantees clean isolation per uploaded file
        collection_name = f"doc_{uuid.uuid4().hex}"
        self._collection = self._client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, chunks: list[Chunk]) -> int:
        """Embed and insert all document chunks into the ChromaDB collection."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        metadatas = [c.metadata for c in chunks]
        embeddings = self._embedder.encode(texts)

        self._collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> list[RetrievedChunk]:
        """Return up to top_k distinct chunks if the best match meets the threshold.

        If the collection is empty or the highest cosine similarity is below
        ``threshold``, returns an empty list so the caller can skip the LLM.
        """
        cleaned_query = query.strip()
        total_docs = self._collection.count()
        if not cleaned_query or total_docs == 0:
            return []

        # Fetch a wider pool so repeated blocks don't crowd out keyword-relevant chunks
        fetch_k = min(top_k * 5, total_docs)
        query_vector = self._embedder.encode([cleaned_query])[0]
        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=fetch_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        candidates: list[RetrievedChunk] = []
        for doc_text, meta, dist in zip(documents, metadatas, distances):
            # ChromaDB cosine space returns distance = 1 - cosine_similarity
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            candidates.append(
                RetrievedChunk(
                    text=doc_text,
                    source_file=str(meta["source_file"]),
                    page=int(meta["page"]),
                    chunk_id=str(meta["chunk_id"]),
                    score=similarity,
                )
            )

        best_cosine = max((c.score for c in candidates), default=0.0)
        if best_cosine < threshold:
            return []

        # Hybrid re-rank: cosine similarity + exact keyword overlap boost
        query_terms = _tokenize(cleaned_query) - _STOPWORDS
        candidates.sort(
            key=lambda item: item.score
            + KEYWORD_BOOST_WEIGHT * _keyword_match_ratio(query_terms, item.text),
            reverse=True,
        )

        selected: list[RetrievedChunk] = []
        for cand in candidates:
            if not _is_near_duplicate(cand.text, selected):
                selected.append(cand)
            if len(selected) == top_k:
                break

        return selected