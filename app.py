"""
AI Document Summarizer & Multi-Doc RAG Q&A - Streamlit web app
--------------------------------------------------------------
Upload one or more PDF/TXT files (including scanned PDFs via Gemini Vision OCR),
generate a streaming summary, and ask questions with latency/error logging.

Run locally:
    streamlit run app.py
"""

import hashlib
import io
import os
import time

import streamlit as st
from dotenv import load_dotenv
from google import genai

from app_logger import get_logger
from chunking import Chunk, chunk_pages
from llm import (
    MAX_CHARS,
    NOT_IN_DOCUMENT_RESPONSE,
    create_client,
    explain_api_error,
    ocr_page_image,
    rewrite_question,
    stream_answer_question,
    stream_summarize_document,
)
from loaders import DocumentLoadError, combine_pages, load_document
from retriever import (
    DEFAULT_TOP_K,
    SIMILARITY_THRESHOLD,
    DocumentRetriever,
    RetrievedChunk,
    SentenceTransformerEmbedder,
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
MAX_FILE_SIZE_MB = 15
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

logger = get_logger()

st.set_page_config(page_title="AI Document Assistant", page_icon="📄", layout="centered")


# ----------------------------------------------------------------------------
# Cached Resources & Helpers
# ----------------------------------------------------------------------------
def get_api_key() -> str:
    """Read the API key from st.secrets (deployment), falling back to .env (local)."""
    try:
        key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        key = None

    if not key:
        load_dotenv()
        key = os.getenv("GEMINI_API_KEY")

    key = (key or "").strip()
    return "" if key == "your_api_key_here" else key


@st.cache_resource
def get_client(api_key: str) -> genai.Client:
    """Create the Gemini client once and reuse it across reruns."""
    return create_client(api_key)


@st.cache_resource
def get_embedder() -> SentenceTransformerEmbedder:
    """Load the local sentence-transformers model once per app session."""
    start = time.perf_counter()
    embedder = SentenceTransformerEmbedder()
    logger.info("Embedding model loaded in %.2fs", time.perf_counter() - start)
    return embedder


@st.cache_resource(show_spinner=False)
def build_cached_index(
    files_fingerprint: tuple[tuple[str, str], ...],
    _files_payload: tuple[tuple[str, bytes], ...],
    _embedder: SentenceTransformerEmbedder,
    _client: genai.Client,
) -> dict:
    """Load (with OCR fallback), chunk, and embed files once per SHA-256 fingerprint."""
    start = time.perf_counter()
    all_chunks: list[Chunk] = []
    combined_sections: list[str] = []
    file_summaries: list[str] = []
    warnings: list[str] = []
    total_pages = 0
    total_ocr_pages = 0

    def run_ocr(png_bytes: bytes) -> str:
        return ocr_page_image(_client, png_bytes)

    for name, raw_bytes in _files_payload:
        try:
            pages = load_document(io.BytesIO(raw_bytes), filename=name, ocr_fn=run_ocr)
        except DocumentLoadError as exc:
            logger.warning("Document load skipped | file=%s | reason=%s", name, exc)
            warnings.append(f"**{name}**: {exc}")
            continue

        ocr_pages = sum(1 for p in pages if p.is_ocr)
        total_ocr_pages += ocr_pages
        file_text = combine_pages(pages)
        file_chunks = chunk_pages(pages)

        all_chunks.extend(file_chunks)
        combined_sections.append(f"=== FILE: {name} ===\n{file_text}")
        ocr_badge = f", {ocr_pages} OCR" if ocr_pages else ""
        file_summaries.append(
            f"**{name}** ({len(pages)}p{ocr_badge}, {len(file_chunks)} chunks)"
        )
        total_pages += len(pages)

    if not all_chunks:
        raise DocumentLoadError(
            "None of the uploaded files contained readable text (even after OCR)."
        )

    retriever = DocumentRetriever(embedder=_embedder)
    retriever.index_chunks(all_chunks)
    full_text = "\n\n".join(combined_sections)

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "Indexed %d file(s) | pages=%d | ocr_pages=%d | chunks=%d | latency=%.0fms",
        len(file_summaries),
        total_pages,
        total_ocr_pages,
        len(all_chunks),
        elapsed_ms,
    )

    return {
        "retriever": retriever,
        "full_text": full_text,
        "char_count": len(full_text),
        "page_count": total_pages,
        "ocr_page_count": total_ocr_pages,
        "chunk_count": len(all_chunks),
        "file_summaries": file_summaries,
        "warnings": warnings,
    }


def render_sources(sources: list[RetrievedChunk]) -> None:
    """Display retrieved chunks with file names, page numbers, and similarity scores."""
    if not sources:
        return
    with st.expander("View sources"):
        for idx, chunk in enumerate(sources, start=1):
            st.markdown(
                f"**Source {idx} — {chunk.source_file} (Page {chunk.page})** "
                f"(similarity: `{chunk.score:.2f}`)"
            )
            st.caption(chunk.text)
            if idx < len(sources):
                st.divider()


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("📄 AI Document Assistant")
st.caption(
    "Upload PDF or TXT files (including scanned PDFs), get a structured summary, then ask questions with file + page citations."
)

api_key = get_api_key()
if not api_key:
    st.error(
        "**GEMINI_API_KEY not found.** Add it to `.streamlit/secrets.toml` or a `.env` file. "
        "Get a free key at [Google AI Studio](https://aistudio.google.com/apikey)."
    )
    st.stop()

client = get_client(api_key)

# --- Sidebar: multi-file upload + size guard + summary button ---------------
with st.sidebar:
    st.header("Your documents")
    uploaded_files = st.file_uploader(
        f"Upload PDF or TXT files (max {MAX_FILE_SIZE_MB} MB each)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        oversized = [f.name for f in uploaded_files if f.size > MAX_FILE_SIZE_BYTES]
        if oversized:
            logger.warning("Rejected oversized upload: %s", ", ".join(oversized))
            st.error(
                f"File(s) exceed the {MAX_FILE_SIZE_MB} MB limit: {', '.join(oversized)}."
            )
            st.stop()

        files_payload = tuple((f.name, f.getvalue()) for f in uploaded_files)
        files_fingerprint = tuple(
            sorted((name, hashlib.sha256(data).hexdigest()) for name, data in files_payload)
        )

        if st.session_state.get("files_fingerprint") != files_fingerprint:
            with st.spinner("Reading and indexing document(s)..."):
                try:
                    embedder = get_embedder()
                    bundle = build_cached_index(
                        files_fingerprint, files_payload, embedder, client
                    )
                except DocumentLoadError as e:
                    logger.error("Indexing aborted: %s", e)
                    st.error(str(e))
                    st.stop()
                except Exception as e:
                    logger.exception("Unexpected indexing error")
                    st.error(f"Could not process these files: {e}")
                    st.stop()

            st.session_state.files_fingerprint = files_fingerprint
            st.session_state.retriever = bundle["retriever"]
            st.session_state.full_text = bundle["full_text"]
            st.session_state.char_count = bundle["char_count"]
            st.session_state.page_count = bundle["page_count"]
            st.session_state.ocr_page_count = bundle["ocr_page_count"]
            st.session_state.chunk_count = bundle["chunk_count"]
            st.session_state.file_summaries = bundle["file_summaries"]
            st.session_state.load_warnings = bundle["warnings"]
            st.session_state.messages = []
            st.session_state.summarized = False

        for warn in st.session_state.get("load_warnings", []):
            st.warning(warn)

        if st.session_state.char_count > MAX_CHARS:
            st.warning(
                f"Long documents: summary uses the first {MAX_CHARS:,} characters "
                f"(Q&A searches all {st.session_state.chunk_count:,} chunks)."
            )

        ocr_note = (
            f" ({st.session_state.ocr_page_count} OCR)"
            if st.session_state.get("ocr_page_count")
            else ""
        )
        st.success(
            f"Loaded **{len(st.session_state.file_summaries)} file(s)** — "
            f"{st.session_state.page_count} page(s){ocr_note}, "
            f"{st.session_state.chunk_count} chunks"
        )
        for item in st.session_state.file_summaries:
            st.caption(f"• {item}")

        if st.button(
            "✨ Generate summary",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.summarized,
        ):
            st.session_state.pending_summary = True

    st.divider()

# --- Main area: chat ---------------------------------------------------------
if not uploaded_files:
    st.info("👈 Upload one or more documents in the sidebar to get started.")
    st.stop()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"])

# Stream summary live in the main chat area when the sidebar button is clicked
if st.session_state.pop("pending_summary", False):
    with st.chat_message("assistant"):
        summary_start = time.perf_counter()
        try:
            summary = str(
                st.write_stream(
                    stream_summarize_document(client, st.session_state.full_text)
                )
            )
            logger.info(
                "Summary generated | chars=%d | latency=%.0fms",
                len(summary),
                (time.perf_counter() - summary_start) * 1000,
            )
            st.session_state.messages.append(
                {"role": "assistant", "content": summary, "sources": []}
            )
            st.session_state.summarized = True
            st.rerun()
        except Exception as e:
            logger.error("Summary failed | error=%s", e)
            st.error(explain_api_error(e))

if not st.session_state.messages:
    st.info("Click **Generate summary** in the sidebar, or ask a question across your documents below.")

# Handle a new question via RAG with live word-by-word streaming
if question := st.chat_input("Ask a question across your documents..."):
    prior_history = list(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    top_k = DEFAULT_TOP_K if len(st.session_state.file_summaries) == 1 else 6
    retrieved_chunks: list[RetrievedChunk] = []
    total_start = time.perf_counter()

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                rewrite_start = time.perf_counter()
                search_query = rewrite_question(client, question, prior_history)
                rewrite_ms = (time.perf_counter() - rewrite_start) * 1000

                ret_start = time.perf_counter()
                retrieved_chunks = st.session_state.retriever.retrieve(
                    search_query,
                    top_k=top_k,
                    threshold=SIMILARITY_THRESHOLD,
                )
                ret_ms = (time.perf_counter() - ret_start) * 1000

            if not retrieved_chunks:
                answer = NOT_IN_DOCUMENT_RESPONSE
                st.markdown(answer)
                logger.info(
                    "Q&A blocked (below threshold) | rewrite=%.0fms | retrieve=%.0fms | total=%.0fms",
                    rewrite_ms,
                    ret_ms,
                    (time.perf_counter() - total_start) * 1000,
                )
            else:
                gen_start = time.perf_counter()
                answer = str(
                    st.write_stream(
                        stream_answer_question(
                            client,
                            question,
                            retrieved_chunks,
                            prior_history,
                        )
                    )
                )
                gen_ms = (time.perf_counter() - gen_start) * 1000
                logger.info(
                    "Q&A answered | top_score=%.2f | chunks=%d | rewrite=%.0fms | retrieve=%.0fms | generate=%.0fms | total=%.0fms",
                    retrieved_chunks[0].score,
                    len(retrieved_chunks),
                    rewrite_ms,
                    ret_ms,
                    gen_ms,
                    (time.perf_counter() - total_start) * 1000,
                )
        except Exception as e:
            logger.error("Q&A failed | error=%s", e)
            answer = f"⚠️ {explain_api_error(e)}"
            retrieved_chunks = []
            st.markdown(answer)

        render_sources(retrieved_chunks)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": retrieved_chunks}
    )