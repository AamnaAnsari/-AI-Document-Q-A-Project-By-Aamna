"""
Google Gemini helpers for summarization, query rewriting, and grounded RAG Q&A.

Includes exponential-backoff retries on transient 429/500/503 API errors,
multi-document citations, and word-by-word streaming.
"""

from collections.abc import Callable, Iterator
import re
import time
from typing import TypeVar

from google import genai
from google.genai import errors, types

from retriever import RetrievedChunk

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
MODEL_NAME = "gemini-2.5-flash"
API_VERSION = "v1beta"
MAX_CHARS = 400_000  
MAX_HISTORY_MESSAGES = 6 
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 2.0
RETRYABLE_HTTP_CODES = {429, 500, 503}

T = TypeVar("T")

NOT_IN_DOCUMENT_RESPONSE = (
    "I couldn't find information about that in the uploaded document(s)."
)

SUMMARY_SYSTEM_PROMPT = """You are a helpful document assistant.
Summarize ONLY the document(s) provided below. Do not invent facts."""

SUMMARY_PROMPT_TEMPLATE = """Summarize the uploaded document(s) using exactly this structure:

## Overview
(2-3 sentences describing what the document(s) are about)

## Key Points
(4-7 bullet points with the most important information)

## Important Details
(Notable names, dates, numbers, or terms, as bullet points. Write "None" if there are none.)

## Conclusion
(1-2 sentences capturing the main takeaway)

=== DOCUMENT(S) START ===
{document}
=== DOCUMENT(S) END ==="""

REWRITE_PROMPT_TEMPLATE = """Rewrite the latest user question into a standalone search query
using the recent conversation so that pronouns (like "it", "they", "this", "that") are resolved.
If the question is already standalone, return it unchanged.
Return ONLY the rewritten query text, with no quotes or explanation.

Recent conversation:
{history}

Latest question: {question}
Standalone query:"""

RAG_SYSTEM_PROMPT = """You are a precise document Q&A assistant.
Answer the user's question using ONLY the retrieved document excerpts below.
- Do not use outside knowledge or guess.
- If the excerpts do not contain enough information to answer, say clearly that the uploaded document(s) do not contain that information, and do NOT include a "Sources:" line.
- Keep your answer concise and clear.
- Whenever you DO answer from the excerpts, end your response with a new line formatted exactly as:
Sources: filename.pdf (page X), other.pdf (page Y)
(List only the unique file + page pairs you actually used to form the answer.)"""


def create_client(api_key: str) -> genai.Client:
    """Create a Gemini client pinned to v1beta."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version=API_VERSION),
    )


def _call_with_retry(fn: Callable[[], T]) -> T:
    """Retry transient Gemini 429/500/503 errors with exponential backoff."""
    delay = INITIAL_BACKOFF_SECONDS
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn()
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code in RETRYABLE_HTTP_CODES and attempt < MAX_RETRIES:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError("Exceeded maximum retry attempts.")


def explain_api_error(error: Exception) -> str:
    """Turn an API exception into a user-friendly message."""
    if isinstance(error, errors.APIError):
        code = getattr(error, "code", None)
        if code in (400, 401, 403):
            raw = str(error)
            if "API_KEY_INVALID" in raw or "API key not valid" in raw:
                return (
                    "Your API key is invalid. Create a new one in Google AI Studio "
                    "and update it."
                )
            if "location is not supported" in raw.lower():
                return "Gemini's free tier isn't available from your current region/network."
            return f"The API rejected the request (HTTP {code}): {raw}"
        if code == 429:
            return "Free-tier rate limit reached even after retries. Please wait a minute and try again."
        if code and code >= 500:
            return "Gemini's servers are temporarily busy. Please try again shortly."
        return f"API error ({code}): {error}"
    return f"Unexpected error: {error}"


def _format_history(messages: list[dict], limit: int = MAX_HISTORY_MESSAGES) -> str:
    """Format recent chat turns into plain text for prompt context."""
    recent = messages[-limit:]
    lines: list[str] = []
    for msg in recent:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def _format_chunks(chunks: list[RetrievedChunk]) -> str:
    """Label each retrieved chunk with its source file name and page number."""
    blocks = [f"[File: {c.source_file} | Page {c.page}]\n{c.text}" for c in chunks]
    return "\n\n---\n\n".join(blocks)


def _build_rag_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict],
) -> str:
    """Build the grounded RAG user prompt shared by normal and streaming calls."""
    context_block = _format_chunks(chunks)
    history_block = _format_history(history) if history else "None"
    return (
        f"=== RETRIEVED EXCERPTS ===\n{context_block}\n=== END EXCERPTS ===\n\n"
        f"Recent conversation (for context only, not a factual source):\n"
        f"{history_block}\n\n"
        f"Question: {question}"
    )


def summarize_document(client: genai.Client, document_text: str) -> str:
    """Generate the structured summary from the combined text (capped at MAX_CHARS)."""
    capped_doc = document_text[:MAX_CHARS]
    response = _call_with_retry(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=SUMMARY_PROMPT_TEMPLATE.format(document=capped_doc),
            config=types.GenerateContentConfig(
                system_instruction=SUMMARY_SYSTEM_PROMPT,
                temperature=0.3,
            ),
        )
    )
    return response.text or "(The model returned an empty summary.)"


def stream_summarize_document(client: genai.Client, document_text: str) -> Iterator[str]:
    """Stream the structured summary word-by-word with retry on initial connection."""
    capped_doc = document_text[:MAX_CHARS]
    stream = _call_with_retry(
        lambda: client.models.generate_content_stream(
            model=MODEL_NAME,
            contents=SUMMARY_PROMPT_TEMPLATE.format(document=capped_doc),
            config=types.GenerateContentConfig(
                system_instruction=SUMMARY_SYSTEM_PROMPT,
                temperature=0.3,
            ),
        )
    )
    for chunk in stream:
        if chunk.text:
            for token in re.split(r"(\s+)", chunk.text):
                if token:
                    yield token
                    time.sleep(0.015)


def rewrite_question(
    client: genai.Client,
    question: str,
    history: list[dict],
) -> str:
    """Rewrite a follow-up question into a standalone search query using history."""
    if not history:
        return question

    prompt = REWRITE_PROMPT_TEMPLATE.format(
        history=_format_history(history),
        question=question,
    )
    try:
        response = _call_with_retry(
            lambda: client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0),
            )
        )
        rewritten = (response.text or "").strip()
        return rewritten or question
    except Exception:
        return question


def answer_question(
    client: genai.Client,
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict],
) -> str:
    """Answer a question grounded strictly in the retrieved chunks with citations."""
    user_prompt = _build_rag_prompt(question, chunks, history)
    response = _call_with_retry(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=RAG_SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
    )
    return response.text or "(The model returned an empty response.)"


def stream_answer_question(
    client: genai.Client,
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict],
) -> Iterator[str]:
    """Stream a grounded RAG answer word-by-word with retry on initial connection."""
    user_prompt = _build_rag_prompt(question, chunks, history)
    stream = _call_with_retry(
        lambda: client.models.generate_content_stream(
            model=MODEL_NAME,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=RAG_SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
    )
    for chunk in stream:
        if chunk.text:
            for token in re.split(r"(\s+)", chunk.text):
                if token:
                    yield token
                    time.sleep(0.015)

def ocr_page_image(client: genai.Client, image_bytes: bytes) -> str:
    """Extract text from a scanned PDF page PNG using Gemini Vision."""
    image_part = types.Part.from_bytes(data=image_bytes, mime_type="image/png")
    prompt = (
        "Extract all readable text from this scanned document page verbatim. "
        "Preserve headings, bullet points, and tables as plain text. "
        "If the page has no readable text, return an empty string."
    )
    response = _call_with_retry(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=[prompt, image_part],
            config=types.GenerateContentConfig(temperature=0.0),
        )
    )
    return (response.text or "").strip()