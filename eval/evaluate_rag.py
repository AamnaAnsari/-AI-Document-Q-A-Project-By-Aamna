"""
Evaluate RAG vs. No-RAG accuracy, page citation accuracy, and context savings.
Supports automatic retry on 429/503 errors and checkpoint resume via results.json.

Usage:
    python eval/evaluate_rag.py --pdf "C:\\Users\\star com\\Downloads\\MEOPE_AIML.pdf" --dataset eval/qa_dataset.json
"""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Callable, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from chunking import chunk_pages
from llm import (
    MAX_CHARS,
    MODEL_NAME,
    NOT_IN_DOCUMENT_RESPONSE,
    answer_question,
    create_client,
)
from loaders import combine_pages, load_document
from retriever import (
    DEFAULT_TOP_K,
    SIMILARITY_THRESHOLD,
    DocumentRetriever,
    SentenceTransformerEmbedder,
)

T = TypeVar("T")

NO_RAG_SYSTEM_PROMPT = """You are a helpful document assistant.
Answer questions using ONLY the document below. If the answer is not in the
document, say clearly that the document does not contain that information.
Keep answers concise and clear.

=== DOCUMENT START ===
{document}
=== DOCUMENT END ==="""

PAIR_JUDGE_PROMPT = """You are a strict grading assistant.
Grade both Candidate A (RAG) and Candidate B (No-RAG) against the Expected Answer.
- If Unanswerable is true, mark true ONLY if the candidate clearly says the document does not contain the information.
- Otherwise, mark true if the candidate captures the key facts from the Expected Answer without contradictions.

Return ONLY valid JSON: {{"rag_correct": true/false, "no_rag_correct": true/false}}

Question: {question}
Unanswerable: {unanswerable}
Expected Answer: {expected}
Candidate A (RAG): {rag_answer}
Candidate B (No-RAG): {no_rag_answer}"""


def call_with_retry(fn: Callable[[], T], max_retries: int = 4) -> T:
    """Retry transient Gemini 429/503 errors with backoff."""
    wait_seconds = 15
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code in (429, 500, 503) and attempt < max_retries:
                print(f"  [HTTP {code}] Waiting {wait_seconds}s before retry {attempt}/{max_retries - 1}...")
                time.sleep(wait_seconds)
                wait_seconds *= 2
                continue
            raise
    raise RuntimeError("Exceeded max retries.")


def parse_cited_pages(answer: str) -> set[int]:
    """Extract cited page numbers from a 'Sources: page X, page Y' line."""
    match = re.search(r"sources:\s*(.+)$", answer, flags=re.IGNORECASE | re.MULTILINE)
    if not match:
        return set()
    return {int(num) for num in re.findall(r"\d+", match.group(1))}


def ask_no_rag(client: genai.Client, full_text: str, question: str) -> str:
    """Baseline: stuff the entire document into the system instruction."""
    response = call_with_retry(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=NO_RAG_SYSTEM_PROMPT.format(
                    document=full_text[:MAX_CHARS]
                ),
                temperature=0.2,
            ),
        )
    )
    return (response.text or "").strip()


def judge_pair(
    client: genai.Client,
    question: str,
    expected: str,
    rag_answer: str,
    no_rag_answer: str,
    unanswerable: bool,
) -> tuple[bool, bool]:
    """Grade both RAG and No-RAG answers in one Gemini JSON call."""
    prompt = PAIR_JUDGE_PROMPT.format(
        question=question,
        unanswerable=unanswerable,
        expected=expected,
        rag_answer=rag_answer,
        no_rag_answer=no_rag_answer,
    )
    response = call_with_retry(
        lambda: client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
    )
    parsed = json.loads((response.text or "{}").strip())
    return bool(parsed.get("rag_correct", False)), bool(parsed.get("no_rag_correct", False))


def evaluate(pdf_path: Path, dataset_path: Path, delay: float, output_path: Path) -> None:
    """Run RAG vs. No-RAG benchmark with automatic resume from output_path."""
    load_dotenv()
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in .env before running evaluation.")

    client = create_client(api_key)

    print(f"Loading and indexing {pdf_path.name}...")
    with pdf_path.open("rb") as f:
        pages = load_document(f, filename=pdf_path.name)
    full_text = combine_pages(pages)
    chunks = chunk_pages(pages)

    embedder = SentenceTransformerEmbedder()
    retriever = DocumentRetriever(embedder=embedder)
    retriever.index_chunks(chunks)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    total = len(dataset)
    no_rag_context_chars = min(len(full_text), MAX_CHARS)

    # Load any previously completed items to resume cleanly
    records: list[dict] = []
    done_ids: set[int] = set()
    if output_path.exists():
        records = json.loads(output_path.read_text(encoding="utf-8"))
        done_ids = {int(r["id"]) for r in records}
        if done_ids:
            print(f"Resuming: {len(done_ids)}/{total} already completed in {output_path}")

    for idx, item in enumerate(dataset, start=1):
        item_id = int(item.get("id", idx))
        if item_id in done_ids:
            continue

        question = item["question"]
        expected = item["expected_answer"]
        expected_pages = set(item.get("expected_pages", []))
        unanswerable = bool(item.get("unanswerable", False))

        print(f"[{idx}/{total}] {question}")

        # --- RAG path ---
        retrieved = retriever.retrieve(
            question, top_k=DEFAULT_TOP_K, threshold=SIMILARITY_THRESHOLD
        )
        if not retrieved:
            rag_answer = NOT_IN_DOCUMENT_RESPONSE
            rag_chars = 0
        else:
            rag_chars = sum(len(c.text) for c in retrieved)
            rag_answer = call_with_retry(
                lambda: answer_question(client, question, retrieved, history=[])
            )
            time.sleep(delay)

        cited_pages = parse_cited_pages(rag_answer)
        cite_ok = (len(cited_pages) == 0) if unanswerable else bool(cited_pages & expected_pages)

        # --- No-RAG baseline path ---
        no_rag_answer = ask_no_rag(client, full_text, question)
        time.sleep(delay)

        # --- Single combined judge call ---
        rag_ok, no_rag_ok = judge_pair(
            client, question, expected, rag_answer, no_rag_answer, unanswerable
        )
        time.sleep(delay)

        records.append(
            {
                "id": item_id,
                "question": question,
                "unanswerable": unanswerable,
                "expected_pages": sorted(expected_pages),
                "rag_context_chars": rag_chars,
                "rag_answer": rag_answer,
                "rag_cited_pages": sorted(cited_pages),
                "rag_correct": rag_ok,
                "citation_correct": cite_ok,
                "no_rag_answer": no_rag_answer,
                "no_rag_correct": no_rag_ok,
            }
        )

        # Checkpoint after every question so progress is never lost
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    rag_correct = sum(int(r["rag_correct"]) for r in records)
    no_rag_correct = sum(int(r["no_rag_correct"]) for r in records)
    citation_correct = sum(int(r["citation_correct"]) for r in records)
    avg_rag_chars = int(
        sum(r.get("rag_context_chars", 0) for r in records) / max(1, len(records))
    )
    reduction_pct = (
        (1.0 - (avg_rag_chars / no_rag_context_chars)) * 100.0
        if no_rag_context_chars
        else 0.0
    )

    print("\n=== EVALUATION SUMMARY (README-READY) ===")
    print("| Metric | RAG | No-RAG (Full Doc) |")
    print("| --- | --- | --- |")
    print(
        f"| Answer Accuracy | {rag_correct}/{len(records)} ({rag_correct / len(records):.0%}) "
        f"| {no_rag_correct}/{len(records)} ({no_rag_correct / len(records):.0%}) |"
    )
    print(
        f"| Citation Accuracy | {citation_correct}/{len(records)} ({citation_correct / len(records):.0%}) | N/A |"
    )
    print(
        f"| Avg Context Sent | {avg_rag_chars:,} chars ({reduction_pct:.0f}% smaller) "
        f"| {no_rag_context_chars:,} chars |"
    )
    print(f"\nDetailed results saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG vs. No-RAG on a PDF.")
    parser.add_argument("--pdf", type=Path, required=True, help="Path to test PDF")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/qa_dataset.json"),
        help="Path to Q&A JSON dataset",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=6.0,
        help="Seconds to pause between Gemini calls to stay within free-tier RPM",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/results.json"),
        help="Where to write detailed JSON results",
    )
    args = parser.parse_args()
    evaluate(args.pdf, args.dataset, args.delay, args.output)