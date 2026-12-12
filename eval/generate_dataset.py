"""
Generate a 20-question RAG evaluation dataset from ANY PDF or TXT file.

Creates 17 grounded in-document Q&A pairs (with exact page numbers) and
3 out-of-scope questions to test the retriever's "not in document" gate.

Usage:
    python eval/generate_dataset.py --file path/to/any.pdf --output eval/qa_dataset.json
"""

import argparse
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv
from google.genai import types

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm import MODEL_NAME, create_client
from loaders import PageContent, load_document

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DEFAULT_NUM_IN_DOC = 17
DEFAULT_NUM_UNANSWERABLE = 3
MAX_CONTEXT_CHARS = 120_000  

DATASET_PROMPT_TEMPLATE = """You are building a rigorous RAG evaluation dataset from the document below.

Generate a JSON array of exactly {total} objects:
- {num_in_doc} items with "unanswerable": false — questions that CAN be answered strictly from the document.
  * Spread questions across different pages (beginning, middle, end).
  * Mix factual lookups, specific numbers/dates/terms, and 2-3 conceptual or comparison questions.
  * Set "expected_pages" to the exact integer page number(s) from the [Page X] headers that contain the answer.
  * Keep "expected_answer" concise (1-2 factual sentences).
- {num_unanswerable} items with "unanswerable": true — questions that are NOT answered anywhere in the document (to test hallucination/threshold blocking).
  * Set "expected_answer" to "Not in document" and "expected_pages" to [].

Return ONLY valid JSON matching this exact schema:
[
  {{
    "id": 1,
    "question": "...",
    "expected_answer": "...",
    "expected_pages": [1],
    "unanswerable": false
  }}
]

=== DOCUMENT START ===
{document}
=== DOCUMENT END ==="""


def _format_pages_for_generation(pages: list[PageContent], max_chars: int) -> str:
    """Format pages with [Page X] headers, evenly sampling if the document is huge."""
    blocks = [f"[Page {p.page}]\n{p.text}" for p in pages]
    joined = "\n\n".join(blocks)
    if len(joined) <= max_chars:
        return joined

    # Sample evenly across the document so early, middle, and late pages are represented
    selected: list[str] = []
    total_chars = 0
    step = max(1, len(blocks) // 25)
    for block in blocks[::step]:
        if total_chars + len(block) > max_chars:
            break
        selected.append(block)
        total_chars += len(block)
    return "\n\n".join(selected)


def generate_dataset(
    file_path: Path,
    output_path: Path,
    num_in_doc: int = DEFAULT_NUM_IN_DOC,
    num_unanswerable: int = DEFAULT_NUM_UNANSWERABLE,
) -> None:
    """Load any PDF/TXT, draft Q&A pairs via Gemini JSON mode, and save to disk."""
    load_dotenv()
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in .env before generating a dataset.")

    print(f"Loading {file_path.name}...")
    with file_path.open("rb") as f:
        pages = load_document(f, filename=file_path.name)

    labeled_doc = _format_pages_for_generation(pages, MAX_CONTEXT_CHARS)
    total = num_in_doc + num_unanswerable

    prompt = DATASET_PROMPT_TEMPLATE.format(
        total=total,
        num_in_doc=num_in_doc,
        num_unanswerable=num_unanswerable,
        document=labeled_doc,
    )

    print(f"Generating {total} Q&A pairs ({num_in_doc} in-doc + {num_unanswerable} unanswerable)...")
    client = create_client(api_key)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json",
        ),
    )

    raw_json = (response.text or "").strip()
    dataset = json.loads(raw_json)

    # Normalize IDs cleanly (1..N)
    for idx, item in enumerate(dataset, start=1):
        item["id"] = idx

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(dataset)} Q&A pairs to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a synthetic RAG evaluation dataset from any PDF or TXT."
    )
    parser.add_argument("--file", type=Path, required=True, help="Path to any PDF or TXT file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/qa_dataset.json"),
        help="Output JSON path",
    )
    parser.add_argument("--in-doc", type=int, default=DEFAULT_NUM_IN_DOC)
    parser.add_argument("--unanswerable", type=int, default=DEFAULT_NUM_UNANSWERABLE)
    args = parser.parse_args()

    generate_dataset(
        file_path=args.file,
        output_path=args.output,
        num_in_doc=args.in_doc,
        num_unanswerable=args.unanswerable,
    )