"""
AI Document Summarizer & Q&A Tool
---------------------------------
Reads a local PDF or TXT file, prints a structured summary, then lets you
ask follow-up questions about the document in the terminal.

Powered by the free tier of Google Gemini (google-genai SDK).

Usage:
    python main.py path/to/document.pdf
"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pypdf import PdfReader

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
MODEL_NAME = "gemini-2.5-flash"

MAX_CHARS = 400_000

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

# Instructions that stay active for the whole conversation.
SYSTEM_PROMPT_TEMPLATE = """You are a helpful document assistant.
Answer questions using ONLY the document below. If the answer is not in the
document, say so clearly instead of guessing. Keep answers concise and clear.

=== DOCUMENT START ===
{document}
=== DOCUMENT END ==="""

# The prompt that produces the structured summary.
SUMMARY_PROMPT = """Summarize the document using exactly this structure:

## Overview
(2-3 sentences describing what the document is about)

## Key Points
(4-7 bullet points with the most important information)

## Important Details
(Notable names, dates, numbers, or terms, as bullet points. Write "None" if there are none.)

## Conclusion
(1-2 sentences capturing the main takeaway)"""


# ----------------------------------------------------------------------------
# Step 1: Read the document
# ----------------------------------------------------------------------------
def read_document(file_path: str) -> str:
    """Read a PDF or TXT file and return its text. Exits with a friendly
    message if something goes wrong."""
    path = Path(file_path)

    if not path.is_file():
        sys.exit(f"Error: file not found: '{file_path}'")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        sys.exit(f"Error: unsupported file type '{extension}'. Use a .pdf or .txt file.")

    try:
        if extension == ".pdf":
            reader = PdfReader(path)
            # extract_text() may return None for pages without text
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:  # corrupted PDF, permission problems, etc.
        sys.exit(f"Error: could not read '{file_path}': {e}")

    text = text.strip()
    if not text:
        sys.exit(
            "Error: no readable text found. If this is a scanned PDF (images only), "
            "it needs OCR first, which this tool does not support."
        )

    if len(text) > MAX_CHARS:
        print(f"Note: document is long, using only the first {MAX_CHARS:,} characters.\n")
        text = text[:MAX_CHARS]

    return text


# ----------------------------------------------------------------------------
# Step 2: Connect to Gemini
# ----------------------------------------------------------------------------
def create_client() -> genai.Client:
    """Load the API key from the .env file and create a Gemini client."""
    load_dotenv()  # reads variables from a local .env file
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key or api_key == "your_api_key_here":
        sys.exit(
            "Error: GEMINI_API_KEY is missing.\n"
            "Create a .env file (copy .env.example) and add your key.\n"
            "Get a free key at https://aistudio.google.com/apikey"
        )

   
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )


def explain_api_error(error: Exception) -> str:
    """Turn an API exception into a beginner-friendly message."""
    if isinstance(error, errors.APIError):
        code = getattr(error, "code", None)
        if code in (400, 401, 403):
            raw = str(error)
            if "API_KEY_INVALID" in raw or "API key not valid" in raw:
                return "Your API key is invalid. Create a new one in Google AI Studio and update .env."
            if "location is not supported" in raw.lower():
                return "Gemini's free tier isn't available from your current region/network."
            # Anything else: show Google's own message so the real cause is visible
            return f"The API rejected the request (HTTP {code}): {raw}"
        if code == 429:
            return (
                "Rate limit reached on the free tier. Wait a minute and try again."
            )
        if code and code >= 500:
            return "Gemini's servers are having trouble. Try again in a moment."
        return f"API error ({code}): {error}"
    return f"Unexpected error: {error}"


# ----------------------------------------------------------------------------
# Step 3: Summary + interactive Q&A
# ----------------------------------------------------------------------------
def start_chat(client: genai.Client, document: str):
    """Create a chat session that remembers the document and past questions."""
    return client.chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT_TEMPLATE.format(document=document),
            temperature=0.3,  # lower = more factual, less creative
        ),
    )


def ask(chat, message: str) -> str:
    """Send a message to the chat and return the reply text."""
    response = chat.send_message(message)
    return response.text or "(The model returned an empty response.)"


def question_loop(chat) -> None:
    """Let the user ask questions until they type 'quit'."""
    print("\nAsk questions about the document. Type 'quit' to exit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        try:
            print(f"\nAI: {ask(chat, question)}\n")
        except Exception as e:
            print(f"\n{explain_api_error(e)}\n")


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize a PDF/TXT file and ask questions about it."
    )
    parser.add_argument("file", help="Path to a .pdf or .txt file")
    args = parser.parse_args()

    document = read_document(args.file)
    print(f"Loaded '{args.file}' ({len(document):,} characters).")

    client = create_client()
    chat = start_chat(client, document)

    print("\nGenerating summary...\n")
    try:
        print(ask(chat, SUMMARY_PROMPT))
    except Exception as e:
        sys.exit(f"\n{explain_api_error(e)}")

    question_loop(chat)


if __name__ == "__main__":
    main()