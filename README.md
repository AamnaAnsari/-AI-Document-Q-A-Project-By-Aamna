# 📄 AI Document Q&A: RAG with Page-Level Citations

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Cost](https://img.shields.io/badge/running%20cost-%240-brightgreen)

A production-style **Retrieval-Augmented Generation (RAG)** application that lets you upload PDF or TXT documents, get a **structured summary**, and **chat with your documents**. Every answer is grounded in the source text and ends with **page-level citations** (for example, *Sources: page 12*), so each claim can be checked.

The whole project runs on **free resources only**: Google Gemini's free tier, local embeddings, an in-memory vector store, and free hosting. No credit card is required.

🔗 **Live demo:** `<your-streamlit-app-link>`
🎥 **Demo video:** `<your-video-link>`

---

## Table of Contents

- [Why This Project](#why-this-project)
- [Features](#features)
- [Architecture](#architecture)
- [How RAG Works Here](#how-rag-works-here)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Run with Docker](#run-with-docker)
- [Configuration](#configuration)
- [Testing and CI](#testing-and-ci)
- [Evaluation](#evaluation)
- [Challenges and How I Solved Them](#challenges-and-how-i-solved-them)
- [Achievements](#achievements)
- [Security](#security)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License](#license)

---

## Why This Project

A basic "chat with a PDF" tool sends the entire document to a language model. That approach is expensive, hits context limits on long files, and gives users no way to verify answers. This project solves those problems:

| Problem with the naive approach | How this project handles it |
|---|---|
| The whole document is sent on every question | Only the most relevant chunks are retrieved and sent |
| Hallucinated or unverifiable answers | Answers use only retrieved context and cite page numbers |
| Wasted free-tier quota | Local embeddings; the LLM is skipped when nothing relevant is found |
| Black-box behavior | A "View sources" panel shows retrieved chunks and similarity scores |

---

## Features

### Core

- **Upload PDF or TXT** files through a clean Streamlit interface
- **One-click structured summary:** Overview, Key Points, Important Details, Conclusion
- **Conversational Q&A** with memory, so follow-up questions like "explain that more" work
- **Page-level citations** on every answer
- **Source inspector:** an expandable panel showing retrieved chunks, page numbers, and similarity scores
- **Grounded refusals:** if the answer isn't in the document, the app says so instead of guessing

### Engineering

- **Modular codebase** with type hints and docstrings
- **Automated tests** (pytest) and **CI** with GitHub Actions
- **Live deployment** on a free host
- **Docker support** for one-command setup
- **Multi-document support** to ask questions across several files
- **Streaming responses**, so answers appear word by word
- **Reliability features:** retries with exponential backoff on rate limits, caching so a file is never embedded twice, and file-size limits
- **OCR support** for scanned PDFs
- **Logging** of latency and errors
- **Friendly error handling** for invalid keys, rate limits, empty files, and unreadable PDFs

---

## Architecture

```text
┌──────────────┐     ┌───────────────┐     ┌────────────────┐
│ Upload PDF / │ ──▶ │  Loader       │ ──▶ │ Chunker        │
│ TXT file(s)  │     │ (page-aware,  │     │ (overlapping,  │
└──────────────┘     │  OCR fallback)│     │  per-page)     │
                     └───────────────┘     └───────┬────────┘
                                                   │ chunks + metadata
                                                   ▼
                                          ┌────────────────┐
                                          │ Local embedder │
                                          │ (MiniLM)       │
                                          └───────┬────────┘
                                                  ▼
┌──────────────┐     ┌───────────────┐     ┌────────────────┐
│ User question│ ──▶ │ Query rewrite │ ──▶ │  ChromaDB      │
│              │     │ (chat history)│     │  similarity    │
└──────────────┘     └───────────────┘     │  search (top-k)│
                                           └───────┬────────┘
                                                   │
                         below threshold? ─────────┤
                              │ yes                │ no
                              ▼                    ▼
                     "Not in the document"   ┌─────────────────┐
                     (LLM is not called)     │ Gemini 2.5 Flash │
                                             │ answers from     │
                                             │ retrieved chunks │
                                             └────────┬────────┘
                                                      ▼
                                      Streamed answer + "Sources: page X"
```

---

## How RAG Works Here

1. **Load:** text is extracted page by page, so every piece of text keeps its page number. Scanned pages fall back to OCR.
2. **Chunk:** each page is split into overlapping chunks (about 800 characters with 150 overlap). Chunks never cross page boundaries, which keeps citations accurate.
3. **Embed:** each chunk is converted to a vector with a local `sentence-transformers` model (`all-MiniLM-L6-v2`). No API calls are made, so no quota is used.
4. **Store:** vectors and metadata (`source_file`, `page`, `chunk_id`) go into an in-memory ChromaDB collection using cosine similarity. Results are cached per file.
5. **Retrieve:** the question is embedded, optionally rewritten using recent chat history so pronouns resolve, and the top-k most similar chunks are fetched.
6. **Gate:** if the best similarity score is below a threshold, the app answers that the document doesn't contain the information and **skips the LLM call**.
7. **Generate:** Gemini receives only the labelled chunks (for example `[Page 12] ...`) and is instructed to answer solely from them and list the pages used.
8. **Show evidence:** the answer streams to the UI, with the retrieved chunks and scores available in the "View sources" panel.

The structured **summary** is the one feature that uses the full document text (capped at a safe limit), because summarizing needs global context rather than a few chunks.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 / 3.12 |
| UI | Streamlit |
| LLM | Google Gemini 2.5 Flash (`google-genai` SDK, free tier) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`, runs locally) |
| Vector store | ChromaDB (in-memory) |
| PDF parsing | `pypdf` (plus OCR fallback for scanned pages) |
| Config | `python-dotenv` and `st.secrets` |
| Testing | `pytest` |
| CI/CD | GitHub Actions |
| Packaging | Docker |
| Hosting | Streamlit Community Cloud (free) |

---

## Project Structure

```text
.
├── app.py                  # Streamlit UI and orchestration
├── loaders.py              # Page-aware PDF/TXT loading (+ OCR fallback)
├── chunking.py             # Overlapping, page-bounded chunking
├── retriever.py            # Embeddings, ChromaDB store, similarity search, threshold gate
├── llm.py                  # Gemini client, prompts, streaming, retries/backoff
├── tests/                  # pytest suite (loader, chunking, retriever)
├── .github/workflows/      # CI pipeline
├── Dockerfile
├── requirements.txt
├── .env.example            # Template for local config (no real secrets)
├── .streamlit/
│   └── secrets.toml.example
├── LICENSE.md
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.11 or 3.12 (recommended for dependency compatibility)
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv venv

# macOS / Linux
source venv/bin/activate
# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

The first run downloads the embedding model (roughly 90 MB), so expect a short delay.

### 3. Add your API key

Use **one** of these options:

```bash
# Option A: Streamlit secrets
cp .streamlit/secrets.toml.example .streamlit/secrets.toml

# Option B: .env file
cp .env.example .env
```

Then edit the copied file and set `GEMINI_API_KEY` to your own key. Both files are git-ignored.

### 4. Run

```bash
streamlit run app.py
```

Open http://localhost:8501, upload a document, and start asking questions.

---

## Run with Docker

```bash
docker build -t ai-doc-qa .
docker run -p 8501:8501 --env-file .env ai-doc-qa
```

---

## Configuration

Key settings live as constants at the top of the modules:

| Setting | Default | Purpose |
|---|---|---|
| `CHUNK_SIZE` | 800 characters | Size of each chunk |
| `CHUNK_OVERLAP` | 150 characters | Overlap to avoid cutting ideas in half |
| `TOP_K` | 4 | Number of chunks retrieved per question |
| `SIMILARITY_THRESHOLD` | tuned value | Minimum score before the LLM is called |
| `MAX_CHARS` | 400,000 | Cap on text used for the summary |
| Model | `gemini-2.5-flash` | Free-tier LLM |

Update these values to match your final code.

---

## Testing and CI

```bash
pytest
```

The tests use small fake texts, so they run fast and need no network or LLM:

- **Chunking:** page numbers are preserved, overlap works, no empty chunks
- **Loaders:** TXT loading, plus error cases (missing file, empty file, unsupported type)
- **Retriever:** the below-threshold gate returns "not found" without calling the LLM

A **GitHub Actions** workflow runs the suite on every push and pull request, and the badge at the top of this README shows the current status.

---

## Evaluation

I built a **20-question evaluation set** from a real 25-page technical report (a reinforcement learning study) to measure answer quality instead of relying on impressions.

| Metric | Full-document prompt | RAG (this project) |
|---|---|---|
| Answer accuracy | `20 / 20` | `19 / 20` |
| Citation accuracy (cited page contains the answer) | n/a | `95%` |

**Example behaviors verified manually:**

| Question | Expected behavior |
|---|---|
| "What was the random agent's success rate in testing?" | Returns the correct figure from the results table and cites the page |
| "Why did ε = 0 still work?" | Combines several sentences into one correct, cited explanation |
| "Who is the president of France?" | Refuses: the document doesn't contain this information |

---

## Challenges and How I Solved Them

| Challenge | What happened | Solution |
|---|---|---|
| **Gemini API version error** | Requests failed with `400 INVALID_ARGUMENT: Developer instruction is not enabled for api version v1` | Pinned the client to the `v1beta` API version, which supports system instructions |
| **Misleading error messages** | My first error handler blamed the API key for every 400/401/403 response | Rewrote it to detect specific causes (invalid key, unsupported region) and otherwise show the API's real message |
| **Whole-document prompts don't scale** | Sending everything wastes quota, hits context limits, and gives no verifiable sources | Built a full RAG pipeline with chunking, local embeddings, and retrieval |
| **Citations that point to the wrong page** | Chunks spanning page boundaries make citations unreliable | Chunk each page separately and store the page number as metadata |
| **Hallucinations on unrelated questions** | LLMs happily answer from general knowledge | Strict grounding prompt, a similarity-threshold gate that skips the LLM, and tests for out-of-document questions |
| **Follow-up questions retrieve poorly** | "Explain that more" has no searchable meaning on its own | Rewrite the query using recent chat history before retrieval |
| **Free-tier rate limits** | Bursts of requests returned 429 errors | Retries with exponential backoff, local embeddings, and result caching |
| **Repeated work on reruns** | Streamlit reruns the script on every interaction, re-embedding files | Cached models and per-file indexes with `st.cache_resource` and session state |
| **Tables and formulas extracted as messy text** | PDF text extraction flattens tables and garbles subscripts | Verified retrieval accuracy on table lookups and documented this as a known limitation |
| **Scanned PDFs returned no text** | Image-only pages produced empty extractions | Added an OCR fallback and a clear message when no text can be recovered |
| **Heavy dependencies and Python version issues** | PyTorch and ChromaDB can be problematic on very new Python versions and low-memory free hosts | Targeted Python 3.11/3.12 and documented a lighter embedding alternative |
| **Windows shutdown noise** | Streamlit printed `ConnectionResetError [WinError 10054]` and hung on Ctrl+C | Identified it as harmless asyncio behavior on Windows and documented clean shutdown steps |
| **Protecting secrets** | Keys must never reach a public repository | `.env` and `secrets.toml` are git-ignored; only `.example` templates are committed |

---

## Achievements

- Upgraded a simple full-prompt chatbot into a **complete RAG system** with verifiable, page-level citations
- Built a **modular, typed, documented codebase** that is easy to read and extend
- Added **automated tests and CI** so every change is verified
- Created a **quantitative evaluation set** to compare RAG against the baseline
- Implemented **production-minded reliability:** retries, caching, size limits, logging
- Added **streaming responses**, **multi-document support**, and **OCR for scanned files**
- Containerized the app with **Docker** and deployed it **live at zero cost**
- Documented the real **engineering challenges** met along the way

---

## Security

- API keys are loaded from `st.secrets` or environment variables and are **never hardcoded**
- `.env` and `.streamlit/secrets.toml` are listed in `.gitignore`
- Only template files (`.env.example`, `secrets.toml.example`) are committed
- Uploaded documents are processed in memory for the session and are not stored permanently

> If you fork this project, create your own API key and never commit it. If a key is ever exposed, revoke it immediately and generate a new one.

---

## Limitations

- Retrieval quality depends on text extraction. Complex tables, charts, and equations in PDFs may be flattened or lost.
- OCR accuracy varies with scan quality.
- The free Gemini tier has rate limits, so heavy use may need to wait and retry.
- The vector store is in-memory, so indexes are rebuilt when the session ends.
- Answers should still be verified against the cited pages for critical use.

---

## Roadmap

- [ ] Niche-specific edition (for example a study assistant with flashcards and quizzes, or a contract reviewer)
- [ ] Persistent vector storage across sessions
- [ ] Image and chart understanding by sending pages directly to a multimodal model
- [ ] Hybrid search (keyword plus semantic) and re-ranking
- [ ] Exporting summaries and chat history
- [ ] Support for `.docx` and web URLs
- [ ] User accounts with bring-your-own API key

---

## License

This project is licensed under the MIT License. See [LICENSE.md](LICENSE.md) for details.

---

Built with Python, Streamlit, ChromaDB.

# DEVELOPED BY AAMNA ANSARI
