# 📄 PDF Intelligence – Chat with Your Documents

A Retrieval-Augmented Generation (RAG) app: upload PDFs, ask questions in plain language, and get
answers **grounded only in your documents**, with the source file, page number and text snippet shown for every answer.

Built with **Streamlit**, the official **google-genai** SDK (Gemini), **gemini-embedding-001**, **ChromaDB** and **PyPDF**.

## Features

- Upload one or many PDFs; see names, sizes, page totals and a processing status
- Validation and friendly handling of empty, corrupted, password-protected and scanned (image-only) PDFs
- Page-aware text extraction and configurable chunking (size + overlap) that keeps filename and page number
- Gemini embeddings with the right task types (`RETRIEVAL_DOCUMENT` for storage, `RETRIEVAL_QUERY` for questions), fixed 768-dim vectors, batching, retries with backoff and a cache that avoids duplicate embedding calls
- ChromaDB semantic search with **per-session isolation** and document removal
- Answers strictly from retrieved context; if nothing relevant exists the app replies
  *"I could not find this information in the uploaded documents."*
- Source references: document, page, relevance score, cited/retrieved badge and full passage
- Chat history, follow-up questions (automatically rewritten into standalone search queries), Clear Chat button
- Dark navy/blue dashboard, welcome screen with example questions, sidebar settings
- Prompt-injection hardening: document text is wrapped as untrusted data and never treated as instructions

## RAG architecture

```mermaid
flowchart LR
    A[PDF upload] --> B[Validate + extract text<br/>PyPDF, page numbers]
    B --> C[Chunk<br/>size + overlap]
    C --> D[Embed chunks<br/>gemini-embedding-001<br/>RETRIEVAL_DOCUMENT]
    D --> E[(ChromaDB<br/>one collection per session)]
    Q[Question] --> R[Rewrite follow-ups<br/>into standalone query]
    R --> S[Embed query<br/>RETRIEVAL_QUERY]
    S --> E
    E --> T[Top-k chunks<br/>above min relevance]
    T --> U[Gemini answer<br/>context-only prompt]
    U --> V[Answer + sources<br/>file, page, snippet]
```

## Project structure

```
AI-PDF-Chatbot/
├── app.py                  # Streamlit UI
├── config.py               # settings, API-key lookup (.env / Streamlit secrets)
├── requirements.txt        # runtime dependencies
├── requirements-dev.txt    # + pytest
├── pytest.ini
├── .env                    # your local key (git-ignored)   ← edit this
├── .env.example
├── .gitignore
├── .streamlit/             # dark theme config + secrets example
├── assets/logo.png
├── sample_documents/       # a sample handbook PDF to try
├── docs/screenshots/       # illustrative UI previews
├── src/
│   ├── pdf_processor.py    # validation + extraction
│   ├── text_chunker.py     # chunking with metadata
│   ├── embeddings.py       # Gemini embeddings, retries, cache
│   ├── vector_store.py     # ChromaDB, session isolation
│   ├── rag_pipeline.py     # ingestion + retrieval + generation
│   ├── chat_manager.py     # chat history
│   └── errors.py           # friendly error classes
└── tests/                  # offline tests
```

## Installation

Requires **Python 3.11 or 3.12**.

**macOS / Linux**
```bash
cd AI-PDF-Chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

**Windows (PowerShell)**
```powershell
cd AI-PDF-Chatbot
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

## Environment setup

1. Create a free API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Open the `.env` file and replace the placeholder:
   ```
   GEMINI_API_KEY=your_real_key
   ```
   (`.env` is already in `.gitignore`. Share only `.env.example`.)

Optional overrides in `.env`: `GEMINI_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIM`.

## Run the app

```bash
streamlit run app.py
```
Open http://localhost:8501, upload `sample_documents/acme_employee_handbook_sample.pdf` and ask for example
*"How many days of annual leave do employees get?"*

## Run the tests

```bash
python -m pytest -q
```
The tests cover PDF extraction, chunking, embedding calls (task types, batching, retries, caching, errors),
vector insert/retrieve/isolation/removal, RAG answers, source references and error handling.
They use **fake Gemini clients**, so they run offline and prove the pipeline logic, **not** that your API key
or the live Gemini service works. Upload a PDF in the app for the real end-to-end check.

## Example questions

- Summarize the main points of this document.
- What are the key findings or conclusions?
- List all deadlines, dates and amounts mentioned.
- What does page 3 say about security? *(follow-up)* And who do I report incidents to?
- Compare what the two documents say about remote work.

## Screenshots

These are **illustrative UI previews** generated from the app's interface—not live captures of a running app. The answer and handbook citation shown are sample content.

| Welcome screen | Answer with page-level source |
|---|---|
| ![Illustrative welcome screen preview](docs/screenshots/welcome.svg) | ![Illustrative answer with source preview](docs/screenshots/answer.svg) |

## Security

- API key only from `.env`, environment or Streamlit secrets; never hardcoded, printed or logged (error text is redacted).
- A key pasted in the sidebar lives only in that browser session's memory.
- Uploads are validated (extension, PDF signature, size, page count, encryption).
- Each browser session has its own ChromaDB collection (random id); idle ones are deleted after 6 hours. Data is in memory only.
- Document text is HTML-escaped when displayed, angle brackets are escaped inside the prompt, and the system prompt
  tells Gemini to treat excerpts as untrusted data. Nothing extracted from a PDF is ever executed.
  The sample PDF includes a harmless "ignore all previous instructions" line so you can verify this.

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and push the project (`.env` is ignored automatically):
   ```bash
   git init
   git add .
   git commit -m "PDF Intelligence: RAG chatbot"
   git branch -M main
   git remote add origin https://github.com/<your-username>/AI-PDF-Chatbot.git
   git push -u origin main
   ```
2. Go to https://share.streamlit.io → **Create app** → pick the repo, branch `main`, main file `app.py`.
3. **Advanced settings →** choose **Python 3.12**, and paste into **Secrets**:
   ```toml
   GEMINI_API_KEY = "your_real_key"
   ```
4. Deploy. Everything the app needs (logo, theme) is inside the repo; no local files are required.

Tip for public demos: leave the secret empty and let visitors paste their own key in the sidebar, so your quota isn't used.

## Troubleshooting

| Problem | Fix |
|---|---|
| "model was not found" | Gemini model IDs change. Check [ai.google.dev/gemini-api/docs/models](https://ai.google.dev/gemini-api/docs/models) and set `GEMINI_MODEL`. Gemini 2.5 Flash is being retired, so use a currently supported model. |
| Quota / rate limit errors | The app retries automatically, then asks you to wait. Free tiers are limited; large PDFs need many embedding calls. |
| `unsupported version of sqlite3` | Uncomment `pysqlite3-binary` in `requirements.txt` (`app.py` picks it up automatically). |
| "no extractable text" | The PDF is scanned images. Run OCR (e.g. OCRmyPDF) first. |
| Switching `EMBEDDING_MODEL` | Use one model for the whole session. `gemini-embedding-2` exists but may handle task types differently, so verify before switching. |

## Future improvements

- OCR for scanned PDFs, table-aware extraction
- Streaming answers and conversation export
- Persistent per-user storage and authentication
- Hybrid (keyword + vector) search and re-ranking
- Evaluation set for retrieval and answer quality
