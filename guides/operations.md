# Running Folio

The [quick start](../README.md#quick-start) builds the React workspace and serves it from the Python process. This guide covers custom collections, model choices, and the local API.

## Configuration

Set these variables in the server environment or in `.env.local` at the repository root. An exported variable takes precedence over the file. Restart `python app.py` after changing a value. Keep server credentials out of the `web/` directory.

Copy the checked-in example to `.env.local` and set `OPENAI_API_KEY` to enable answers. A blank value allows you to browse the sample documents in lexical mode. [Example configuration](../.env.example)

| Variable | Default | Effect |
| --- | --- | --- |
| `OPENAI_API_KEY` | Unset | Enables generation and OpenAI embeddings in this server process. Lexical mode can serve the document library without it. |
| `OPENAI_MODEL` | `gpt-6.2-sol` | Responses API model used to produce claims with source IDs. Choose a model with structured output support. |
| `RETRIEVAL_MODE` | `lexical` | `lexical` uses local BM25 ranking. `hybrid` combines lexical and vector rankings. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model for hybrid retrieval. A change selects a separate set of cache entries. |
| `KNOWLEDGE_DIR` | The repository’s `docs/` | Directory scanned at startup. An absolute path works regardless of where you launch the server. |
| `PORT` | `8000` | Local HTTP port for the API and built workspace. |

The project uses OpenAI’s Python SDK, FastAPI, Uvicorn, Pydantic, pypdf, and python-dotenv. Install the pinned backend requirements together. The frontend uses React and Vite with versions recorded in its npm lockfile. [Backend packages](../requirements.txt) · [Frontend manifest](../web/package.json)

### Choosing an answer model

The November 17, 2026 API release includes `gpt-6.2-sol` and `gpt-6.2-astra`. Start with the default Sol model for short document questions. To assess Astra on questions that require reconciling sources, run the same questions against the same corpus and compare the supporting passages, answer accuracy, latency, and API usage. The offline retrieval evaluation exercises ranking only. [API changelog](https://developers.openai.com/api/docs/changelog) · [Sol capabilities](https://developers.openai.com/api/docs/models/gpt-6.2-sol) · [Astra capabilities](https://developers.openai.com/api/docs/models/gpt-6.2-astra)

### Hybrid retrieval and its cache

With `RETRIEVAL_MODE=hybrid` and a key configured, startup embeds uncached document passages in batches. Folio reuses a local SQLite cache keyed by embedding model and a SHA-256 hash of the passage text. A changed passage or a new model can incur another API charge. Each search sends its question to the embedding endpoint. Folio combines the BM25 ranking and cosine similarity ranking with reciprocal rank fusion. [Embedding model](https://developers.openai.com/api/docs/models/text-embedding-3-small) · [Implementation](../semantic.py)

The cache lives at `.cache/knowledge-chat/embeddings.sqlite3`. It contains model names, passage hashes, and vectors. The running index uses only passages in the collection loaded at startup. Removing a document and restarting takes it out of search results, but old vectors can remain in the cache. To clear them, stop Folio and remove the cache file. The next hybrid startup embeds the current collection again. Clearing this file does not remove your source documents.

## Preparing a collection

Point `KNOWLEDGE_DIR` to a folder of UTF-8 TXT, Markdown, JSON, or text-based PDF files. Subfolders are supported. Hidden entries and links are skipped during traversal. Folio rejects unsupported files and reports unreadable sources during startup, so keep the collection separate from project guides and build outputs.

The loader splits text into overlapping passages of up to 1,600 characters with a target overlap of 160. PDF passages retain their page number. Encrypted PDFs and pages without extractable text require a readable text copy or OCR before ingestion. The collection limit is 10,000 passages. Restart the server after adding, changing, or removing a document. [Document loader and ranking](../knowledge.py)

## Request flow and API

The React app calls these endpoints on the local FastAPI server.

| Request | Result |
| --- | --- |
| `GET /api/workspace` | Model, retrieval mode, whether a server key is configured, and the document list with file formats and passage counts. |
| `GET /api/document?name=workshop-notes.txt` | Extracted passages and locators for that indexed document. Use the exact name from the document list. |
| `POST /api/ask` | Accepts JSON with one `question` string of 1–8,000 characters. Returns claims and their cited source records, or a `no_evidence` result. |

For a quick check with the sample collection, open the [workspace metadata](http://127.0.0.1:8000/api/workspace) or [workshop notes](http://127.0.0.1:8000/api/document?name=workshop-notes.txt). With a key configured, the following Python example exercises the same answer endpoint as the workspace.

```python
import json
from urllib.request import Request, urlopen

question = {"question": "What is the label on the orange parts bin?"}
request = Request(
    "http://127.0.0.1:8000/api/ask",
    data=json.dumps(question).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urlopen(request) as response:
    print(json.load(response))
```

Each question stands on its own. For example, ask “What does the visitor guide say to bring for pickup?” The server retrieves up to five passages and sends the current question, passage text, filenames, and locators to the Responses API. It requests structured claims with source IDs and sets `store=False`. The server verifies that each returned ID exists in the retrieved set. Read the cited text to judge whether it supports the claim. OpenAI’s data controls describe provider-side retention. [Structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs) · [Data controls](https://developers.openai.com/api/docs/guides/your-data)

## Using the workspace

1. Open **Source library** and filter by filename. Select a file to read its extracted passages.
2. In **Ask Folio**, enter a complete question or select a sample to fill the editor. Choose **Ask Folio** to submit. Enter submits from the editor, and Shift+Enter inserts a line break.
3. Select a citation to read the supporting passage. **Read all document passages** opens the rest of the indexed file. Press Escape or choose **Close source** to return to the citation.
4. After insufficient evidence, choose **Edit question** to start from the original wording. After a request error, **Retry question** resends the same text. Other drafts remain available from **Conversations in this tab**. Reloading or closing the tab clears those conversations and drafts.

You can browse or switch conversations while an answer is pending. Folio keeps the result with its original question when the request completes. After a setup change and server restart, choose **Check again** in the existing tab to keep any draft. [Workspace verification](workspace-review.md)

## Migrating an older checkout

1. Preserve any personal documents in your existing `docs/` folder. To keep a private collection separate from the samples, point `KNOWLEDGE_DIR` at its directory.
2. Create a fresh virtual environment and install the current `requirements.txt`. Dependency installation and the React build are in the [quick start](../README.md#quick-start).
3. Move any API key you previously assigned in `app.py` into the server environment or root `.env.local`. If a key was committed, revoke it and issue a replacement.
4. Run `python app.py` and open the local URL. Folio reads the source documents directly when it starts. The prior `index.json` is unused and can be archived. The original empty `Add json txt or pdfs here.txt` marker is ignored if present.
5. Try the same self-contained question and check the cited text. The former Gradio share link and raw conversation HTML have been replaced by the local React workspace.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| The home page asks for a frontend build | From `web/`, run `npm ci` and `npm run build`. Restart the Python process so it mounts `web/dist/` at the root. |
| Port 8000 is in use or opens another app | Set `PORT=8001` in `.env.local` if port 8001 is free. Restart Folio and open the URL printed by Uvicorn. |
| A document is missing | Check `KNOWLEDGE_DIR`, filename extension, and whether the entry is hidden or linked. Restart after changes. |
| A scan or encrypted PDF stops startup | Supply a text-based copy with readable text on each page. |
| The library opens but Ask Folio is disabled | Check that there is an indexed document and a nonempty question. If the setup message asks for a key, set `OPENAI_API_KEY` in the server environment or root `.env.local` and restart. |
| OpenAI rejects the model or reports a usage limit | Check the model ID, API project access, and billing or rate limits in the project that owns the key. |
| An answer lacks evidence | Open the source first, use a distinctive term in the question, and check the passages returned. For paraphrases, compare results in hybrid mode. |

When editing the frontend, run `python app.py` on port 8000 and start `npm run dev` from `web/` in a second terminal. Follow the local URL Vite prints. Its development proxy forwards `/api` to port 8000. Use the built workspace when validating the single-server quick start.
