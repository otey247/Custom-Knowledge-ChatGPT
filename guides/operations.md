# Running Folio

The [quick start](../README.md#quick-start) builds the React workspace and serves it from the Python process. This guide covers custom collections, model choices, and the local API.

## Configuration

Set these variables in the server environment or in `.env.local` at the repository root. An exported variable takes precedence over the file. Restart `python app.py` after changing a value. Keep server credentials out of the `web/` directory.

Copy the checked-in example to `.env.local`. In lexical mode you can browse the sample documents before enabling an answer model. [Example configuration](../.env.example)

| Variable | Default | Effect |
| --- | --- | --- |
| `RETRIEVAL_MODE` | `lexical` | `lexical` uses local BM25 ranking. `hybrid` combines lexical and vector rankings. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model for hybrid retrieval. A change selects a separate set of cache entries. |
| `KNOWLEDGE_DIR` | The repository’s `docs/` | Directory scanned at startup. An absolute path works regardless of where you launch the server. |
| `PORT` | `8000` | Local HTTP port for the API and built workspace. |

Install the pinned backend requirements together. The frontend uses React and Vite with versions recorded in its npm lockfile. [Backend packages](../requirements.txt) · [Frontend manifest](../web/package.json)

## Configuring answer models

Enable as many providers as you need. Each model must support structured JSON output on its provider’s API. The picker uses model IDs you’ve configured on the server.

| Provider | Enable with | Model settings | Default |
| --- | --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | `OPENAI_MODELS` or `OPENAI_MODEL` | `gpt-6.2-sol` |
| Claude | `ANTHROPIC_API_KEY` | `ANTHROPIC_MODELS` or `ANTHROPIC_MODEL` | `claude-sonnet-5-5` |
| Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `GEMINI_MODELS` or `GEMINI_MODEL` | `gemini-3.8-flash` |
| Ollama | Set a model ID and run Ollama | `OLLAMA_MODELS` or `OLLAMA_MODEL` | Choose an installed model |

The plural variables accept comma-separated model IDs and take precedence over the singular variables. Set `FOLIO_DEFAULT_MODEL` to an available `provider:model` ID, such as `anthropic:claude-sonnet-5-5`. Otherwise Folio chooses the first enabled provider in the table and its first listed model. Existing `OPENAI_API_KEY` and `OPENAI_MODEL` settings continue to work. The OpenAI SDK also honors `OPENAI_BASE_URL` if set. [OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs) · [Claude models](https://platform.claude.com/docs/en/models/overview) · [Gemini models](https://aistudio.google.com/docs/models)

### Run with local Ollama

1. Start Ollama on the same computer as Folio. For local-only use, set `OLLAMA_NO_CLOUD=1` in the Ollama process and restart it. [Ollama’s local-only settings](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features)
2. Run `ollama list` and copy an installed chat model’s name exactly, including any tag. Put it in `OLLAMA_MODELS` in Folio’s `.env.local`. Add more names separated by commas if needed.
3. Keep `RETRIEVAL_MODE=lexical` for a local workflow. Restart Folio and choose the Ollama model from **Answer model**.

Folio uses `http://127.0.0.1:11434` by default. Set `OLLAMA_BASE_URL` if your local server uses a different loopback port. Folio checks the model’s metadata before sending the question and passages and declines models identified as remote. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

### Hybrid retrieval and its cache

With `RETRIEVAL_MODE=hybrid` and `OPENAI_API_KEY` set, startup sends uncached document passages to the OpenAI embeddings endpoint in batches. Each search sends its question to that endpoint, regardless of the answer model. Folio reuses a local SQLite cache keyed by embedding model and a SHA-256 hash of the passage text. A changed passage or a new embedding model can incur another API charge. Folio combines the BM25 ranking and cosine similarity ranking with reciprocal rank fusion. [Embedding model](https://developers.openai.com/api/docs/models/text-embedding-3-small) · [Implementation](../semantic.py)

The cache lives at `.cache/knowledge-chat/embeddings.sqlite3`. It contains model names, passage hashes, and vectors. The running index uses only passages in the collection loaded at startup. Removing a document and restarting takes it out of search results, but old vectors can remain in the cache. To clear them, stop Folio and remove the cache file. The next hybrid startup embeds the current collection again. Clearing this file does not remove your source documents.

## Preparing a collection

Point `KNOWLEDGE_DIR` to a folder of UTF-8 TXT, Markdown, JSON, or text-based PDF files. Subfolders are supported. Hidden entries and links are skipped during traversal. Folio rejects unsupported files and reports unreadable sources during startup, so keep the collection separate from project guides and build outputs.

The loader splits text into overlapping passages of up to 1,600 characters with a target overlap of 160. PDF passages retain their page number. Encrypted PDFs and pages without extractable text require a readable text copy or OCR before ingestion. The collection limit is 10,000 passages. Restart the server after adding, changing, or removing a document. [Document loader and ranking](../knowledge.py)

## Request flow and API

The React app calls these endpoints on the local FastAPI server.

| Request | Result |
| --- | --- |
| `GET /api/workspace` | Configured models, `default_model_id`, answer readiness, retrieval mode, and indexed documents. Each model has an `id`, `provider`, human-readable `label`, and `name`. |
| `GET /api/document?name=workshop-notes.txt` | Extracted passages and locators for that indexed document. Use the exact name from the document list. |
| `POST /api/ask` | Accepts one `question` string of 1–8,000 characters and an optional `model_id` from the model list. Omitting it uses the server default. An unavailable ID returns an error. |

With an answer model configured, the following Python example uses the default model. Set the optional `model_id` field to choose a different one. [Workspace metadata](http://127.0.0.1:8000/api/workspace) · [Workshop notes](http://127.0.0.1:8000/api/document?name=workshop-notes.txt)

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

Each question stands on its own. The server sends the current question and up to five passages, including relative filenames and locators, to the selected model. It requests structured claims and validates that their source IDs refer to retrieved passages. The endpoint returns claims and cited source records or a `no_evidence` result. Read the cited text to judge whether it supports a claim. [Security and data handling](../SECURITY.md)

## Using the workspace

1. Open **Source library** and filter by filename. Select a file to read its extracted passages.
2. In **Ask Folio**, choose an **Answer model** and enter a complete question or select a sample to fill the editor. Choose **Ask Folio** to submit. Enter submits from the editor, and Shift+Enter inserts a line break.
3. Select a citation to read the supporting passage. **Read all document passages** opens the rest of the indexed file. Press Escape or choose **Close source** to return to the citation.
4. After insufficient evidence, choose **Edit question** to start from the original wording. **Retry question** uses the original model. An edited question uses the current selection. Other drafts remain available from **Conversations in this tab**. Reloading or closing the tab clears those conversations and drafts.

You can browse or switch conversations while an answer is pending. Folio keeps the result with its original question and model when the request completes. After a setup change and server restart, choose **Refresh models** or **Check again** to update the model list without losing a draft. [Workspace verification](workspace-review.md)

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
| The library opens but Ask Folio is disabled | Check that there is an indexed document, a nonempty question, and a configured answer model. Read any setup message above the composer. |
| A cloud provider rejects a request | Check the exact model ID, structured-output support, project access, and billing or rate limits. |
| Ollama fails to answer | Check that Ollama is running on loopback and that `ollama list` shows the model listed in Folio’s configuration. |
| An answer lacks evidence | Open the source first, use a distinctive term in the question, and check the passages returned. For paraphrases, compare results in hybrid mode. |

When editing the frontend, run `python app.py` on port 8000 and start `npm run dev` from `web/` in a second terminal. Follow the local URL Vite prints. Its development proxy forwards `/api` to port 8000. Use the built workspace when validating the single-server quick start.
