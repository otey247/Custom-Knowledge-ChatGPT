# Folio · Custom Knowledge Workspace

Folio helps people working with a local document collection find facts and check the evidence. Browse your files, ask a question, and open a citation to read the passage behind the answer.

## See it in action

![Folio shows the parts bin answer RC-17, its numbered citation, and the supporting passage from workshop-notes.txt](guides/assets/folio-workspace.webp)

[See the mobile question composer](guides/workspace-review.md#mobile-screenshot)

Ask **“What is the label on the orange parts bin?”** using the sample repair café documents. The supporting passage in `workshop-notes.txt`, chunk 1, gives the label **RC-17**. The screenshot shows the running app with a repeatable sample response. [Read the workshop notes](docs/workshop-notes.txt)

You can reproduce the retrieval step without an API key.

```console
$ python -m evals.retrieval
PASS  When does intake close? -> visitor-guide.md, chunk 1
PASS  What is the label on the orange parts bin? -> workshop-notes.txt, chunk 1
PASS  What should I bring to collect a repaired item? -> visitor-guide.md, chunk 1
PASS  Which constellations are visible from Antarctica? -> no match
4/4 lexical retrieval checks passed.
```

## Key capabilities

- Filter documents by filename and read indexed Markdown, plain text, JSON, and text-based PDFs. PDF citations include the page number.
- Inspect a cited passage or read the rest of its document. Folio verifies that each citation refers to a retrieved passage. Use the passage to judge whether it supports the claim.
- Choose an OpenAI, Claude, Gemini, or local Ollama model for each question. Folio shows the destination before sending and records the model beside the answer.
- Edit a question after an insufficient-evidence response, or retry a failed request. Drafts and conversations stay in the current browser tab.

## Quick start

Clone the repository and create a Python environment.

```sh
git clone https://github.com/otey247/Custom-Knowledge-ChatGPT.git
cd Custom-Knowledge-ChatGPT
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash or Zsh. Then install, build, and start Folio from the repository root.

```sh
python -m pip install -r requirements.txt
npm --prefix web ci
npm --prefix web run build
python app.py
```

Open the URL printed by the server and choose **Source library** to see two sample documents. To enable answers, copy `.env.example` to `.env.local`, set a provider key or an installed Ollama model, and restart the server. Choose an **Answer model**, select a sample question, and choose **Ask Folio**. [Default localhost URL](http://127.0.0.1:8000) · [Example configuration](.env.example) · [Provider setup](guides/operations.md#configuring-answer-models)

## Prerequisites and compatibility

| Component | Requirement |
| --- | --- |
| Python | 3.11, 3.12, or 3.13. The backend dependency pins are in [requirements.txt](requirements.txt). |
| Node.js and npm | Node 22.12+ on the 22.x line, or Node 24 LTS. Install the frontend dependencies with the checked-in [npm lockfile](web/package-lock.json). |
| Answer model | A provider key with access to a model that supports structured JSON, or a running Ollama server with a compatible local model. |
| Hybrid retrieval | An OpenAI API key for embeddings. The default keyword retrieval works locally. |

## Architecture

```mermaid
flowchart LR
    Browser[React workspace] <--> API[FastAPI on localhost]
    Corpus[Document folder] --> Search[Local passage index and ranking]
    API --> Search
    Search -. Hybrid mode .-> Embeddings[OpenAI Embeddings API]
    Search --> Model[Selected answer model]
    Model --> Citations[Citation ID validation]
    Citations --> API
```

The server loads the collection at startup. For each question it ranks passages, gives the model the selected text, and resolves citation IDs back to files. The browser and API share one local origin. [Request flow and API](guides/operations.md#request-flow-and-api)

## Development and testing

Run the offline tests, retrieval evaluation, and documentation checks from the repository root.

```sh
python -m unittest discover -s tests -v
python -m evals.retrieval
python scripts/validate_readme.py README.md --check-linked-docs
```

For frontend changes, build the app and exercise the affected workflow in a browser. CI runs the Python checks across the listed versions and builds the React app. [Workspace review](guides/workspace-review.md) · [CI workflow](.github/workflows/checks.yml)

## Configuration and security

Point `KNOWLEDGE_DIR` at your collection and restart. The server binds to loopback, and anyone who can reach the local service can read the corpus. Keep provider keys in the server environment or Git-ignored `.env.local`.

Folio sends the current question, source locators, and selected passages to the chosen answer model. With keyword retrieval and a local-only Ollama setup, the workflow stays on your computer. Hybrid retrieval separately sends uncached passages and search queries to the OpenAI embeddings endpoint, regardless of the selected answer model. [Settings and cache lifecycle](guides/operations.md#configuration) · [Security](SECURITY.md)

## Documentation and support

- [Operations, migration, and troubleshooting](guides/operations.md)
- [Workspace walkthrough and verification coverage](guides/workspace-review.md)
- [Sample visitor guide](docs/visitor-guide.md) and [workshop notes](docs/workshop-notes.txt)
- [Report a bug](https://github.com/otey247/Custom-Knowledge-ChatGPT/issues) or [report a security concern](SECURITY.md#reporting-a-vulnerability)

## Contributing

Include a sample question, the expected evidence, and the checks you ran when changing retrieval or answers. [Contributor guide](CONTRIBUTING.md)

## License

This repository does not specify a license for its own code. Contact the repository owner for permission to reuse it.
