# Folio · Custom Knowledge ChatGPT

Folio is a local workspace for asking questions about a folder of documents. Browse the collection, ask a question, and check each cited passage against its source. Two short documents from a fictional repair café let you try it before adding your own files.

## See it in action

![Folio’s local document workspace with the sample repair café collection](guides/assets/folio-workspace.webp)

**What is the label on the orange parts bin?** With the sample collection, GPT-6.2 Sol returned **RC-17** and cited `[1]`, pointing to `workshop-notes.txt`, chunk 1. The passage reads “The orange parts bin is labeled RC-17.” [Read the sample document](docs/workshop-notes.txt)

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

- Browse Markdown, plain text, JSON, and text-based PDFs in one collection. PDF citations include the page number.
- Search locally with BM25 keyword ranking. Enable hybrid retrieval to include passages with similar meaning even when the wording differs.
- Ask a question and inspect the evidence for individual claims. Folio checks that each citation identifies a retrieved passage and reports insufficient evidence when retrieval finds nothing or the model declines to answer.

## Quick start

Clone the repository and create a Python environment.

```sh
git clone https://github.com/otey247/Custom-Knowledge-ChatGPT.git
cd Custom-Knowledge-ChatGPT
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash or Zsh. Then install the backend, build the workspace, and start the server.

```sh
python -m pip install -r requirements.txt
cd web
npm ci
npm run build
cd ..
python app.py
```

Open [Folio on localhost](http://127.0.0.1:8000) to browse the two sample documents. Lexical mode supports browsing without credentials. To generate an answer, put `OPENAI_API_KEY` in the server environment or the repository root’s `.env.local`, restart the server, and ask the orange-bin question above. Stop the server with Ctrl+C.

## Prerequisites and compatibility

| Component | Requirement |
| --- | --- |
| Python | 3.11, 3.12, or 3.13. The backend dependency pins are in [requirements.txt](requirements.txt). |
| Node.js and npm | Node 22.12+ on the 22.x line, or Node 24 LTS. Install the frontend dependencies with the checked-in [npm lockfile](web/package-lock.json). |
| OpenAI API | A project key with access to the configured answer model. Hybrid mode also requires access to the embedding model. |

Folio defaults to `gpt-6.2-sol`. Set `OPENAI_MODEL=gpt-6.2-astra` to try a more capable reasoning model on harder questions. OpenAI released both API models on November 17, 2026. [API changelog](https://developers.openai.com/api/docs/changelog) · [GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) · [GPT-6.2 Astra](https://developers.openai.com/api/docs/models/gpt-6.2-astra)

## Architecture

```mermaid
flowchart LR
    Corpus[Document folder] --> Index[Local passages and locators]
    Index --> Search[Retrieval]
    Browser[React workspace] <--> API[FastAPI on localhost]
    API --> Search
    Search -. Hybrid mode .-> Embeddings[OpenAI Embeddings API]
    Search --> Evidence[Ranked evidence]
    Evidence --> Model[OpenAI Responses API]
    Model --> Citations[Citation checks]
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

For frontend changes, run `npm ci` and `npm run build` in `web/`, then open the workspace served by `python app.py`. CI runs the Python checks across all three listed versions and builds the React app. [CI workflow](.github/workflows/checks.yml)

## Configuration and security

The default corpus lives in `docs/`. To use private files, point `KNOWLEDGE_DIR` at a separate directory and restart. The server binds to loopback. Browsers with access to the service can read the corpus.

In lexical mode, answer generation sends the current question, source locators, and selected passages to OpenAI. In hybrid mode, Folio also sends uncached passage text and each search query to the Embeddings API. The API key belongs in the server environment. [Settings and cache lifecycle](guides/operations.md#configuration) · [Security](SECURITY.md)

## Documentation and support

- [Operations, migration, and troubleshooting](guides/operations.md)
- [Sample visitor guide](docs/visitor-guide.md) and [workshop notes](docs/workshop-notes.txt)
- [Report a bug](https://github.com/otey247/Custom-Knowledge-ChatGPT/issues) or [report a security concern](SECURITY.md#reporting-a-vulnerability)

## Contributing

Include a sample question, the expected evidence, and the checks you ran when changing retrieval or answers. [Contributor guide](CONTRIBUTING.md)

## License

This repository does not specify a license for its own code. Contact the repository owner for permission to reuse it.
