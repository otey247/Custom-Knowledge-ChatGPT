"""Serve a local React document workspace and its question-answering API."""

import json
import os
import re
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from knowledge import Chunk, load_chunks, search
from model_providers import (
    DEFAULT_MODEL, PROVIDERS, IncompleteAnswer, ModelAnswer, RemoteOllamaModel,
    configured_models, openai_model,
)
from semantic import SemanticIndex


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CORPUS = PROJECT_DIR / "docs"
DEFAULT_BUILD = PROJECT_DIR / "web" / "dist"
INVALID_ANSWER = "The model returned an incomplete answer or invalid citations. Try rephrasing your question."
NO_EVIDENCE = {"status": "no_evidence", "claims": [], "sources": []}
MODEL_REQUIRED = "Configure an answer model in .env.local and restart Folio. See .env.example for the available providers."
HYBRID_KEY_REQUIRED = "Hybrid retrieval needs OPENAI_API_KEY for embeddings. Add it or use lexical retrieval, then restart Folio."
DEV_ORIGINS = {"http://127.0.0.1:5173", "http://localhost:5173", "http://[::1]:5173"}
LOCAL_HOST = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", re.I)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=8000)
    model_id: str | None = Field(default=None, min_length=1, max_length=200)


def source_record(i: int, passage: Chunk) -> dict:
    return {"id": i, "source": passage.source, "locator": passage.locator, "text": passage.text}


def validated_answer(output: str, passages: list[Chunk]) -> dict:
    try:
        answer = ModelAnswer.model_validate_json(output)
    except ValidationError:
        raise HTTPException(502, INVALID_ANSWER) from None
    if not answer.claims:
        return NO_EVIDENCE
    used = set()
    claims = []
    for claim in answer.claims:
        ids = list(dict.fromkeys(claim.sources))
        if not claim.text.strip() or not ids or any(i < 1 or i > len(passages) for i in ids):
            raise HTTPException(502, INVALID_ANSWER)
        used.update(ids)
        claims.append({"text": claim.text.strip(), "sources": ids})
    sources = [source_record(i, passages[i - 1]) for i in sorted(used)]
    return {"status": "answered", "claims": claims, "sources": sources}


def provider_error(error: Exception, provider: str) -> HTTPException:
    # Exception strings and response bodies can contain credentials and request content.
    if isinstance(error, IncompleteAnswer):
        return HTTPException(502, INVALID_ANSWER)
    if isinstance(error, RemoteOllamaModel):
        return HTTPException(503, "This Ollama model runs remotely. Choose a locally installed Ollama model.")
    label = PROVIDERS[provider]
    status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    if provider == "ollama":
        return HTTPException(502, "The Ollama request failed. Check that Ollama is running and the model is installed, then retry.")
    if status == 401:
        return HTTPException(503, f"{label} rejected the configured key. Check the key and restart Folio.")
    if status in (403, 404):
        return HTTPException(503, f"Check the configured {label} model ID and your API project's model access.")
    if status == 400:
        return HTTPException(502, f"{label} rejected the request. Check the API key and that the model supports this operation.")
    if status == 429:
        return HTTPException(429, f"{label} reported a usage limit. Check billing and rate limits, then retry.")
    return HTTPException(502, f"The {label} request failed. Check the connection and model configuration, then retry.")


def create_app(chunks: list[Chunk], *, client=None, model=DEFAULT_MODEL, mode="lexical",
               static_dir: Path = DEFAULT_BUILD, models=None, default_model_id=None) -> FastAPI:
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    documents = defaultdict(list)
    for chunk in chunks:
        documents[chunk.source].append(chunk)
    if models is None:
        models = [openai_model(client, model)] if client is not None else []
    model_by_id = {choice.id: choice for choice in models}
    if default_model_id and default_model_id not in model_by_id:
        raise ValueError("FOLIO_DEFAULT_MODEL must match a configured provider and model ID.")
    default = model_by_id.get(default_model_id) if default_model_id else next(iter(model_by_id.values()), None)
    retrieve = partial(search, chunks)
    retrieval_issue = None
    if mode == "hybrid":
        if client is None:
            retrieval_issue = HYBRID_KEY_REQUIRED
        else:
            try:
                retrieve = SemanticIndex(client, chunks).search
            except Exception as error:
                detail = provider_error(error, "openai").detail
                retrieval_issue = f"Could not build the hybrid index. {detail} Restart Folio to rebuild it."

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        host = request.headers.get("host", "")
        if not LOCAL_HOST.fullmatch(host):
            return JSONResponse({"detail": "Use the local workspace address."}, status_code=400)
        if request.method == "POST":
            origin = request.headers.get("origin")
            same_origin = f"{request.url.scheme}://{host}"
            if request.headers.get("sec-fetch-site") == "cross-site" or (
                origin is not None and origin != same_origin and origin not in DEV_ORIGINS
            ):
                return JSONResponse({"detail": "This workspace accepts local requests only."}, status_code=403)
            if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                return JSONResponse({"detail": "Send the question as application/json."}, status_code=415)
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, _error):
        detail = "Supply the name of an indexed document."
        if request.url.path == "/api/ask":
            detail = "Send a question of 1 to 8,000 characters and optionally a model_id from the workspace."
        return JSONResponse({"detail": detail}, status_code=422)

    @app.get("/api/workspace")
    def workspace():
        return {
            "model": default.name if default else model, "mode": mode,
            "configured": default is not None and retrieval_issue is None,
            "models": [choice.metadata() for choice in model_by_id.values()],
            "default_model_id": default.id if default else None,
            "setup_message": retrieval_issue or (MODEL_REQUIRED if not default else None),
            "documents": [
                {"name": name, "chunks": len(documents[name]), "format": Path(name).suffix[1:].lower()}
                for name in sorted(documents)
            ],
        }

    @app.get("/api/document")
    def document(name: str):
        if name not in documents:
            raise HTTPException(404, "Document not found in the index.")
        return {"name": name, "passages": [
            {"locator": p.locator, "text": p.text} for p in documents[name]
        ]}

    @app.post("/api/ask", max_body_size=131072)
    def ask(body: Question):
        choice = model_by_id.get(body.model_id) if body.model_id is not None else default
        if body.model_id is not None and choice is None:
            raise HTTPException(422, "This model is unavailable. Refresh the model list and select a configured model.")
        if retrieval_issue:
            raise HTTPException(503, retrieval_issue)
        try:
            passages = retrieve(body.question)
        except Exception as error:
            raise provider_error(error, "openai") from None
        if not passages:
            return NO_EVIDENCE
        if choice is None:
            raise HTTPException(503, MODEL_REQUIRED)
        evidence = [source_record(i, p) for i, p in enumerate(passages, 1)]
        payload = json.dumps({"question": body.question, "passages": evidence}, ensure_ascii=False)
        try:
            output = choice.generate(payload)
        except Exception as error:
            raise provider_error(error, choice.provider) from None
        return validated_answer(output, passages)

    if (static_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="web")
    else:
        @app.get("/")
        def missing_build():
            raise HTTPException(503, "Build the React app in web with npm ci and npm run build, or start Vite with npm run dev.")

    return app


def main():
    load_dotenv(PROJECT_DIR / ".env.local", override=False)
    mode = os.getenv("RETRIEVAL_MODE", "lexical").strip().lower()
    if mode not in ("lexical", "hybrid"):
        raise SystemExit("Set RETRIEVAL_MODE to lexical or hybrid.")
    try:
        port = int(os.getenv("PORT", "8000"))
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError:
        raise SystemExit("Set PORT to an integer from 1 to 65535.") from None
    try:
        chunks = load_chunks(Path(os.getenv("KNOWLEDGE_DIR") or DEFAULT_CORPUS))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not load the document collection. {error}") from None
    try:
        with ExitStack() as stack:
            models, embedding_client = configured_models(os.environ, stack)
            default_id = os.getenv("FOLIO_DEFAULT_MODEL", "").strip() or None
            app = create_app(chunks, client=embedding_client, models=models, mode=mode, default_model_id=default_id)
            uvicorn.run(app, host="127.0.0.1", port=port, access_log=False, proxy_headers=False)
    except ValueError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
