import React, { useEffect, useRef, useState } from "react";
import { FileText, X } from "lucide-react";

export async function requestJson(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Couldn’t reach Folio. Check that the local server is running and try again.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const message = typeof body?.detail === "string" ? body.detail : "Folio couldn’t complete the request. Try again.";
    throw new Error(message);
  }
  if (!body) throw new Error("Folio received an unreadable response. Try again.");
  return body;
}

export function Status({ error = false, children, action, onAction }) {
  return <div className={error ? "status-message is-error" : "status-message"}>
    <p role={error ? "alert" : "status"}>{children}</p>
    {action && <button className="button" onClick={onAction}>{action}</button>}
  </div>;
}

function DocumentName({ name }) {
  const parts = name.split("/");
  return <span className="document-name">
    <strong>{parts.pop()}</strong>
    {!!parts.length && <small>{parts.join("/")}/</small>}
  </span>;
}

export function EvidencePanel({ documents, turn, onOpen, onLibrary }) {
  const sources = turn?.answer?.sources || [];
  if (!documents.length) return null;
  return <aside className="evidence-panel" aria-labelledby="evidence-title">
    {sources.length ? <>
      <h2 id="evidence-title">Sources in this answer</h2>
      <ul>{sources.map(passage => <li key={passage.id}>
        <button className="evidence-item" onClick={event => onOpen({ name: passage.source, passage }, event)}>
          <span className="evidence-number">{passage.id}</span>
          <DocumentName name={passage.source} />
          <small className="evidence-locator">{passage.locator}</small>
        </button>
      </li>)}</ul>
    </> : <>
      <h2 id="evidence-title">Documents</h2>
      <ul>{documents.slice(0, 4).map(({ name }) => <li key={name}>
        <button className="evidence-item" onClick={event => onOpen({ name }, event)}>
          <FileText aria-hidden="true" /><DocumentName name={name} />
        </button>
      </li>)}</ul>
    </>}
    <button className="text-action" onClick={onLibrary}>Browse all {documents.length} {documents.length === 1 ? "document" : "documents"}</button>
  </aside>;
}

export function Library({ documents, loading, error, onRetry, onOpen }) {
  const [filter, setFilter] = useState("");
  const query = filter.trim().toLowerCase();
  const matches = documents.filter(doc => doc.name.toLowerCase().includes(query));
  return <section className="library-view" aria-label="Documents">
    {loading ? <Status>Loading documents…</Status> : error
      ? <Status error action="Reload documents" onAction={onRetry}>{error}</Status>
      : !documents.length ? <Status action="Check again" onAction={onRetry}>
        Add a TXT, Markdown, JSON, or text-based PDF file to your knowledge folder and restart Folio.
      </Status>
      : <>
        <label className="filter-label" htmlFor="document-filter">Find a document</label>
        <input id="document-filter" type="search" value={filter} onChange={event => setFilter(event.target.value)} />
        <p className="result-count" role="status">
          {query && matches.length === 0 ? "No documents match." : matches.length + (matches.length === 1 ? " document" : " documents")}
        </p>
        {!matches.length
          ? <button className="button" onClick={() => {
            setFilter("");
            document.getElementById("document-filter")?.focus();
          }}>Clear search</button>
          : <ul className="document-list">{matches.map(doc => <li key={doc.name}>
            <button className="document-item" onClick={event => onOpen({ name: doc.name }, event)}>
              <FileText aria-hidden="true" />
              <DocumentName name={doc.name} />
              <span className="document-count">{doc.chunks} {doc.chunks === 1 ? "passage" : "passages"}</span>
            </button>
          </li>)}</ul>}
      </>}
  </section>;
}

export function SourceDialog({ selection, onClose }) {
  const ref = useRef(null);
  const [source, setSource] = useState(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const cited = selection.passage;
  const [wholeDocument, setWholeDocument] = useState(!cited);

  useEffect(() => {
    const dialog = ref.current;
    dialog.showModal();
    return () => dialog.close();
  }, []);

  useEffect(() => {
    if (!wholeDocument) return;
    const controller = new AbortController();
    setError("");
    requestJson("/api/document?name=" + encodeURIComponent(selection.name), { signal: controller.signal })
      .then(data => { if (!controller.signal.aborted) setSource(data); })
      .catch(err => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [selection.name, wholeDocument, attempt]);

  const passages = wholeDocument && source ? source.passages : cited ? [cited] : null;
  return <dialog className="source-dialog" ref={ref} aria-labelledby="dialog-title"
    onCancel={event => { event.preventDefault(); onClose(); }}>
    <header className="dialog-header">
      <div>
        <p>{cited ? "Citation " + cited.id : "Source document"}</p>
        <h2 id="dialog-title">{selection.name}</h2>
      </div>
      <button className="icon-button" autoFocus aria-label="Close source" onClick={onClose}><X aria-hidden="true" /></button>
    </header>
    <div className="dialog-body">
      {cited && <button className="button document-toggle" aria-expanded={wholeDocument} aria-controls="source-passages"
        onClick={() => setWholeDocument(value => !value)}>
        {wholeDocument ? "Show cited passage only" : "Read all document passages"}
      </button>}
      <div id="source-passages">
        {wholeDocument && (error
          ? <Status error action="Reload passages" onAction={() => setAttempt(n => n + 1)}>{error}</Status>
          : !source && <Status>Loading passages…</Status>)}
        {passages?.length === 0 && <Status>No extracted passages are available.</Status>}
        {passages?.map(passage => <section className="passage" key={passage.locator}>
            <h3>{passage.locator}{wholeDocument && source && passage.locator === cited?.locator && " · cited passage"}</h3>
            <p>{passage.text}</p>
          </section>)}
      </div>
    </div>
  </dialog>;
}
