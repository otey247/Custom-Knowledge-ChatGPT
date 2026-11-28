import React, { useEffect, useRef, useState } from "react";
import { BookOpen, ChevronRight, FileText, X } from "lucide-react";

export async function requestJson(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const message = typeof body?.detail === "string" ? body.detail : "The workspace request failed. Please try again.";
    throw new Error(message);
  }
  if (!body) throw new Error("The workspace returned an unreadable response. Please try again.");
  return body;
}

export function Status({ error, children, onRetry }) {
  return <div className={`status-message${error ? " is-error" : ""}`} role={error ? "alert" : "status"}>
    <span>{children}</span>
    {onRetry && <button className="retry-button" onClick={onRetry}>Try again</button>}
  </div>;
}

export function Library({ documents, loading, error, onRetry, onOpen }) {
  return <section className="library-view" aria-labelledby="library-title">
    <header className="library-heading">
      <h1 id="library-title">Source <em>library.</em></h1>
      <p className="library-summary">Browse the documents Folio uses to answer your questions.</p>
    </header>
    {loading ? <Status>Loading your sources…</Status> : error ? <Status error onRetry={onRetry}>{error}</Status>
      : !documents.length ? <Status>Your library is empty. Add a supported file to your knowledge folder and restart the server.</Status>
      : <div className="document-list">
        {documents.map(doc => <button key={doc.name} className="document-item" onClick={() => onOpen({ name: doc.name })}>
          <span className="document-icon"><FileText size={22} /></span>
          <span className="document-info"><strong>{doc.name}</strong><small>{String(doc.format).toUpperCase()}</small></span>
          <span className="document-count">{doc.chunks} {doc.chunks === 1 ? "passage" : "passages"}</span>
          <ChevronRight aria-hidden="true" size={17} />
        </button>)}
      </div>}
  </section>;
}

export function SourceDialog({ selection, onClose }) {
  const ref = useRef(null);
  const [document, setDocument] = useState(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const cited = selection.passage;
  useEffect(() => {
    const dialog = ref.current;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  useEffect(() => {
    if (cited) return;
    const controller = new AbortController();
    setDocument(null);
    setError("");
    requestJson("/api/document?name=" + encodeURIComponent(selection.name), { signal: controller.signal })
      .then(data => { if (!controller.signal.aborted) setDocument(data); })
      .catch(err => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [selection.name, cited, attempt]);
  const passages = cited ? [cited] : document?.passages;
  return <div className="dialog-backdrop"><dialog className="source-dialog" ref={ref}
    aria-labelledby="dialog-title" onCancel={event => { event.preventDefault(); onClose(); }}
    onClick={event => {
      if (event.target !== event.currentTarget) return;
      const rect = event.currentTarget.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) onClose();
    }}>
    <header className="dialog-header">
      <BookOpen size={23} aria-hidden="true" />
      <div><span className="dialog-type">{cited ? "Cited passage" : "Source document"}</span><h2 className="dialog-title" id="dialog-title">{selection.name}</h2></div>
      <button className="icon-button dialog-close" autoFocus aria-label="Close source" onClick={onClose}><X size={20} /></button>
    </header>
    <div className="dialog-body">
      {error ? <Status error onRetry={() => setAttempt(n => n + 1)}>{error}</Status>
        : !passages ? <Status>Loading passages…</Status>
        : passages.length === 0 ? <Status>No passages are available for this document.</Status>
        : passages.map((passage, i) => <section className="passage" key={i}>
          <h3 className="passage-locator">{passage.locator}</h3>
          <p className="passage-text">{passage.text}</p>
        </section>)}
    </div>
  </dialog></div>;
}
