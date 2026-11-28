import React from "react";
import { ArrowUp, BookOpen, Clock, FileText, Info, Layers, Package, Search, Ticket } from "lucide-react";
import { Status } from "./Library.jsx";

export function Welcome({ documents, onPick }) {
  const names = new Set(documents.map(doc => doc.name));
  const suggestions = names.has("visitor-guide.md") && names.has("workshop-notes.txt")
    ? [[Clock, "When does repair intake close?"], [Ticket, "How do I collect a repaired item?"], [Package, "Where is the orange parts bin stored?"]]
    : [[Search, "Find a specific detail", "Where do the documents describe "], [Layers, "Compare two sources", "How do the sources differ on "], [BookOpen, "Explain a term", "What do the documents say about "]];
  return <section className="welcome" aria-labelledby="welcome-title">
    <img className="hero-image" src="/library.webp" alt="Architectural illustration of a library" />
    <h1 className="welcome-title" id="welcome-title">Ask your <em>library.</em></h1>
    <p className="welcome-description">Explore your documents in conversation. Follow each answer back to its source.</p>
    <h2 className="suggestion-label">Try a question</h2>
    <div className="suggestions">{suggestions.map(([Icon, label, prompt]) =>
      <button key={label} className="suggestion" onClick={() => onPick(prompt || label, !prompt)}>
        <span className="suggestion-icon"><Icon size={19} aria-hidden="true" /></span>
        <span className="suggestion-text">{label}</span>
      </button>)}</div>
  </section>;
}

export function ChatThread({ turns, onSource, onRetry }) {
  return <section className="chat-thread" aria-label="Conversation">
    {turns.map(turn => <article className="turn" key={turn.id}>
      <div className="user-message"><span className="sr-only">You asked </span>{turn.question}</div>
      <div className="assistant-message"><span className="answer-mark"><BookOpen size={17} aria-hidden="true" /></span>
        <div className="answer-content">
          <strong className="answer-author">Folio</strong>
          {turn.pending ? <Status>Looking through your library…</Status>
            : turn.error ? <Status error onRetry={() => onRetry(turn)}>{turn.error}</Status>
            : turn.answer.status === "no_evidence" ? <p className="claim">I couldn’t find enough evidence in your documents to answer that question.</p>
            : <>
              {turn.answer.claims.map((claim, i) => <p className="claim" key={i}>{claim.text}{" "}
                {claim.sources.map(id => <button key={id} className="citation-chip" aria-label={`Inspect source ${id}`}
                  onClick={() => onSource(turn.answer.sources.find(s => s.id === id))}>{id}</button>)}
              </p>)}
              <div className="reference-list" aria-label="Cited passages">
                {turn.answer.sources.map(source => <button key={source.id} className="reference-chip"
                  onClick={() => onSource(source)}><FileText size={14} aria-hidden="true" />{source.source} · {source.locator}</button>)}
              </div>
            </>}
        </div>
      </div>
    </article>)}
  </section>;
}

export function Composer({ text, setText, onSend, busy, inputRef }) {
  return <footer className="composer-shell">
    <form className="composer" onSubmit={event => { event.preventDefault(); onSend(); }}>
      <textarea ref={inputRef} aria-label="Question about your documents" placeholder="Ask a question about your documents…"
        rows={2} maxLength={8000} value={text} onChange={event => setText(event.target.value)}
        onKeyDown={event => {
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            if (!busy) onSend();
          }
        }} />
      <button className="send-button" type="submit" disabled={busy || !text.trim()} aria-label="Send question">
        <ArrowUp aria-hidden="true" size={20} />
      </button>
    </form>
    <p className="composer-note"><Info size={13} aria-hidden="true" />Answers use passages from your reference files.</p>
  </footer>;
}
