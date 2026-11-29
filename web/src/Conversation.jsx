import React, { useState } from "react";
import { BookOpen } from "lucide-react";
import { Status } from "./Library.jsx";

const examples = [
  "When does intake close?",
  "What is the label on the orange parts bin?",
  "What should I bring to collect a repaired item?",
];

export function QuestionStart({ documents, canAsk, hasDraft, onPick }) {
  const names = new Set(documents.map(doc => doc.name));
  if (!canAsk || hasDraft || !names.has("visitor-guide.md") || !names.has("workshop-notes.txt")) return null;
  return <section className="examples" aria-labelledby="example-title">
    <h2 id="example-title">Sample questions</h2>
    <ul>{examples.map(question => <li key={question}>
      <button className="example" onClick={() => onPick(question)}>{question}</button>
    </li>)}</ul>
  </section>;
}

function ModelDisclosure({ model, mode, id }) {
  if (!model) return null;
  const endpoint = {
    ollama: "Ollama on this computer",
    openai: "the configured OpenAI endpoint",
  }[model.provider] || "the " + model.label + " API";
  return <p className="field-help request-note" id={id}>
    Folio sends your question and selected passages to {endpoint}.
    {mode === "hybrid" && " Hybrid search also uses the OpenAI embeddings endpoint for questions and uncached document passages."}
  </p>;
}

function Recovery({ turn, busy, canAsk, onRetry, onRevise, retryAvailable, selectedModel, mode }) {
  const [revision, setRevision] = useState(null);
  const id = "revise-" + turn.id;
  const editId = "edit-" + turn.id;
  return <>
    <div className="recovery-actions">
      {turn.error && retryAvailable && <button className="button" disabled={busy || !canAsk} onClick={onRetry}>Retry question</button>}
      <button id={editId} className="button" disabled={busy || !canAsk || revision !== null}
        onClick={() => setRevision(turn.question)}>Edit question</button>
    </div>
    {revision !== null && <form className="revision" onSubmit={event => {
      event.preventDefault();
      if (!revision.trim() || busy || !canAsk) return;
      onRevise(revision);
      setRevision(null);
    }}>
      <label htmlFor={id}>Revised question</label>
      {selectedModel && <p className="field-help">Answer model · {selectedModel.label} · {selectedModel.name}</p>}
      <ModelDisclosure model={selectedModel} mode={mode} />
      <textarea autoFocus id={id} rows={3} required maxLength={8000} value={revision}
        onChange={event => setRevision(event.target.value)} />
      <div className="recovery-actions">
        <button className="button primary" disabled={!revision.trim() || busy || !canAsk}>Ask revised question</button>
        <button className="button" type="button" onClick={() => {
          setRevision(null);
          requestAnimationFrame(() => document.getElementById(editId)?.focus());
        }}>Cancel edit</button>
      </div>
    </form>}
  </>;
}

export function ChatThread({ turns, onSource, onRetry, onRevise, busy, canAsk, models, selectedModel, mode }) {
  return <section className="chat-thread" aria-label="Conversation">
    {turns.map(turn => <article className="turn" key={turn.id}>
      <h2 className="user-message" id={"question-" + turn.id} tabIndex={-1}>
        <span className="sr-only">Question </span>{turn.question}
      </h2>
      <p className="turn-model">{turn.model.label} · {turn.model.name}</p>
      <div className="assistant-message">
        <BookOpen className="answer-mark" aria-hidden="true" />
        <div className="answer-content">
          <p className="sr-only" role="status">{turn.pending ? "Waiting for an answer."
            : turn.answer?.status === "answered" ? "Answer available."
            : turn.answer?.status === "no_evidence" ? "Insufficient evidence. You can edit your question." : ""}</p>
          {turn.pending ? <p className="pending-message">Waiting for an answer…</p>
            : turn.error || turn.answer.status === "no_evidence" ? <>
              {turn.error ? <Status error>{turn.error}</Status> : <p className="no-evidence">
                The documents don’t provide enough evidence to answer this question. Try naming a document or adding a specific detail.
              </p>}
              <Recovery turn={turn} busy={busy} canAsk={canAsk} onRetry={() => onRetry(turn)} onRevise={onRevise}
                retryAvailable={models.some(model => model.id === turn.model.id)} selectedModel={selectedModel} mode={mode} />
            </>
            : <>
              {turn.answer.claims.map((claim, i) => <p className="claim" key={i}>{claim.text}
                {claim.sources.map(id => {
                  const passage = turn.answer.sources.find(source => source.id === id);
                  return <button key={id} className="citation-chip"
                    aria-label={["Open citation " + id, passage.source, passage.locator].join(", ")}
                    onClick={event => onSource({ name: passage.source, passage }, event)}>{id}</button>;
                })}
              </p>)}
            </>}
        </div>
      </div>
    </article>)}
  </section>;
}

export function Composer({ text, setText, onSend, busy, inputRef, canAsk, mode, models, selectedModel, onModelChange, onReload }) {
  return <form className="composer" onSubmit={event => { event.preventDefault(); onSend(); }}>
    {selectedModel && <div className="model-choice">
      <label htmlFor="answer-model">Answer model</label>
      <div className="model-controls">
        <select id="answer-model" value={selectedModel.id} onChange={event => onModelChange(event.target.value)}
          aria-describedby="request-note">
          {models.map(model => <option key={model.id} value={model.id}>{model.label} · {model.name}</option>)}
        </select>
        <button type="button" className="text-action" onClick={onReload}>Refresh models</button>
      </div>
    </div>}
    <label htmlFor="question">Your question</label>
    <p className="field-help" id="question-help">Folio answers each question on its own.</p>
    <ModelDisclosure model={selectedModel} mode={mode} id="request-note" />
    <div className="question-field">
      <textarea ref={inputRef} id="question" aria-describedby={selectedModel ? "question-help request-note" : "question-help"}
        rows={3} maxLength={8000} value={text} onChange={event => setText(event.target.value)}
        onKeyDown={event => {
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            if (canAsk && !busy) onSend();
          }
        }} />
      <div className="composer-actions">
        <span><kbd>Enter</kbd> to send · <kbd>Shift + Enter</kbd> for a new line</span>
        <button className="button primary" type="submit" disabled={!canAsk || busy || !text.trim()}>
          {busy ? "Waiting…" : "Ask Folio"}
        </button>
      </div>
    </div>
  </form>;
}
