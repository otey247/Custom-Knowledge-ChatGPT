import React, { useEffect, useRef, useState } from "react";
import { BookOpen, ChevronRight, Database, Library as LibraryIcon, Menu, MessageSquare, Plus, X } from "lucide-react";
import { ChatThread, Composer, Welcome } from "./Conversation.jsx";
import { Library, SourceDialog, Status, requestJson } from "./Library.jsx";

function Sidebar({ open, onClose, view, count, chats, active, onNew, onView, onSelect }) {
  const sidebar = useRef(null);
  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement;
    const buttons = sidebar.current.querySelectorAll("button");
    buttons[0]?.focus();
    const desktop = window.matchMedia("(min-width: 761px)");
    const closeOnResize = event => { if (event.matches) onClose(); };
    desktop.addEventListener("change", closeOnResize);
    const trap = event => {
      if (event.key === "Escape") onClose();
      if (event.key !== "Tab") return;
      if (event.shiftKey && document.activeElement === buttons[0]) {
        event.preventDefault();
        buttons[buttons.length - 1]?.focus();
      } else if (!event.shiftKey && document.activeElement === buttons[buttons.length - 1]) {
        event.preventDefault();
        buttons[0]?.focus();
      }
    };
    sidebar.current.addEventListener("keydown", trap);
    const node = sidebar.current;
    return () => {
      desktop.removeEventListener("change", closeOnResize);
      node.removeEventListener("keydown", trap);
      previous?.focus();
    };
  }, [open]);
  return <>
    {open && <button className="mobile-backdrop" onClick={onClose} aria-label="Close navigation" tabIndex={-1} />}
    <aside ref={sidebar} id="workspace-sidebar" className={`sidebar${open ? " is-open" : ""}`}
      role={open ? "dialog" : undefined} aria-modal={open || undefined} aria-label="Workspace navigation">
      <div className="brand"><span className="brand-mark"><BookOpen size={25} aria-hidden="true" /></span>
        <div className="brand-copy"><span className="brand-name">Folio</span><span className="brand-subtitle">Custom knowledge workspace</span></div>
        <button className="icon-button mobile-close" aria-label="Close navigation" onClick={onClose}><X size={20}/></button>
      </div>
      <button className="new-chat" onClick={onNew}><Plus size={17} aria-hidden="true" />New conversation</button>
      <nav className="workspace-nav" aria-label="Workspace">
        <h2 className="nav-label">Workspace</h2>
        <button className={`nav-item${view === "ask" ? " active" : ""}`} aria-current={view === "ask" ? "page" : undefined}
          onClick={() => onView("ask")}><MessageSquare size={17} aria-hidden="true" />Ask Folio</button>
        <button className={`nav-item${view === "library" ? " active" : ""}`} aria-current={view === "library" ? "page" : undefined}
          onClick={() => onView("library")}><LibraryIcon size={18} aria-hidden="true" />Source library
          {count !== undefined && <span className="nav-count">{count}</span>}</button>
      </nav>
      <div className="recent-section"><h2 className="nav-label">Recent</h2>
        <div className="recent-list">{chats.length ? chats.map(chat =>
          <button key={chat.id} className={`recent-item${view === "ask" && chat.id === active ? " active" : ""}`}
            onClick={() => onSelect(chat.id)} title={chat.title}><MessageSquare size={15} aria-hidden="true" /><span>{chat.title}</span></button>)
          : <span className="recent-empty">No conversations yet</span>}</div>
      </div>
      <div className="sidebar-footer"><Database size={15} aria-hidden="true" /><span>Local workspace</span></div>
    </aside>
  </>;
}

export default function App() {
  const [workspace, setWorkspace] = useState(null);
  const [workspaceError, setWorkspaceError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [view, setView] = useState("ask");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [chats, setChats] = useState([]);
  const [active, setActive] = useState(0);
  const [drafts, setDrafts] = useState({});
  const [selection, setSelection] = useState(null);
  const input = useRef(null);
  const scrollPane = useRef(null);
  const inFlight = useRef(new Set());
  const nextId = useRef(0);
  const newId = () => ++nextId.current;
  const current = chats.find(chat => chat.id === active);
  const turns = current?.turns || [];
  const busy = turns.some(turn => turn.pending);
  const draftKey = active;
  const draft = drafts[draftKey] || "";
  const setDraft = text => setDrafts(old => ({ ...old, [draftKey]: text }));
  const documents = workspace?.documents || [];
  const loading = !workspace && !workspaceError;
  const retryWorkspace = () => setAttempt(n => n + 1);

  useEffect(() => {
    const controller = new AbortController();
    setWorkspaceError("");
    requestJson("/api/workspace", { signal: controller.signal })
      .then(data => { if (!controller.signal.aborted) setWorkspace(data); })
      .catch(error => { if (!controller.signal.aborted) setWorkspaceError(error.message); });
    return () => controller.abort();
  }, [attempt]);
  useEffect(() => {
    if (view === "ask" && current && scrollPane.current) scrollPane.current.scrollTop = scrollPane.current.scrollHeight;
  }, [view, active, current]);

  function navigate(next) {
    setView(next);
    setMobileOpen(false);
    setSelection(null);
  }
  function startChat() {
    navigate("ask");
    setActive(newId());
    requestAnimationFrame(() => input.current?.focus());
  }
  function pickSuggestion(text, complete) {
    if (complete) {
      send(undefined, text);
      return;
    }
    setDraft(text);
    input.current?.focus();
  }
  function updateTurn(chatId, turnId, values) {
    setChats(old => old.map(chat => chat.id !== chatId ? chat :
      { ...chat, turns: chat.turns.map(turn => turn.id !== turnId ? turn : { ...turn, ...values }) }));
  }
  async function send(retry, suggested) {
    const question = retry ? retry.question : (suggested || draft).trim();
    if (!question || busy || inFlight.current.has(draftKey)) return;
    const chatId = active;
    const turnId = retry ? retry.id : newId();
    // Reserve the current chat synchronously so repeated Enter presses cannot double-submit.
    inFlight.current.add(chatId);
    const turn = { id: turnId, question, pending: true, error: "" };
    if (!current) {
      setChats(old => [{ id: chatId, title: question, turns: [turn] }, ...old]);
    } else if (retry) {
      updateTurn(chatId, turnId, turn);
    } else {
      setChats(old => old.map(chat => chat.id === chatId ? { ...chat, turns: [...chat.turns, turn] } : chat));
    }
    if (!retry) setDraft("");
    try {
      const answer = await requestJson("/api/ask", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      updateTurn(chatId, turnId, { pending: false, answer });
    } catch (error) {
      updateTurn(chatId, turnId, { pending: false, error: error.message });
    } finally {
      inFlight.current.delete(chatId);
    }
  }
  const label = view === "library" ? "Source library" : "Ask Folio";
  return <div className="folio-app">
    <Sidebar open={mobileOpen} onClose={() => setMobileOpen(false)} count={workspace?.documents.length}
      view={view} chats={chats} active={active} onNew={startChat} onView={navigate}
      onSelect={id => { setActive(id); navigate("ask"); }} />
    <main className="main-pane" inert={mobileOpen || undefined}>
      <header className="topbar">
        <button className="icon-button menu-toggle" onClick={() => setMobileOpen(true)} aria-label="Open navigation"
          aria-controls="workspace-sidebar" aria-expanded={mobileOpen}><Menu size={21}/></button>
        <div className="breadcrumb"><span>Workspace</span><ChevronRight size={13} aria-hidden="true" /><strong>{label}</strong></div>
        {workspace?.mode && <span className="mode-pill" title={`Model: ${workspace.model}`}><span className="mode-dot" />
          {workspace.mode === "hybrid" ? "Hybrid retrieval" : "Lexical retrieval"}</span>}
      </header>
      <div className="workspace-body" ref={scrollPane}>
        {view === "library" ? <Library documents={documents} loading={loading} error={workspaceError} onRetry={retryWorkspace} onOpen={setSelection} />
          : turns.length ? <ChatThread turns={turns} onRetry={send}
              onSource={source => { if (source) setSelection({ name: source.source, passage: source }); }} />
          : <>
            <Welcome documents={documents} onPick={pickSuggestion} />
            {loading && <Status>Loading your workspace…</Status>}
            {workspaceError && <Status error onRetry={retryWorkspace}>{workspaceError}</Status>}
            {workspace && !documents.length && <Status>Your library is empty. Add a source document and restart the server.</Status>}
          </>}
      </div>
      {view === "ask" && <Composer text={draft} setText={setDraft} onSend={() => send()} busy={busy} inputRef={input} />}
    </main>
    {selection && <SourceDialog selection={selection} onClose={() => setSelection(null)} />}
  </div>;
}
