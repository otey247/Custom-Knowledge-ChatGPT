import React, { useEffect, useRef, useState } from "react";
import { BookOpen, Files, Menu, MessageSquare, Plus, X } from "lucide-react";
import { ChatThread, Composer, QuestionStart } from "./Conversation.jsx";
import { EvidencePanel, Library, SourceDialog, Status, requestJson } from "./Library.jsx";

function Sidebar({ open, close, view, chats, active, onNew, onView, onSelect }) {
  const sidebar = useRef(null);
  useEffect(() => {
    if (!open) return;
    const node = sidebar.current;
    node.querySelector("button")?.focus();
    const desktop = window.matchMedia("(min-width: 761px)");
    const closeOnResize = event => { if (event.matches) close(); };
    function handleKey(event) {
      if (event.key === "Escape") close();
      if (event.key !== "Tab") return;
      const buttons = node.querySelectorAll("button");
      const first = buttons[0];
      const last = buttons[buttons.length - 1];
      if ((event.shiftKey && document.activeElement === first) ||
          (!event.shiftKey && document.activeElement === last)) {
        event.preventDefault();
        (event.shiftKey ? last : first)?.focus();
      }
    }
    desktop.addEventListener("change", closeOnResize);
    node.addEventListener("keydown", handleKey);
    return () => {
      desktop.removeEventListener("change", closeOnResize);
      node.removeEventListener("keydown", handleKey);
    };
  }, [open, close]);

  return <>
    {open && <div className="mobile-backdrop" onClick={close} aria-hidden="true" />}
    <aside ref={sidebar} id="workspace-sidebar" className={open ? "sidebar is-open" : "sidebar"}
      role={open ? "dialog" : undefined} aria-modal={open || undefined} aria-label="Workspace navigation">
      <div className="brand">
        <BookOpen size={25} aria-hidden="true" />
        <span>Folio</span>
        <button className="icon-button mobile-close" aria-label="Close navigation" onClick={close}>
          <X aria-hidden="true" />
        </button>
      </div>
      <button className="button new-chat" onClick={onNew}><Plus aria-hidden="true" />New conversation</button>
      <nav className="workspace-nav" aria-label="Workspace">
        <button className="nav-item" aria-current={view === "ask" ? "page" : undefined} onClick={() => onView("ask")}>
          <MessageSquare aria-hidden="true" />Ask Folio
        </button>
        <button className="nav-item" aria-current={view === "library" ? "page" : undefined} onClick={() => onView("library")}>
          <Files aria-hidden="true" />Source library
        </button>
      </nav>
      <section className="history" aria-label="Conversations in this tab">
        <h2>Conversations in this tab</h2>
        {chats.map(chat => <button key={chat.id} className="history-item"
          aria-current={view === "ask" && chat.id === active ? "true" : undefined}
          onClick={() => onSelect(chat.id)} title={chat.title}>{chat.title}</button>)}
        {!chats.length && <p>No conversations yet</p>}
      </section>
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
  const [selectedId, setSelectedId] = useState(null);
  const [selection, setSelection] = useState(null);
  const input = useRef(null);
  const heading = useRef(null);
  const menu = useRef(null);
  const sourceOpener = useRef(null);
  const scrollPane = useRef(null);
  const inFlight = useRef(new Set());
  const nextId = useRef(0);
  const current = chats.find(chat => chat.id === active);
  const turns = current?.turns || [];
  const busy = turns.some(turn => turn.pending);
  const draft = drafts[active] || "";
  const documents = workspace?.documents || [];
  const models = workspace?.models || [];
  const selectedModel = models.find(model => model.id === selectedId) ??
    models.find(model => model.id === workspace?.default_model_id);
  const loading = !workspace && !workspaceError;
  const canAsk = Boolean(workspace?.configured && selectedModel && documents.length);
  const recent = [...chats, ...Object.entries(drafts)
    .filter(([id, value]) => value.trim() && !chats.some(chat => chat.id === Number(id)))
    .map(([id, value]) => ({ id: Number(id), title: "Draft · " + value.trim() }))].sort((a, b) => b.id - a.id);
  function retryWorkspace() {
    setWorkspace(null);
    setWorkspaceError("");
    setAttempt(value => value + 1);
    heading.current?.focus();
  }
  const setDraft = value => setDrafts(old => ({ ...old, [active]: value }));
  const closeMenu = React.useCallback(() => {
    setMobileOpen(false);
    requestAnimationFrame(() => menu.current?.focus());
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setWorkspaceError("");
    requestJson("/api/workspace", { signal: controller.signal })
      .then(data => { if (!controller.signal.aborted) setWorkspace(data); })
      .catch(error => { if (!controller.signal.aborted) setWorkspaceError(error.message); });
    return () => controller.abort();
  }, [attempt]);

  function navigate(next, focusQuestion = false) {
    setView(next);
    setMobileOpen(false);
    requestAnimationFrame(() => {
      scrollPane.current?.scrollTo(0, 0);
      const target = focusQuestion && input.current ? input : heading;
      target.current?.focus();
    });
  }

  function openSource(next, event) {
    sourceOpener.current = event.currentTarget;
    setSelection(next);
  }

  function closeSource() {
    setSelection(null);
    requestAnimationFrame(() => {
      const opener = sourceOpener.current;
      (opener?.isConnected ? opener : heading.current)?.focus();
    });
  }

  function updateTurn(chatId, turnId, values) {
    setChats(old => old.map(chat => chat.id !== chatId ? chat : {
      ...chat, turns: chat.turns.map(turn => turn.id !== turnId ? turn : { ...turn, ...values }),
    }));
  }

  async function send(question, priorTurn) {
    question = question.trim();
    const choice = priorTurn ? models.find(model => model.id === priorTurn.model.id) : selectedModel;
    if (!question || !canAsk || !choice || inFlight.current.has(active)) return;
    const chatId = active;
    const turnId = priorTurn?.id ?? ++nextId.current;
    inFlight.current.add(chatId);
    const turn = { id: turnId, question, model: choice, pending: true, error: "", answer: null };
    if (!current) {
      setChats(old => [{ id: chatId, title: question, turns: [turn] }, ...old]);
    } else if (priorTurn) {
      updateTurn(chatId, turnId, turn);
    } else {
      setChats(old => old.map(chat => chat.id === chatId ? { ...chat, turns: [...chat.turns, turn] } : chat));
    }
    requestAnimationFrame(() => document.getElementById("question-" + turnId)?.focus());
    // The request still belongs to this conversation if the reader switches views.
    try {
      const answer = await requestJson("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, model_id: choice.id }),
      });
      updateTurn(chatId, turnId, { pending: false, answer });
    } catch (error) {
      updateTurn(chatId, turnId, { pending: false, error: error.message });
    } finally {
      inFlight.current.delete(chatId);
    }
  }

  function focusComposer() {
    requestAnimationFrame(() => input.current?.focus());
  }

  function askDraft() {
    if (!draft.trim() || busy || !canAsk || inFlight.current.has(active)) return;
    send(draft);
    setDraft("");
  }

  const label = view === "library" ? "Source library" : "Ask your documents";
  const lastTurn = turns.at(-1);
  return <div className="folio-app">
    <a className="skip-link" href="#workspace-content" onClick={event => {
      event.preventDefault();
      heading.current?.focus();
    }}>Skip to workspace</a>
    <Sidebar open={mobileOpen} close={closeMenu} view={view} chats={recent} active={active} onView={navigate}
      onNew={() => { setActive(++nextId.current); navigate("ask", true); }}
      onSelect={id => { setActive(id); navigate("ask"); }} />
    <main className="main-pane" inert={mobileOpen || undefined}>
      <header className="topbar">
        <button ref={menu} className="icon-button menu-toggle" onClick={() => setMobileOpen(true)}
          aria-label="Open navigation" aria-controls="workspace-sidebar" aria-expanded={mobileOpen}>
          <Menu aria-hidden="true" />
        </button>
        <h1 id="workspace-content" tabIndex={-1} ref={heading}>{label}</h1>
      </header>
      <div className="workspace-body" ref={scrollPane}>
        {view === "library"
          ? <Library documents={documents} loading={loading} error={workspaceError} onRetry={retryWorkspace} onOpen={openSource} />
          : <div className="workspace-grid">
            <div className="question-column">
              {loading && <Status>Loading your workspace…</Status>}
              {workspaceError && <Status error action="Reload workspace" onAction={retryWorkspace}>{workspaceError}</Status>}
              {workspace && !documents.length &&
                <Status action="Check again" onAction={retryWorkspace}>Add a document to your knowledge folder and restart Folio.</Status>}
              {workspace?.setup_message && documents.length > 0 &&
                <Status action="Check again" onAction={retryWorkspace}>{workspace.setup_message} You can still read documents and write a draft.</Status>}
              {lastTurn && <ChatThread turns={turns} onSource={openSource}
                onRetry={turn => send(turn.question, turn)} onRevise={send} busy={busy} canAsk={canAsk}
                models={models} selectedModel={selectedModel} mode={workspace?.mode} />}
              <Composer text={draft} setText={setDraft} onSend={askDraft} busy={busy}
                inputRef={input} canAsk={canAsk} mode={workspace?.mode}
                models={models} selectedModel={selectedModel} onModelChange={setSelectedId} onReload={retryWorkspace} />
              {!lastTurn && <QuestionStart documents={documents} canAsk={canAsk} hasDraft={Boolean(draft.trim())}
                onPick={question => { setDraft(question); focusComposer(); }} />}
            </div>
            <EvidencePanel documents={documents} turn={lastTurn} onOpen={openSource} onLibrary={() => navigate("library")} />
          </div>}
      </div>
    </main>
    {selection && <SourceDialog selection={selection} onClose={closeSource} />}
  </div>;
}
