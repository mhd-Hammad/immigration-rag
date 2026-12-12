import { useEffect, useRef, useState } from "react";
import { ask, loadChat, type AskResponse } from "./api";
import { listChats, openChat, removeChat, setOpenChat, touchChat, type ChatItem } from "./chats";
import Answer from "./Answer";
import References, { flashRef } from "./References";

type Message =
  | { role: "user"; text: string; time: string }
  | { role: "assistant"; data: AskResponse; time: string }
  | { role: "error"; text: string; time: string };

// Start-page examples: [question, what it shows]
const EXAMPLES: [string, string][] = [
  ["Does a passing mention in a magazine count as published material for EB-1A?", "Cited answer"],
  ["Do articles about my company count as published material about me for EB-1A?", "Cited answer"],
  ["How does the EB-5 investor green card work?", "No sources — general background"],
  ["Can I sponsor my brother for a green card as a U.S. citizen?", "Outside this tool"],
];

const NOTICE: Record<string, string> = {
  general: "General background — not from our sources",
  not_covered: "Not covered by our sources",
  out_of_scope: "Outside what this tool covers",
  no_citation: "Not answered from our sources",
};

// Already shown by the label, so not repeated
const GENERAL_LEAD = /^Our sources do not cover this question directly\.[^\n]*\n*/;

const clock = (d: Date) => d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
const now = () => clock(new Date());
const when = (iso: string) => {  // sidebar date: time today, else day and month
  const d = new Date(iso);
  return d.toDateString() === new Date().toDateString() ? clock(d) : d.toLocaleDateString([], { day: "numeric", month: "short" });
};

const Bot = () => (
  <div className="avatar" aria-hidden="true">
    <svg viewBox="0 0 24 24"><path d="M11 2h2v3h4a3 3 0 0 1 3 3v8a3 3 0 0 1-3 3H7a3 3 0 0 1-3-3V8a3 3 0 0 1 3-3h4V2Zm-2 9a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3Zm6 0a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3ZM1 10h2v4H1v-4Zm20 0h2v4h-2v-4Z" /></svg>
  </div>
);

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [active, setActive] = useState<number | null>(null);   // answer shown in References
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(false);
  const [chats, setChats] = useState<ChatItem[]>(listChats);
  const [sideOpen, setSideOpen] = useState(() => localStorage.getItem("sideOpen") === "1");  // closed by default
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });  // must not return its Promise
  }, [messages, busy]);

  useEffect(() => {  // reopen the last chat after a page refresh
    const id = openChat();
    if (id) void open(id);
  }, []);

  async function open(id: string) {
    if (busy || loading) return;
    setLoading(true);
    try {
      const turns = await loadChat(id);
      if (turns === null) {  // gone from the server
        setChats(removeChat(id));
        newChat();
        return;
      }
      const msgs: Message[] = turns.flatMap((t) => {
        const time = t.at ? clock(new Date(t.at)) : "";
        return [
          { role: "user" as const, text: t.question, time },
          { role: "assistant" as const, time,
            data: { thread_id: id, answer: t.answer, status: t.status, related_laws: t.related_laws,
                    related_cases: t.related_cases, more_cases: t.more_cases, seconds: 0 } },
        ];
      });
      setMessages(msgs);
      setThreadId(id);
      setActive(msgs.length ? msgs.length - 1 : null);
      setOpenChat(id);
    } catch (e) {
      setMessages([{ role: "error", text: (e as Error).message, time: now() }]);
    } finally {
      setLoading(false);
    }
  }

  async function send(question: string) {
    const q = question.trim();
    if (q.length < 3 || busy || loading) return;
    const first = messages.find((m) => m.role === "user");
    setInput("");
    setMessages((m) => [...m, { role: "user", text: q, time: now() }]);
    setBusy(true);
    try {
      const data = await ask(q, threadId);
      setThreadId(data.thread_id);
      setOpenChat(data.thread_id);
      setChats(touchChat(data.thread_id, first && first.role === "user" ? first.text : q));
      setMessages((m) => {
        setActive(m.length);
        return [...m, { role: "assistant", data, time: now() }];
      });
    } catch (e) {
      setMessages((m) => [...m, { role: "error", text: (e as Error).message, time: now() }]);
    } finally {
      setBusy(false);
    }
  }

  function newChat() {
    setMessages([]);
    setThreadId(null);
    setActive(null);
    setOpenChat(null);
  }

  function toggleSide() {
    setSideOpen((o) => {
      localStorage.setItem("sideOpen", o ? "0" : "1");
      return !o;
    });
  }

  function forget(id: string) {
    setChats(removeChat(id));
    if (id === threadId) newChat();
  }

  const shown = active !== null ? messages[active] : undefined;
  const refs = shown && shown.role === "assistant" ? shown.data : null;
  const asked = active !== null && active > 0 ? messages[active - 1] : undefined;  // the question for that answer
  const forQuestion = asked && asked.role === "user" ? asked.text : undefined;

  return (
    <div className={`page${sideOpen ? "" : " side-closed"}`}>
      <aside className="history">
        <div className="side-top">
          <button className="icon-btn" onClick={toggleSide} aria-expanded={sideOpen}
                  title={sideOpen ? "Close sidebar" : "Open sidebar"} aria-label={sideOpen ? "Close sidebar" : "Open sidebar"}>
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4h16a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Zm0 2v12h5V6H4Zm7 0v12h9V6h-9Z" /></svg>
          </button>
          <button className="icon-btn" onClick={newChat} disabled={busy || loading} title="New chat" aria-label="New chat">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 5h2v6h6v2h-6v6h-2v-6H5v-2h6V5Z" /></svg>
          </button>
        </div>
        <div className="side-body">
        <h3>Your chats</h3>
        {chats.length === 0 && <p className="muted">Chats you start are listed here, on this browser only.</p>}
        <ul>
          {chats.map((c) => (
            <li key={c.id} className={c.id === threadId ? "on" : ""}>
              <button className="chat-link" onClick={() => open(c.id)} disabled={busy || loading} title={c.title}>
                <span className="chat-title">{c.title}</span>
                <span className="chat-when">{when(c.updated)}</span>
              </button>
              <button className="chat-x" onClick={() => forget(c.id)} aria-label="Remove from list" title="Remove from list">×</button>
            </li>
          ))}
        </ul>
        </div>
      </aside>

      <div className="chat">
        <header className="chat-head">
          <Bot />
          <div className="head-text">
            <div className="title-row">
              <h1>Immigration Law Assistant</h1>
              <span className="online">Online</span>
            </div>
            <p>Ask about U.S. employment-based immigration: H-1B, L-1, O-1, EB-1, EB-2/NIW, EB-3, and PERM.</p>
          </div>
        </header>

        <main className="messages">
          {loading && <div className="thinking">Loading chat…</div>}
          {messages.length === 0 && !loading && (
            <div className="empty">
              <p>Answers cite the regulation, statute, USCIS Policy Manual, and AAO or court decisions. Try:</p>
              {EXAMPLES.map(([q, kind]) => (
                <button key={q} className="example" onClick={() => send(q)}>
                  {q}<span className="example-kind">{kind}</span>
                </button>
              ))}
            </div>
          )}

          {messages.map((m, i) => {
            if (m.role === "user")
              return (
                <div key={i} className="row right">
                  <div className="bubble user">{m.text}<span className="time">{m.time}</span></div>
                </div>
              );
            if (m.role === "error")
              return <div key={i} className="row"><div className="bubble error">{m.text}</div></div>;
            const d = m.data;
            return (
              <div key={i} className={`row bot${active === i ? " selected" : ""}`} onClick={() => setActive(i)}>
                <Bot />
                <div className="bubble assistant">
                  <div className="name">Immigration Law Assistant<span className="time">{m.time}{d.seconds ? ` · ${d.seconds}s` : ""}</span></div>
                  {NOTICE[d.status] && <div className={`notice ${d.status}`}>{NOTICE[d.status]}</div>}
                  <Answer text={d.status === "general" ? d.answer.replace(GENERAL_LEAD, "") : d.answer}
                          onTag={(tag) => { setActive(i); flashRef(tag); }} />
                  {(d.related_laws.length > 0 || d.related_cases.length > 0) && (
                    <button className={`sources-btn${active === i ? " on" : ""}`}
                            onClick={(e) => { e.stopPropagation(); setActive(i); }}>
                      {active === i ? "Showing sources" : "Show sources"} ({d.related_laws.length} law{d.related_laws.length === 1 ? "" : "s"},{" "}
                      {d.related_cases.length} case{d.related_cases.length === 1 ? "" : "s"})
                    </button>
                  )}
                </div>
              </div>
            );
          })}
          {busy && (
            <div className="row bot">
              <Bot />
              <div className="bubble assistant thinking">Searching laws and cases…</div>
            </div>
          )}
          <div ref={bottom} />
        </main>

        <form className="composer" onSubmit={(e) => { e.preventDefault(); send(input); }}>
          <textarea value={input} maxLength={1000} rows={1} placeholder="Type your immigration question…"
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input); } }} />
          <button type="submit" className="send" disabled={busy || loading || input.trim().length < 3}>
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 21 23 12 2 3v7l15 2-15 2v7Z" /></svg> Send
          </button>
        </form>
        <div className="secure">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2a5 5 0 0 0-5 5v3H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8a2 2 0 0 0-2-2h-1V7a5 5 0 0 0-5-5Zm-3 8V7a3 3 0 0 1 6 0v3H9Z" /></svg>
          Personal details are masked before processing. General information, not legal advice.
        </div>
      </div>

      <References laws={refs?.related_laws ?? []} cases={refs?.related_cases ?? []} more={refs?.more_cases ?? []}
                  status={refs?.status} forQuestion={refs ? forQuestion : undefined} />
    </div>
  );
}
