// Backend types and call

export type Status = "answered" | "general" | "not_covered" | "out_of_scope" | "no_citation";

export interface LawCard {
  tag: string;
  label: string;
  authority: string;
  last_updated: string;
  url: string;
  cited_in_question: boolean;
  heading?: string;
  summary?: string;
  used_in_answer?: boolean;
  text?: string;                                  // full clause, as the model saw it
  subclauses?: string[];
  parents?: { label: string; text: string }[];
}

export interface VersionNote {
  clause: string;
  status: string;
  text_as_of: string;
}

export interface CaseCard {
  tag: string;
  citation: string;
  weight: string;
  outcome: string;
  categories: string[];
  applies_to: string[];
  quote: string;
  section: string;
  url: string;
  version_notes: VersionNote[];
  used_in_answer?: boolean;
  text?: string;                                  // full passage, as the model saw it
  conclusion?: string;
}

export interface MoreCase {
  citation: string;
  weight: string;
  outcome: string;
  url: string;
}

export interface AskResponse {
  thread_id: string;
  answer: string;
  status: Status;
  related_laws: LawCard[];
  related_cases: CaseCard[];
  more_cases: MoreCase[];
  seconds: number;
}

export interface Turn {
  question: string;
  answer: string;
  status: Status;
  related_laws: LawCard[];
  related_cases: CaseCard[];
  more_cases: MoreCase[];
  at: string | null;
}

// Set VITE_API_URL in production; in development Vite forwards /api
const BASE = import.meta.env.VITE_API_URL ?? "/api";

const WAIT_MS = 180_000;  // how long to wait for the server to finish starting
const RETRY_MS = 3_000;

// The server is still starting: our 503, or the host's own 502/504 page (not our JSON error)
function starting(res: Response): boolean {
  if (res.status === 503 || res.status === 504) return true;
  return res.status === 502 && !(res.headers.get("content-type") ?? "").includes("application/json");
}

// fetch, but wait and retry while the server is starting; onWaiting is called once when waiting begins
async function fetchWhenReady(url: string, init?: RequestInit, onWaiting?: () => void): Promise<Response> {
  const end = Date.now() + WAIT_MS;
  let told = false;
  for (;;) {
    let res: Response | null = null;
    try {
      res = await fetch(url, init);
      if (!starting(res)) return res;
    } catch (e) {  // network error while the server restarts
      if (Date.now() > end) throw e;
    }
    if (Date.now() > end) {
      if (res) return res;
      throw new Error("The assistant did not start in time. Please try again.");
    }
    if (!told) { onWaiting?.(); told = true; }
    await new Promise((r) => setTimeout(r, RETRY_MS));
  }
}

// Opening the page doesn't reach the server (the host serves the page), so ping it to start waking up
export function wake(): void {
  fetch(`${BASE}/health`).catch(() => {});
}

// null: the chat no longer exists on the server
export async function loadChat(threadId: string): Promise<Turn[] | null> {
  const res = await fetchWhenReady(`${BASE}/chats/${encodeURIComponent(threadId)}`);
  if (res.ok) return (await res.json()).turns;
  if (res.status === 404 || res.status === 422) return null;
  throw new Error("Could not load this chat. Please try again.");
}

function httpError(status: number): Error {
  if (status === 429) return new Error("Too many questions in a minute. Please wait a moment and try again.");
  if (status === 422) return new Error("Please write a full question (3 to 1,000 characters).");
  return new Error("The answer service is not available right now. Please try again.");
}

export interface Step {
  node: string;
  covered?: boolean;
  needs_general?: boolean;
}

// Answer as it is written: onStep (progress), onToken (draft words); resolves with the checked answer
export async function askStream(question: string, threadId: string | null,
                                onStep: (s: Step) => void, onToken: (t: string) => void): Promise<AskResponse> {
  const res = await fetchWhenReady(`${BASE}/ask/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ question, thread_id: threadId }),
  }, () => onStep({ node: "waking" }));
  if (!res.ok || !res.body) throw httpError(res.status);
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let cut: number;
    while ((cut = buf.indexOf("\n\n")) >= 0) {  // one event per blank line
      const raw = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      const event = raw.match(/^event: (.*)$/m)?.[1];
      const data = raw.match(/^data: (.*)$/m)?.[1];
      if (!event || data === undefined) continue;
      const d = JSON.parse(data);
      if (event === "step") onStep(d);
      else if (event === "token") onToken(d.text);
      else if (event === "done") return d as AskResponse;
      else if (event === "error") throw new Error(d.detail);
    }
  }
  throw new Error("The answer was cut off. Please try again.");
}
