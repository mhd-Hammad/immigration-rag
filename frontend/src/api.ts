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

// null: the chat no longer exists on the server
export async function loadChat(threadId: string): Promise<Turn[] | null> {
  const res = await fetch(`${BASE}/chats/${encodeURIComponent(threadId)}`);
  if (res.ok) return (await res.json()).turns;
  if (res.status === 404 || res.status === 422) return null;
  throw new Error("Could not load this chat. Please try again.");
}

export async function ask(question: string, threadId: string | null): Promise<AskResponse> {
  const res = await fetch(`${BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, thread_id: threadId }),
  });
  if (res.ok) return res.json();
  if (res.status === 429) throw new Error("Too many questions in a minute. Please wait a moment and try again.");
  if (res.status === 422) throw new Error("Please write a full question (3 to 1,000 characters).");
  throw new Error("The answer service is not available right now. Please try again.");
}
