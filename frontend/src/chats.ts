// Past chats on this browser (no accounts): ids and titles only; the turns stay on the server

export interface ChatItem {
  id: string;
  title: string;
  updated: string;   // ISO time
}

const LIST = "chats";
const OPEN = "openChat";
const MAX = 30;

export function listChats(): ChatItem[] {
  try {
    const v = JSON.parse(localStorage.getItem(LIST) ?? "[]");
    return Array.isArray(v) ? v : [];
  } catch {
    return [];
  }
}

function save(items: ChatItem[]) {
  localStorage.setItem(LIST, JSON.stringify(items.slice(0, MAX)));
}

// New chats get the first question as title; newest first
export function touchChat(id: string, firstQuestion: string): ChatItem[] {
  const items = listChats();
  const old = items.find((c) => c.id === id);
  const title = old?.title ?? (firstQuestion.length > 60 ? firstQuestion.slice(0, 57) + "…" : firstQuestion);
  const next = [{ id, title, updated: new Date().toISOString() }, ...items.filter((c) => c.id !== id)];
  save(next);
  return next;
}

// Keeps its place in the list; an empty name keeps the old title
export function renameChat(id: string, title: string): ChatItem[] {
  const name = title.trim().slice(0, 80);
  const next = listChats().map((c) => (c.id === id && name ? { ...c, title: name } : c));
  save(next);
  return next;
}

export function removeChat(id: string): ChatItem[] {
  const next = listChats().filter((c) => c.id !== id);
  save(next);
  if (openChat() === id) setOpenChat(null);
  return next;
}

// The open chat is per tab (sessionStorage): a new tab starts a new chat, a refresh keeps the same one.
// The chat list above stays shared by all tabs (localStorage).
localStorage.removeItem(OPEN);  // older versions kept it shared

export function openChat(): string | null {
  return sessionStorage.getItem(OPEN);
}

export function setOpenChat(id: string | null) {
  if (id) sessionStorage.setItem(OPEN, id);
  else sessionStorage.removeItem(OPEN);
}
