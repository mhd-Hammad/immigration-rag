// References panel: sources of the selected answer
import { useEffect, useState } from "react";
import type { CaseCard, LawCard, MoreCase, Status } from "./api";
import { citing, matches, sentences } from "./match";

export interface OpenTag { tag: string; at: number }   // "at" lets the same tag reopen a closed card

interface Part { label?: string; text: string; main?: boolean }

// Full source text; the main part's sentences that the answer relies on are marked
function FullText({ tag, parts, answer, open, onToggle }:
                  { tag: string; parts: Part[]; answer?: string; open: boolean; onToggle: () => void }) {
  if (!parts.some((p) => p.text)) return null;
  const cited = answer ? citing(answer, tag) : [];
  return (
    <div className="full">
      <button className="full-btn" onClick={onToggle} aria-expanded={open}>
        {open ? "Hide full text" : "Read full text"}
      </button>
      {open && (
        <div className="full-text">
          {parts.filter((p) => p.text).map((p, k) => {
            const sents = sentences(p.text);
            const hit = p.main ? matches(sents, cited) : new Set<number>();
            return (
              <div key={k} className={p.main ? "part main" : "part"}>
                {p.label && <div className="part-label">{p.label}</div>}
                <p>{sents.map((s, i) => hit.has(i)
                  ? <mark key={i} title="Matches the answer">{s} </mark>
                  : <span key={i}>{s} </span>)}</p>
              </div>
            );
          })}
          {cited.length > 0 && <div className="full-note">Highlighted: closest match to the answer's sentences citing {tag}.</div>}
        </div>
      )}
    </div>
  );
}

function useOpen(tag: string, openTag: OpenTag | null) {
  const [open, setOpen] = useState(false);
  useEffect(() => { if (openTag?.tag === tag) setOpen(true); }, [openTag, tag]);
  return [open, () => setOpen((o) => !o)] as const;
}

function LawFull({ l, answer, openTag }: { l: LawCard; answer?: string; openTag: OpenTag | null }) {
  const [open, toggle] = useOpen(l.tag, openTag);
  const parts: Part[] = [
    ...(l.parents ?? []).map((p) => ({ label: `Context: ${p.label}`, text: p.text })),
    { label: l.label, text: l.text ?? "", main: true },
    ...(l.subclauses ?? []).map((s) => ({ label: "Sub-clause", text: s, main: true })),
  ];
  return <FullText tag={l.tag} parts={parts} answer={answer} open={open} onToggle={toggle} />;
}

function CaseFull({ c, answer, openTag }: { c: CaseCard; answer?: string; openTag: OpenTag | null }) {
  const [open, toggle] = useOpen(c.tag, openTag);
  const parts: Part[] = [
    { label: c.section ? `Passage (${c.section.toLowerCase()})` : "Passage", text: c.text ?? "", main: true },
    { label: "Conclusion", text: c.conclusion ?? "" },
  ];
  return <FullText tag={c.tag} parts={parts} answer={answer} open={open} onToggle={toggle} />;
}

const AUTHORITY: Record<string, string> = { regulation: "Regulation", statute: "Statute (INA)", policy: "USCIS Policy Manual" };

export function refId(tag: string) {
  return `ref-${tag}`;
}

export function flashRef(tag: string) {
  window.setTimeout(() => {  // wait for the panel to switch
    const el = document.getElementById(refId(tag));
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    el.classList.add("flash");
    window.setTimeout(() => el.classList.remove("flash"), 1400);
  }, 50);
}

const Shield = () => (
  <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
    <path d="M12 2 4 5v6c0 5 3.4 9.4 8 11 4.6-1.6 8-6 8-11V5l-8-3Zm-1.2 13.6-3.4-3.4 1.4-1.4 2 2 4.6-4.6 1.4 1.4-6 6Z" />
  </svg>
);
const Gavel = () => (
  <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
    <path d="m14.5 2.5 7 7-2.1 2.1-1.4-1.4-4.3 4.3 1.4 1.4-2.1 2.1-7-7 2.1-2.1 1.4 1.4 4.3-4.3-1.4-1.4 2.1-2.1ZM3 19h10v2H3v-2Z" />
  </svg>
);

interface Props {
  laws: LawCard[]; cases: CaseCard[]; more: MoreCase[]; status?: Status; forQuestion?: string;
  answer?: string; openTag: OpenTag | null;
}

const NO_SOURCES: Partial<Record<Status, [string, string]>> = {
  general: ["No sources for this answer.", "It is general background and is not verified against our legal texts."],
  out_of_scope: ["No sources.", "The question is outside what this tool covers."],
  not_covered: ["No sources.", "Our legal texts do not cover this question."],
  no_citation: ["No sources.", "The sources found did not answer this question."],
};

export default function References({ laws, cases, more, status, forQuestion, answer, openTag }: Props) {
  const empty = status ? NO_SOURCES[status] : undefined;
  return (
    <aside className="refs">
      <h3>References</h3>
      {forQuestion && <div className="for-q"><span>For:</span> {forQuestion}</div>}
      {!laws.length && !cases.length && (empty
        ? <div className="no-src"><strong>{empty[0]}</strong> {empty[1]}</div>
        : <p className="muted">Sources for an answer appear here. Click a tag like <span className="chip chip-L">L1</span> to jump to it.</p>)}

      {laws.length > 0 && (
        <section className="ref-box">
          <div className="ref-title"><Shield /> Legal Clause{laws.length > 1 ? "s" : ""}</div>
          {laws.map((l) => (
            <div key={l.tag} id={refId(l.tag)} className={`ref${l.used_in_answer === false ? " unused" : ""}`}>
              <div className="ref-head">
                <span className="chip chip-L">{l.tag}</span>
                <a href={l.url} target="_blank" rel="noreferrer">{l.label}</a>
              </div>
              {l.heading && <div className="ref-sub">{l.heading}</div>}
              {l.summary && <p className="ref-text">{l.summary}</p>}
              <div className="ref-meta">{AUTHORITY[l.authority] ?? l.authority} · current as of {l.last_updated}</div>
              <LawFull key={`${forQuestion}-${l.tag}`} l={l} answer={answer} openTag={openTag} />
            </div>
          ))}
        </section>
      )}

      {cases.length > 0 && (
        <section className="ref-box">
          <div className="ref-title"><Gavel /> Related Cases</div>
          {cases.map((c) => (
            <div key={c.tag} id={refId(c.tag)} className={`ref${c.used_in_answer === false ? " unused" : ""}`}>
              <div className="ref-head">
                <span className="chip chip-C">{c.tag}</span>
                <a href={c.url} target="_blank" rel="noreferrer">{c.citation}</a>
              </div>
              <div className="ref-meta">
                <span className={c.weight.startsWith("Binding") ? "badge binding" : "badge"}>{c.weight}</span>
                {c.outcome && c.outcome !== "n/a" && <span className="badge">{c.outcome}</span>}
              </div>
              {c.applies_to.length > 0 && <div className="ref-meta">Applies {c.applies_to.join(", ")}</div>}
              {c.quote && <p className="ref-text quote">“{c.quote}”</p>}
              {c.version_notes.map((n) => (
                <div key={n.clause} className="note">
                  Applied the {n.text_as_of} wording of a regulation that has since {n.status === "removed" ? "been removed" : "changed"}.
                </div>
              ))}
              <CaseFull key={`${forQuestion}-${c.tag}`} c={c} answer={answer} openTag={openTag} />
            </div>
          ))}
          {more.length > 0 && (
            <details className="more">
              <summary>More related cases ({more.length})</summary>
              <ul>
                {more.map((m) => (
                  <li key={m.url + m.citation}>
                    <a href={m.url} target="_blank" rel="noreferrer">{m.citation}</a>
                    <span className="ref-meta"> · {m.weight}</span>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </section>
      )}
    </aside>
  );
}
