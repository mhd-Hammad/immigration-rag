// Answer text: headings, lists, bold, and [L1]/[C2] tags as clickable chips
import type { ReactNode } from "react";

const TAG = /\[((?:[LC]\d+)(?:\s*,\s*[LC]\d+)*)\]/g;
const EMPHASIS = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/g;
const BULLET = /^\s*[-*•]\s+/;
const NUMBER = /^\s*\d+[.)]\s+/;
const HEADING = /^(#{1,4}\s+.+|\*\*[^*]+\*\*:?)$/;

type Tag = (tag: string) => void;

function emphasis(text: string, key: string): ReactNode[] {
  return text.split(EMPHASIS).map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) return <strong key={`${key}-${i}`}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("*") && part.endsWith("*") && part.length > 2) return <em key={`${key}-${i}`}>{part.slice(1, -1)}</em>;
    return part;
  });
}

function inline(text: string, key: string, onTag: Tag): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(TAG)) {
    out.push(...emphasis(text.slice(last, m.index), `${key}-t${last}`));
    for (const tag of m[1].split(",").map((t) => t.trim())) {
      out.push(
        <button key={`${key}-${m.index}-${tag}`} className={`chip chip-${tag[0]}`} onClick={() => onTag(tag)}
                title={tag.startsWith("L") ? "Show the law" : "Show the case"}>
          {tag}
        </button>,
      );
    }
    last = (m.index ?? 0) + m[0].length;
  }
  out.push(...emphasis(text.slice(last), `${key}-end`));
  return out;
}

export default function Answer({ text, onTag }: { text: string; onTag: Tag }) {
  const lines = text.split("\n").map((l) => l.trimEnd());
  const blocks: ReactNode[] = [];
  let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (!l.trim()) { i++; continue; }
    if (BULLET.test(l) || NUMBER.test(l)) {
      const ordered = NUMBER.test(l);
      const items: ReactNode[] = [];
      while (i < lines.length && (ordered ? NUMBER : BULLET).test(lines[i])) {
        items.push(<li key={i}>{inline(lines[i].replace(ordered ? NUMBER : BULLET, ""), `li${i}`, onTag)}</li>);
        i++;
      }
      blocks.push(ordered ? <ol key={`b${i}`}>{items}</ol> : <ul key={`b${i}`}>{items}</ul>);
      continue;
    }
    if (HEADING.test(l.trim())) {
      const title = l.trim().replace(/^#+\s*/, "").replace(/^\*\*|\*\*:?$|:$/g, "");
      blocks.push(<h5 key={`h${i}`}>{inline(title, `h${i}`, onTag)}</h5>);
      i++;
      continue;
    }
    if (/^General information, not legal advice/.test(l) || /^Sources current as of/.test(l)) {
      blocks.push(<p key={`n${i}`} className="small-note">{l}</p>);
      i++;
      continue;
    }
    blocks.push(<p key={`p${i}`}>{inline(l, `p${i}`, onTag)}</p>);
    i++;
  }
  return <div className="answer">{blocks}</div>;
}
