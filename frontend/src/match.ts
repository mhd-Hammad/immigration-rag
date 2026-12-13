// Which source sentences an answer relies on: word overlap with the answer sentences that cite the tag

const STOP = new Set(("that this with from have were been which their there they them than then shall must "
  + "also only such other under into upon about when where what does more most some will would could should "
  + "these those each your being because whether").split(" "));

const TAGS = /\[((?:[LC]\d+)(?:\s*,\s*[LC]\d+)*)\]/g;

function words(s: string): Set<string> {
  return new Set((s.toLowerCase().match(/[a-z][a-z'-]{3,}/g) ?? []).filter((w) => !STOP.has(w)));
}

export function sentences(text: string): string[] {
  return text.split(/(?<=[.;:!?])\s+|\n+/).map((s) => s.trim()).filter(Boolean);
}

// Answer sentences that carry this tag, tags removed
export function citing(answer: string, tag: string): string[] {
  return sentences(answer).filter((s) => [...s.matchAll(TAGS)].some((m) => m[1].split(",").map((t) => t.trim()).includes(tag)))
    .map((s) => s.replace(TAGS, ""));
}

// Indexes of the best-matching source sentences (up to 2)
export function matches(source: string[], cited: string[]): Set<number> {
  const want = new Set(cited.flatMap((s) => [...words(s)]));
  if (!want.size) return new Set();
  const scored = source.map((s, i) => {
    const w = words(s);
    const hit = [...w].filter((x) => want.has(x)).length;
    return { i, hit, score: hit / Math.max(4, Math.min(w.size, want.size)) };  // legal sentences run long
  }).filter((x) => x.hit >= 3 && x.score >= 0.4);
  return new Set(scored.sort((a, b) => b.score - a.score).slice(0, 2).map((x) => x.i));
}
