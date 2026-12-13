"""Guardrails before search: mask personal data (GLiNER), check topic scope."""

from __future__ import annotations

import re

# GLiNER small v2.1, 8-bit ONNX (183 MB), run with ONNX Runtime (no torch)
PII_MODEL = "onnx-community/gliner_small-v2.1"
PII_ONNX = "onnx/model_int8.onnx"
PII_LABELS = {  # GLiNER label -> tag
    "person": "PERSON", "email": "EMAIL", "phone number": "PHONE", "address": "ADDRESS",
    "passport number": "PASSPORT_NUMBER", "social security number": "SSN", "date of birth": "DATE_OF_BIRTH",
}
PII_THRESHOLD = 0.5
ID_PATTERNS = [  # fixed formats: rules catch these more reliably than the model
    (re.compile(r"\bA[-\s]?\d{3}[-\s]?\d{3}[-\s]?\d{3}\b|\bA[-\s]?\d{8}\b"), "A_NUMBER"),
    (re.compile(r"\b(?:EAC|WAC|LIN|SRC|NBC|MSC|IOE|YSC)\d{10}\b", re.I), "RECEIPT_NUMBER"),
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "EMAIL"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "SSN"),
    (re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]\d{4}\b"), "PHONE"),
    # a passport number or date alone is too varied; mask the one right after its label
    (re.compile(r"\bpassport(?:\s+(?:number|no\.?|#))?\s*[:#]?\s*([A-Z0-9]{6,9})\b", re.I), "PASSPORT_NUMBER"),
    (re.compile(r"\b(?:born(?:\s+on)?|d\.?o\.?b\.?|date\s+of\s+birth(?:\s+is)?)\s*[:#]?\s*"
                r"((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
                r"|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s+\d{4}"
                r"|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}-\d{2}-\d{2})", re.I), "DATE_OF_BIRTH"),
]
CASE_BEFORE = re.compile(r"(?:\bMatter\s+of|\bIn\s+re|\bv\.?|\bvs\.?)\s*$", re.I)
CASE_AFTER = re.compile(r"^\s*(?:v\.?|vs\.?)\s", re.I)
CASE_INSIDE = re.compile(r"^\s*(?:Matter\s+of|In\s+re)\b|\s(?:v\.?|vs\.?)\s", re.I)


def is_case_name(text: str, start: int, end: int) -> bool:
    """Case names like 'Matter of Dhanasar' are public citations, not PII."""
    return bool(CASE_INSIDE.search(text[start:end]) or CASE_BEFORE.search(text[max(0, start - 12):start])
                or CASE_AFTER.match(text[end:end + 6]))


WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")  # GLiNER's word splitter


class Gliner:
    """GLiNER span model on ONNX Runtime: labels as a prompt, then a score for every span of up to max_width words."""

    def __init__(self, model: str, onnx_path: str):
        import json
        from pathlib import Path

        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer

        d = Path(snapshot_download(model, allow_patterns=[onnx_path, "*.json", "*.model", "*.txt"]))
        cfg = json.loads((d / "gliner_config.json").read_text())
        self.max_width, self.max_len, self.ent, self.sep = cfg["max_width"], cfg["max_len"], cfg["ent_token"], cfg["sep_token"]
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False  # keeps memory low on a 1 GB server
        self.session = ort.InferenceSession(str(d / onnx_path), opts, providers=["CPUExecutionProvider"])

    def predict_entities(self, text: str, labels: list[str], threshold: float = 0.5) -> list[dict]:
        """Non-overlapping entities: text, label, score, start, end (character positions)."""
        import numpy as np

        words = [(m.start(), m.end()) for m in WORD.finditer(text)][:self.max_len]
        if not words:
            return []
        prompt = [x for label in labels for x in (self.ent, label)] + [self.sep]
        enc = self.tok.encode(prompt + [text[s:e] for s, e in words], is_pretokenized=True)
        n, p = len(words), len(prompt)
        ids = np.array([enc.ids], dtype=np.int64)
        words_mask, last = np.zeros_like(ids), None
        for i, w in enumerate(enc.word_ids):  # first piece of each text word gets its 1-based number
            if w is not None and w >= p and w != last:
                words_mask[0, i] = w - p + 1
            last = w
        spans = np.array([[(s, s + k) for s in range(n) for k in range(self.max_width)]], dtype=np.int64)
        span_mask = spans[..., 1] < n
        logits = self.session.run(["logits"], {
            "input_ids": ids, "attention_mask": np.ones_like(ids), "words_mask": words_mask,
            "text_lengths": np.array([[n]], dtype=np.int64), "span_idx": spans * span_mask[..., None],
            "span_mask": span_mask})[0][0]  # (words, widths, labels)
        probs = 1 / (1 + np.exp(-logits))
        found = sorted(((float(probs[s, k, c]), s, s + k, c) for s, k, c in zip(*np.nonzero(probs > threshold))
                        if s + k < n), reverse=True)
        out, taken = [], []
        for score, s, e, c in found:  # highest score first, no overlaps
            if any(s <= b and a <= e for a, b in taken):
                continue
            taken.append((s, e))
            out.append({"text": text[words[s][0]:words[e][1]], "label": labels[c], "score": score,
                        "start": words[s][0], "end": words[e][1]})
        return sorted(out, key=lambda x: x["start"])


class PiiMasker:
    def __init__(self, model: str = PII_MODEL, onnx_path: str = PII_ONNX):
        self.model = Gliner(model, onnx_path)

    def mask(self, text: str) -> tuple[str, list[str]]:
        """Return the text with PII replaced by [TYPE], and the types found."""
        spans = []
        for rx, tag in ID_PATTERNS:
            g = 1 if rx.groups else 0  # mask only the number when the pattern has a group
            spans += [(m.start(g), m.end(g), tag) for m in rx.finditer(text)
                      if not any(s < m.end(g) and m.start(g) < t for s, t, _ in spans)]
        for e in self.model.predict_entities(text, list(PII_LABELS), PII_THRESHOLD):
            start, end = e["start"], e["end"]
            if any(s < end and start < t for s, t, _ in spans):  # overlap
                continue
            if e["label"] == "person" and (len(text[start:end].strip()) < 3 or is_case_name(text, start, end)):
                continue  # "I", "me", or a case name
            spans.append((start, end, PII_LABELS[e["label"]]))
        for s, t, tag in sorted(spans, reverse=True):  # from the end, so offsets stay valid
            text = f"{text[:s]}[{tag}]{text[t:]}"
        return text, sorted({tag for *_, tag in spans})

    def node(self, state: dict) -> dict:
        """Graph node: everything after this sees only the masked question."""
        masked, found = self.mask(state["question"])
        return {"question": masked, "pii_found": found}


# --- Scope check: one short Claude call ---
SCOPE_PROMPT = """You screen questions for a research tool on US employment-based immigration law \
(employment visas such as H-1B, L-1, O-1, E-2, TN; employment green cards EB-1 to EB-3, EB-5, NIW, PERM; \
and the USCIS/DOL rules, procedures, and appeals for them).

Answer "yes" if the question asks about these laws, rules, evidence, procedures, or how they were applied.
Answer "no" if it is about another area (family, asylum, citizenship, criminal, tax), is not about law at all, \
or asks for live facts our legal texts cannot hold (current processing times, fees, case status).
Reply with one word: yes or no.

Question: {question}"""


def make_scope_check(llm):
    def in_scope(question: str) -> bool:
        reply = llm.invoke(SCOPE_PROMPT.format(question=question))
        text = reply.content if isinstance(reply.content, str) else "".join(
            b.get("text", "") for b in reply.content if isinstance(b, dict))
        return not text.strip().lower().startswith("no")
    return in_scope


def make_input_check(in_scope) -> callable:
    """Graph node: mark off-topic questions."""
    def check_input(state: dict) -> dict:
        return {"blocked": "" if in_scope(state["question"]) else "out_of_scope"}
    return check_input
