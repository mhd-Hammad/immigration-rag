"""Guardrails before search: mask personal data (GLiNER), check topic scope."""

from __future__ import annotations

import re

# GLiNER small v2.1, 8-bit ONNX (183 MB), run by fast_gliner (Rust + ONNX Runtime, no torch)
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
    # a passport number alone is too varied; mask the code right after the word "passport"
    (re.compile(r"\bpassport(?:\s+(?:number|no\.?|#))?\s*[:#]?\s*([A-Z0-9]{6,9})\b", re.I), "PASSPORT_NUMBER"),
]
CASE_BEFORE = re.compile(r"(?:\bMatter\s+of|\bIn\s+re|\bv\.?|\bvs\.?)\s*$", re.I)
CASE_AFTER = re.compile(r"^\s*(?:v\.?|vs\.?)\s", re.I)
CASE_INSIDE = re.compile(r"^\s*(?:Matter\s+of|In\s+re)\b|\s(?:v\.?|vs\.?)\s", re.I)


def is_case_name(text: str, start: int, end: int) -> bool:
    """Case names like 'Matter of Dhanasar' are public citations, not PII."""
    return bool(CASE_INSIDE.search(text[start:end]) or CASE_BEFORE.search(text[max(0, start - 12):start])
                or CASE_AFTER.match(text[end:end + 6]))


def char_offset(text: str, byte_pos: int) -> int:
    """fast_gliner gives UTF-8 byte positions; convert to character positions."""
    return len(text.encode("utf-8")[:byte_pos].decode("utf-8", errors="ignore"))


class PiiMasker:
    def __init__(self, model: str = PII_MODEL, onnx_path: str = PII_ONNX):
        from fast_gliner import FastGLiNER  # Linux/macOS wheels; no Windows wheel
        self.model = FastGLiNER.from_pretrained(model, onnx_path=onnx_path, execution_provider="cpu",
                                                allow_patterns=[onnx_path, "*.json", "*.model", "*.txt"])

    def mask(self, text: str) -> tuple[str, list[str]]:
        """Return the text with PII replaced by [TYPE], and the types found."""
        spans = []
        for rx, tag in ID_PATTERNS:
            g = 1 if rx.groups else 0  # mask only the number when the pattern has a group
            spans += [(m.start(g), m.end(g), tag) for m in rx.finditer(text)
                      if not any(s < m.end(g) and m.start(g) < t for s, t, _ in spans)]
        for e in self.model.predict_entities(text, list(PII_LABELS)):
            if e["score"] < PII_THRESHOLD or e["label"] not in PII_LABELS:
                continue
            start, end = char_offset(text, e["start"]), char_offset(text, e["end"])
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
