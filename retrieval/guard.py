"""Guardrails before search: mask personal data (GLiNER), check topic scope."""

from __future__ import annotations

import re

PII_MODEL = "urchade/gliner_multi_pii-v1"   # open-source, runs on CPU
PII_LABELS = {  # GLiNER label -> placeholder
    "person": "PERSON", "email": "EMAIL", "phone number": "PHONE", "address": "ADDRESS",
    "passport number": "PASSPORT_NUMBER", "social security number": "SSN", "date of birth": "DATE_OF_BIRTH",
}
PII_THRESHOLD = 0.5
# Fixed-format US immigration numbers: exact patterns are more reliable than a model
ID_PATTERNS = [
    (re.compile(r"\bA[-\s]?\d{3}[-\s]?\d{3}[-\s]?\d{3}\b|\bA[-\s]?\d{8}\b"), "A_NUMBER"),       # alien registration no.
    (re.compile(r"\b(?:EAC|WAC|LIN|SRC|NBC|MSC|IOE|YSC)\d{10}\b", re.I), "RECEIPT_NUMBER"),    # USCIS receipt no.
]


CASE_BEFORE = re.compile(r"(?:\bMatter\s+of|\bIn\s+re|\bv\.?|\bvs\.?)\s*$", re.I)
CASE_AFTER = re.compile(r"^\s*(?:v\.?|vs\.?)\s", re.I)


CASE_INSIDE = re.compile(r"^\s*(?:Matter\s+of|In\s+re)\b|\s(?:v\.?|vs\.?)\s", re.I)


def is_case_name(text: str, start: int, end: int) -> bool:
    """'Matter of Dhanasar', 'In re X', 'Smith v. Jones': party names in case citations are not PII."""
    return bool(CASE_INSIDE.search(text[start:end]) or CASE_BEFORE.search(text[max(0, start - 12):start])
                or CASE_AFTER.match(text[end:end + 6]))


class PiiMasker:
    def __init__(self, model: str = PII_MODEL):
        from gliner import GLiNER
        self.model = GLiNER.from_pretrained(model)

    def mask(self, text: str) -> tuple[str, list[str]]:
        """Return the text with PII replaced by [TYPE], and the types found."""
        spans = [(m.start(), m.end(), tag) for rx, tag in ID_PATTERNS for m in rx.finditer(text)]
        for e in self.model.predict_entities(text, list(PII_LABELS), threshold=PII_THRESHOLD):
            if any(s < e["end"] and e["start"] < t for s, t, _ in spans):  # overlaps a match already found
                continue
            if e["label"] == "person" and (len(e["text"].strip()) < 3 or is_case_name(text, e["start"], e["end"])):
                continue  # "I", "me"; or a party in a case name, which is a public legal citation
            spans.append((e["start"], e["end"], PII_LABELS[e["label"]]))
        for s, t, tag in sorted(spans, reverse=True):  # replace from the end so offsets stay valid
            text = f"{text[:s]}[{tag}]{text[t:]}"
        return text, sorted({tag for *_, tag in spans})

    def node(self, state: dict) -> dict:
        """Graph node: search and the LLM only ever see the masked question."""
        masked, found = self.mask(state["question"])
        return {"question": masked, "pii_found": found}


# --- Topic scope check (Claude on Bedrock, one short call) ---
SCOPE_PROMPT = """You screen questions for a research tool on US employment-based immigration law \
(employment visas such as H-1B, L-1, O-1, E-2, TN; employment green cards EB-1 to EB-3, NIW, PERM; \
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
    """Graph node: refuse off-topic questions before search."""
    def check_input(state: dict) -> dict:
        return {"blocked": "" if in_scope(state["question"]) else "out_of_scope"}
    return check_input
