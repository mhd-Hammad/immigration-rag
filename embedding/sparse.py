"""BM25 sparse vectors. Same code for chunks and queries; Qdrant adds IDF."""

from __future__ import annotations

import re
import zlib
from collections import Counter

K1, B = 1.2, 0.75
STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with "
           "which not been may must any such under".split())
# Citation token like 214.2(h)(4)(iii)(a) kept whole, or a plain word like h-1b
TOKEN = re.compile(r"(?:[a-z]\.)?\d+[a-z]?(?:\.\d+[a-z]?)?(?:\([a-z0-9]{1,6}\))+|[a-z0-9]+(?:[-'.][a-z0-9]+)*")


def tokens(text: str) -> list[str]:
    out = []
    for t in TOKEN.findall(text.lower()):
        if re.fullmatch(r"(?:[a-z]\.)+[a-z]", t):  # c.f.r -> cfr
            t = t.replace(".", "")
        t = re.sub(r"'s$", "", t)
        if t in STOP:
            continue
        out.append(t)
        if "(" in t:  # also add each shorter prefix: 214.2(h), 214.2(h)(4), ... and 214.2
            parts = t.split("(")
            out += ["(".join(parts[:i]) for i in range(1, len(parts))]
    return out


def token_id(t: str) -> int:
    return zlib.crc32(t.encode("utf-8")) & 0x7FFFFFFF


def doc_vector(text: str, avg_len: float) -> tuple[list[int], list[float]]:
    tf = Counter(token_id(t) for t in tokens(text))
    n = sum(tf.values())
    ids = sorted(tf)
    return ids, [tf[i] * (K1 + 1) / (tf[i] + K1 * (1 - B + B * n / avg_len)) for i in ids]


def query_vector(text: str) -> tuple[list[int], list[float]]:
    ids = sorted({token_id(t) for t in tokens(text)})
    return ids, [1.0] * len(ids)
