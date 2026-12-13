# Immigration RAG

Cited answers on US employment-based immigration law, for an immigration law firm.

## How it works

```mermaid
flowchart LR
    subgraph Data["Built once"]
        S["Official sources<br/>INA, CFR, Policy Manual,<br/>AAO and court decisions"] --> P["Pipeline<br/>clean, link, chunk, embed"]
    end
    subgraph Q["Qdrant Cloud"]
        L[("laws<br/>4,862 clauses")]
        C[("cases<br/>5,542 passages")]
    end
    P --> L & C
    U["React app"] -->|"question"| F["FastAPI"]
    F --> M["Mask PII"] --> K["Check scope"] --> R["Search laws + cases"] --> A["LLM answer<br/>with [L1] [C1]"] --> V["Verify citations,<br/>save chat"]
    R <--> L & C
    V -->|"streamed answer"| U
```

1. **Request:** the React app posts the question and a `thread_id` to FastAPI (`/api/ask/stream`), which streams
   progress and answer tokens back as server-sent events.
2. **Mask:** GLiNER (ONNX Runtime) plus regex rules replace names, emails, phones, SSNs, A-numbers and receipt
   numbers with tags like `[PERSON]`.
3. **Rewrite and scope:** LangGraph rewrites a follow-up into a full question from the last 3 turns; one LLM call
   refuses off-topic questions.
4. **Search laws:** hybrid search in Qdrant (Qwen3 dense vectors + BM25, merged with RRF), reranked by
   bge-reranker-base; top 3 clauses, always one regulation or statute, with parent and sub-clauses.
5. **Search cases:** decisions that cite those clauses, plus a direct search; 4 kept, at most 2 per decision,
   precedents first.
6. **Coverage check:** if the best reranker score is below the cutoff, the app answers with labelled general
   background instead.
7. **Answer:** the LLM gets the sources inside `<sources>` tags and must tag every rule (`[L1]`, `[C1]`).
8. **Verify and save:** tags it was not given are dropped, an answer with no valid tag falls back to general
   background, and the turn is saved to PostgreSQL by the LangGraph checkpointer.

## What it does
- Answers questions on H-1B, L-1, O-1, TN, E-2, PERM, EB-1/EB-2/NIW/EB-3 and I-485.
- Click a tag to read the source text, with the matching sentence highlighted.
- Streams answers and saves chats.

## Components
| Part | Built with | Job |
|---|---|---|
| Frontend | React, Vite, TypeScript | Chat, live answer, sources panel, saved chats |
| Backend | FastAPI | API, rate limit, streaming, serves the frontend |
| Flow | LangGraph | Mask → check scope → search → answer → verify citations → save |
| Search | Qdrant Cloud | Two collections: `laws` (4,862 clauses) and `cases` (5,542 decision passages) |
| Embedding, reranker | Cloudflare Workers AI | Qwen3-Embedding-0.6B and bge-reranker-base |
| Answer | LLM | Writes the answer from the sources only |
| PII masking | GLiNER on ONNX Runtime | Names, emails, phones, IDs → `[PERSON]`, `[EMAIL]` … |
| Chat memory | PostgreSQL | Saved chats |
| Tracing | Langfuse | One trace per question |
| Hosting | Coaade | One server app |

## Data
| Collection | Sources |
|---|---|
| `laws` | INA, 8 CFR, 20 CFR (govinfo, uscode.house.gov), USCIS Policy Manual (uscis.gov) |
| `cases` | 398 AAO decisions from 2026, 33 precedent and adopted decisions, 50 federal court opinions |

Each case passage is linked to the laws it cites, so a law's matching cases come with it.
