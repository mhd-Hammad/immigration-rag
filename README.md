# Immigration RAG

Cited answers on US employment-based immigration law, for an immigration law firm.

## Scope
It covers only employment-based immigration: work visas (H-1B, L-1, O-1, TN, E-2) and employment green cards
(PERM, EB-1, EB-2/NIW, EB-3, I-485). Family, citizenship, student, asylum and removal questions are refused, and so
are live facts like fees, processing times and case status.

## How it works
1. **Ask:** the React app sends the question to the FastAPI backend, and the answer streams back word by word.
2. **Mask:** names, emails, phones and ID numbers are replaced with tags like `[PERSON]` (GLiNER plus rules).
3. **Check:** follow-ups are rewritten into a full question, and off-topic questions are refused.
4. **Search:** hybrid search (meaning + keywords) in Qdrant finds the top laws, then the decisions that apply them;
   a reranker orders the results.
5. **Answer:** the LLM writes the answer from those sources only and tags each rule (`[L1]`, `[C1]`).
6. **Verify and save:** tags it was not given are removed; if the sources don't cover the question, the answer is
   labelled general background. The chat is saved to PostgreSQL.

<img width="453" height="224" alt="Screenshot 2026-12-13 232751" src="https://github.com/user-attachments/assets/a5598342-57fb-4eaa-b65a-c2fa3dd86ec6" />


## What it does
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
