# Immigration RAG

A retrieval-augmented generation (RAG) assistant for a US immigration firm.

## Data workflow

![Data workflow](docs/data_pipeline.png)

Editable source: [`docs/data_pipeline.drawio`](docs/data_pipeline.drawio)

## Domain (locked)

**Employment-based immigration.** Nothing outside this domain is in scope.

### In scope
- Temporary employment categories: H-1B (including H-4), L-1A/L-1B, O-1, TN, E-2
- Permanent employment-based residency: PERM labor certification, I-140 (EB-1, EB-2, EB-2 NIW, EB-3), I-485 adjustment of status, priority date rules (monthly Visa Bulletin cutoff data is not included)
- Related topics: premium processing, RFEs, AC21 portability, employer compliance (I-9)

### Out of scope
- Family-based immigration, naturalization, student status (F-1/OPT), asylum, removal defense

## Data sources

Two collections (laws and cases) plus a mapping that links them.

### Laws
| Source | What | Where from |
|---|---|---|
| USCIS Policy Manual | 75 chapters: Vol 1 Parts B (signatures), E (evidence, RFEs, decisions); Vol 2 Parts A, L (L-1), M (O-1), P (TN); Vol 6 Parts E (PERM), F (EB-1/2/3); Vol 7 Parts A, B, E (I-485, AC21); Vol 8 Part J (fraud) | uscis.gov, 10 s crawl delay per robots.txt |
| Regulations (8 CFR) | 20 employment sections, incl. 214.2(e)(h)(l)(o) E-2/H-1B/L-1/O-1, 204.5, 103.2–103.5, 245.25, 106.4, 274a | govinfo bulk data XML |
| Regulations (20 CFR) | Part 656 (PERM) and 655.700–760 (H-1B wage rules) | govinfo bulk data XML |
| Statute (INA) | 11 sections (101(a), 201, 203, 204, 205, 212 parts, 214, 245, 248, 274A, 291), US Code numbers converted to INA numbers | uscode.house.gov XML |

The Policy Manual has no chapters for H-1B or E-2, so those rules come from 8 CFR 214.2.
Official citation labels (e.g. "INA 204(j)", "8 CFR 214.2(h)", "6 USCIS-PM F.5(D)(3)") are kept exactly as published, because cases cite them by those labels.

### Cases
| Source | What | Where from |
|---|---|---|
| AAO non-precedent decisions | 398 from 2026 (EB-1A 100, EB-2/NIW 100, H-1B 71, EB-3 49, L-1 36, EB-1C 23, O-1 11, EB-1B 8) | uscis.gov PDFs |
| AAO precedent and adopted decisions | 19 precedents (incl. *Dhanasar*, *Chawathe*) and 14 adopted decisions | justice.gov EOIR, uscis.gov |
| Federal court opinions | 50 (H-1B 29, L-1 10, AC21 9, O-1 2, E-2 1) | CourtListener API |

### Dropped
Visa Bulletin, DOL guidance, form instruction PDFs, fees, and the SQL router are out of scope.

## Project layout

```
data/raw/                 downloads, untouched (Policy Manual HTML, eCFR XML, US Code XML, AAO PDFs, precedents, CourtListener JSON)
data/processed/           pipeline outputs, not in git (the app reads Qdrant only)
  manifests/              one row per unique document after duplicate removal
  laws/laws.jsonl         4,672 law records (built from statute/regulations/policy_manual.jsonl)
  cases/cases.jsonl       1,562 case sections from 481 documents, each with a citation line
  map/versions.json       cited clauses whose text changed after the decision (from version_map.py)
  reports/dedupe_report.json   duplicates removed and files excluded (read by the case cleaner)
docs/
  data_pipeline.drawio    pipeline diagram with the problems solved at each step (open with draw.io)
  data_format.md          fields of every law and case record
  preprocessing_log.md    measured results of each data step
ingestion/                download scripts
preprocessing/            cleaning, citation reading, linking
chunking/                 parent-child chunks (build_chunks.py); each child stores its parent_id
```

Chunks are written to `data/chunks/` (not in git; rebuild with `python chunking/build_chunks.py`):
laws 4,862 chunks (one per clause, long clauses split), cases 5,563 chunks (250–400 word windows inside one section).

## Rebuilding the processed data

Run from the project root with the virtual environment's Python:

| Step | Script |
|---|---|
| Downloads | `ingestion/scrape_policy_manual.py`, `download_statute_regs.py`, `list_aao_decisions.py`, `download_aao_sample.py`, `download_precedents.py`, `fetch_cited_precedents.py`, `download_courtlistener.py` (needs `COURTLISTENER_TOKEN` in `.env`) |
| Duplicates | `preprocessing/dedupe.py` |
| Laws | `clean_policy_manual.py`, `clean_regulations.py`, `clean_statute.py`, then `build_laws.py` |
| Cases | `clean_cases.py` |
| Version check of old citations | `version_map.py` (eCFR history from 2017, govinfo annual CFR 1996–2016) |
| Chunks | `chunking/build_chunks.py` |
| Embed and load Qdrant | `embedding/embed.ipynb` on Colab (reads the chunk files from Google Drive) |

Shared modules used by the cleaners: `citations.py` (reads citations into standard IDs), `terms.py`
(categories, forms, keywords), `internal_refs.py` (cross-references inside laws), `linking.py` (matches case
citations to law records). Install dependencies with `pip install -r requirements-pipeline.txt`
(the server alone needs only `requirements.txt`).

## Processing status

- Pipeline diagram with the problems solved at each step: `docs/data_pipeline.png` (editable source `docs/data_pipeline.drawio`)
- Processed data format (contract for laws and cases): [`docs/data_format.md`](docs/data_format.md)
- Measured results of every data step (downloads, duplicates, text checks, citation reader, term list, cleaned laws, link coverage, bugs fixed): [`docs/preprocessing_log.md`](docs/preprocessing_log.md)
- Laws cleaned: 4,672 records. AAO law citations linked to a law record: 97.9%; court opinions: 90.9%.
- Cases cleaned: 481 documents in 1,562 sections (regulations 96.3%, INA 95.5%, Policy Manual 100% of citations linked).
- Version check: 441 (case, regulation clause) pairs from pre-2026 decisions; 17 clauses changed or removed since, none renumbered. Notes stored on 82 case chunks.
- Chunked and embedded into Qdrant Cloud (`laws`, `cases`). Next: retrieval with LangChain.

## Disclaimer
This project provides general information, not legal advice.

## Design decisions

- **Data layers:** two text collections, kept separate.
  - `authority`: laws, regulations, USCIS policy, form instructions. Chunked by heading (parent-child).
  - `cases`: AAO and other published decisions. Chunked by decision section (facts, analysis, conclusion).
  - Shared metadata on both: category, source type, date, URL.
- **Mapping:** a rule table linking laws and cases. Each rule has a permanent `rule_id`, and every official label for it (including aliases such as AC21 §106(c) = INA 204(j), and renumbered labels with date ranges) points to that ID. Cases are linked by the rules they cite, resolved using the decision date.
- **Vector database:** Qdrant (open source, hybrid search, payload filtering). Local Docker for development, Qdrant Cloud free tier for the live demo. Decided.
- **Retrieval:** hybrid (dense plus keyword), then reranking. Rules are ranked above cases, and non-precedent decisions are labeled persuasive only.
- **Frontend:** React.
- **Backend:** FastAPI (recommended, not yet confirmed).
- **Multi-tenancy:** not included. Single public knowledge base.
- **Embedding model:** the same model must be used in every stage. The model name is stored in config and in chunk metadata. Dense: Qwen3-Embedding-0.6B (leading choice; BGE-M3 and a small English model such as bge-small-en-v1.5 are the comparison baselines). Sparse: BM25 vectors in Qdrant for exact terms (form numbers, categories, citations). Hybrid search fuses both. To verify: query latency and cold-start time on the Space's free CPU, and retrieval scores on the evaluation set (dense-only vs hybrid).
- **Embedding compute plan (decided):** initial bulk embedding runs on a Colab GPU. Query-time embedding runs on Hugging Face (Docker Space). Development uses local Docker Qdrant and small test batches. Both stages must use the same open model, so the model has to fit the Space's free CPU hardware (BGE-M3, or Qwen3-Embedding-0.6B as a lighter fallback). Using the OpenAI API for embeddings would replace the Hugging Face part, so it is no longer the plan.
- **Deployment:** deployed with a public live demo. Hosting choice is deferred until the production-grade work below is planned. Options discussed: Hugging Face Docker Space plus Qdrant Cloud (free, no expiry), or AWS (free credits expire after about 6 months).

## Retrieval flow (decided)

1. **Clause:** hybrid search on the laws collection, top 5 child chunks (e.g. `8 CFR 214.2(h)(4)(iii)`).
2. **Parent:** fetch each child's `parent_label` record for context; fetch a shared parent once.
3. **Direct cases:** case sections citing the clause or a provision below it (e.g. `214.2(h)(4)(iii)(A)` counts for `214.2(h)(4)(iii)`); citations only to a broad ancestor (`214.2(h)`) rank low. Rank by similarity to the question, keep top 5.
4. **Related cases:** for each provision the clause itself cites (text or footnotes, e.g. AC21 106(a), 106(b)), top 5 citing case sections each. One hop only; total capped (e.g. 15).
5. **Merge:** a case found both ways is kept once as direct. Context order: clause, parent, direct cases, related cases, each labeled with source, authority, outcome, and date. Total context capped.
6. **Coverage check:** if the best law match is weak, or the question concerns something recent that the data does not cover, say the sources do not cover it and point to the official source instead of guessing. Every answer states the data date.

Known gap found while designing this: the $100,000 H-1B payment (Presidential Proclamation 10973 and its 2026 extension, USCIS guidance, and 2026 court orders) is not in the data. Adding a dated "recent developments" source is an open decision.

Preprocessing requirements that follow from this flow: every law section has `parent_label`; every law section stores the provisions it cites; case citations are stored at full depth so prefix matching works.

## Production-grade requirements

### Retrieval quality
- Evaluation set of 30 to 50 questions with expected sources and answers.
- Metrics for retrieval (recall@k, MRR) and answers (faithfulness, citation correctness).
- Every change to chunking, embeddings, or prompts reruns the evaluation to catch regressions.

### Answer safety
Users are the firm's own staff, and the sources are official government text, so the guards protect client data and
answer quality rather than filter what lawyers may ask (questions about fraud findings or a client's facts are allowed).
- PII masking (GLiNER, open source, CPU, plus exact patterns for A-numbers and USCIS receipt numbers): names, contact
  details, passport and ID numbers are replaced with tags before search or the LLM see the question. Case names stay.
- Scope check: one short LLM call; questions outside employment-based immigration, or about live facts the legal
  texts cannot hold (processing times, fees, case status), are refused.
- Injection-safe prompt: the question and sources are wrapped as data, and the model is told never to follow
  instructions found inside them.
- Every claim cites a retrieved passage; tags the model was not given are removed; an answer with no citation is
  replaced by a "could not produce a cited answer" message. If nothing relevant is retrieved, the system declines.
- Disclaimer, the date of the law text used, and a note when a case applied older wording of a regulation.
- Not included: a content-moderation model (e.g. Llama Guard) or a jailbreak detector (e.g. Prompt Guard). For an
  internal tool they would block legitimate legal research; add them if the app is opened to the public.

### Data pipeline
- Idempotent ingestion using stable chunk IDs and content hashes, so re-runs create no duplicates.
- Each chunk carries embedding model name, source URL, effective date, and last-checked date.
- Raw documents are kept so any stage can be rebuilt.
- Retries and logging for scrape and embedding jobs.

### Backend engineering
- Configuration and secrets through environment variables, validated at startup.
- Input validation and length limits (Pydantic).
- Rate limiting and a daily LLM spend cap.
- Timeouts, retries, and fallbacks for LLM and Qdrant calls.
- Streaming responses and clear error messages.
- Health and readiness endpoints.

### Observability
- Structured logging that avoids storing personal details.
- Per-request tracing: retrieved chunks, scores, prompt, latency, token cost.
- Metrics for latency, error rate, and cost per query.

### Code quality
- Linting, formatting, and type checks (ruff, mypy, ESLint).
- CI (GitHub Actions) that runs lint and the evaluation set.
- Docker and Docker Compose for local setup.
- README with an architecture diagram, setup steps, and evaluation results.
- Automated tests: undecided (not included unless requested).

### Security and compliance
- Pinned and scanned dependencies.
- CORS restricted to the frontend origin.
- Public sources only, with attribution. No real client data.

### Priority order
1. Evaluation set with metrics
2. Citations and a "don't know" behavior
3. Idempotent, versioned ingestion
4. Rate limits, spend cap, and input validation
5. Tracing and logging
6. CI that runs the evaluation
7. Docker Compose setup and a strong README

## Deployment requirements
- Hosted vector DB (Qdrant Cloud free tier) and a hosted API and UI.
- Handling for idle hosts waking up (health check or a loading message in the UI).
- Visible "general information, not legal advice" disclaimer on every page and answer.

## Still open
- LLM provider for the answer step (default: OpenAI)
- Embedding model (see above)
- React setup: Vite or Next.js, and TypeScript or JavaScript (leaning Vite and TypeScript)
- Whether to add automated tests
- Final hosting choice
