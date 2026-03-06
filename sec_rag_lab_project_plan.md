# SecRAG Lab: Adaptive RAG for Security Engineering Knowledge

## Project thesis

Build a production-style RAG platform that automatically selects the best retrieval strategy for a query, explains why it chose that strategy, and shows measurable tradeoffs in answer quality, latency, and cost.

The system will support:

- Advanced RAG
- Modular RAG
- GraphRAG
- Agentic RAG
- Corrective RAG

Using a security-focused corpus makes the project more credible for both AI engineering and security engineering roles.

---

## 1. End-state vision

A user submits a question like:

- "What does NIST recommend for privileged access review frequency?"
- "How does CWE-79 relate to OWASP XSS guidance and mitigation controls?"
- "Investigate this cloud finding and map it to likely control gaps and remediation."

The platform should:

1. classify the query,
2. route it to the right RAG strategy,
3. retrieve and display evidence,
4. produce a cited answer,
5. score the result,
6. let the user compare it against other strategies.

That is the core differentiator.

---

## 2. Portfolio-ready outcomes

By the end, the repo should demonstrate:

- multi-strategy retrieval design
- practical routing logic
- failure recovery and correction
- graph-based knowledge retrieval
- agentic planning and iterative retrieval
- evaluation harnesses and benchmarking
- observability and tracing
- clean API and UI
- reproducible experiments

That is a much stronger signal than a standard "chat with your docs" project.

---

## 3. Scope

### In scope

- ingestion pipeline for a security corpus
- chunking, metadata extraction, embeddings
- hybrid retrieval with reranking
- graph entity/relationship extraction
- query router
- corrective retry / rewrite flow
- agentic retrieval workflow
- evaluation dashboard
- FastAPI backend
- simple UI for side-by-side comparisons
- benchmark dataset with labeled question types

### Out of scope for v1

- multi-tenant auth
- enterprise SSO
- real-time collaboration
- full production deployment on Kubernetes
- human feedback loop / RLHF
- fine-tuning models

---

## 4. Core use cases

### Use case 1: policy Q&A
Best fit: **Advanced RAG**

Example:
"What does NIST say about access reviews for privileged accounts?"

### Use case 2: relationship-heavy investigation
Best fit: **GraphRAG**

Example:
"How does CWE-79 connect to OWASP guidance, mitigations, and likely detection methods?"

### Use case 3: multi-step research
Best fit: **Agentic RAG**

Example:
"Investigate misconfigured S3 exposure, map it to controls, and recommend remediations."

### Use case 4: vague or weak query
Best fit: **Corrective RAG**

Example:
"What are the best security settings for cloud?"
The system should detect weak retrieval, rewrite the query, and retry.

### Use case 5: system-level comparison
Best fit: **Modular RAG**

Lets you compare pipelines and swap components.

---

## 5. Architecture decisions

These are the decisions to lock in early.

### ADR-001: Domain
**Decision:** security-focused corpus  
**Why:** matches your background, strengthens portfolio narrative, and gives strong relationship-heavy data for GraphRAG.

### ADR-002: Backend
**Decision:** FastAPI  
**Why:** clean, industry-standard, easy for async endpoints and API-first design.

### ADR-003: Orchestration
**Decision:** use **LangGraph for agentic workflows**, but keep retrieval interfaces custom and simple  
**Why:** LangGraph is a recognizable skill, but you do not want the whole project to become framework glue.

### ADR-004: Vector storage
**Decision:** **pgvector + Postgres** for MVP  
**Why:** realistic, simple, strong hiring signal, easier than introducing too many infra components.

### ADR-005: Keyword retrieval
**Decision:** BM25 via OpenSearch or Tantivy-backed option later; start with a Python BM25 implementation for MVP  
**Why:** proves hybrid retrieval without overcomplicating initial setup.

### ADR-006: Graph layer
**Decision:** start with **NetworkX + persisted graph tables**, optionally add Neo4j in polish phase  
**Why:** keeps MVP portable and easy to run locally.

### ADR-007: Reranking
**Decision:** add reranker as a pluggable stage after initial retrieval  
**Why:** this is one of the biggest real-world quality improvements.

### ADR-008: Evaluation
**Decision:** combine automated evals with small benchmark sets and custom metrics  
**Why:** portfolio reviewers care more about thoughtful evaluation than big claims.

### ADR-009: UI
**Decision:** Streamlit for MVP, optional Next.js later  
**Why:** faster to build and demo.

### ADR-010: Observability
**Decision:** structured logs + Langfuse/OpenTelemetry hooks  
**Why:** strong engineering signal and useful for debugging routing behavior.

---

## 6. Recommended tech stack

### Core
- Python 3.11
- uv
- FastAPI
- Pydantic
- SQLAlchemy
- Postgres + pgvector
- Alembic
- pytest
- ruff
- mypy
- pre-commit

### Retrieval / NLP
- sentence-transformers or OpenAI embeddings
- rank-bm25
- cross-encoder reranker or API reranker
- spaCy or instructor-style extraction for entities
- NetworkX

### Agentic layer
- LangGraph

### Evaluation
- RAGAS or DeepEval
- promptfoo
- custom benchmark scripts

### UI / observability
- Streamlit
- Langfuse
- OpenTelemetry
- optional Prometheus/Grafana later

---

## 7. Repository structure

```text
sec-rag-lab/
├── apps/
│   ├── api/
│   │   ├── main.py
│   │   ├── routers/
│   │   ├── schemas/
│   │   └── deps/
│   └── ui/
│       └── streamlit_app.py
├── src/
│   ├── core/
│   │   ├── config.py
│   │   ├── logging.py
│   │   ├── models.py
│   │   └── metrics.py
│   ├── ingestion/
│   │   ├── loaders/
│   │   ├── chunking/
│   │   ├── metadata/
│   │   └── pipelines/
│   ├── retrieval/
│   │   ├── interfaces/
│   │   ├── vector/
│   │   ├── keyword/
│   │   ├── hybrid/
│   │   ├── rerank/
│   │   └── filters/
│   ├── rag/
│   │   ├── advanced/
│   │   ├── graph/
│   │   ├── corrective/
│   │   ├── agentic/
│   │   ├── routing/
│   │   └── generation/
│   ├── graph/
│   │   ├── extraction/
│   │   ├── builders/
│   │   └── traversal/
│   ├── eval/
│   │   ├── datasets/
│   │   ├── scorers/
│   │   ├── benchmarks/
│   │   └── reports/
│   └── db/
│       ├── models/
│       ├── repos/
│       └── migrations/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── graph/
│   └── benchmark/
├── docs/
│   ├── architecture/
│   ├── adrs/
│   ├── experiments/
│   └── demo/
├── scripts/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── eval/
├── .github/
│   ├── workflows/
│   └── ISSUE_TEMPLATE/
├── docker-compose.yml
├── pyproject.toml
├── Makefile
└── README.md
```

---

## 8. Branch strategy

### Main branches
- `main` → protected, always deployable/demoable
- `develop` → optional; only use if you want staging integration
- Recommended simplification: feature branches merge directly into `main` through PRs

### Feature branch naming
- `feat/001-repo-bootstrap`
- `feat/002-ingestion-pipeline`
- `feat/003-vector-retrieval`
- `feat/004-hybrid-rag-baseline`

### Supporting branch prefixes
- `docs/`
- `test/`
- `fix/`
- `chore/`

### PR rules
Every PR must:
- pass lint/type/test checks
- update docs if behavior changed
- include screenshots or sample output when UI/API changes
- include acceptance criteria checklist in PR description

---

## 9. Milestones

### Milestone 1: Foundation
Set up repo, tooling, data model, and ingestion

### Milestone 2: Baseline RAG
Implement Advanced RAG baseline and make it demoable

### Milestone 3: Corrective and routing
Add routing logic and failure recovery

### Milestone 4: GraphRAG
Add entity extraction, graph build, and graph-based retrieval

### Milestone 5: Agentic RAG
Add planner and iterative retrieval workflows

### Milestone 6: Evaluation and polish
Benchmarking, UI compare mode, observability, docs, deployment

---

## 10. MVP-to-polish phases

### Phase 1 — MVP
Goal: a user can ask a question and get a cited answer using Advanced RAG.

Includes:
- ingestion
- chunking
- embeddings
- vector retrieval
- keyword retrieval
- hybrid retrieval
- reranking
- answer generation
- citations
- API endpoint
- basic UI

### Phase 2 — Smart system
Goal: the system can decide if retrieval was weak and recover.

Includes:
- confidence heuristics
- corrective query rewrite
- fallback retrieval
- router v1
- retrieval diagnostics

### Phase 3 — Relationship reasoning
Goal: support graph-based questions and show why GraphRAG helps.

Includes:
- entity extraction
- relationship graph
- traversal retrieval
- graph-grounded answer mode

### Phase 4 — Multi-step reasoning
Goal: support iterative research workflows.

Includes:
- planner
- multi-step retrieval loop
- evidence accumulation
- answer synthesis trace

### Phase 5 — Portfolio polish
Goal: make the repo interview-ready.

Includes:
- benchmark suite
- metrics dashboard
- compare mode
- docs and architecture diagrams
- demo scripts
- deployment guide
- screenshots and sample queries

---

## 11. GitHub issues

Below is the issue plan in build order.

### Issue 001 — Bootstrap repository and developer tooling
**Branch:** `feat/001-repo-bootstrap`

#### Goal
Create a clean, reproducible engineering foundation.

#### Tasks
- initialize repo structure
- configure `uv`
- add `ruff`, `mypy`, `pytest`, `pre-commit`
- add `.env.example`
- add Makefile tasks
- configure CI for lint, type check, tests
- create README skeleton

#### Acceptance criteria
- `make lint`, `make test`, and `make typecheck` run locally
- CI runs on pull requests
- repo structure exists
- README includes setup and project vision

#### Depends on
None

---

### Issue 002 — Define domain schema and persistence layer
**Branch:** `feat/002-db-schema`

#### Goal
Create a durable data model for documents, chunks, entities, relationships, queries, and evaluations.

#### Tasks
- define SQLAlchemy models
- add Alembic migrations
- create tables for:
  - documents
  - chunks
  - embeddings metadata
  - entities
  - relationships
  - query runs
  - retrieval results
  - answer evaluations
- wire Postgres config

#### Acceptance criteria
- migrations apply cleanly
- schema supports retrieval and eval storage
- repository layer exposes CRUD helpers

#### Depends on
001

---

### Issue 003 — Build ingestion pipeline
**Branch:** `feat/003-ingestion-pipeline`

#### Goal
Load a small security corpus into the system.

#### Tasks
- create loaders for markdown, HTML, PDF text, JSON
- normalize raw docs
- store documents in database
- add ingestion CLI command
- log ingestion stats

#### Acceptance criteria
- user can ingest a sample corpus from `/data/raw`
- ingestion stores document metadata and normalized text
- ingestion reports counts and failures

#### Depends on
002

---

### Issue 004 — Implement chunking and metadata extraction
**Branch:** `feat/004-chunking-metadata`

#### Goal
Create retrieval-ready chunks with useful metadata.

#### Tasks
- implement chunking strategies:
  - fixed token
  - semantic-ish section-aware
- extract metadata:
  - title
  - source
  - section
  - tags
  - document type
- persist chunk records

#### Acceptance criteria
- chunking is configurable
- chunks include source metadata and offsets
- chunk previews can be inspected from CLI or script

#### Depends on
003

---

### Issue 005 — Add embeddings and vector retrieval
**Branch:** `feat/005-vector-retrieval`

#### Goal
Support similarity retrieval over embedded chunks.

#### Tasks
- plug in embedding model
- persist embeddings to pgvector
- implement vector retriever interface
- return top-k results with scores

#### Acceptance criteria
- embeddings can be generated for all chunks
- vector retrieval endpoint or script works
- retrieval returns chunks with scores and metadata

#### Depends on
004

---

### Issue 006 — Add keyword retrieval and hybrid fusion
**Branch:** `feat/006-hybrid-retrieval`

#### Goal
Improve recall using lexical + semantic retrieval.

#### Tasks
- implement BM25 retriever
- add hybrid fusion strategy
- expose retrieval mode selection
- compare vector-only vs hybrid

#### Acceptance criteria
- keyword retrieval works independently
- hybrid retrieval combines keyword and vector signals
- simple benchmark shows cases where hybrid improves recall

#### Depends on
005

---

### Issue 007 — Add reranking stage
**Branch:** `feat/007-reranker`

#### Goal
Improve precision after first-stage retrieval.

#### Tasks
- implement reranker interface
- add cross-encoder or API reranker
- rerank top-N retrieved chunks
- store pre-rerank and post-rerank order

#### Acceptance criteria
- reranking can be toggled on/off
- reranked results differ meaningfully from base retrieval
- retrieval logs show rank movement

#### Depends on
006

---

### Issue 008 — Build Advanced RAG baseline pipeline
**Branch:** `feat/008-advanced-rag-baseline`

#### Goal
Ship the first end-to-end answer generation pipeline.

#### Tasks
- create answer generator using retrieved context
- add citations and source spans
- build pipeline:
  query -> retrieve -> rerank -> generate -> store run
- add FastAPI endpoint
- add baseline UI flow

#### Acceptance criteria
- user can submit a query and receive a cited answer
- answer includes supporting chunks
- run metadata is stored
- baseline demo works end-to-end

#### Depends on
007

---

### Issue 009 — Create benchmark dataset and evaluation harness
**Branch:** `feat/009-eval-harness`

#### Goal
Measure quality rather than relying on vibes.

#### Tasks
- create benchmark dataset with labeled query types:
  - fact lookup
  - policy guidance
  - relationship reasoning
  - multi-step investigation
  - vague/underspecified
- add evaluation runners
- record latency, cost, answer faithfulness, citation coverage

#### Acceptance criteria
- benchmark dataset exists in repo
- eval command runs against baseline pipeline
- report output is generated as JSON/Markdown

#### Depends on
008

---

### Issue 010 — Add query classification and router v1
**Branch:** `feat/010-router-v1`

#### Goal
Route a query to the best available strategy.

#### Tasks
- implement query classifier with labels:
  - direct-doc-qa
  - relationship-heavy
  - multi-step
  - underspecified
- create router interface
- route initial queries between:
  - advanced rag
  - corrective rag placeholder
  - graph rag placeholder
  - agentic rag placeholder
- store routing explanation

#### Acceptance criteria
- router returns selected strategy and rationale
- UI/API exposes router decision
- benchmark labels can be compared against router decisions

#### Depends on
009

---

### Issue 011 — Build Corrective RAG
**Branch:** `feat/011-corrective-rag`

#### Goal
Recover when retrieval quality is poor.

#### Tasks
- define retrieval confidence heuristics
- add weak-context detection
- add query rewrite strategy
- add retry and fallback retrieval flow
- support abstain response when evidence is insufficient

#### Acceptance criteria
- vague or weak queries trigger corrective flow
- rewritten query is visible in trace
- system can abstain when confidence remains low
- benchmark shows corrective flow improves weak-query performance

#### Depends on
010

---

### Issue 012 — Add retrieval diagnostics and evidence trace UI
**Branch:** `feat/012-diagnostics-ui`

#### Goal
Make system behavior visible and explainable.

#### Tasks
- show retrieved chunks
- show rerank movement
- show confidence score
- show corrected query if applicable
- show selected pipeline and why

#### Acceptance criteria
- UI clearly explains pipeline behavior
- retrieval trace can be inspected for any run
- screenshots can be used in portfolio docs

#### Depends on
011

---

### Issue 013 — Build entity extraction pipeline for GraphRAG
**Branch:** `feat/013-entity-extraction`

#### Goal
Extract structured knowledge from the corpus.

#### Tasks
- identify entities such as:
  - standard
  - control
  - vulnerability
  - weakness
  - cloud service
  - mitigation
- extract relationships
- persist entities and relationships

#### Acceptance criteria
- extracted entities are stored and queryable
- relationship records are created
- extraction pipeline works on sample corpus

#### Depends on
004, 002

---

### Issue 014 — Build graph construction and traversal retrieval
**Branch:** `feat/014-graph-retrieval`

#### Goal
Support multi-hop, relationship-aware retrieval.

#### Tasks
- build graph from extracted entities/edges
- implement traversal-based retrieval
- support query-to-entity linking
- combine graph evidence with document evidence

#### Acceptance criteria
- graph retrieval can answer relationship-heavy queries
- graph traversal path is exposed in logs/UI
- benchmark includes cases where graph mode outperforms baseline

#### Depends on
013

---

### Issue 015 — Build GraphRAG answer pipeline
**Branch:** `feat/015-graph-rag`

#### Goal
Add end-to-end graph-grounded answering.

#### Tasks
- create graph retrieval pipeline
- synthesize answer from graph context + supporting docs
- add citations to graph-derived and document-derived evidence
- integrate into router

#### Acceptance criteria
- relationship-heavy questions route to graph mode
- output references both graph path and source docs
- compare mode shows graph improvement on relevant tasks

#### Depends on
014, 010

---

### Issue 016 — Build Agentic RAG planner
**Branch:** `feat/016-agentic-planner`

#### Goal
Support multi-step research and investigation workflows.

#### Tasks
- define planning schema
- add LangGraph workflow
- decompose complex query into steps
- retrieve per step
- accumulate evidence and synthesize final answer

#### Acceptance criteria
- complex questions trigger multi-step plan
- plan and step outputs are stored
- evidence is gathered across multiple retrieval passes

#### Depends on
010

---

### Issue 017 — Add tool-aware agentic retrieval loop
**Branch:** `feat/017-agentic-loop`

#### Goal
Make agentic mode useful rather than decorative.

#### Tasks
- add retrieval tool abstraction
- allow iterative query refinement
- add stopping conditions
- add answer synthesis from multi-step evidence

#### Acceptance criteria
- agentic mode completes multi-step tasks with visible reasoning trace
- loop stops deterministically
- benchmark includes agentic-specific scenarios

#### Depends on
016

---

### Issue 018 — Integrate all pipelines into unified adaptive system
**Branch:** `feat/018-unified-routing`

#### Goal
Make the project feel like one product, not four separate demos.

#### Tasks
- unify routing into one orchestrator
- add strategy comparison mode
- standardize run schema across pipelines
- standardize output contract

#### Acceptance criteria
- one API accepts a query and returns:
  - selected strategy
  - answer
  - evidence
  - scores
  - trace metadata
- compare mode can run multiple strategies on same query

#### Depends on
015, 017, 011

---

### Issue 019 — Add evaluation dashboard and experiment reports
**Branch:** `feat/019-eval-dashboard`

#### Goal
Show measurable tradeoffs across strategies.

#### Tasks
- add per-strategy metrics:
  - latency
  - token cost
  - faithfulness
  - citation coverage
  - retrieval quality
  - strategy win rate
- generate experiment reports
- surface charts in UI

#### Acceptance criteria
- dashboard shows comparative metrics
- report artifacts can be exported
- README screenshots come from real runs

#### Depends on
018

---

### Issue 020 — Add observability, structured logging, and tracing
**Branch:** `feat/020-observability`

#### Goal
Make the system debuggable and production-minded.

#### Tasks
- add structured logs
- add trace IDs
- integrate Langfuse or OTel hooks
- add pipeline timing breakdowns

#### Acceptance criteria
- each request has an end-to-end trace
- logs show retrieval, rerank, generation, correction, and routing timings
- slow or failing stages are easy to diagnose

#### Depends on
018

---

### Issue 021 — Harden tests and add regression coverage
**Branch:** `feat/021-regression-tests`

#### Goal
Prevent breakage as the system grows.

#### Tasks
- unit tests for each retriever and router
- integration tests for each RAG pipeline
- regression tests for benchmark queries
- golden output or bounded assertions where appropriate

#### Acceptance criteria
- test coverage exists for all major modules
- benchmark regressions are detectable in CI
- core workflows are protected against breaking changes

#### Depends on
018

---

### Issue 022 — Write portfolio-grade docs and architecture assets
**Branch:** `docs/022-portfolio-docs`

#### Goal
Make the repo interview-ready and easy to evaluate.

#### Tasks
- write final README
- add architecture diagram
- add ADR docs
- add benchmark methodology
- add demo walkthrough
- add screenshots/GIFs
- write "why this project matters" section

#### Acceptance criteria
- README is complete and polished
- docs explain when each RAG strategy should be used
- reviewer can reproduce the demo with clear instructions

#### Depends on
019, 020, 021

---

### Issue 023 — Add deployment and demo environment
**Branch:** `feat/023-deployment`

#### Goal
Make the project easy to run and share.

#### Tasks
- Dockerize app
- add docker-compose
- add one-command local startup
- optional cloud deploy docs

#### Acceptance criteria
- local deployment is documented
- app can be run with minimal setup
- portfolio demo environment is reproducible

#### Depends on
022

---

## 12. Suggested labels

Use these GitHub labels:

- `phase:mvp`
- `phase:smart-routing`
- `phase:graph`
- `phase:agentic`
- `phase:polish`
- `type:backend`
- `type:data`
- `type:eval`
- `type:docs`
- `type:ui`
- `priority:p0`
- `priority:p1`
- `priority:p2`

---

## 13. Definition of done

An issue is not done until:

- code is merged
- tests pass
- docs are updated
- sample output or screenshot exists if relevant
- acceptance criteria are checked off
- CI passes

---

## 14. Recommended MVP order

Do not build everything at once.

### Sprint 1
- 001
- 002
- 003
- 004

### Sprint 2
- 005
- 006
- 007
- 008

### Sprint 3
- 009
- 010
- 011
- 012

### Sprint 4
- 013
- 014
- 015

### Sprint 5
- 016
- 017
- 018

### Sprint 6
- 019
- 020
- 021
- 022
- 023

---

## 15. What the MVP demo should show

By the first good demo, the reviewer should be able to:

1. load the UI,
2. ask a security question,
3. see retrieved evidence,
4. get a cited answer,
5. see whether retrieval was corrected,
6. compare at least two strategies,
7. view latency and quality metrics.

That is enough to be impressive before GraphRAG and Agentic RAG are fully mature.

---

## 16. Best benchmark categories

Your benchmark set should include around 10–20 questions per category.

### Categories
- direct factual retrieval
- policy interpretation
- relationship reasoning
- attack-path or dependency reasoning
- vague / underspecified questions
- multi-step investigative questions

### What to score
- faithfulness
- citation relevance
- answer completeness
- retrieval precision proxy
- latency
- cost
- strategy selection accuracy

---

## 17. Resume bullets this project could support

Once completed, this project can credibly support bullets like:

- Built an adaptive Retrieval-Augmented Generation platform that routes queries across Advanced, Graph, Agentic, and Corrective RAG pipelines based on query complexity and retrieval confidence.
- Engineered a hybrid retrieval stack with vector search, keyword retrieval, reranking, and citation-grounded answer generation, improving benchmark answer quality across security knowledge tasks.
- Designed a graph-based retrieval workflow for multi-hop security reasoning, linking standards, weaknesses, vulnerabilities, and mitigations into explainable evidence paths.
- Implemented evaluation and observability for RAG systems, including faithfulness, citation coverage, latency, and per-strategy win-rate reporting.

---

## 18. Naming recommendation

For the public repo, use one of these:

- `sec-rag-lab`
- `adaptive-rag-workbench`
- `poly-rag-router`
- `rag-strategy-lab`

Best choice: **`sec-rag-lab`**

It is simple, memorable, and aligned with your background.

---

## 19. Recommended implementation style with Codex or Claude Code

Use the coding agent issue-by-issue.

For each issue:
- give the issue description
- tell it to create the branch
- require tests
- require README/doc updates
- require CI to pass before finalizing

That keeps the repo controlled and clean.

---

## 20. Best next step

Start with **Issues 001–004 only** and get the repo skeleton, schema, ingestion, and chunking right before touching agentic or graph logic.

Once that is in place, move to retrieval, reranking, and the Advanced RAG baseline.
