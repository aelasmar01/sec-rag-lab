# SecRAG Lab

Adaptive retrieval-augmented generation (RAG) platform for security engineering knowledge.

## Vision

SecRAG Lab routes each query to the most appropriate retrieval strategy and makes the tradeoffs observable:

- advanced retrieval pipeline (hybrid + rerank + cited generation)
- corrective retrieval for weak context
- graph-driven retrieval for relationship-heavy questions
- agentic retrieval for multi-step investigations

This repository currently implements the foundation cycle (Issues 001-009): repository bootstrap, schema, ingestion, chunking, vector retrieval, hybrid retrieval, reranking, Advanced RAG baseline, and an evaluation harness.

## Tech stack

- Python 3.11
- uv
- FastAPI
- Streamlit (baseline query flow)
- SQLAlchemy + Alembic
- Postgres + pgvector
- pytest, ruff, mypy, pre-commit

## Quick start (Windows + Docker)

1. Create and sync environment:

```powershell
uv sync --all-groups
```

2. Copy env file:

```powershell
Copy-Item .env.example .env
```

3. Start Postgres:

```powershell
docker compose up -d db
```

4. Run migrations:

```powershell
uv run alembic upgrade head
```

5. Ingest sample data:

```powershell
uv run secrag ingest --input-path data/raw
```

Optional filters and dry run:

```powershell
uv run secrag ingest --input-path data/raw --format md --format json --dry-run --log-format plain
```

6. Chunk ingested documents:

```powershell
uv run secrag chunk-documents --strategy section-aware
```

7. Preview chunks:

```powershell
uv run secrag preview-chunks --source data/raw/nist_access_review.md --limit 5
```

8. Generate chunk embeddings (local deterministic provider):

```powershell
uv run secrag embed-chunks --provider hash --dimensions 3072
```

9. Run vector search:

```powershell
uv run secrag vector-retrieve --provider hash --dimensions 3072 --query "privileged access review frequency" --top-k 3
```

10. Run retrieval by mode:

```powershell
uv run secrag retrieve --mode keyword --query "audit logging guidance" --top-k 3
uv run secrag retrieve --mode hybrid --provider hash --dimensions 3072 --query "privileged access review frequency" --top-k 3
```

11. Run retrieval with optional reranking (second-stage precision pass):

```powershell
uv run secrag retrieve --mode vector --provider hash --dimensions 3072 --query "privileged access review quarterly evidence collect" --top-k 8 --no-rerank
uv run secrag retrieve --mode vector --provider hash --dimensions 3072 --query "privileged access review quarterly evidence collect" --top-k 8 --rerank --reranker-provider token-overlap --rerank-top-n 8
```

12. Compare vector vs hybrid recall on benchmark cases:

```powershell
uv run secrag benchmark-retrieval --provider hash --dimensions 3072 --top-k 1
```

13. Run end-to-end baseline answer generation (retrieve -> rerank -> generate -> persist):

```powershell
uv run secrag answer-query --provider hash --dimensions 3072 --mode hybrid --query "What does NIST recommend for privileged access review frequency?" --top-k 4 --rerank --rerank-top-n 4 --answer-provider template
```

14. Run API and query endpoint:

```powershell
uv run uvicorn apps.api.main:app --reload
```

Then POST to `/query`:

```powershell
curl -X POST http://127.0.0.1:8000/query ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"What does NIST recommend for privileged access review frequency?\",\"mode\":\"hybrid\",\"top_k\":4,\"rerank\":true,\"embedding_provider\":\"hash\",\"embedding_dimensions\":3072,\"answer_generator_provider\":\"template\"}"
```

15. Launch Streamlit baseline UI:

```powershell
uv run streamlit run apps/ui/streamlit_app.py
```

16. Run answer benchmark/eval harness and export JSON + Markdown reports:

```powershell
uv run secrag benchmark-answers --provider hash --dimensions 3072 --mode hybrid --top-k 4 --rerank --rerank-top-n 4 --answer-provider template --dataset data/benchmark/advanced_rag_eval_cases.json --output-dir docs/experiments
```

## Development commands

- lint: `uv run ruff check .`
- format check: `uv run ruff format --check .`
- type check: `uv run mypy src apps tests`
- tests: `uv run pytest`

Optional GNU Make wrappers are available for Linux/macOS users.

## Repository structure

```text
apps/
  api/
  ui/
src/
  core/
  ingestion/
  db/
  ...
data/
  raw/
tests/
docs/
```

## Sample corpus

`data/raw` includes reproducible starter files across mixed formats:

- `nist_access_review.md`
- `owasp_xss_guidance.html`
- `cwe_79.json`
- `cwe_79_brief.pdf`

## Roadmap (condensed)

- Issue 001: bootstrap repo and tooling
- Issue 002: schema + persistence
- Issue 003: ingestion pipeline
- Issue 004: chunking + metadata
- Issue 005+: retrieval, reranking, answer generation, router, graph and agentic pipelines

## Acceptance checklist (Issues 001-009)

- [x] uv-based lint/type/test commands are defined
- [x] CI checks run on pull requests
- [x] schema + migrations are included
- [x] ingestion supports md/html/json/pdf with structured reporting
- [x] fixed-token and section-aware chunking implemented
- [x] Streamlit scaffold added
- [x] chunk embeddings persisted in pgvector table
- [x] vector retrieval CLI returns scored evidence
- [x] keyword retrieval works independently (BM25)
- [x] hybrid retrieval supports vector + keyword fusion with mode selection
- [x] benchmark command compares vector-only vs hybrid recall
- [x] reranking is toggleable and applied as a second-stage retrieval step
- [x] rerank movement (pre/post rank) is persisted in `retrieval_results`
- [x] Advanced RAG baseline pipeline runs end-to-end (retrieve, rerank, generate, store run)
- [x] FastAPI `/query` endpoint returns cited answers with retrieval evidence
- [x] Streamlit baseline query flow renders answer, citations, and retrieval trace
- [x] benchmark dataset includes labeled query categories for answer evaluation
- [x] benchmark runner records latency, citation coverage, faithfulness proxy, and completeness proxy
- [x] benchmark reports can be exported as JSON and Markdown artifacts
