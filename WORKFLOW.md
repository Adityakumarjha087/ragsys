# How ragsys works

ragsys answers questions over a PDF corpus (SEBI circulars by default) with hybrid retrieval and
cited, validated answers. It has two halves:

1. **Ingestion (offline job)**: parse PDFs, chunk them, embed (dense + BM25 sparse) and write a new
   versioned Qdrant collection, then atomically point the serving alias at it (blue/green).
2. **Serving**: a FastAPI service (and the same code behind the CLI and the evaluation harness)
   that retrieves, decides whether the evidence is strong enough to answer, generates an answer
   with numbered citations, checks every citation against the passages actually shown to the
   model, and caches the result.

All behaviour (parser, chunker, which retrieval stages run, thresholds, models, cache) comes from
YAML configs in `configs/`; secrets and endpoints come from environment variables.

## Request / data flow

```mermaid
flowchart TB
    subgraph Ingest[Ingestion · ragsys ingest]
        PDF[PDFs in data/raw] --> PARSE[Docling parser<br/>PyMuPDF fallback]
        PARSE --> DOC[Document<br/>canonical text + element spans<br/>cached in data/parsed]
        DOC --> CHUNK[Chunker<br/>fixed · recursive · structural]
        CHUNK --> EMB[Dense: bge-base via fastembed<br/>Sparse: BM25 encoder]
        EMB --> COLL[(Qdrant collection<br/>alias__version)]
        COLL --> SWAP[Atomic alias swap]
    end
    subgraph Serve[Query · POST /v1/query or /v1/query/stream]
        Q[Query] --> CACHE{Cache hit?<br/>query + config fingerprint + index version}
        CACHE -- yes --> OUT[Answer]
        CACHE -- no --> DENSE[Dense top-k]
        CACHE -- no --> SPARSE[Sparse top-k]
        DENSE --> RRF[Reciprocal Rank Fusion]
        SPARSE --> RRF
        RRF --> RERANK[Cross-encoder rerank]
        RERANK --> GATE{Abstention gate<br/>relevance signals}
        GATE -- too weak --> IDK[I don't know]
        GATE -- ok --> LLM[LLM: Anthropic or offline extractive<br/>streamed tokens]
        LLM --> CITE[Validate n citation markers<br/>against the context]
        CITE --> STORE[Cache store · cost · log · trace]
        STORE --> OUT
        IDK --> OUT
    end
    SWAP -. alias .-> DENSE
    SWAP -. alias .-> SPARSE
```

## Main components

| Path | Responsibility |
|---|---|
| `config.py` | `Settings` (environment) and `PipelineConfig` (YAML, composable via `extends:`); a config fingerprint used in cache keys and eval reports. |
| `factory.py` | Composition root: turns config into concrete objects (Qdrant client and store, embedder, reranker, LLM, cache, tracer, `RAGService`). Tests pass fakes here. |
| `ingestion/` | Parsers (Docling, PyMuPDF, a shared builder producing exact character spans), chunkers (`fixed`, `recursive`, `structural`) and the ingest pipeline. |
| `indexing/` | BM25 tokenizer and sparse encoder (`bm25.py`); Qdrant collection management, metadata and the blue/green alias swap (`qdrant_store.py`). |
| `embeddings/` | fastembed ONNX embedder and an offline hashing embedder for tests. |
| `retrieval/` | Dense and sparse retrievers, RRF fusion, rerankers (fastembed cross-encoder or lexical), and `pipeline.py`, which runs only the enabled stages and keeps each stage's hits for evaluation. |
| `generation/` | Prompts, the `AnswerGenerator`, abstention policy, citation parsing/validation, and LLM clients (Anthropic, offline extractive, disk cache for eval). |
| `service.py` | Request orchestration: cache → retrieval (in a worker thread) → abstention → streamed generation → citation validation → cost → cache store → log + trace. Emits typed events. |
| `cache.py` | Exact-match answer cache: none, in-memory LRU, or Redis. Cache errors degrade to a miss. |
| `api/` | FastAPI app: `POST /v1/query` (JSON), `POST /v1/query/stream` (SSE: `sources`, `token`*, `done` or `error`), `GET /healthz`, `GET /readyz`; request-id middleware. |
| `evaluation/` | Test-set generation and human review, retrieval metrics (recall@k, MRR, per-stage recall), answer metrics (RAGAS or lexical judge), the experiment runner and Markdown/CSV/JSON reports. |
| `observability/` | structlog JSON logging, Langfuse tracing (no-op without keys), token cost accounting. |
| `devtools/` | Synthetic sample PDFs (`ragsys sample-data`) and a polite, resumable SEBI downloader (`ragsys fetch-sebi`). |
| `cli.py` | `ragsys ingest`, `query`, `testset`, `eval`, `serve`, `sample-data`, `fetch-sebi`. |

## Data model and storage

- **Qdrant**: one collection per ingest version (`<alias>__<version>`), each point a chunk with a
  named dense vector, a BM25 sparse vector and a payload (chunk id, document id/title, pages,
  section path, character span, source path/URL, date). The serving code reads through the alias.
  `QDRANT_URL` can be `:memory:`, a local path (embedded mode) or a server URL.
- **Files** (git-ignored `data/`): raw PDFs, cached parses (`data/parsed`), test sets
  (`data/testsets/*.jsonl`, gold answers as character spans so one test set scores every chunker),
  and the LLM disk cache used by evaluation. Eval reports go to `eval/results/<timestamp>/`.
- **Redis** (optional): cached answers as JSON with a TTL.

## External services

- **Anthropic API**: answer generation, test-set generation and the RAGAS judge
  (`configs/base.yaml`). `configs/local.yaml` replaces all three with offline components.
- **Qdrant**: vector store (embedded or server).
- **Redis**: shared response cache (Docker config).
- **Langfuse** (optional): traces.
- **Hugging Face** (model downloads by fastembed / Docling) and **sebi.gov.in** (corpus download).

## Local setup

```bash
uv sync --all-extras          # includes docling (ingest) and ragas (eval)
cp .env.example .env          # defaults: Qdrant on disk, configs/local.yaml (offline)
uv run ragsys sample-data     # synthetic sample PDFs + test items
uv run ragsys ingest --strategy all
uv run ragsys query "How long must intermediaries preserve KYC records?"
uv run ragsys serve           # http://localhost:8000/docs
```

With Docker: `docker compose up -d` starts Qdrant, Redis and the API (`configs/docker.yaml`);
`docker compose --profile jobs run --rm ingest` builds the index from `./data/raw`.

## Tests

```bash
uv run pytest -m "not slow"   # hermetic: no network, keys or model downloads
uv run pytest -m slow         # real ONNX embedder, both rerankers, Docling (downloads models)
uv run ruff check src tests && uv run ruff format --check src tests && uv run mypy
```

Two RAGAS tests need the optional `eval` extra (`uv sync --all-extras` or `--extra eval`).
CI (`.github/workflows/ci.yml`) runs lint, mypy and the fast suite, then builds the Docker image.

## Deployment

Not deployed publicly: it needs an LLM API key, a Qdrant instance and an ingested corpus. The
intended deployment is the Docker image (`Dockerfile`, slim, without Docling) with Qdrant and
Redis as in `docker-compose.yml`, `RAG_CONFIG=configs/docker.yaml`, readiness on `/readyz`, and
ingestion run as a separate job that swaps the alias when the new index is complete.
`scripts/smoke_test.sh` checks a running API end to end.

## Environment variables

Names only (see `.env.example`): `ANTHROPIC_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`,
`REDIS_URL`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`, `RAG_CONFIG`,
`LOG_LEVEL`, `LOG_JSON`. Docker Compose also reads `DOCKER_RAG_CONFIG`.
