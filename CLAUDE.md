# CLAUDE.md — InfoRAG Developer Reference

## Project Overview

InfoRAG is an enterprise-grade multimodal RAG (Retrieval-Augmented Generation) solution built on FastAPI + LightRAG + RAGAnything. It supports multi-knowledgebase management, document processing, knowledge graph queries, and metadata-filtered retrieval.

**Version:** 0.1.0 | **Python:** >=3.10 | **License:** MIT

## Architecture

```
HTTP Request → FastAPI Router → Service Layer → LightRAG/Database
                                     ↓
                              Repository (DB)
```

- **Routers** (`src/inforag/routers/v1/`) — HTTP endpoints, request validation
- **Services** (`src/inforag/services/`) — Business logic
  - `rag_service.py` — Init/config/health wrapper (no document/query/graph logic)
  - `kb_manager.py` — Per-KB RAG instances, document CRUD, metadata, queries, graph
- **Repositories** (`src/inforag/db/repositories/`) — Database access (SQLAlchemy 2.0 async)
- **Models** (`src/inforag/models/`) — Pydantic request/response schemas
- **DB ORM** (`src/inforag/db/models.py`) — SQLAlchemy declarative models

### Dependency Injection

`src/inforag/dependencies.py` — Singleton pattern with module-level globals:
- `init_database()` / `get_database()` — AsyncEngine + session factory
- `init_rag_service()` / `get_rag_service()` — Global RAGService
- `init_kb_manager()` / `get_kb_manager()` — KnowledgebaseManager with DB
- `verify_api_key()` — Optional X-API-KEY header auth

Init order in `main.py` lifespan: Database → RAGService → KBManager

### Database

- SQLAlchemy 2.0 async with `DeclarativeBase`, `Mapped`, `mapped_column`
- SQLite (default, zero-config) or PostgreSQL (production)
- Tables: `knowledgebases`, `batches`, `documents`, `batch_failures`, `metadata_fields`, `document_metadata`
- Schema DDL: `scripts/pg_schema.sql`
- No migrations — direct `create_tables()` from ORM models

### Storage Backends (4 Dimensions)

LightRAG has 4 storage dimensions, all configurable via env vars. Registry: `src/inforag/storage_backends.py` (vector-only compat: `src/inforag/vector_backends.py`).

All 4 are passed to LightRAG via `lightrag_kwargs` in `kb_manager.py` (per-KB initialization). LightRAG reads backend-specific connection env vars (e.g., `NEO4J_URI`, `POSTGRES_USER`) directly from the environment.

**Vector Storage** (`VECTOR_STORAGE`):

| Backend | Class Name | Local? | Native Metadata Filter |
|---------|-----------|--------|----------------------|
| NanoVectorDB (default) | `NanoVectorDBStorage` | Yes | No |
| FAISS | `FaissVectorDBStorage` | Yes | No |
| PostgreSQL/pgvector | `PGVectorStorage` | No | Yes |
| Milvus | `MilvusVectorDBStorage` | No | Yes |
| Qdrant | `QdrantVectorDBStorage` | No | Yes |
| MongoDB Atlas | `MongoVectorDBStorage` | No | Yes |

**Graph Storage** (`GRAPH_STORAGE`):

| Backend | Class Name | Local? | Required Env Vars |
|---------|-----------|--------|-------------------|
| NetworkX (default) | `NetworkXStorage` | Yes | _(none)_ |
| Neo4j | `Neo4JStorage` | No | `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` |
| PostgreSQL | `PGGraphStorage` | No | `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DATABASE` |
| MongoDB | `MongoGraphStorage` | No | `MONGO_URI`, `MONGO_DATABASE` |

**KV Storage** (`KV_STORAGE`):

| Backend | Class Name | Local? | Required Env Vars |
|---------|-----------|--------|-------------------|
| JSON Files (default) | `JsonKVStorage` | Yes | _(none)_ |
| PostgreSQL | `PGKVStorage` | No | `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DATABASE` |
| MongoDB | `MongoKVStorage` | No | `MONGO_URI`, `MONGO_DATABASE` |
| Redis | `RedisKVStorage` | No | `REDIS_URI` |

**Doc Status Storage** (`DOC_STATUS_STORAGE`):

| Backend | Class Name | Local? | Required Env Vars |
|---------|-----------|--------|-------------------|
| JSON File (default) | `JsonDocStatusStorage` | Yes | _(none)_ |
| PostgreSQL | `PGDocStatusStorage` | No | `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DATABASE` |
| MongoDB | `MongoDocStatusStorage` | No | `MONGO_URI`, `MONGO_DATABASE` |
| Redis | `RedisDocStatusStorage` | No | `REDIS_URI` |

**Scaling readiness:** `GET /api/v1/config/storage-backends` returns `scaling_ready: true` when ALL 4 dimensions use remote (non-local) backends. For horizontal scaling, all backends must be remote so that pods don't rely on local filesystem state.

### Per-KB Isolation

Each knowledgebase gets its own:
- `KBInstance` object with isolated RAGAnything instance
- Directory structure: `{kb_storage_dir}/{kb_id}/rag_storage/`, `uploads/`, `parser_output/`
- Lazy initialization via `_ensure_rag_initialized()`

### Document Processing Pipeline

`kb_manager.py` `process_document()` handles all document ingestion with a two-path approach:

**Fast path — Plain text files** (`.txt`, `.md`, `.csv`):
- Reads file directly, inserts via `kb.rag.lightrag.ainsert()`.
- No parser overhead — instant processing.

**Full path — Complex documents** (PDF, images, Office, HTML):
1. HybridParser routes file to the appropriate sub-parser by extension.
2. Parser returns `list[dict]` content blocks (text, tables, equations, images).
3. Content inserted via `kb.rag.insert_content_list()` — bypasses RAGAnything's
   hardcoded parser selection in `parse_document()`.

**Why the bypass:** RAGAnything's `process_document_complete()` internally creates
its own `DoclingParser()` or `MineruParser()` based on `config.parser` string,
ignoring any `doc_parser` attribute override. Our approach parses externally
with HybridParser, then feeds pre-parsed content directly into RAGAnything's
multimodal chunking + insertion pipeline.

### Document Parsing — Three-Tier Architecture

InfoRAG uses a three-tier parser system controlled by the `PARSER` env var. `HybridParser` in `src/inforag/parser/hybrid_parser.py` orchestrates all three tiers.

**Parser Modes (`PARSER` env var):**

| Value | Behavior |
|-------|----------|
| `auto` (default) | Try advanced parser first; fall back to simple if available; fail with install hint |
| `simple` | Always use SimpleParser for PDF/Office (fast, lightweight, text-only) |
| `advanced` | Always use PaddleOCR+Docling (fails if not installed) |
| `hybrid` | Backward-compat alias → treated as `advanced` |

**Three Install Tiers:**

```
pip install -e .                    → text files only (.txt, .md, .csv)
pip install -e ".[simple]"          → + PDF/DOCX/PPTX/XLSX text extraction (~2MB libs)
pip install -e ".[paddle,docling]"  → + OCR, layout analysis, tables, formulas (~1GB+)
```

**Routing logic (advanced mode):**

| File Types | Parser | Engine |
|------------|--------|--------|
| `.txt`, `.md`, `.csv` | Direct text insert | No parser needed (fast path) |
| `.pdf` | PPStructureV3Parser | PaddleOCR PP-StructureV3 |
| Images (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`) | PPStructureV3Parser | PaddleOCR PP-StructureV3 |
| Office (`.doc`, `.docx`, `.ppt`, `.pptx`, `.xls`, `.xlsx`) | DoclingParser | Docling |
| HTML (`.html`, `.htm`, `.xhtml`) | DoclingParser | Docling |

**Routing logic (simple mode):**

| File Types | Parser | Library |
|------------|--------|---------|
| `.pdf` | SimpleParser | pdfplumber (text + tables as markdown) or pypdf fallback (text-only) |
| `.docx` | SimpleParser | python-docx |
| `.pptx` | SimpleParser | python-pptx |
| `.xlsx` | SimpleParser | openpyxl |
| Images, `.doc`, `.html` | _(not supported)_ | Raises `ParserNotAvailableError` with install hint |

**Auto mode fallback:** For `.pdf`, `.docx`, `.pptx`, `.xlsx` — tries advanced first, falls back to simple if advanced parser not installed. Images, legacy binary formats (`.doc`, `.ppt`, `.xls`), and HTML have no simple fallback and require the advanced parser.

**Key classes:**
- `HybridParser(Parser)` — Main entry point. Extends RAGAnything's `Parser` base class. Constructor takes `mode` param (`auto`/`simple`/`advanced`). Lazy-initializes sub-parsers on first use via guarded imports.
- `SimpleParser(Parser)` — Lightweight text/table extraction using pdfplumber (PDF text + tables as markdown), pypdf (PDF text-only fallback), python-docx, python-pptx, openpyxl. Guarded imports — each library optional. Returns same `list[dict]` format as advanced parsers. PDF tables are converted to markdown format. Table regions are excluded from text extraction to avoid duplication.
- `PPStructureV3Parser(Parser)` — Wraps PaddleOCR's `paddlex.create_pipeline("PP-StructureV3")`. Provides layout detection (20 categories), table recognition (SLANeXt), formula recognition (PP-FormulaNet), chart-to-table (PP-Chart2Table), reading order recovery, and markdown/JSON output. Handles PP-StructureV3 V2 result format (`parsing_res_list` with `block_label`/`block_content` fields).
- `DoclingParser` — From `raganything.parser`. Handles Office docs and HTML natively.

**Initialization:** All sub-parsers use guarded imports (try/except at module level storing class or None) and lazy init (`@property` with backing fields). Unavailable parsers raise `ParserNotAvailableError` with install hints. Pipelines are heavy — initialized once on first parse call, then reused.

**Config:** `PARSER=auto` in `.env` (default). Status endpoint: `GET /api/v1/config/parsers`. Install tiers shown above. `check_installation()` varies by mode: `auto` returns True if any parser available, `simple` checks simple libs, `advanced` checks PaddleOCR/Docling.

**PaddlePaddle version:** On Windows CPU, use PaddlePaddle 3.1.0 (3.0.0 missing `fused_rms_norm_ext`, 3.3.0 has OneDNN/PIR incompatibility).

**Output format:** All parsers return `list[dict]` — each dict has `type` (`text`/`table`/`equation`/`image`), content fields, and `page_idx`. This feeds into RAGAnything's multimodal chunking pipeline.

## Key Patterns

### ID Generation (UUID-based, multi-pod safe)
- KB: `kb-{uuid4_hex[:12]}`
- Document: `doc-{uuid4_hex[:12]}`
- Batch: `batch-{uuid4_hex[:12]}`
- Metadata field: `mf-{uuid4_hex[:12]}`

Uses `uuid.uuid4()` for globally unique IDs — no per-process counter, safe across multiple pods.

### Distributed Document Lock
`document_repo.claim_for_processing(doc_id, expected_status)` — Atomic SQL UPDATE that sets status to `"processing"` only if current status matches `expected_status`. Returns row count (0 = already claimed by another pod). Used in `kb_manager.process_document()` to prevent duplicate processing across pods.

### Error Handling
`src/inforag/exceptions.py` — All inherit from `InfoRAGError(code, message, status_code)`:
- `KnowledgebaseNotFoundError` (404), `KnowledgebaseAlreadyExistsError` (409)
- `DocumentNotFoundError` (404), `DocumentAlreadyProcessingError` (409)
- `BatchNotFoundError` (404), `UnsupportedFileTypeError` (400)
- `MetadataFieldNotFoundError` (404), `MetadataFieldAlreadyExistsError` (409)
- `AuthenticationError` (401), `RAGNotInitializedError` (503), `ParserNotAvailableError` (503)

### Query Flow (KB-scoped)
1. Router receives `QueryRequest` (with optional `metadata_filters`)
2. If metadata_filters → `filter_documents_by_metadata()` → get allowed doc IDs
3. If no matches → return "No documents match" immediately
4. Inject doc ID constraint into system prompt
5. Call `kb.rag.lightrag.aquery(query_text, param=QueryParam(...))`
6. Wrap result in `{"response": ..., "filter_metadata": ...}`

### Metadata System
- Fields defined per KB: `metadata_fields` table (string/number/date types)
- Values per document: `document_metadata` table (value_text/value_number/value_date)
- Filtering: AND-based intersection, operators: eq, ne, gt, lt, gte, lte, contains
- Repository: `src/inforag/db/repositories/metadata_repo.py`

## API Endpoints (44 total)

All under `/api/v1` prefix. KB is the foundational construct — all document, query, and graph operations are KB-scoped. No global document/query/graph endpoints exist.

### Health & Config (6)
- `GET /health` — Liveness check
- `GET /health/ready` — Readiness probe (503 if not ready)
- `GET /config` — System configuration (no secrets)
- `GET /config/parsers` — Parser installation & routing
- `GET /config/vector-backends` — Vector DB backend list
- `GET /config/storage-backends` — All 4 storage dimensions + scaling readiness

### Knowledgebase CRUD (6)
- `POST /knowledgebases` — Create (201)
- `GET /knowledgebases` — List (paginated)
- `GET /knowledgebases/{id}` — Detail
- `PATCH /knowledgebases/{id}` — Update name/description
- `DELETE /knowledgebases/{id}` — Delete (cascades)
- `GET /knowledgebases/{id}/stats` — Statistics

### KB Metadata Fields (4)
- `POST /knowledgebases/{id}/metadata` — Create field (201)
- `GET /knowledgebases/{id}/metadata` — List fields
- `PATCH /knowledgebases/{id}/metadata/{field_id}` — Rename
- `DELETE /knowledgebases/{id}/metadata/{field_id}` — Delete (cascades values)

### KB Documents (12)
- `POST /knowledgebases/{id}/documents` — Upload
- `GET /knowledgebases/{id}/documents` — List (filter, sort, search, paginate)
- `POST /knowledgebases/{id}/documents/metadata` — Batch set metadata
- `POST /knowledgebases/{id}/documents/bulk` — Bulk enable/disable/delete
- `GET /knowledgebases/{id}/documents/{doc_id}` — Detail
- `PATCH /knowledgebases/{id}/documents/{doc_id}` — Update
- `GET /knowledgebases/{id}/documents/{doc_id}/metadata` — Get metadata
- `PUT /knowledgebases/{id}/documents/{doc_id}/metadata` — Set metadata
- `POST /knowledgebases/{id}/documents/{doc_id}/process` — Process (202)
- `POST /knowledgebases/{id}/documents/{doc_id}/retry` — Retry failed (202)
- `DELETE /knowledgebases/{id}/documents/{doc_id}` — Delete
- `POST /knowledgebases/{id}/documents/text` — Insert text

### KB Queries (5)
- `POST /knowledgebases/{id}/query` — Query (supports metadata_filters)
- `POST /knowledgebases/{id}/query/stream` — Streaming
- `POST /knowledgebases/{id}/query/context` — Context only
- `POST /knowledgebases/{id}/query/multimodal` — Multimodal
- `POST /knowledgebases/{id}/query/vlm` — VLM-enhanced

### KB Knowledge Graph (7)
- `GET /knowledgebases/{id}/graph/stats` — Node/edge counts, entity types
- `GET /knowledgebases/{id}/graph` — Full graph (max_nodes limit)
- `GET /knowledgebases/{id}/graph/labels` — Entity type labels
- `GET /knowledgebases/{id}/graph/labels/popular` — Top N labels
- `GET /knowledgebases/{id}/graph/subgraph` — Neighborhood subgraph
- `GET /knowledgebases/{id}/graph/entities/{name}` — Entity detail
- `GET /knowledgebases/{id}/graph/entities/{name}/exists` — Existence check

### Batch Operations (4)
- `POST /knowledgebases/{id}/batches` — Batch upload (201)
- `GET /knowledgebases/{id}/batches` — List batches
- `GET /knowledgebases/{id}/batches/{batch_id}` — Batch status
- `POST /knowledgebases/{id}/batches/{batch_id}/process` — Process batch

### Multi-KB Query (1)
- `POST /knowledgebases/query` — Fan-out + LLM merge

### Images (1)
- `GET /images/{document_id}/{filename}` — Serve parsed images

## Testing

350+ tests total. Run: `python -m pytest tests/ -v`

### Unit Tests (~324 tests, 16 files)

Key fixtures in `tests/conftest.py`:
- `MockRAGService` — Mocks LightRAG, graph, doc_status (used by health, images, auth)
- `MockKBManager` — Real KB logic, mocked RAG backend (used by most endpoint tests)
- `client` / `auth_client` — TestClient with mocked RAG, no/with auth
- `kb_client` — TestClient with MockKBManager (in-memory, no DB)
- `test_settings` — Settings pointing to tmp dirs

KB tests in `tests/test_knowledgebases.py`:
- `db_kb_client` — TestClient with real SQLite DB (for metadata tests)
- `created_kb` — Pre-created KB for tests that need one

### Integration Tests (26 tests, `tests/integration/`)

Real RAG + DB instances with mocked LLM/embedding. Session-scoped event loop
(required because LightRAG's global singleton lock managers bind to the first loop).

- `test_rag_initialization.py` — RAG init, parser bypass, LightRAG kwargs
- `test_kb_lifecycle.py` — KB CRUD, insert text, query modes, delete
- `test_metadata_query.py` — Metadata-filtered queries
- `test_db_integration.py` — DB persistence, document CRUD, batch upload, distributed locking

Run integration only: `python -m pytest tests/integration/ -v`
Skip integration: `python -m pytest tests/ -m "not integration" -v`

### E2E Test (`scripts/e2e_test.py`)

40-test suite that hits the live server. Covers all API groups: health, KB CRUD,
metadata fields, document upload/management, batch upload, bulk actions,
document processing (HybridParser + RAG insertion), KB knowledge graph, and cleanup.
All document/query/graph tests are KB-scoped (no global endpoints).

Run: `python scripts/e2e_test.py` (requires server on localhost:8000)

## File Layout

```
src/inforag/
  __init__.py              # __version__ = "0.1.0"
  main.py                  # create_app(), lifespan, run()
  config.py                # Settings(BaseSettings) with .env
  dependencies.py          # DI singletons
  exceptions.py            # Custom exceptions + handlers
  vector_backends.py       # Vector DB registry (backward compat)
  storage_backends.py      # All 4 storage dimension registries
  db/
    engine.py              # Database class (connect, create_tables)
    models.py              # ORM: KnowledgebaseRow, DocumentRow, BatchRow, etc.
    repositories/
      base.py              # BaseRepository(session)
      knowledgebase_repo.py
      document_repo.py
      batch_repo.py
      metadata_repo.py
  models/                  # Pydantic schemas
    common.py, knowledgebases.py, documents.py, queries.py,
    multi_query.py, batch.py, graph.py, metadata.py, health.py, responses.py
  routers/v1/
    __init__.py            # Assembles all sub-routers
    health.py, knowledgebases.py, kb_graph.py,
    batch.py, multi_query.py, images.py
  services/
    rag_service.py         # Init/config/health wrapper (thin)
    kb_manager.py          # KBInstance + KnowledgebaseManager (all business logic)
  parser/
    __init__.py            # Exports HybridParser, SimpleParser
    hybrid_parser.py       # Routes by file type + mode (auto/simple/advanced)
    simple_parser.py       # Lightweight text extraction (pypdf, docx, pptx, xlsx)
    ppstructure_parser.py  # PaddleOCR PP-StructureV3
  middleware/
    request_id.py          # X-Request-ID header

tests/
  conftest.py              # MockRAGService, MockKBManager fixtures
  test_*.py                # 16 unit test files (~324 tests)
  integration/
    conftest.py            # Session-scoped event loop, mock LLM/embed
    test_rag_initialization.py
    test_kb_lifecycle.py
    test_metadata_query.py
    test_db_integration.py

scripts/
  e2e_test.py              # 40-test E2E suite against live server
  pg_schema.sql            # PostgreSQL DDL
```
