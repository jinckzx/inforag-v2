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
  - `rag_service.py` — Global RAG singleton (wraps RAGAnything/LightRAG)
  - `kb_manager.py` — Per-KB RAG instances, document CRUD, metadata, queries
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

### Vector DB Backends

Configurable via `VECTOR_STORAGE` env var. Registry: `src/inforag/vector_backends.py`

| Backend | Class Name | Native Metadata Filter |
|---------|-----------|----------------------|
| NanoVectorDB (default) | `NanoVectorDBStorage` | No |
| FAISS | `FaissVectorDBStorage` | No |
| PostgreSQL/pgvector | `PGVectorStorage` | Yes |
| Milvus | `MilvusVectorDBStorage` | Yes |
| Qdrant | `QdrantVectorDBStorage` | Yes |
| MongoDB Atlas | `MongoVectorDBStorage` | Yes |

Passed to LightRAG via `lightrag_kwargs={"vector_storage": settings.vector_storage}` in both `rag_service.py` and `kb_manager.py`.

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

### Document Parsing — HybridParser

`src/inforag/parser/hybrid_parser.py` — Routes files to the best parser by extension.

**Routing logic:**

| File Types | Processing | Engine |
|------------|-----------|--------|
| `.txt`, `.md`, `.csv` | Direct text insert | No parser needed (fast path) |
| `.pdf` | PPStructureV3Parser | PaddleOCR PP-StructureV3 |
| Images (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`) | PPStructureV3Parser | PaddleOCR PP-StructureV3 |
| Office (`.doc`, `.docx`, `.ppt`, `.pptx`, `.xls`, `.xlsx`) | DoclingParser | Docling |
| HTML (`.html`, `.htm`, `.xhtml`) | DoclingParser | Docling |

**Key classes:**
- `HybridParser(Parser)` — Main entry point. Extends RAGAnything's `Parser` base class. Lazy-initializes both sub-parsers on first use.
- `PPStructureV3Parser(Parser)` — Wraps PaddleOCR's `paddlex.create_pipeline("PP-StructureV3")`. Provides layout detection (20 categories), table recognition (SLANeXt), formula recognition (PP-FormulaNet), chart-to-table (PP-Chart2Table), reading order recovery, and markdown/JSON output. Handles PP-StructureV3 V2 result format (`parsing_res_list` with `block_label`/`block_content` fields).
- `DoclingParser` — From `raganything.parser`. Handles Office docs and HTML natively.

**Initialization:** Both sub-parsers use lazy init (`@property` with `_paddle`/`_docling` backing fields). Pipelines are heavy — initialized once on first parse call, then reused.

**Config:** `PARSER=hybrid` in `.env`. Status endpoint: `GET /api/v1/config/parsers`. Install: `pip install -e ".[paddle]"` for PaddleOCR, `pip install -e ".[docling]"` for Docling. Either or both can be installed — `check_installation()` returns True if at least one is available.

**PaddlePaddle version:** On Windows CPU, use PaddlePaddle 3.1.0 (3.0.0 missing `fused_rms_norm_ext`, 3.3.0 has OneDNN/PIR incompatibility).

**Output format:** All parsers return `list[dict]` — each dict has `type` (`text`/`table`/`equation`/`image`), content fields, and `page_idx`. This feeds into RAGAnything's multimodal chunking pipeline.

## Key Patterns

### ID Generation
- KB: `kb-{sha256[:12]}` from `"kb:{name}:{timestamp}:{counter}"`
- Document: `doc-{sha256[:12]}`
- Batch: `batch-{sha256[:12]}`
- Metadata field: `mf-{sha256[:12]}`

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

## API Endpoints (54 total)

All under `/api/v1` prefix.

### Health & Config (5)
- `GET /health` — Liveness check
- `GET /health/ready` — Readiness probe (503 if not ready)
- `GET /config` — System configuration (no secrets)
- `GET /config/parsers` — Parser installation & routing
- `GET /config/vector-backends` — Vector DB backend list

### Global Documents (8)
- `POST /documents` — Upload file
- `GET /documents` — List (paginated, filtered)
- `GET /documents/{id}` — Detail
- `POST /documents/{id}/process` — Start processing (202)
- `GET /documents/{id}/status` — Processing status
- `POST /documents/{id}/retry` — Retry failed
- `DELETE /documents/{id}` — Delete
- `POST /documents/text` — Insert raw text

### Global Queries (5)
- `POST /query` — Standard RAG query
- `POST /query/stream` — NDJSON streaming
- `POST /query/context` — Context only (no LLM)
- `POST /query/multimodal` — With images/tables/equations
- `POST /query/vlm` — VLM-enhanced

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

### KB Documents (11)
- `POST /knowledgebases/{id}/documents` — Upload
- `GET /knowledgebases/{id}/documents` — List (filter, sort, search, paginate)
- `POST /knowledgebases/{id}/documents/metadata` — Batch set metadata
- `POST /knowledgebases/{id}/documents/bulk` — Bulk enable/disable/delete
- `GET /knowledgebases/{id}/documents/{doc_id}` — Detail
- `PATCH /knowledgebases/{id}/documents/{doc_id}` — Update
- `GET /knowledgebases/{id}/documents/{doc_id}/metadata` — Get metadata
- `PUT /knowledgebases/{id}/documents/{doc_id}/metadata` — Set metadata
- `POST /knowledgebases/{id}/documents/{doc_id}/process` — Process
- `DELETE /knowledgebases/{id}/documents/{doc_id}` — Delete
- `POST /knowledgebases/{id}/documents/text` — Insert text

### KB Queries (4)
- `POST /knowledgebases/{id}/query` — Query (supports metadata_filters)
- `POST /knowledgebases/{id}/query/stream` — Streaming
- `POST /knowledgebases/{id}/query/context` — Context only
- `POST /knowledgebases/{id}/query/multimodal` — Multimodal

### Batch Operations (4)
- `POST /knowledgebases/{id}/batches` — Batch upload (201)
- `GET /knowledgebases/{id}/batches` — List batches
- `GET /knowledgebases/{id}/batches/{batch_id}` — Batch status
- `POST /knowledgebases/{id}/batches/{batch_id}/process` — Process batch

### Multi-KB Query (1)
- `POST /knowledgebases/query` — Fan-out + LLM merge

### Knowledge Graph (7)
- `GET /graph/stats` — Node/edge counts
- `GET /graph` — Full graph (max_nodes limit)
- `GET /graph/labels` — Entity type labels
- `GET /graph/labels/popular` — Top N labels
- `GET /graph/subgraph` — Neighborhood subgraph
- `GET /graph/entities/{name}` — Entity detail
- `GET /graph/entities/{name}/exists` — Existence check

### Images (1)
- `GET /images/{document_id}/{filename}` — Serve parsed images

## Testing

332 tests total. Run: `python -m pytest tests/ -v`

### Unit Tests (309 tests, 15 files)

Key fixtures in `tests/conftest.py`:
- `MockRAGService` — Mocks LightRAG, graph, doc_status
- `client` / `auth_client` — TestClient with mocked RAG, no/with auth
- `test_settings` — Settings pointing to tmp dirs

KB tests in `tests/test_knowledgebases.py`:
- `MockKBManager` — Real KB logic, mocked RAG backend
- `kb_client` — TestClient with MockKBManager (in-memory, no DB)
- `db_kb_client` — TestClient with real SQLite DB (for metadata tests)

### Integration Tests (23 tests, `tests/integration/`)

Real RAG + DB instances with mocked LLM/embedding. Session-scoped event loop
(required because LightRAG's global singleton lock managers bind to the first loop).

- `test_rag_initialization.py` — RAG init, parser bypass, LightRAG kwargs
- `test_kb_lifecycle.py` — KB CRUD, insert text, query modes, delete
- `test_metadata_query.py` — Metadata-filtered queries
- `test_db_integration.py` — DB persistence, document CRUD, batch upload

Run integration only: `python -m pytest tests/integration/ -v`
Skip integration: `python -m pytest tests/ -m "not integration" -v`

### E2E Test (`scripts/e2e_test.py`)

40-test suite that hits the live server. Covers all API groups: health, KB CRUD,
metadata fields, document upload/management, batch upload, bulk actions,
document processing (HybridParser + RAG insertion), knowledge graph, and cleanup.

Run: `python scripts/e2e_test.py` (requires server on localhost:8000)

## File Layout

```
src/inforag/
  __init__.py              # __version__ = "0.1.0"
  main.py                  # create_app(), lifespan, run()
  config.py                # Settings(BaseSettings) with .env
  dependencies.py          # DI singletons
  exceptions.py            # Custom exceptions + handlers
  vector_backends.py       # Vector DB registry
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
    health.py, documents.py, queries.py, knowledgebases.py,
    batch.py, multi_query.py, graph.py, images.py
  services/
    rag_service.py         # Global RAGService singleton
    kb_manager.py          # KBInstance + KnowledgebaseManager
  parser/
    hybrid_parser.py       # Routes by file type
    ppstructure_parser.py  # PaddleOCR PP-StructureV3
  middleware/
    request_id.py          # X-Request-ID header

tests/
  conftest.py              # MockRAGService, MockKBManager fixtures
  test_*.py                # 15 unit test files (309 tests)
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
