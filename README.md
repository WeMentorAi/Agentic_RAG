# wementor-RAG

A Retrieval-Augmented Generation (RAG) setup using PostgreSQL with pgvector and LangGraph for orchestration. It maintains two complementary vector pathways:

- Row-level vectors stored directly in your `problem_vectorized` table (for SQL-side analytics and ranking)
- Chunk-level vectors stored via a `PGVector` vector store (langchain-postgres) for high-quality semantic retrieval

## Table of Contents
- Overview
- Architecture
- Prerequisites
- Installation
- Configuration (.env)
- Database Setup
- How It Works (Data Flows)
- Scripts
  - embedding.py
  - ingest_from_pg.py
  - rag_store.py
  - test_pg_connection.py
- Typical Run Order
- Troubleshooting
- Optional Improvements

## Overview
This project ingests problem statements from Postgres, computes embeddings with OpenAI, and stores them in two forms:
- Per-row vectors kept in the same SQL table (`problem_vectorized`) for direct SQL usage
- Chunked document vectors stored via `PGVector` (langchain-postgres) in Postgres for RAG-style retrieval

## Architecture
- PostgreSQL + pgvector
  - Table: `problem_vectorized(
      problem_id BIGINT,
      title TEXT,
      text TEXT,
      category_id BIGINT,
      difficulty TEXT,
      emb_title VECTOR,         -- pgvector
      emb_text VECTOR,          -- pgvector
      emb_category VECTOR,      -- pgvector
      emb_difficulty VECTOR,    -- pgvector
      created_at TIMESTAMPTZ
    )`
  - The pgvector extension must be enabled in the database.

- LangGraph + OpenAI + Postgres
  - LangGraph drives the agentic RAG workflow and control flow
  - Embeddings via `langchain-openai` (`OpenAIEmbeddings(model="text-embedding-3-small")`)
  - Vector storage via `langchain-postgres` (`PGVector`) to persist chunk vectors + metadata in Postgres

## Prerequisites
- Python 3.10+
- PostgreSQL 14+ with pgvector extension installed
- An OpenAI API key

## Installation
```bash
# from the project root
pip install -r requirements.txt
```

`requirements.txt` includes: python-dotenv, psycopg[binary], openai, langgraph, langchain-openai, langchain-postgres, langchain-text-splitters, langchain-community, langchain, pgvector, SQLAlchemy, numpy, asyncpg.

## Configuration (.env)
Create a `.env` file in the project root:
```env
# PostgreSQL connection
DATABASE_URL=postgresql://USER:PASS@HOST:PORT/DB_NAME

# OpenAI
OPENAI_API_KEY=sk-...
```

If you use a local Postgres with a non-default port or password, update accordingly. Example used elsewhere: `postgresql://postgres:Wementor2025@localhost:2345/wementor_local`.

## Database Setup
Enable pgvector in your database and ensure your schema is ready.
```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Make sure table `problem_vectorized` exists with the columns above and that the `emb_*` columns are of an appropriate vector type matching your embedding dimensionality (e.g., `vector(1536)` for older models, or the correct size for your current model).

## How It Works (Data Flows)
There are two complementary paths:

1) Row-level vectors (SQL-side)
- `embedding.py` scans rows where `emb_title` or `emb_text` is missing
- It computes embeddings with OpenAI and updates those columns (idempotently with COALESCE)
- Result: your SQL table stores vectors you can query and analyze directly with SQL

2) Chunk-level vectors (retrieval-side)
- `ingest_from_pg.py` loads rows, splits `text` into overlapping chunks, adds metadata, and writes to the `PGVector` store (langchain-postgres)
- The store computes embeddings for each chunk (by default) and persists embeddings and metadata in Postgres
- Result: a high-quality retrieval index for RAG

These paths can co-exist. The row-level vectors enable SQL analytics; the chunk-level vectors enable semantic retrieval over granular chunks.

## Scripts

### embedding.py
Purpose: Backfill per-row vectors.

Key behavior:
- Connects to Postgres (DSN inside the file or via env)
- Selects rows where `emb_title` or `emb_text` is NULL but `title`/`text` is non-empty
- Calls OpenAI embeddings (`text-embedding-3-small` by default)
- Updates `emb_title`/`emb_text` using COALESCE to avoid overwriting existing data
- Batches, prints problematic inputs if OpenAI returns validation errors

Run:
```bash
python embedding.py
```

Notes:
- Ensure `OPENAI_API_KEY` is set
- Ensure `pgvector` extension and the `emb_*` columns exist with the correct dimensionality

### ingest_from_pg.py
Purpose: Build the retrieval index (chunked documents) in the `PGVector` store (langchain-postgres).

Key behavior:
- Loads env (`DATABASE_URL`)
- Queries: `SELECT problem_id, title, text FROM problem_vectorized WHERE text IS NOT NULL AND length(btrim(text)) > 0 ORDER BY problem_id`
- Splits `text` into overlapping chunks with `RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)`
- Attaches metadata: `problem_id`, `title`, `source = problem_vectorized`, `chunk_index`
- Creates stable per-chunk IDs: `"{problem_id}:{idx}"`
- Calls `vector_store.add_documents(docs, ids=ids)`

Run:
```bash
python ingest_from_pg.py
```

Notes:
- By default, embeddings are computed per chunk during `add_documents` using the configuration in `rag_store.py`
- If you want to avoid re-embedding, you can compute chunk embeddings yourself and use an API that accepts precomputed vectors (depends on your `langchain-postgres` version)

### rag_store.py
Purpose: Configure the `PGVector` vector store (langchain-postgres) and embeddings used by LangGraph flows.

Key behavior:
- Loads `.env`
- Builds `OpenAIEmbeddings(model="text-embedding-3-small")`
- Instantiates `PGVector` with `create_extension=True` and `use_jsonb=True`
- Exposes `vector_store` used by `ingest_from_pg.py` and LangGraph graphs

You typically don’t run this directly; it’s imported by other scripts.

### test_pg_connection.py
Purpose: Sanity check that your DB credentials are correct and the server is reachable.

Run:
```bash
python test_pg_connection.py
```

## Typical Run Order
1) Verify environment and DB connectivity
```bash
python test_pg_connection.py
```

2) Backfill row-level vectors (optional, but recommended if you want SQL-side vector analytics)
```bash
python embedding.py
```

3) Build the retrieval index (chunk-level vectors)
```bash
python ingest_from_pg.py
```

## Troubleshooting
- Authentication errors: verify `DATABASE_URL` and `OPENAI_API_KEY` in `.env`
- Dimension mismatch: ensure your `emb_*` vector columns match the embedding dimensionality of your model
- pgvector extension not found: run `CREATE EXTENSION IF NOT EXISTS vector;` with sufficient privileges
- No rows processed: check that `text` is non-empty; adjust the SQL filter if needed
- Slow ingestion: add batching to `ingest_from_pg.py` (e.g., write 500–1000 docs at a time)

## Optional Improvements
- Batching in `ingest_from_pg.py` for memory and throughput
- Upsert/skip logic for already ingested chunk IDs
- Hybrid search (BM25 + vector) using LangChain Postgres hybrid options
- Precompute chunk embeddings in `ingest_from_pg.py` and store directly to avoid re-embedding inside the vector store
- Add minimal CLI/logging around scripts for observability
