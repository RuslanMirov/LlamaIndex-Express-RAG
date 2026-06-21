# Node.js RAG API (LlamaIndex.TS + pgvector)

Two endpoints: ingest any file type, then chat over it with RAG. Embeddings are
stored in Postgres via pgvector.

## Setup

```bash
npm install
cp .env.example .env     # fill in values (see below)
npm start
```

All secrets — including the OpenAI key — are read from env. Nothing is hardcoded.

### Required env

| Var | Purpose | Default |
|-----|---------|---------|
| `OPENAI_API_KEY` | OpenAI auth (LLM + embeddings) | — (required) |
| `DATABASE_URL`   | Postgres connection string | — (required) |
| `LLM_MODEL`      | Chat model | `gpt-4o-mini` |
| `EMBED_MODEL`    | Embedding model | `text-embedding-3-small` |
| `EMBED_DIM`      | Embedding dimensions (must match model) | `1536` |
| `PG_TABLE`       | Table for vectors (auto-created) | `llamaindex_embeddings` |
| `PORT`           | HTTP port | `3000` |
| `UPLOAD_DIR`     | Temp upload dir | `./uploads` |

`EMBED_DIM` must equal the model output: `text-embedding-3-small` = 1536,
`text-embedding-3-large` = 3072. A mismatch causes insert errors.

## Database bootstrap

On startup the server:
1. Connects to the `postgres` maintenance database.
2. **Creates the target database if it doesn't exist** (the role needs `CREATEDB`;
   if it lacks the privilege, it logs a warning and assumes the DB exists).
3. Runs `CREATE EXTENSION IF NOT EXISTS vector` in the target DB.
4. Lets `PGVectorStore` auto-create the embeddings table on first insert.

So a fresh Postgres needs no manual SQL — just a reachable `DATABASE_URL` whose
role can create databases. If your role can't, create the DB once manually:

```sql
CREATE DATABASE ragdb;
\c ragdb
CREATE EXTENSION IF NOT EXISTS vector;
```

## Endpoints

### POST /add — ingest any file type or raw text
`SimpleDirectoryReader` auto-parses by extension (.pdf, .docx, .csv, .md, .txt,
.html, .json …).

```bash
# File upload (any type)
curl -F "file=@./paper.pdf" http://localhost:3000/add

# Raw text
curl -X POST http://localhost:3000/add \
  -H "Content-Type: application/json" \
  -d '{"text":"Matheism asserts mathematical structure constitutes reality."}'
```

### POST /chat — RAG query
```bash
curl -X POST http://localhost:3000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"What does the document say?","topK":3}'
```

Returns `{ answer, sources[] }`.

### GET /health
```bash
curl http://localhost:3000/health   # { "ok": true }
```

## Performance: HNSW index

`PGVectorStore` manages its own table. After data lands, add an HNSW index for
fast ANN search:

```sql
CREATE INDEX ON llamaindex_embeddings
USING hnsw (embeddings vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```

## Notes

- The store uses its own fixed schema (id, content, metadata, embeddings); it
  won't reuse an existing custom pgvector table. For that, drop the store
  abstraction and run retrieval with a custom query.
- For production, pin exact `llamaindex` / `@llamaindex/*` versions — the package
  split moves fast.
