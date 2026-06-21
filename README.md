# Node.js RAG API (LlamaIndex)

## Setup
```bash
npm install
export OPENAI_API_KEY=sk-...
npm start
```

## Endpoints

### POST /add — ingest any file type or raw text
SimpleDirectoryReader auto-parses by extension (.pdf, .docx, .csv, .md, .txt, .html, .json…).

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

Returns `{ answer, sources[] }`. The index persists to `./storage`.

## Notes
- Swap models in `Settings` (LLM / embedding).
- For PDF/DOCX parsing, LlamaIndex pulls the needed loaders automatically.
- For production: replace the default vector store with Postgres/pgvector or Qdrant via `storageContextFromDefaults({ vectorStore })`.
