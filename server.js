import "dotenv/config";
import express from "express";
import multer from "multer";
import fs from "fs";
import path from "path";
import pg from "pg";
import {
  Document,
  VectorStoreIndex,
  Settings,
  storageContextFromDefaults,
  SimpleDirectoryReader,
} from "llamaindex";
import { OpenAI, OpenAIEmbedding } from "@llamaindex/openai";
import { PGVectorStore } from "@llamaindex/postgres";

// ---- Env ----
const PORT = process.env.PORT || 3000;
const UPLOAD_DIR = process.env.UPLOAD_DIR || "./uploads";
const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const DATABASE_URL = process.env.DATABASE_URL;
const LLM_MODEL = process.env.LLM_MODEL || "gpt-4o-mini";
const EMBED_MODEL = process.env.EMBED_MODEL || "text-embedding-3-small";
const EMBED_DIM = Number(process.env.EMBED_DIM || 1536);
const PG_TABLE = process.env.PG_TABLE || "llamaindex_embeddings";

if (!OPENAI_API_KEY) throw new Error("Missing OPENAI_API_KEY in env.");
if (!DATABASE_URL) throw new Error("Missing DATABASE_URL in env.");

fs.mkdirSync(UPLOAD_DIR, { recursive: true });

// ---- LlamaIndex settings (key pulled from env, passed explicitly) ----
Settings.llm = new OpenAI({ apiKey: OPENAI_API_KEY, model: LLM_MODEL });
Settings.embedModel = new OpenAIEmbedding({ apiKey: OPENAI_API_KEY, model: EMBED_MODEL });

// ---- Bootstrap: create database (if missing) + vector extension ----
async function ensureDatabase() {
  const url = new URL(DATABASE_URL);
  const targetDb = url.pathname.slice(1); // strip leading "/"

  // Connect to the maintenance "postgres" db to create the target if absent
  const adminUrl = new URL(DATABASE_URL);
  adminUrl.pathname = "/postgres";
  const admin = new pg.Client({ connectionString: adminUrl.toString() });
  await admin.connect();
  try {
    const { rowCount } = await admin.query(
      "SELECT 1 FROM pg_database WHERE datname = $1",
      [targetDb]
    );
    if (rowCount === 0) {
      // identifier can't be parameterized; quote to be safe
      await admin.query(`CREATE DATABASE "${targetDb.replace(/"/g, '""')}"`);
      console.log(`Created database "${targetDb}".`);
    }
  } catch (err) {
    // If the role lacks CREATEDB, surface a clear message but continue
    console.warn(`Could not auto-create database (${err.message}). Assuming it exists.`);
  } finally {
    await admin.end();
  }

  // Now ensure the vector extension exists in the target db
  const target = new pg.Client({ connectionString: DATABASE_URL });
  await target.connect();
  try {
    await target.query("CREATE EXTENSION IF NOT EXISTS vector");
    console.log("pgvector extension ready.");
  } finally {
    await target.end();
  }
}

await ensureDatabase();

// ---- pgvector store ----
const vectorStore = new PGVectorStore({
  clientConfig: { connectionString: DATABASE_URL },
  tableName: PG_TABLE, // auto-created if missing
  dimensions: EMBED_DIM,
});

const storageContext = await storageContextFromDefaults({ vectorStore });
let index = await VectorStoreIndex.fromVectorStore(vectorStore);

// ---- Upload handling ----
const upload = multer({ dest: UPLOAD_DIR });

const app = express();
app.use(express.json());

/**
 * POST /add — any file type (multipart 'file') OR JSON { text }
 */
app.post("/add", upload.single("file"), async (req, res) => {
  try {
    let documents = [];

    if (req.file) {
      const ext = path.extname(req.file.originalname) || "";
      const namedPath = req.file.path + ext;
      fs.renameSync(req.file.path, namedPath);

      const reader = new SimpleDirectoryReader();
      documents = await reader.loadData({ directoryPath: path.dirname(namedPath) });
      documents = documents.filter((d) =>
        (d.metadata?.file_path || "").includes(path.basename(namedPath))
      );
      fs.unlinkSync(namedPath);
    } else if (req.body?.text) {
      documents = [new Document({ text: req.body.text, metadata: { source: "inline" } })];
    } else {
      return res.status(400).json({ error: "Provide a file (multipart 'file') or JSON { text }." });
    }

    if (documents.length === 0) {
      return res.status(400).json({ error: "No parseable content found." });
    }

    for (const doc of documents) await index.insert(doc);

    res.json({ status: "ok", added: documents.length });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: err.message });
  }
});

/**
 * POST /chat — RAG query against pgvector
 */
app.post("/chat", async (req, res) => {
  try {
    const { message, topK = 3 } = req.body || {};
    if (!message) return res.status(400).json({ error: "Missing 'message'." });

    const queryEngine = index.asQueryEngine({ similarityTopK: topK });
    const result = await queryEngine.query({ query: message });

    res.json({
      answer: result.message?.content ?? result.toString(),
      sources: (result.sourceNodes || []).map((n) => ({
        score: n.score,
        text: n.node.getContent().slice(0, 200),
        metadata: n.node.metadata,
      })),
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: err.message });
  }
});

app.get("/health", (_, res) => res.json({ ok: true }));

app.listen(PORT, () => console.log(`RAG API (pgvector) on http://localhost:${PORT}`));
