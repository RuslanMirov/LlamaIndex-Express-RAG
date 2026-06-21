import express from "express";
import multer from "multer";
import fs from "fs";
import path from "path";
import {
  Document,
  VectorStoreIndex,
  Settings,
  storageContextFromDefaults,
  SimpleDirectoryReader,
} from "llamaindex";
import { OpenAI, OpenAIEmbedding } from "@llamaindex/openai";

// ---- Config ----
const PORT = process.env.PORT || 3000;
const STORAGE_DIR = process.env.STORAGE_DIR || "./storage";
const UPLOAD_DIR = process.env.UPLOAD_DIR || "./uploads";

fs.mkdirSync(STORAGE_DIR, { recursive: true });
fs.mkdirSync(UPLOAD_DIR, { recursive: true });

// ---- LlamaIndex global settings ----
Settings.llm = new OpenAI({ model: "gpt-4o-mini" });
Settings.embedModel = new OpenAIEmbedding({ model: "text-embedding-3-small" });

// ---- Persistent index (load once, rebuild as docs are added) ----
let storageContext = await storageContextFromDefaults({ persistDir: STORAGE_DIR });
let index;

async function loadIndex() {
  try {
    index = await VectorStoreIndex.init({ storageContext });
  } catch {
    index = null; // nothing persisted yet
  }
}
await loadIndex();

// ---- File upload handling ----
const upload = multer({ dest: UPLOAD_DIR });

const app = express();
app.use(express.json());

/**
 * POST /add
 * Accepts ANY file type via multipart "file", OR raw text via JSON { text }.
 * SimpleDirectoryReader auto-selects the right parser per extension
 * (.pdf, .docx, .csv, .md, .txt, .html, .json, etc.).
 */
app.post("/add", upload.single("file"), async (req, res) => {
  try {
    let documents = [];

    if (req.file) {
      // Preserve original extension so LlamaIndex picks the correct reader
      const ext = path.extname(req.file.originalname) || "";
      const namedPath = req.file.path + ext;
      fs.renameSync(req.file.path, namedPath);

      const reader = new SimpleDirectoryReader();
      documents = await reader.loadData({ directoryPath: path.dirname(namedPath) });
      // keep only the file we just added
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

    if (!index) {
      index = await VectorStoreIndex.fromDocuments(documents, { storageContext });
    } else {
      for (const doc of documents) await index.insert(doc);
    }

    res.json({ status: "ok", added: documents.length });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: err.message });
  }
});

/**
 * POST /chat  { message, topK? }
 * RAG: retrieves relevant chunks and answers with the LLM.
 */
app.post("/chat", async (req, res) => {
  try {
    const { message, topK = 3 } = req.body || {};
    if (!message) return res.status(400).json({ error: "Missing 'message'." });
    if (!index) return res.status(400).json({ error: "No data ingested yet. Call /add first." });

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

app.get("/health", (_, res) => res.json({ ok: true, hasIndex: !!index }));

app.listen(PORT, () => console.log(`RAG API on http://localhost:${PORT}`));
