/**
 * Integration tests for server.js
 *
 * Uses the built-in Node test runner (no extra dependencies):
 *   npm test          # or: node --test test.js
 *
 * server.js is a top-level script (it connects to Postgres and calls
 * app.listen() on import), so it is exercised the way it actually runs:
 * spawned as a child process, then driven over HTTP.
 *
 * Requirements: OPENAI_API_KEY and DATABASE_URL in .env (or the
 * environment). Without them the whole suite is skipped instead of
 * failing. /add and /chat call the OpenAI API for real, so running this
 * suite costs a few embedding/completion tokens.
 */

import "dotenv/config";
import { after, before, describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import net from "node:net";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import pg from "pg";

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const BOOT_TIMEOUT_MS = 60_000;
const REQUEST_TIMEOUT_MS = 60_000;

// Isolate test state from any real data: own table, own upload dir.
const TEST_TABLE = process.env.TEST_PG_TABLE || "test_llamaindex_embeddings";
const TEST_UPLOAD_DIR = path.join(ROOT, ".test-uploads");

const missingEnv = ["OPENAI_API_KEY", "DATABASE_URL"].filter((k) => !process.env[k]);
const skip =
  missingEnv.length > 0 && `missing env: ${missingEnv.join(", ")} (copy .env.example to .env)`;

/** Ask the OS for a free port so parallel runs don't collide. */
function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

/** Poll /health until the server answers or we give up. */
async function waitForHealth(baseUrl, child, deadline) {
  let lastErr;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      throw new Error(`server exited early (code ${child.exitCode})`);
    }
    try {
      const res = await fetch(`${baseUrl}/health`);
      if (res.ok) return;
      lastErr = new Error(`/health returned ${res.status}`);
    } catch (err) {
      lastErr = err;
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`server did not become healthy in ${BOOT_TIMEOUT_MS}ms: ${lastErr?.message}`);
}

/** Drop whatever pgvector table the store created for this run. */
async function dropTestTable() {
  const client = new pg.Client({ connectionString: process.env.DATABASE_URL });
  await client.connect();
  try {
    const quoted = (t) => `"${t.replace(/"/g, '""')}"`;
    // The store may prefix the configured name; drop both spellings.
    for (const name of [TEST_TABLE, `data_${TEST_TABLE}`]) {
      await client.query(`DROP TABLE IF EXISTS ${quoted(name)}`);
    }
  } finally {
    await client.end();
  }
}

describe("server.js", { skip, timeout: BOOT_TIMEOUT_MS + REQUEST_TIMEOUT_MS }, () => {
  let child;
  let baseUrl;
  let serverLog = "";

  /** POST helper that surfaces the server log when a request blows up. */
  async function post(pathname, init) {
    const res = await fetch(`${baseUrl}${pathname}`, {
      method: "POST",
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      ...init,
    });
    const body = await res.json().catch(() => ({}));
    return { status: res.status, body };
  }

  before(async () => {
    fs.rmSync(TEST_UPLOAD_DIR, { recursive: true, force: true });

    const port = await freePort();
    baseUrl = `http://127.0.0.1:${port}`;

    child = spawn(process.execPath, ["server.js"], {
      cwd: ROOT,
      env: {
        ...process.env,
        PORT: String(port),
        PG_TABLE: TEST_TABLE,
        UPLOAD_DIR: TEST_UPLOAD_DIR,
      },
      stdio: ["ignore", "pipe", "pipe"],
    });
    child.stdout.on("data", (d) => (serverLog += d));
    child.stderr.on("data", (d) => (serverLog += d));

    try {
      await waitForHealth(baseUrl, child, Date.now() + BOOT_TIMEOUT_MS);
    } catch (err) {
      throw new Error(`${err.message}\n--- server output ---\n${serverLog}`);
    }
  });

  after(async () => {
    if (child && child.exitCode === null) {
      child.kill("SIGTERM");
      await new Promise((r) => child.once("exit", r));
    }
    fs.rmSync(TEST_UPLOAD_DIR, { recursive: true, force: true });
    await dropTestTable().catch((err) =>
      console.warn(`could not drop test table: ${err.message}`)
    );
  });

  it("GET /health reports ok", async () => {
    const res = await fetch(`${baseUrl}/health`);
    assert.equal(res.status, 200);
    assert.deepEqual(await res.json(), { ok: true });
  });

  it("POST /add rejects a request with neither file nor text", async () => {
    const { status, body } = await post("/add", {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert.equal(status, 400);
    assert.match(body.error, /Provide a file/i);
  });

  it("POST /add indexes inline text", async () => {
    const { status, body } = await post("/add", {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: "The project mascot is a llama named Bartholomew who was adopted in 2019.",
      }),
    });
    assert.equal(status, 200, JSON.stringify(body));
    assert.equal(body.status, "ok");
    assert.equal(body.added, 1);
  });

  it("POST /add indexes an uploaded file", async () => {
    const form = new FormData();
    form.append(
      "file",
      new Blob(["The office coffee machine is a Rancilio Silvia, serial number RS-4417."], {
        type: "text/plain",
      }),
      "facts.txt"
    );

    const { status, body } = await post("/add", { body: form });
    assert.equal(status, 200, JSON.stringify(body));
    assert.equal(body.status, "ok");
    assert.ok(body.added >= 1, `expected at least one document, got ${body.added}`);
    // The uploaded temp file must not be left behind.
    assert.deepEqual(fs.readdirSync(TEST_UPLOAD_DIR), []);
  });

  it("POST /chat rejects a missing message", async () => {
    const { status, body } = await post("/chat", {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert.equal(status, 400);
    assert.match(body.error, /message/i);
  });

  it("POST /chat answers from the indexed documents", async () => {
    const { status, body } = await post("/chat", {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: "What is the name of the project mascot?", topK: 3 }),
    });

    assert.equal(status, 200, JSON.stringify(body));
    assert.equal(typeof body.answer, "string");
    assert.ok(body.answer.length > 0, "answer should not be empty");
    assert.match(body.answer, /Bartholomew/i);

    assert.ok(Array.isArray(body.sources), "sources should be an array");
    assert.ok(body.sources.length > 0, "expected at least one retrieved source");
    for (const source of body.sources) {
      assert.equal(typeof source.text, "string");
      assert.ok(source.text.length <= 200, "source text is truncated to 200 chars");
      assert.equal(typeof source.metadata, "object");
    }
  });

  it("returns 404 for an unknown route", async () => {
    const res = await fetch(`${baseUrl}/nope`);
    assert.equal(res.status, 404);
  });
});
