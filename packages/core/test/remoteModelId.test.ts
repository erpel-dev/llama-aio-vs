import assert from "node:assert/strict";
import * as fs from "node:fs";
import { createServer, type Server } from "node:http";
import * as os from "node:os";
import * as path from "node:path";
import { after, before, describe, it } from "node:test";

// Each test file runs in its own process: point the shared data root
// (~/.llama-aio-vs) at a temp home before core reads it.
const home = fs.mkdtempSync(path.join(os.tmpdir(), "llama-aio-remote-id-"));
process.env.HOME = home;
process.env.USERPROFILE = home;

import { streamChatCompletion } from "../src/chatClient";
import { ConfigFile } from "../src/config";
import { ProcessManager } from "../src/processManager";
import { SettingsStore } from "../src/settings";

/**
 * Frontends without their own poller (the TUI) rely on ProcessManager to probe
 * the remote server and to name the model it serves.
 */
describe("ProcessManager remote model id", () => {
  let server: Server;
  let url: string;
  const chatModels: unknown[] = [];

  before(async () => {
    server = createServer((req, res) => {
      const route = new URL(req.url || "/", "http://x").pathname;
      if (route === "/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end('{"status":"ok"}');
      } else if (route === "/v1/models") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ object: "list", data: [{ id: "fixture-model", object: "model" }] }));
      } else if (route === "/v1/chat/completions") {
        let raw = "";
        req.on("data", (c) => (raw += c));
        req.on("end", () => {
          const model = (JSON.parse(raw) as { model?: unknown }).model;
          chatModels.push(model);
          if (model !== "fixture-model") {
            res.writeHead(400, { "Content-Type": "application/json" });
            res.end(JSON.stringify({ error: { message: `model '${String(model)}' not found` } }));
            return;
          }
          res.writeHead(200, { "Content-Type": "text/event-stream" });
          res.end('data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n');
        });
      } else {
        res.writeHead(404);
        res.end();
      }
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    url = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
  });

  after(() => {
    server.close();
    fs.rmSync(home, { recursive: true, force: true });
  });

  it("probes in remote mode so status, model id and chat follow the server", async () => {
    const store = new SettingsStore(new ConfigFile());
    await store.setRemoteServer(url);
    await store.setLastRemoteModelId("fixture-model");
    const pm = new ProcessManager(store);
    assert.equal(pm.getStatus().running, false, "nothing probed yet");

    await pm.refreshRemote();
    assert.equal(pm.getStatus().running, true, "healthy remote reads as running");
    assert.equal(pm.remoteModelId(), "fixture-model");

    let text = "";
    for await (const ev of streamChatCompletion({
      endpoint: store.getEndpoint(),
      model: pm.remoteModelId(),
      messages: [{ role: "user", content: "hello" }],
    })) {
      if (ev.kind === "text") text += ev.text;
    }
    assert.equal(text, "hi");
    assert.deepEqual(chatModels, ["fixture-model"]);
  });

  it("remembers the served id for the endpoint and falls back to it", async () => {
    const config = new ConfigFile();
    const store = new SettingsStore(config);
    // Switching endpoints clears the remembered id; switch back to start clean.
    await store.setRemoteServer("http://127.0.0.1:1");
    await store.setRemoteServer(url);
    assert.equal(store.getServerPreferences().lastRemoteModelId, "");
    const pm = new ProcessManager(store);
    await pm.refreshRemote(true);
    assert.equal(store.getServerPreferences().lastRemoteModelId, "fixture-model");
    // A new monitor (fresh TUI start) knows the id before its first probe.
    const fresh = new ProcessManager(new SettingsStore(config));
    assert.equal(fresh.remoteModelId(), "fixture-model");
  });

  it("does not store a stale probe's model id under the endpoint switched to meanwhile", async () => {
    // Remote A answers /v1/models only once released; B is configured meanwhile.
    let reached!: () => void;
    const aReached = new Promise<void>((r) => (reached = r));
    let release!: () => void;
    const released = new Promise<void>((r) => (release = r));
    const a = createServer((req, res) => {
      const route = new URL(req.url || "/", "http://x").pathname;
      if (route === "/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end('{"status":"ok"}');
      } else if (route === "/v1/models") {
        reached();
        void released.then(() => {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ object: "list", data: [{ id: "model-A", object: "model" }] }));
        });
      } else {
        res.writeHead(404);
        res.end();
      }
    });
    await new Promise<void>((resolve) => a.listen(0, "127.0.0.1", resolve));
    try {
      const urlA = `http://127.0.0.1:${(a.address() as { port: number }).port}`;
      const store = new SettingsStore(new ConfigFile());
      await store.setRemoteServer(urlA);
      const pm = new ProcessManager(store);
      const probing = pm.refreshRemote(true);
      await aReached;
      await store.setRemoteServer(url);
      release();
      await probing;
      assert.equal(store.getServerPreferences().remoteUrl, url);
      assert.notEqual(store.getServerPreferences().lastRemoteModelId, "model-A", "A's id saved under B");
      assert.notEqual(pm.remoteModelId(), "model-A");
      await pm.refreshRemote(true);
      assert.equal(pm.remoteModelId(), "fixture-model");
    } finally {
      a.close();
    }
  });

  it("names no model and does not probe in local mode", async () => {
    const store = new SettingsStore(new ConfigFile());
    await store.setServerMode("local");
    const pm = new ProcessManager(store);
    await pm.refreshRemote();
    assert.equal(pm.remoteModelId(), undefined);
    assert.equal(pm.remote.current(), undefined);
  });
});
