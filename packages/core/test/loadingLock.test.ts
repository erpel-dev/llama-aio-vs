import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as http from "node:http";
import * as net from "node:net";
import * as os from "node:os";
import * as path from "node:path";
import { spawn, type ChildProcess } from "node:child_process";
import { after, afterEach, before, beforeEach, describe, it } from "node:test";

// Own process per test file: the shared data root moves to a temp home first.
const home = fs.mkdtempSync(path.join(os.tmpdir(), "llama-aio-loading-"));
process.env.HOME = home;
process.env.USERPROFILE = home;

import { ConfigFile } from "../src/config";
import { getLaunchLockPath } from "../src/launchLock";
import { getLockPath } from "../src/paths";
import { ProcessManager } from "../src/processManager";
import { SettingsStore } from "../src/settings";

/** Another window's launch, seen from this one: only its lock files and its server process. */
describe("a server another window is still loading", { skip: process.platform === "win32" }, () => {
  let store: SettingsStore;
  let pm: ProcessManager;
  let port = 0;
  let server: ChildProcess;
  let otherWindow: ChildProcess;
  let answering: http.Server | undefined;
  let health = 503;
  const model = path.join(home, "model.gguf");

  before(async () => {
    const bin = path.join(home, "llama-server");
    fs.writeFileSync(bin, "#!/bin/sh\nsleep 60\nexit 0\n", { mode: 0o755 });
    fs.writeFileSync(model, "not really a gguf");
    port = await new Promise<number>((resolve) => {
      const s = net.createServer().listen(0, "127.0.0.1", () => {
        const p = (s.address() as net.AddressInfo).port;
        s.close(() => resolve(p));
      });
    });
    const config = new ConfigFile();
    await config.setPreferences({ backend: "path", launchMode: "background", port } as never);
    store = new SettingsStore(config);
    await store.setState({ selectedModelPath: model });
  });

  beforeEach(() => {
    pm = new ProcessManager(store);
    server = spawn(path.join(home, "llama-server"), [], { stdio: "ignore" });
    otherWindow = spawn(process.execPath, ["-e", "setTimeout(() => {}, 60000)"], { stdio: "ignore" });
    fs.mkdirSync(path.dirname(getLockPath()), { recursive: true });
    const startedAt = new Date().toISOString();
    fs.writeFileSync(getLockPath(), JSON.stringify({
      pid: server.pid, port, host: "127.0.0.1", modelPath: model, startedAt, binary: "llama-server", args: [], loading: true,
    }));
    fs.writeFileSync(getLaunchLockPath(), JSON.stringify({ pid: otherWindow.pid, startedAt, kind: "start" }));
  });

  afterEach(async () => {
    server.kill("SIGKILL");
    otherWindow.kill("SIGKILL");
    fs.rmSync(getLockPath(), { force: true });
    fs.rmSync(getLaunchLockPath(), { force: true });
    await new Promise<void>((resolve) => (answering ? answering.close(() => resolve()) : resolve()));
    answering = undefined;
  });
  after(() => fs.rmSync(home, { recursive: true, force: true }));

  const listen = async () => {
    answering = http.createServer((_req, res) => { res.writeHead(health); res.end("{}"); });
    await new Promise<void>((resolve) => answering!.listen(port, "127.0.0.1", resolve));
  };

  it("reads as loading, not as running", async () => {
    const status = await pm.refreshStatus();
    assert.equal(status.running, false);
    assert.equal(status.starting, true);
    assert.match(status.startMessage || "", /Loading model/);
    assert.equal(status.modelPath, model);
    assert.equal(status.configDirty, false);
  });

  it("reads as running once the launching window says it is ready", async () => {
    const { loading: _loading, ...ready } = JSON.parse(fs.readFileSync(getLockPath(), "utf8"));
    fs.writeFileSync(getLockPath(), JSON.stringify(ready));
    const status = await pm.refreshStatus();
    assert.equal(status.running, true);
    assert.equal(status.starting, false);
  });

  it("becomes running by itself when the launching window was closed", async () => {
    const gone = new Promise((resolve) => otherWindow.once("exit", resolve));
    otherWindow.kill("SIGKILL");
    await gone;
    health = 503;
    await listen();
    assert.equal((await pm.refreshStatus()).starting, true, "still loading");
    health = 200;
    const status = await pm.refreshStatus();
    assert.equal(status.running, true);
    assert.equal(status.starting, false);
    assert.equal(JSON.parse(fs.readFileSync(getLockPath(), "utf8")).loading, undefined, "for every window");
  });
});
