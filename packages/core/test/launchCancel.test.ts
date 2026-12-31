import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as net from "node:net";
import * as os from "node:os";
import * as path from "node:path";
import { after, before, describe, it } from "node:test";

// Each test file runs in its own process: point the shared data root
// (~/.llama-aio-vs) at a temp home before core reads it.
const home = fs.mkdtempSync(path.join(os.tmpdir(), "llama-aio-home-"));
const bin = path.join(home, "bin");
process.env.HOME = home;
process.env.USERPROFILE = home;

// The module object itself (not a namespace copy), so spawn can be wrapped.
import childProcess from "node:child_process";
import { ConfigFile } from "../src/config";
import { miniGguf } from "./helpers";
import { getLockPath } from "../src/paths";
import { isPidAlive } from "../src/processIdentity";
import { LaunchCancelledError, ProcessManager, readLogTail } from "../src/processManager";
import { SettingsStore } from "../src/settings";

function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const port = (srv.address() as net.AddressInfo).port;
      srv.close(() => resolve(port));
    });
  });
}

describe("ProcessManager stop during start", { skip: process.platform === "win32" }, () => {
  let pm: ProcessManager;
  let store: SettingsStore;
  const pidFile = path.join(home, "fake-server.pid");
  const keyFile = path.join(home, "fake-server.key");

  before(async () => {
    // A "llama-server" that never answers HTTP: start keeps waiting until stopped.
    fs.mkdirSync(bin, { recursive: true });
    const fake = path.join(bin, "llama-server");
    fs.writeFileSync(
      fake,
      [
        "#!/bin/sh",
        'case "$1" in --help) echo "--ctx-size N"; exit 0;; --version|--list-devices) echo "version: 1 (fake)"; exit 0;; esac',
        `echo $$ > "${pidFile}"`,
        `echo "\${LLAMA_API_KEY:-}" > "${keyFile}"`,
        'echo "loading model"',
        "exec sleep 60",
        "",
      ].join("\n"),
      { mode: 0o755 }
    );
    process.env.PATH = `${bin}${path.delimiter}${process.env.PATH || ""}`;
    const model = path.join(home, "model.gguf");
    fs.writeFileSync(model, "not really a gguf");

    const config = new ConfigFile();
    await config.setPreferences({ backend: "path", launchMode: "background", port: await freePort() } as never);
    store = new SettingsStore(config);
    await store.setState({ selectedModelPath: model });
    pm = new ProcessManager(store);
  });

  after(() => {
    fs.rmSync(home, { recursive: true, force: true });
  });

  it("swaps files in before a server starts, never while one runs", async () => {
    const events: string[] = [];
    const running = () => fs.existsSync(pidFile) && isPidAlive(Number(fs.readFileSync(pidFile, "utf8").trim()));
    pm.beforeLaunch = async () => { events.push(running() ? "while running" : "before"); };
    try {
      const outcome = pm.start().catch((e: unknown) => e);
      for (let i = 0; i < 100 && !running(); i++) await new Promise((r) => setTimeout(r, 50));
      assert.deepEqual(events, ["before"]);
      await pm.stop(true);
      await outcome;
    } finally {
      pm.beforeLaunch = undefined;
      fs.rmSync(pidFile, { force: true });
    }
  });

  it("ends the start with LaunchCancelledError and kills the child", async () => {
    const starting = pm.start();
    const outcome = starting.then(
      () => "resolved",
      (e: unknown) => e
    );
    // Wait until the fake server is running, then press Stop.
    for (let i = 0; i < 100 && !fs.existsSync(pidFile); i++) {
      await new Promise((r) => setTimeout(r, 50));
    }
    assert.ok(fs.existsSync(pidFile), "fake llama-server was spawned");
    const pid = Number(fs.readFileSync(pidFile, "utf8").trim());
    assert.match(fs.readFileSync(keyFile, "utf8").trim(), /^[a-f0-9]{64}$/, "launch carries LLAMA_API_KEY");
    await pm.stop(true);
    const result = await outcome;
    assert.ok(result instanceof LaunchCancelledError, `expected cancel, got ${String(result)}`);
    assert.equal(isPidAlive(pid), false);
    assert.equal(pm.getStatus().starting, false, "launch lock released");
  });

  it("cancels a launch that Stop catches in its preflight", async () => {
    const reservation = pm.reserveLaunch();
    assert.ok(reservation);
    assert.equal(pm.reserveLaunch(), undefined, "a second Start waits for the first");
    assert.equal(pm.claimLaunch("start"), undefined, "nothing claims past a preparing launch");
    assert.equal(pm.isLaunchClaimed(), true);
    assert.equal(pm.isLaunchClaimed(reservation), false, "the preparing launch may still update llama.cpp");
    const preparing = pm.getStatus();
    assert.equal(preparing.starting, true, "Stop is offered while the launch prepares");
    assert.match(preparing.startMessage || "", /Preparing to start/);
    await pm.stop(true);
    assert.equal(reservation.cancelled, true);
    assert.equal(pm.claimLaunch("start", undefined, reservation), undefined, "a stopped preflight never spawns");
    assert.equal(pm.isLaunchClaimed(), false);
    assert.equal(pm.getStatus().starting, false);
    const next = pm.reserveLaunch();
    const token = pm.claimLaunch("start", undefined, next);
    assert.ok(token, "the next Start claims normally");
    assert.equal(pm.isLaunchClaimed(), true);
    pm.releaseLaunch(token);
  });

  it("reaps a child when Stop lands before the provisional lock exists", async () => {
    // Press Stop on the child's `spawn` event: the launch has a child but has
    // not yet recorded its pid or written the lock, and nothing listens yet.
    const original = childProcess.spawn;
    let childPid: number | undefined;
    let lockExistedAtStop: boolean | undefined;
    let stopping: Promise<void> | undefined;
    (childProcess as { spawn: unknown }).spawn = (...args: Parameters<typeof original>) => {
      const child = original(...args);
      const opts = args[2] as { detached?: boolean } | undefined;
      if (opts?.detached) {
        childPid = child.pid;
        child.once("spawn", () => {
          lockExistedAtStop = fs.existsSync(getLockPath());
          stopping = pm.stop(true);
        });
      }
      return child;
    };
    try {
      const result = await pm.start().then(
        () => "resolved",
        (e: unknown) => e
      );
      await stopping;
      assert.ok(result instanceof LaunchCancelledError, `expected cancel, got ${String(result)}`);
      assert.ok(childPid, "launch spawned a child");
      assert.equal(lockExistedAtStop, false, "Stop ran before the provisional lock was written");
      await new Promise((r) => setTimeout(r, 300));
      assert.equal(isPidAlive(childPid), false, "cancelled launch left its child running");
      assert.equal(fs.existsSync(getLockPath()), false, "no stale lock after cancel");
      assert.equal(pm.getStatus().starting, false, "launch lock released");
    } finally {
      (childProcess as { spawn: unknown }).spawn = original;
      if (childPid && isPidAlive(childPid)) {
        process.kill(childPid, "SIGKILL");
      }
    }
  });

  it("does not publish a ready lock when Stop finishes during the post-ready port lookup", async () => {
    // Readiness succeeds, then the pid lookup is held while Stop runs to the end.
    const original = childProcess.spawn;
    const internals = pm as unknown as {
      isHttpReady: (endpoint?: string) => Promise<boolean>;
      findPidsOnPort: (port: number) => Promise<number[]>;
    };
    const ownReady = Object.getOwnPropertyDescriptor(internals, "isHttpReady");
    const ownFind = Object.getOwnPropertyDescriptor(internals, "findPidsOnPort");
    const realReady = internals.isHttpReady.bind(pm);
    const realFind = internals.findPidsOnPort.bind(pm);
    let childPid: number | undefined;
    let lookupStarted!: () => void;
    const lookupHeld = new Promise<void>((r) => (lookupStarted = r));
    let releaseLookup!: (pids: number[]) => void;
    let held = false;
    (childProcess as { spawn: unknown }).spawn = (...args: Parameters<typeof original>) => {
      const child = original(...args);
      if ((args[2] as { detached?: boolean } | undefined)?.detached) {
        childPid = child.pid;
      }
      return child;
    };
    internals.isHttpReady = (endpoint?: string) => (childPid ? Promise.resolve(true) : realReady(endpoint));
    internals.findPidsOnPort = (port: number) => {
      if (childPid && !held) {
        held = true;
        lookupStarted();
        return new Promise<number[]>((r) => (releaseLookup = r));
      }
      return realFind(port);
    };
    try {
      const outcome = pm.start().then(
        (status) => status,
        (e: unknown) => e
      );
      await lookupHeld;
      await pm.stop(true);
      assert.equal(fs.existsSync(getLockPath()), false, "Stop cleared the lock");
      releaseLookup([]);
      const result = await outcome;
      assert.ok(result instanceof LaunchCancelledError, `expected cancel, got ${JSON.stringify(result)}`);
      assert.equal(fs.existsSync(getLockPath()), false, "cancelled start recreated server.lock.json");
      assert.ok(childPid);
      assert.equal(isPidAlive(childPid), false);
      assert.equal(pm.getStatus().starting, false);
    } finally {
      (childProcess as { spawn: unknown }).spawn = original;
      for (const [key, own] of [["isHttpReady", ownReady], ["findPidsOnPort", ownFind]] as const) {
        if (own) Object.defineProperty(internals, key, own);
        else delete (internals as Record<string, unknown>)[key];
      }
      if (childPid && isPidAlive(childPid)) {
        process.kill(childPid, "SIGKILL");
      }
    }
  });

  it("keeps the reason of a failed start until the next launch or Stop", async () => {
    const model = store.getState().selectedModelPath;
    const missing = path.join(home, "gone.gguf");
    try {
      await store.setState({ selectedModelPath: missing });
      await assert.rejects(pm.start(), /Model file not found/);
      assert.match(pm.getStatus().failure || "", /Model file not found/);
      await store.setState({ selectedModelPath: model });
      assert.equal(pm.getStatus().failure, undefined, "says nothing about another model");
      const draft = path.join(home, "draft.gguf");
      fs.writeFileSync(draft, miniGguf({ "general.architecture": { type: "string", value: "dflash" },
        "dflash.target_layers": { type: "u32[]", value: [1] } }));
      await store.setState({ selectedModelPath: draft });
      await assert.rejects(pm.start(), /DFlash draft.*cannot run on its own/);
      const running = pm as unknown as { stopServer: () => Promise<unknown> };
      const stop = running.stopServer;
      running.stopServer = async () => assert.fail("Reload should preserve the running server");
      await assert.rejects(pm.reload(), /DFlash draft.*cannot run on its own/);
      running.stopServer = stop;
      assert.throws(() => pm.describeCommandLine(), /DFlash draft.*cannot run on its own/);
      await store.setState({ selectedModelPath: missing });
      const again = pm.reserveLaunch();
      pm.releaseReservation(again);
      assert.equal(pm.getStatus().failure, undefined, "a new Start clears it");
      await assert.rejects(pm.start());
      await pm.stop(true);
      assert.equal(pm.getStatus().failure, undefined, "Stop clears it");
    } finally {
      await store.setState({ selectedModelPath: model });
    }
  });

  it("a later start is not affected by the earlier cancel", async () => {
    fs.rmSync(pidFile, { force: true });
    const starting = pm.start().catch((e: unknown) => e);
    for (let i = 0; i < 100 && !fs.existsSync(pidFile); i++) {
      await new Promise((r) => setTimeout(r, 50));
    }
    // Still waiting for HTTP, not cancelled by the previous stop.
    assert.equal(pm.getStatus().starting, true);
    for (let i = 0; i < 100 && !fs.existsSync(getLockPath()); i++) {
      await new Promise((r) => setTimeout(r, 20));
    }
    assert.equal(JSON.parse(fs.readFileSync(getLockPath(), "utf8")).loading, true, "other windows can tell it is loading");
    await pm.stop(true);
    assert.ok((await starting) instanceof LaunchCancelledError);
    assert.equal(pm.getStatus().failure, undefined, "a cancelled start did not fail");
  });
});

describe("readLogTail", () => {
  it("returns only the last bytes, starting at a full line", () => {
    const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "llama-aio-log-")), "server.log");
    const lines = Array.from({ length: 5000 }, (_, i) => `line ${i} ${"x".repeat(40)}`);
    fs.writeFileSync(file, lines.join("\n") + "\n");
    const tail = readLogTail(file, 1024);
    assert.ok(tail.length <= 1024);
    assert.match(tail, /^line \d+ x+\n/, "starts at a line boundary");
    assert.ok(tail.trimEnd().endsWith(`line 4999 ${"x".repeat(40)}`));
    assert.equal(readLogTail(path.join(path.dirname(file), "missing.log")), "");
  });
});
