import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import * as processIdentity from "../src/processIdentity";
import {
  InstallDeferredError,
  LlamaInstaller,
  peekCachedLatestReleaseTag,
  peekVerifiedLatestReleaseTag,
  rememberLatestReleaseTag,
} from "../src/llamaInstaller";
import { logStartedAt, ProcessManager } from "../src/processManager";
import type { SettingsStore } from "../src/settings";

/**
 * Point the data root (`~/.llama-aio-vs`) at `root` for one test. `os.homedir()`
 * reads `HOME` on POSIX and `USERPROFILE` on Windows, so both are set.
 */
function withHome(t: { after(fn: () => void): void }, root: string): void {
  for (const key of ["HOME", "USERPROFILE"] as const) {
    const prev = process.env[key];
    process.env[key] = root;
    t.after(() => {
      if (prev === undefined) delete process.env[key];
      else process.env[key] = prev;
    });
  }
  assert.equal(os.homedir(), root);
}

/** A temp home with an installed CPU build and a newer archive to install over it. */
function fixture(t: { after(fn: () => void): void }) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "llama-unattended-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  withHome(t, root);
  const installRoot = path.join(root, "install");
  const live = path.join(installRoot, "cpu", "bin");
  fs.mkdirSync(live, { recursive: true });
  fs.writeFileSync(path.join(live, "llama-server"), "#!/bin/sh\necho 'version: 1 (old)'\n", { mode: 0o755 });
  fs.writeFileSync(path.join(installRoot, "cpu", "VERSION"), "b100\nasset=old.zip\nbackend=cpu\n");
  const src = path.join(root, "src", "build", "bin");
  fs.mkdirSync(src, { recursive: true });
  fs.writeFileSync(path.join(src, "llama-server"), "#!/bin/sh\necho 'version: 200 (new)'\n", { mode: 0o755 });
  const archive = path.join(root, "llama-b200-bin-ubuntu-x64.tar.gz");
  execFileSync("tar", ["-czf", archive, "-C", path.join(root, "src"), "build"]);
  const config = new Map<string, unknown>([["installDir", installRoot], ["backend", "cpu"]]);
  const store = {
    getConfig: () => ({ get: (k: string) => config.get(k), update: async (k: string, v: unknown) => void config.set(k, v) }),
  } as unknown as SettingsStore;
  return { installer: new LlamaInstaller(store), live, archive, installRoot };
}

describe("unattended llama.cpp install", { skip: process.platform === "win32" }, () => {
  it("leaves the install untouched when a llama-server runs from it", async (t) => {
    const { installer, live, archive, installRoot } = fixture(t);
    t.mock.method(processIdentity, "findLlamaServerPidsUsingDir", () => [4242]);
    const stop = t.mock.method(processIdentity, "stopLlamaServersUsingDir", async () => []);
    await assert.rejects(
      installer.installFromArchive(archive, { uiBackend: "cpu", deferIfServerRunning: true }),
      (e: unknown) => e instanceof InstallDeferredError && e.pids[0] === 4242
    );
    assert.equal(stop.mock.callCount(), 0, "no server was stopped");
    assert.match(fs.readFileSync(path.join(live, "llama-server"), "utf8"), /old/);
    assert.deepEqual(fs.readdirSync(path.join(installRoot, "cpu")).filter((n) => n.startsWith("bin.new-")), []);
  });

  it("installs when nothing runs from it, without stopping anything", async (t) => {
    const { installer, live, archive } = fixture(t);
    t.mock.method(processIdentity, "findLlamaServerPidsUsingDir", () => []);
    const stop = t.mock.method(processIdentity, "stopLlamaServersUsingDir", async () => []);
    await installer.installFromArchive(archive, { uiBackend: "cpu", deferIfServerRunning: true });
    assert.equal(stop.mock.callCount(), 0, "a server started after the scan is never stopped");
    assert.match(fs.readFileSync(path.join(live, "llama-server"), "utf8"), /new/);
  });

  it("still stops servers for an install the user started", async (t) => {
    const { installer, live, archive } = fixture(t);
    t.mock.method(processIdentity, "findLlamaServerPidsUsingDir", () => [4242]);
    const stop = t.mock.method(processIdentity, "stopLlamaServersUsingDir", async () => [4242]);
    await installer.installFromArchive(archive, { uiBackend: "cpu" });
    assert.equal(stop.mock.callCount(), 1);
    assert.match(fs.readFileSync(path.join(live, "llama-server"), "utf8"), /new/);
  });
});

describe("release cache after an install", { skip: process.platform === "win32" }, () => {
  it("keeps the verification when the verified latest tag is installed", async (t) => {
    const { installer, live, archive } = fixture(t);
    t.mock.method(processIdentity, "findLlamaServerPidsUsingDir", () => []);
    t.mock.method(processIdentity, "stopLlamaServersUsingDir", async () => []);
    rememberLatestReleaseTag("b200", true);
    await installer.installFromArchive(archive, { uiBackend: "cpu" });
    assert.match(fs.readFileSync(path.join(live, "llama-server"), "utf8"), /new/);
    assert.equal(peekVerifiedLatestReleaseTag(), "b200", "a later diagnosis knows b200 is the newest release");
  });

  it("records a tag newer than the lookup as unverified", async (t) => {
    const { installer, archive } = fixture(t);
    t.mock.method(processIdentity, "findLlamaServerPidsUsingDir", () => []);
    t.mock.method(processIdentity, "stopLlamaServersUsingDir", async () => []);
    rememberLatestReleaseTag("b150", true);
    await installer.installFromArchive(archive, { uiBackend: "cpu" });
    assert.equal(peekCachedLatestReleaseTag(), "b200");
    assert.equal(peekVerifiedLatestReleaseTag(), undefined);
  });
});

describe("launch-scoped server log", () => {
  it("parses the start header", () => {
    assert.equal(logStartedAt("# llama-aio-vs start 2026-12-05T03:00:00.000Z\n# mode=background\n"), Date.parse("2026-12-05T03:00:00.000Z"));
    assert.equal(logStartedAt("load_model: something\n"), undefined);
  });

  it("returns only a log written by this launch", (t) => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "llama-launch-log-"));
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));
    withHome(t, root);
    const pm = Object.create(ProcessManager.prototype) as ProcessManager;
    const logDir = path.join(root, ".llama-aio-vs", "runtime");
    fs.mkdirSync(logDir, { recursive: true });
    const logPath = path.join(logDir, "llama-server.log");
    const at = Date.parse("2026-12-05T03:00:00.000Z");
    fs.writeFileSync(logPath, `# llama-aio-vs start ${new Date(at).toISOString()}\nunknown pre-tokenizer type: 'qwen4'\n`);
    assert.match(pm.readLaunchLogLines(at), /qwen4/);
    assert.equal(pm.readLaunchLogLines(at + 1), "", "an older log is not this launch's");
    fs.writeFileSync(logPath, "no header\n");
    assert.equal(pm.readLaunchLogLines(0), "");
  });
});
