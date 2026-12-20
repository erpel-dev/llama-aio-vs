import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import * as processIdentity from "../src/processIdentity";
import * as rocm from "../src/rocmRuntime";
import {
  InstallCancelledError,
  InstallDeferredError,
  LlamaInstaller,
  peekCachedLatestReleaseTag,
  peekVerifiedLatestReleaseTag,
  rememberLatestReleaseTag,
  resolveLatestReleaseTag,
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

describe("latest build per backend", { skip: process.platform !== "linux" || process.arch !== "x64" }, () => {
  const nightly = (tag: string, ...targets: string[]) => ({
    tag_name: tag,
    assets: targets.map(target => ({
      name: `llama-${tag}-bin-${target}`,
      browser_download_url: `https://github.com/ggml-org/llama.cpp/releases/download/${tag}/${target}`,
    })),
  });
  const newest = nightly("b13518", "win-rocm-10.0-x64.zip", "ubuntu-vulkan-x64.tar.gz");
  const compatible = nightly("b13468", "ubuntu-rocm-10.0-x64.tar.gz");

  it("offers and installs the newest Linux ROCm archive while Vulkan tracks the newest tag", async (t) => {
    const { installer, archive } = fixture(t);
    await installer.setBackend("rocm");
    t.mock.method(rocm, "rocmSupport", () => ({ available: true }));
    t.mock.method(processIdentity, "findLlamaServerPidsUsingDir", () => []);
    const urls: string[] = [];
    t.mock.method(globalThis, "fetch", async (url: string) => {
      urls.push(url);
      if (url.includes("/releases?")) {
        return Response.json([newest, nightly("b13467", "ubuntu-rocm-10.0-x64.tar.gz"), compatible]);
      }
      if (url.endsWith("/tags/b13518")) return Response.json(newest);
      if (url.endsWith("/tags/b13468")) return Response.json(compatible);
      return new Response(fs.readFileSync(archive));
    });
    assert.equal((await installer.getUpdateCheck(true)).latestTag, "b13468");
    assert.equal(installer.peekUpdateCheck().latestTag, "b13468");
    await installer.installOrUpgrade(undefined, "rocm", { deferIfServerRunning: true });
    assert.ok(urls.includes(compatible.assets[0].browser_download_url));
    assert.equal(installer.readBackendVersion().tag, "b13468");
    assert.equal(installer.peekUpdateCheck().updateAvailable, false);
    assert.equal(peekVerifiedLatestReleaseTag("rocm"), "b13468");
    await installer.setBackend("vulkan");
    assert.equal((await installer.getUpdateCheck(false)).latestTag, "b13518");
    await installer.setBackend("rocm");
    assert.equal(installer.peekUpdateCheck().latestTag, "b13468");

    // Explicit requests must never substitute another tag.
    await assert.rejects(installer.installByTag("b13518"), /No rocm archive.*b13518/);
    assert.equal(installer.readBackendVersion().tag, "b13468");
  });

  it("looks beyond the first page, and cancellation stops the search", async (t) => {
    const requests = t.mock.method(globalThis, "fetch", async (url: string) => {
      if (!url.includes("page=2")) return Response.json(Array(30).fill(newest));
      return Response.json([compatible]);
    });
    assert.equal(await resolveLatestReleaseTag(undefined, "rocm"), "b13468");
    assert.equal(requests.mock.callCount(), 2);
    const cancelled = new AbortController();
    requests.mock.mockImplementationOnce(async () => {
      cancelled.abort();
      return Response.json(Array(30).fill(newest));
    });
    await assert.rejects(resolveLatestReleaseTag(cancelled.signal, "rocm"), InstallCancelledError);
    assert.equal(requests.mock.callCount(), 3);
  });

  it("never downgrades and never treats a missing archive as an available update", async (t) => {
    const { installer } = fixture(t);
    await installer.setBackend("rocm");
    t.mock.method(installer, "readBackendVersion", () => ({ tag: "b13500" }));
    const requests = t.mock.method(globalThis, "fetch", async () => Response.json([newest, compatible]));
    assert.equal(await installer.installOrUpgrade(undefined, "rocm", { force: true }), "b13500");
    assert.equal(requests.mock.callCount(), 1);
    requests.mock.mockImplementation(async () => Response.json([newest]));
    const check = await installer.getUpdateCheck(true);
    assert.equal(check.updateAvailable, false);
    assert.equal(check.checkFailed, true);
    assert.deepEqual(installer.peekUpdateCheck(), check);
    assert.deepEqual(await installer.getUpdateCheck(false), check);
    assert.equal(requests.mock.callCount(), 2);
    assert.equal(check.noMatchingBuild, "No rocm build for linux/x64 in the last 150 nightlies.");
    // Install right after the check reuses its answer instead of paging again.
    await assert.rejects(installer.installOrUpgrade(), /No rocm archive for linux\/x64/);
    assert.equal(requests.mock.callCount(), 2);
  });
});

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
    rememberLatestReleaseTag("b200", true, "cpu");
    await installer.installFromArchive(archive, { uiBackend: "cpu" });
    assert.match(fs.readFileSync(path.join(live, "llama-server"), "utf8"), /new/);
    assert.equal(peekVerifiedLatestReleaseTag("cpu"), "b200", "a later diagnosis knows b200 is the newest release");
  });

  it("records a tag newer than the lookup as unverified", async (t) => {
    const { installer, archive } = fixture(t);
    t.mock.method(processIdentity, "findLlamaServerPidsUsingDir", () => []);
    t.mock.method(processIdentity, "stopLlamaServersUsingDir", async () => []);
    rememberLatestReleaseTag("b150", true, "cpu");
    await installer.installFromArchive(archive, { uiBackend: "cpu" });
    assert.equal(peekCachedLatestReleaseTag("cpu"), "b200");
    assert.equal(peekVerifiedLatestReleaseTag("cpu"), undefined);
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
