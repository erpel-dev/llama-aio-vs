// Failed-launch reporting: the llama.cpp update offer and its guards.
// Runs the compiled module with a stub `vscode`.
//   npm test -w llama-aio-vs
const assert = require("node:assert/strict");
const { describe, it, beforeEach } = require("node:test");
const Module = require("module");
const path = require("path");

const toasts = [];
let nextPick;
const origResolve = Module._resolveFilename;
Module._resolveFilename = function (request, ...rest) {
  return request === "vscode" ? "vscode" : origResolve.call(this, request, ...rest);
};
require.cache.vscode = {
  id: "vscode", filename: "vscode", loaded: true,
  exports: {
    window: {
      createOutputChannel: () => ({ appendLine() {}, show() {}, dispose() {} }),
      showErrorMessage: async (msg, ...items) => { toasts.push({ msg, items }); return nextPick?.(items); },
      showWarningMessage: async () => undefined,
      setStatusBarMessage: () => undefined,
    },
    workspace: {}, env: {}, Uri: { file: (fsPath) => ({ fsPath }) },
  },
};
const { initServerDiagnostics, reportLaunchFailure } = require(path.join(__dirname, "..", "out-harness", "serverDiagnostics.js"));

const QWEN4_LOG = "llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'";
let launchLog = "";
initServerDiagnostics({ readRecentLogLines: () => QWEN4_LOG, readLaunchLogLines: () => launchLog });

function context(extra = {}) {
  const ctx = { installed: { tag: "b12900" }, latestTag: undefined, launchStartedAt: Date.now(), updates: 0, ...extra };
  ctx.updateAndRetry = async () => { ctx.updates++; };
  return ctx;
}

describe("reportLaunchFailure llama.cpp update offer", () => {
  beforeEach(() => { toasts.length = 0; nextPick = undefined; launchLog = ""; });

  it("explains an old build's loader error and updates on request", async () => {
    launchLog = QWEN4_LOG;
    nextPick = (items) => items[0];
    const ctx = context();
    await reportLaunchFailure("Start failed", new Error("llama-server exited"), undefined, ctx);
    assert.match(toasts[0].msg, /does not know the model's tokenizer \("qwen4"\)\. The model is newer than this llama\.cpp build\./);
    assert.deepEqual(toasts[0].items, ["Update llama.cpp & retry", "Show output"]);
    await new Promise((r) => setImmediate(r));
    assert.equal(ctx.updates, 1);
  });

  it("does not diagnose a previous server's log for a failure before spawn", async () => {
    launchLog = ""; // The log predates this launch.
    const ctx = context();
    await reportLaunchFailure("Start failed", new Error("Model file not found: /m/missing.gguf"), undefined, ctx);
    assert.equal(toasts.length, 1);
    assert.match(toasts[0].msg, /Model file not found/);
    assert.deepEqual(toasts[0].items, ["Show output"]);
    assert.equal(ctx.updates, 0);
  });

  it("does not update when a PATH notification is dismissed", async () => {
    launchLog = QWEN4_LOG;
    nextPick = () => undefined; // Closed with the X.
    const ctx = context({ pathBackend: true, installed: { binaryVersion: "version: 1.1.0-dev (build 12900, commit abc)" } });
    await reportLaunchFailure("Start failed", new Error("llama-server exited"), undefined, ctx);
    assert.deepEqual(toasts[0].items, ["Show output"]);
    assert.match(toasts[0].msg, /Update the system llama-server package/);
    await new Promise((r) => setImmediate(r));
    assert.equal(ctx.updates, 0);
  });

  it("only rules out an update against a looked-up latest release", async () => {
    launchLog = QWEN4_LOG;
    await reportLaunchFailure("Start failed", new Error("exited"), undefined, context({ installed: { tag: "b13002" }, latestTag: "b13002" }));
    assert.match(toasts[0].msg, /Even the newest llama\.cpp release \(b13002\) cannot load it yet/);
    assert.deepEqual(toasts[0].items, ["Show output"]);
    toasts.length = 0;
    // No verified latest tag (e.g. the cache was seeded by installing an older tag): offer the update.
    await reportLaunchFailure("Start failed", new Error("exited"), undefined, context({ installed: { tag: "b12900" }, latestTag: undefined }));
    assert.deepEqual(toasts[0].items, ["Update llama.cpp & retry", "Show output"]);
  });
});
