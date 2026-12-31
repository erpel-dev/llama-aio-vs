// Message-level tests for the sidebar provider (estimate, fit preset, discard, spill
// confirmation). Runs the compiled provider with a stub `vscode` module.
//   npm test -w llama-aio-vs
const assert = require("node:assert/strict");
const { describe, it, beforeEach } = require("node:test");
const Module = require("module");
const path = require("path");
const fs = require("node:fs");
const os = require("node:os");
const http = require("node:http");

const shown = [];
let copilotChatInstalled = true;
const origResolve = Module._resolveFilename;
Module._resolveFilename = function (request, ...rest) {
  return request === "vscode" ? "vscode" : origResolve.call(this, request, ...rest);
};
let lastPanel;
require.cache.vscode = {
  id: "vscode",
  filename: "vscode",
  loaded: true,
  exports: {
    window: {
      showWarningMessage: async (msg, opts) => {
        shown.push({ msg, modal: !!(opts && opts.modal) });
        return undefined;
      },
      showInformationMessage: async () => undefined,
      showErrorMessage: async () => undefined,
      showOpenDialog: async () => undefined,
      showInputBox: async () => undefined,
      // Attachment pickers list library files first; by default tests take "Browse…".
      showQuickPick: async (items) => items.find((i) => i.browse),
      withProgress: async (_o, fn) => fn({ report() {} }),
      // Advanced settings tab: a fake panel whose messages tests can drive.
      createWebviewPanel: () => {
        const panel = {
          posted: [],
          webview: {
            options: {}, html: "", cspSource: "",
            asWebviewUri: (u) => ({ toString: () => u.fsPath }),
            postMessage: (m) => { panel.posted.push(m); return Promise.resolve(true); },
            onDidReceiveMessage: (h) => { panel.handler = h; return { dispose() {} }; },
          },
          onDidDispose: (h) => { panel.dispose = h; return { dispose() {} }; },
          reveal() { panel.revealed = (panel.revealed || 0) + 1; },
        };
        lastPanel = panel;
        return panel;
      },
    },
    workspace: {},
    commands: { executeCommand: async () => undefined },
    env: {},
    UIKind: { Desktop: 1, Web: 2 },
    extensions: { getExtension: (id) => (copilotChatInstalled && id === "GitHub.copilot-chat" ? {} : undefined) },
    QuickPickItemKind: { Separator: -1, Default: 0 },
    Uri: { file: fsPath => ({ fsPath }), joinPath: (base, ...parts) => ({ fsPath: path.join(base.fsPath, ...parts) }) },
    ProgressLocation: {},
    lm: undefined,
    LanguageModelChatMessage: undefined,
    LanguageModelTextPart: undefined,
    CancellationTokenSource: undefined,
    ViewColumn: {},
    EventEmitter: class {},
  },
};

const core = require("@llama-aio/core");
const { SettingsViewProvider } = require(path.join(__dirname, "..", "out-harness", "settingsView.js"));

it("an open managed gateway stops forwarding in remote mode and resumes in local mode", async (t) => {
  const seen = [];
  const server = http.createServer((req, res) => { seen.push(req.headers.authorization); res.end("ok"); });
  await new Promise(r => server.listen(0, "127.0.0.1", r));
  let remote = false;
  const provider = Object.create(SettingsViewProvider.prototype);
  provider.store = { isRemote: () => remote, getEndpoint: () => `http://127.0.0.1:${server.address().port}` };
  t.after(() => { provider.dispose(); server.close(); });
  const url = await provider.ensureWebUiGateway();
  // The test uses its own key, never the user's managed credential.
  provider.webUiGateway.options.apiKey = () => "synthetic-test-key";
  const request = () => new Promise((resolve, reject) => {
    http.get(url + "props", res => { res.resume(); res.on("end", () => resolve(res.statusCode)); }).on("error", reject);
  });
  assert.equal(await request(), 200);
  remote = true;
  assert.equal(await request(), 502);
  assert.deepEqual(seen, ["Bearer synthetic-test-key"]);
  remote = false;
  assert.equal(await request(), 200);
  assert.equal(seen.length, 2);
});

describe("removal through a symlinked models directory", () => {
  for (const role of ["main", "mmproj", "draft"]) {
    it(`stops before deleting and clears the ${role} path after unlink`, async (t) => {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-remove-alias-"));
      t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
      const real = path.join(dir, "real"); fs.mkdirSync(real);
      const alias = path.join(dir, "models"); fs.symlinkSync(real, alias, "junction");
      const target = path.join(real, "target.gguf"); fs.writeFileSync(target, "GGUF");
      const selected = path.join(alias, "target.gguf");
      let state = {
        selectedModelPath: role === "main" ? selected : "/other/model.gguf",
        modelCapabilities: { path: selected }, modelMaxContext: 8192,
        loadSettings: { ...core.DEFAULT_LOAD_SETTINGS,
          mmprojPath: role === "mmproj" ? selected : "",
          draftModelPath: role === "draft" ? selected : "" },
      };
      const events = [];
      await SettingsViewProvider.prototype.removeOwnedQuant.call({
        store: { getConfig: () => ({ get: key => key === "modelsDir" ? alias : undefined }),
          getState: () => state, setState: async patch => { state = { ...state, ...patch }; } },
        processManager: { getStatus: () => ({ running: true, modelPath: state.selectedModelPath }),
          stop: async force => { assert.equal(force, true); events.push("stop"); } },
        deleteOwnedFile: async file => { events.push("delete"); fs.unlinkSync(file); },
        removeEmptyOwnedDir: async () => undefined, pushState: async () => undefined,
      }, selected, []);
      assert.deepEqual(events, ["stop", "delete"]);
      assert.equal(fs.existsSync(selected), false);
      if (role === "main") {
        assert.equal(state.selectedModelPath, "");
        assert.equal(state.modelCapabilities, undefined);
        assert.equal(state.modelMaxContext, undefined);
      } else {
        assert.equal(state.selectedModelPath, "/other/model.gguf");
        assert.equal(state.loadSettings[role === "mmproj" ? "mmprojPath" : "draftModelPath"], "");
      }
    });
  }
});

describe("model removal", () => {
  it("deletes the files permanently instead of moving them to the trash", async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-remove-permanent-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const target = path.join(dir, "model.gguf");
    fs.writeFileSync(target, "GGUF");
    const trashCalls = [];
    const vscode = require("vscode");
    const priorFs = vscode.workspace && vscode.workspace.fs;
    if (vscode.workspace) vscode.workspace.fs = { delete: async (...a) => { trashCalls.push(a); } };
    t.after(() => { if (vscode.workspace) vscode.workspace.fs = priorFs; });
    let state = { selectedModelPath: "/other/model.gguf", loadSettings: { ...core.DEFAULT_LOAD_SETTINGS } };
    await SettingsViewProvider.prototype.removeOwnedQuant.call({
      store: { getConfig: () => ({ get: key => key === "modelsDir" ? dir : undefined }),
        getState: () => state, setState: async patch => { state = { ...state, ...patch }; } },
      processManager: { getStatus: () => ({ running: false }), stop: async () => undefined },
      deleteOwnedFile: SettingsViewProvider.prototype.deleteOwnedFile,
      removeEmptyOwnedDir: async () => undefined, pushState: async () => undefined,
    }, target, []);
    assert.equal(fs.existsSync(target), false);
    assert.deepEqual(trashCalls, []);
  });
});

describe("deleting only what was confirmed", () => {
  // Review scenario: shard 2 finishes downloading while the confirmation for
  // shard 1 alone is open. Nothing unconfirmed may be deleted.
  const setup = (t, answers) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-remove-confirm-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const first = path.join(dir, "test-model-00001-of-00002.gguf");
    const second = path.join(dir, "test-model-00002-of-00002.gguf");
    fs.writeFileSync(first, "GGUF");
    const window = require("vscode").window;
    const prior = window.showWarningMessage;
    const prompts = [];
    window.showWarningMessage = async (msg, _opts, ...buttons) => {
      prompts.push(msg);
      if (prompts.length === 1) fs.writeFileSync(second, "GGUF");
      const answer = answers[prompts.length - 1];
      return typeof answer === "function" ? answer(buttons) : answer;
    };
    t.after(() => { window.showWarningMessage = prior; });
    let state = { selectedModelPath: first, loadSettings: { ...core.DEFAULT_LOAD_SETTINGS } };
    const host = {
      store: { getConfig: () => ({ get: key => key === "modelsDir" ? dir : undefined }),
        getState: () => state, setState: async patch => { state = { ...state, ...patch }; } },
      processManager: { getStatus: () => ({ running: false }), stop: async () => undefined },
      deleteOwnedFile: SettingsViewProvider.prototype.deleteOwnedFile,
      removeEmptyOwnedDir: async () => undefined, pushState: async () => undefined,
    };
    host.removeOwnedQuant = SettingsViewProvider.prototype.removeOwnedQuant;
    return { first, second, prompts, host };
  };

  it("asks again and keeps every file when the new set is declined", async (t) => {
    const { first, second, prompts, host } = setup(t, ["Delete", undefined]);
    await SettingsViewProvider.prototype.removeSelectedModel.call(host);
    assert.equal(prompts.length, 2);
    assert.match(prompts[1], /changed while you were confirming.*test-model-00002-of-00002\.gguf/);
    assert.equal(fs.existsSync(first), true);
    assert.equal(fs.existsSync(second), true);
  });

  it("deletes the new set once it is confirmed", async (t) => {
    const { first, second, prompts, host } = setup(t, ["Delete", (buttons) => buttons[0]]);
    await SettingsViewProvider.prototype.removeSelectedModel.call(host);
    assert.equal(prompts.length, 2);
    assert.equal(fs.existsSync(first), false);
    assert.equal(fs.existsSync(second), false);
  });

  it("deletes without asking again when the library dialog listed every shard", async (t) => {
    const { first, second, prompts, host } = setup(t, []);
    fs.writeFileSync(second, "GGUF");
    await host.removeOwnedQuant(first, [], [first, second]);
    assert.equal(prompts.length, 0);
    assert.equal(fs.existsSync(first), false);
    assert.equal(fs.existsSync(second), false);
  });
});

describe("partial download cleanup", () => {
  for (const startDuringConfirmation of [false, true]) {
    it(`preserves a transfer${startDuringConfirmation ? " started during confirmation" : " already running"}`, async (t) => {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-clean-active-"));
      let response;
      const server = http.createServer((_req, res) => {
        response = res;
        res.writeHead(200, { "Content-Length": 2 }); res.write("a");
      });
      await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
      const dest = path.join(dir, "active.gguf");
      const orphan = path.join(dir, "orphan.gguf.partial");
      const spec = { dest, label: "active", expectedSize: 2, url: `http://127.0.0.1:${server.address().port}` };
      let job;
      t.after(async () => {
        if (job) core.downloadManager.cancel(job.job.id);
        server.closeAllConnections();
        await new Promise(resolve => server.close(resolve));
        core.downloadManager.clearFinished();
        fs.rmSync(dir, { recursive: true, force: true });
      });
      const waitFor = async check => {
        const until = Date.now() + 2000;
        while (!check()) {
          assert.ok(Date.now() < until, "transfer did not start");
          await new Promise(resolve => setTimeout(resolve, 5));
        }
      };
      if (startDuringConfirmation) fs.writeFileSync(dest + ".partial", "z");
      else {
        job = core.downloadManager.enqueue(spec);
        await waitFor(() => fs.existsSync(dest + ".partial") && fs.statSync(dest + ".partial").size === 1);
        fs.writeFileSync(orphan, "unused");
      }
      const removed = [];
      t.mock.method(require("vscode").window, "showWarningMessage", async () => {
        if (startDuringConfirmation) job = core.downloadManager.enqueue(spec);
        return "Clean";
      });
      await SettingsViewProvider.prototype.cleanPartialDownloads.call({
        store: { getConfig: () => ({ get: key => key === "modelsDir" ? dir : undefined }) },
        deleteOwnedFile: async file => { removed.push(file); await fs.promises.rm(file); },
        pushState: async () => undefined,
      });
      assert.deepEqual(removed, startDuringConfirmation ? [] : [orphan]);
      assert.equal(fs.existsSync(dest + ".partial"), true);
      await waitFor(() => !!response);
      response.end("b");
      await job.done;
      assert.equal(fs.readFileSync(dest, "utf8"), "ab");
    });
  }
});

const GiB = 1024 ** 3;
const caps = {
  path: "/m/Test-27B-Q4_K_M.gguf",
  name: "Test 27B",
  architecture: "qwen3",
  fileSizeBytes: 11 * GiB,
  blockCount: 48,
  embeddingLength: 5120,
  attentionHeadCount: 40,
  attentionHeadCountKv: 8,
  keyLength: 128,
  valueLength: 128,
  maxContextLength: 262144,
  isMoe: false,
};
const gpus = [
  { totalBytes: 16 * GiB, usedBytes: 1 * GiB, name: "AMD Radeon RX 9070", index: 0, llamaDeviceId: "Vulkan0", source: "test" },
  { totalBytes: 16 * GiB, usedBytes: 0, name: "AMD Radeon RX 9060 XT", index: 1, llamaDeviceId: "Vulkan1", source: "test" },
];

function setup(loadOverrides = {}, remoteInfo, serverFeatures = core.NO_SERVER_FEATURES, modelCaps = caps, opts = {}) {
  let state = {
    selectedModelPath: caps.path,
    modelCapabilities: modelCaps,
    loadSettings: { ...core.DEFAULT_LOAD_SETTINGS, contextLength: 65536, splitMode: "none", ...loadOverrides },
    requestSettings: { ...core.DEFAULT_REQUEST_SETTINGS },
  };
  const config = new Map([["launchMode", "externalTerminal"]]);
  if (opts.modelsDir) config.set("modelsDir", opts.modelsDir);
  const loraApplied = [];
  const launched = {
    modelPath: opts.store ? opts.store.getState().selectedModelPath : caps.path,
    loadSettings: JSON.parse(JSON.stringify(opts.cpu ? core.normalizeLoadSettingsForCpuBackend(state.loadSettings) : (opts.store || { getState: () => state }).getState().loadSettings)),
    launchMode: "externalTerminal",
    startedAt: new Date().toISOString(),
  };
  const store = opts.store || {
    getState: () => state,
    getConfig: () => ({ get: (k) => config.get(k), update: async (k, v) => void config.set(k, v) }),
    updateLoadSettings: async (p) => {
      state = { ...state, loadSettings: { ...state.loadSettings, ...p } };
    },
    updateRequestSettings: async (p) => {
      state = { ...state, requestSettings: { ...state.requestSettings, ...p } };
    },
    applySelectedModel: async () => state,
    // Without saved profiles: the profile tests use a real SettingsStore.
    getProfilesView: () => undefined,
    getActiveProfile: () => undefined,
    getProfileName: (_model, launched) => launched.name,
    ensureAutoProfile: async () => false,
    restoreLaunched: async (load, _profile, options) => store.updateLoadSettings(
      options?.cpuBackend ? { ...load, ...core.pickCpuIgnoredFields(state.loadSettings) } : load),
    isPromptReplacementsEnabled: () => false,
    isWikipediaLookupEnabled: () => false,
    isDuplicateToolCallGuardEnabled: () => false,
    getEndpoint: () => "http://127.0.0.1:8742",
    isRemote: () => !!remoteInfo,
    getServerPreferences: () => ({
      mode: remoteInfo ? "remote" : "local",
      remoteUrl: "",
      remoteLabel: "",
      lastRemoteModelId: "",
      plainHttpConfirmed: [],
    }),
    getServerTarget: () => ({ mode: remoteInfo ? "remote" : "local", baseUrl: "http://127.0.0.1:8742", label: "this machine" }),
  };
  const pm = {
    getStatus: () => ({ running: true, starting: false, pid: 1, endpoint: "http://127.0.0.1:8742", message: "Running", configDirty: JSON.stringify(store.getState().loadSettings) !== JSON.stringify(launched.loadSettings) }),
    refreshStatus: async () => pm.getStatus(),
    isHttpReady: async () => true,
    resolveBinary: () => "",
    getServerFeatures: async () => ({ ...serverFeatures }),
    applyLoraScales: async () => {
      if (opts.loraFails) throw new Error("server said no");
      const wanted = store.getState().loadSettings.loraAdapters || [];
      loraApplied.push(JSON.parse(JSON.stringify(wanted)));
      launched.loadSettings.loraAdapters = launched.loadSettings.loraAdapters.map(a => wanted.find(w => w.path === a.path) ?? a);
    },
    isCpuBackend: () => !!opts.cpu,
    effectiveLaunchMode: () => config.get("launchMode") === "background" ? "background" : "externalTerminal",
    launchModeFallbackReason: () => undefined,
    getLaunchedConfig: () => launched,
    claimLaunch: () => ({}),
    releaseLaunch() {},
    remote: { current: () => remoteInfo, nextRetryAt: () => undefined },
  };
  const installer = {
    getInstalledInfo: () => ({ activeBackend: "vulkan", tag: "b1" }),
    getInstalledInfoCached() {
      return this.getInstalledInfo();
    },
    getUiBackendOptions: () => [],
    resolveActiveUiBackend: () => "vulkan",
    peekUpdateCheck: () => ({ pending: false }),
    getUpdateCheck: async () => ({ pending: false }),
  };
  const perf = { get: () => perf.now || {}, detailLines: () => [], hasLastRequestContext: () => false, hasLastResponseTrace: () => false, setSpeculativeMode() {}, setTarget() {}, getTarget() { return undefined; } };
  const posted = [];
  let handler, visibility, visible = true;
  const provider = new SettingsViewProvider(
    { fsPath: path.join(__dirname, "..") },
    store,
    pm,
    installer,
    perf,
    async () => undefined,
    opts.actions || {},
    () => undefined
  );
  // Deterministic GPUs instead of probing the test machine.
  provider.detectGpusForEstimate = () => gpus;
  provider.resolveWebviewView(
    {
      webview: {
        options: {},
        html: "",
        cspSource: "",
        asWebviewUri: (u) => ({ toString: () => u.fsPath }),
        postMessage: (m) => {
          posted.push(m);
          return Promise.resolve(true);
        },
        onDidReceiveMessage: (h) => {
          handler = h;
          return { dispose() {} };
        },
      },
      onDidDispose: () => ({ dispose() {} }),
      onDidChangeVisibility: (h) => { visibility = h; return { dispose() {} }; },
      get visible() { return visible; },
    },
    {},
    {}
  );
  const setVisible = (value) => { visible = value; visibility(); };
  return { setVisible, pm, send: (m) => handler(m), posted, getState: () => store.getState(), launched, perf, opts, provider, loraApplied };
}

describe("PLE attachment controls", () => {
  it("renders the real sidebar bundle through pick, clear, missing-file and old-build states", async t => {
    const { JSDOM } = require("jsdom");
    const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
    const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true, url: "https://preview.invalid" });
    t.after(() => dom.window.close());
    const sent = [];
    dom.window.acquireVsCodeApi = () => ({ postMessage: m => sent.push(m), getState: () => null, setState() {} });
    dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
    const ui = setup({}, undefined, { ...core.NO_SERVER_FEATURES, externalPle: "--shard" }, { ...caps, pleSupported: true });
    await ui.provider.pushState();
    const payload = ui.posted.filter(m => m.type === "state").at(-1).payload;
    const paint = patch => dom.window.dispatchEvent(new dom.window.MessageEvent("message", { data: { type: "state", payload: { ...payload, ...patch } } }));
    const el = id => dom.window.document.getElementById(id);
    paint({});
    assert.equal(el("pleName").textContent, "Built-in");
    assert.equal(el("pickPleBtn").disabled, false);
    el("pickPleBtn").click();
    assert.equal(sent.at(-1).type, "pickPle");
    paint({ pleTable: { supported: true, path: "/models/very-long-name-ple.gguf", bytes: 1024 } });
    assert.equal(el("pleName").textContent, "very-long-name-ple.gguf");
    assert.equal(el("clearPleBtn").classList.contains("hidden"), false);
    el("clearPleBtn").click();
    assert.equal(sent.at(-1).type, "clearPle");
    paint({ pleTable: { supported: true, path: "/missing.gguf", problem: "File not found" }, serverFeatures: core.NO_SERVER_FEATURES });
    assert.equal(el("pleHint").textContent, "File not found");
    assert.equal(el("pickPleBtn").disabled, true);
    assert.equal(el("clearPleBtn").disabled, false, "can detach after a binary downgrade");
    paint({ pleTable: { supported: true, missing: true }, memoryView: null });
    assert.equal(el("pleName").textContent, "Not attached");
    assert.equal(el("memVerdict").textContent, "Attach a PLE table to estimate memory.");
    paint({ pleTable: { supported: false, path: "" } });
    assert.equal(el("pleAttach").classList.contains("hidden"), true);
  });
  it("picks a table without replacing the model, lists Reload changes, and clears it", async t => {
    t.mock.method(require("vscode").window, "showOpenDialog", async () => [{ fsPath: "/m/ple-q8.gguf" }]);
    const ui = setup({}, undefined, { ...core.NO_SERVER_FEATURES, probed: true, externalPle: "--shard" }, { ...caps, pleSupported: true });
    await ui.send({ type: "pickPle" });
    assert.equal(ui.getState().selectedModelPath, caps.path);
    assert.equal(ui.getState().loadSettings.plePath, "/m/ple-q8.gguf");
    let payload = ui.posted.filter(m => m.type === "state").at(-1).payload;
    assert.ok(payload.changes.some(c => c.key === "plePath" && c.to === "ple-q8.gguf"));
    assert.equal(payload.pleTable.path, "/m/ple-q8.gguf");
    await ui.send({ type: "clearPle" });
    assert.equal(ui.getState().loadSettings.plePath, "");
    payload = ui.posted.filter(m => m.type === "state").at(-1).payload;
    assert.equal(payload.changes.some(c => c.key === "plePath"), false);
  });
  it("refuses unsupported and remote picks before opening a dialog", async t => {
    const dialog = t.mock.method(require("vscode").window, "showOpenDialog");
    await assert.rejects(setup().provider.pickPle(), /Update llama.cpp/);
    await assert.rejects(setup({}, { state: "ready" }).provider.pickPle(), /remote server/);
    assert.equal(dialog.mock.callCount(), 0);
  });
  it("rejects a pick when the connection changes while the file dialog is open", async t => {
    const ui = setup({}, undefined, { ...core.NO_SERVER_FEATURES, externalPle: "--shard" });
    t.mock.method(require("vscode").window, "showOpenDialog", async () => {
      ui.provider.store.isRemote = () => true;
      return [{ fsPath: "/m/ple.gguf" }];
    });
    await assert.rejects(ui.provider.pickPle(), /connection changed/);
    assert.equal(ui.getState().loadSettings.plePath, "");
  });
  it("leaves a selection unchanged when the dialog is cancelled", async () => {
    const ui = setup({ plePath: "/m/existing.gguf" }, undefined, { ...core.NO_SERVER_FEATURES, externalPle: "--ple" });
    await ui.provider.pickPle();
    assert.equal(ui.getState().loadSettings.plePath, "/m/existing.gguf");
  });
  it("discarding a pre-feature launch snapshot restores the built-in table", async () => {
    const ui = setup();
    delete ui.launched.loadSettings.plePath;
    await ui.send({ type: "saveLoad", payload: { plePath: "/m/new.gguf" }, silent: true });
    await ui.send({ type: "discardChanges" });
    assert.equal(ui.getState().loadSettings.plePath, "");
  });
});

describe("DFlash draft download", () => {
  it("recalculates the same search with unsaved GPU settings and ignores stale searches", async () => {
    const ui = setup({ speculativeMode: "dflash", gpuOffload: 99, contextLength: 4096 });
    await ui.send({ type: "ready" });
    const file = { path: "dflash-Test-27B-Q4_0.gguf", size: 6 * GiB, url: "fixture" };
    ui.provider.hf = () => ({
      listLocalModels: () => [],
      searchGgufModels: async () => [{ id: "fixture/Test-27B-GGUF" }],
      listGgufFiles: async () => [file],
      probeDraft: async () => ({ ...caps, path: file.path, architecture: "dflash", blockCount: 5, fileSizeBytes: file.size }),
    });
    await ui.send({ type: "findDflash", model: caps.path, requestId: 7 });
    assert.equal(ui.posted.find(m => m.type === "dflashChoices").choices.length, 1);
    const estimate = async (draftRequestId, splitMode) => {
      await ui.send({ type: "estimate", draftRequestId, seq: 1, payload: { splitMode, tensorSplit: "" } });
      return ui.posted.filter(m => m.type === "memoryEstimate").at(-1).drafts;
    };
    assert.equal(await estimate(6, "none"), undefined);
    const single = await estimate(7, "none");
    assert.equal(single.recommended, -1);
    assert.match(single.rows[0].detail, /both GPUs/);
    assert.equal((await estimate(7, "layer")).recommended, 0);
    assert.equal(ui.getState().loadSettings.splitMode, "none");
  });

  it("keeps the sidebar's pending edits when the draft request is rejected", async () => {
    const ui = setup({ speculativeMode: "off" });
    const payload = { contextLength: 4096, speculativeMode: "dflash" };
    // No search was run in this panel, so the index cannot be resolved.
    await ui.send({ type: "useDflash", model: caps.path, requestId: 7, index: 0, payload });
    assert.equal(ui.getState().loadSettings.contextLength, 4096);
    assert.equal(ui.getState().loadSettings.speculativeMode, "dflash");
    assert.deepEqual(ui.posted.filter(m => m.type === "dflashDone"),
      [{ type: "dflashDone", requestId: 7, note: "Find drafts again to refresh the list." }]);
  });

  it("explains how to use a draft downloaded with its model, and refuses a malformed draft choice", async t => {
    const ui = setup();
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dflash-combined-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const draftDest = path.join(dir, "dflash-Test-27B-Q4_0.gguf");
    fs.writeFileSync(draftDest, "GGUF");
    ui.provider.hf = () => ({ localDestFor: () => draftDest });
    const hfModule = require(path.join(__dirname, "..", "out-harness", "huggingFace.js"));
    const download = t.mock.method(hfModule, "downloadGgufSelection", async () => "/m/Test-27B-Q4_0.gguf");
    const selected = [];
    ui.provider.modelActions = { ...ui.provider.modelActions, selectModel: async (...args) => { selected.push(args); } };
    const { window } = require("vscode");
    const info = t.mock.method(window, "showInformationMessage", async () => undefined);
    const error = t.mock.method(window, "showErrorMessage", async () => undefined);
    await ui.provider.runLibraryDownload("fixture/Test-27B-GGUF", "Test-27B-Q4_0.gguf", { path: "dflash-Test-27B-Q4_0.gguf", size: 4 });
    assert.deepEqual(selected, [["/m/Test-27B-Q4_0.gguf", true]]);
    assert.match(info.mock.calls[0].arguments[0], /Downloaded DFlash draft dflash-Test-27B-Q4_0\.gguf\. Click it in the library/);
    await ui.provider.runLibraryDownload("fixture/Test-27B-GGUF", "Test-27B-Q4_0.gguf", { path: 5, size: "x" });
    assert.equal(download.mock.callCount(), 1);
    assert.match(error.mock.calls[0].arguments[0], /draft choice was invalid/);
  });
});

describe("Overthinking penalty in Advanced settings", () => {
  const open = async (t, ui, view) => {
    const { JSDOM } = require("jsdom");
    const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
    const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true, url: "https://preview.invalid" });
    t.after(() => dom.window.close());
    const doc = dom.window.document;
    doc.body.classList.add("view-" + view);
    const style = doc.createElement("style");
    style.textContent = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.css"), "utf8");
    doc.head.appendChild(style);
    const sent = [];
    dom.window.acquireVsCodeApi = () => ({ postMessage: m => sent.push(m), getState: () => null, setState() {} });
    dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
    await ui.provider.pushState();
    const paint = () => dom.window.dispatchEvent(new dom.window.MessageEvent("message", { data: JSON.parse(JSON.stringify(ui.posted.findLast(m => m.type === "state"))) }));
    paint();
    const shown = id => {
      for (let el = doc.getElementById(id); el && el !== doc.body; el = el.parentElement) {
        if (dom.window.getComputedStyle(el).display === "none") return false;
      }
      return true;
    };
    return { sent, paint, shown, window: dom.window, el: id => doc.getElementById(id) };
  };
  const wait = () => new Promise(r => setTimeout(r, 300));

  it("shows it only in the Advanced tab, saves just that change, and marks it as changed", async t => {
    const ui = setup();
    const sidebar = await open(t, ui, "sidebar");
    assert.equal(sidebar.shown("overthinkingPenalty"), false);
    assert.equal(sidebar.shown("openRemoteAdvancedBtn"), false);
    const adv = await open(t, ui, "advanced");
    assert.equal(adv.shown("overthinkingPenalty"), true);
    adv.el("overthinkingPenalty").click();
    await wait();
    assert.deepEqual(JSON.parse(JSON.stringify(adv.sent.at(-1))), { type: "saveRequest", payload: { overthinkingPenalty: true } });
    assert.equal(adv.el("overthinkingPenalty").closest(".toggle").classList.contains("changed"), true);
    await ui.send(adv.sent.at(-1));
    await ui.provider.pushState();
    sidebar.paint();
    assert.match(sidebar.el("copilotSum").textContent, /overthink −2/);
    sidebar.el("temperature").value = "0.3";
    sidebar.el("temperature").dispatchEvent(new sidebar.window.Event("change"));
    await wait();
    assert.deepEqual({ ...sidebar.sent.at(-1).payload }, { temperature: 0.3 }, "the sidebar cannot undo the Advanced tab's edit");
  });

  it("resets with Advanced settings, not with the sampling reset", async () => {
    const ui = setup();
    await ui.send({ type: "saveRequest", payload: { overthinkingPenalty: true, overthinkingPenaltyStrength: 3, temperature: 0.1 } });
    await ui.send({ type: "resetRequestDefaults" });
    assert.equal(ui.getState().requestSettings.temperature, core.DEFAULT_REQUEST_SETTINGS.temperature);
    assert.equal(ui.getState().requestSettings.overthinkingPenaltyStrength, 3);
    await ui.send({ type: "resetAdvancedLoad" });
    assert.equal(ui.getState().requestSettings.overthinkingPenalty, false);
    assert.equal(ui.getState().requestSettings.overthinkingPenaltyStrength, 2);
  });

  it("stays reachable on a remote server, without the settings that server owns", async t => {
    const ui = setup({}, { state: "ready", isLlamaCpp: true, url: "http://10.0.0.2:8080", probes: [] });
    const sidebar = await open(t, ui, "sidebar");
    assert.equal(sidebar.shown("openRemoteAdvancedBtn"), true);
    sidebar.el("openRemoteAdvancedBtn").click();
    assert.equal(sidebar.sent.at(-1).type, "openAdvanced");
    const adv = await open(t, ui, "advanced");
    assert.equal(adv.shown("overthinkingPenalty"), true);
    assert.equal(adv.shown("evalBatchSize"), false);
    adv.el("overthinkingPenalty").ownerDocument.body.classList.add("no-model");
    assert.equal(adv.shown("overthinkingPenalty"), true, "no local model is needed");
  });
});

const devices = { ...core.NO_SERVER_FEATURES, probed: true, mmprojDevice: true, draftDevice: true };
/** The real page, connected to the provider in both directions. */
async function page(t, load, features = devices, modelCaps = caps, cards = gpus, opts = {}) {
  const { JSDOM } = require("jsdom");
  const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
  const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true, url: "https://preview.invalid" });
  t.after(() => dom.window.close());
  const ui = setup(load, undefined, features, modelCaps, opts);
  ui.provider.detectGpusForEstimate = () => cards;
  const sent = [];
  let saved = null, work = Promise.resolve(), delivered = 0;
  const deliver = () => {
    for (; delivered < ui.posted.length; delivered++) {
      dom.window.dispatchEvent(new dom.window.MessageEvent("message", { data: JSON.parse(JSON.stringify(ui.posted[delivered])) }));
    }
  };
  dom.window.acquireVsCodeApi = () => ({
    postMessage: m => { sent.push(m); if (!/^pick(?!Profile)|openAdvanced/.test(m.type)) work = work.then(() => ui.send(JSON.parse(JSON.stringify(m)))).then(deliver); },
    getState: () => saved, setState: v => { saved = v; },
  });
  dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
  const el = id => dom.window.document.getElementById(id);
  // Saves are debounced by 280 ms.
  const settle = async () => { await work; await new Promise(r => setTimeout(r, 320)); await work; };
  await work;
  return {
    ui, sent, el, settle,
    /** A message that does not come from this page; its answers still reach it. */
    host: async m => { await ui.send(m); deliver(); await settle(); },
    load: () => ui.getState().loadSettings,
    row: id => [...el(id).children].map(b => b.textContent + (b.classList.contains("active") ? "*" : b.classList.contains("auto-hit") ? "~" : "")).join(" | "),
    click: async (id, label) => { [...el(id).children].find(b => b.textContent === label).click(); await settle(); },
    menu: async label => { [...el("draftMenu").children].find(b => b.firstChild.textContent === label).click(); await settle(); },
    hidden: id => el(id).classList.contains("hidden"),
  };
}

describe("DFlash drafts in the library", () => {
  /** Header-only GGUF, large enough for the library to list it. */
  function writeModel(file, arch, width) {
    const u32 = n => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
    const u64 = n => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; };
    const str = v => Buffer.concat([u64(Buffer.byteLength(v)), Buffer.from(v)]);
    const text = v => [u32(8), str(v)], num = v => [u32(4), u32(v)];
    const kv = [["general.architecture", text(arch)], ["general.name", text(path.basename(file, ".gguf"))], [arch + ".block_count", num(arch === "dflash" ? 2 : 32)],
      [arch + ".context_length", num(8192)], [arch + ".embedding_length", num(width)],
      ...(arch === "dflash" ? [["dflash.target_layers", [u32(9), u32(4), u64(2), u32(2), u32(30)]]] : [])];
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, Buffer.concat([u32(0x46554747), u32(3), u64(0), u64(kv.length), ...kv.flatMap(([k, v]) => [str(k), ...v]), Buffer.alloc(64)]));
    fs.truncateSync(file, 200 * 1024 * 1024);
    return file;
  }
  async function draftPage(t) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-draft-page-"));
    const config = new core.ConfigFile(path.join(dir, "config.json"));
    t.after(() => { config.dispose(); fs.rmSync(dir, { recursive: true, force: true }); core.invalidateModelLibraryCache(); });
    await config.setPreferences({ modelsDir: path.join(dir, "models"), installDir: path.join(dir, "install"), launchMode: "background" });
    const file = (repo, name, arch, width) => writeModel(path.join(dir, "models", repo, name), arch, width);
    const files = {
      host: file("acme__Example", "Example-8B-Q4_K_M.gguf", "llama", 4096),
      other: file("acme__Other", "Other-7B-Q4_K_M.gguf", "llama", 4096),
      draft: file("acme__Drafts", "dflash-Example-8B-Q4_K.gguf", "dflash", 4096),
      stray: file("acme__Stray", "dflash-Unknown-9B-Q4_K.gguf", "dflash", 4096),
    };
    core.invalidateModelLibraryCache();
    const store = new core.SettingsStore(config);
    store.detectCards = async () => ({ cpuOnly: false, gpus });
    await store.applySelectedModel(files.host, { cpuOnly: false });
    let p;
    const selected = [];
    p = await page(t, undefined, devices, caps, gpus, { store, actions: { selectModel: async f => {
      selected.push(f);
      await store.applySelectedModel(f, { cpuOnly: false });
      await p.ui.provider.pushState();
    } } });
    await p.host({ type: "ready" });
    const list = p.el("libraryList");
    const row = f => [...list.querySelectorAll(".lib-quant")].find(r => r.dataset.path === f);
    // The header pass that finds out which files are drafts runs after the state is shown.
    for (let i = 0; i < 40 && !row(files.stray).querySelector(".draft"); i++) await p.host({ type: "ready" });
    const window = list.ownerDocument.defaultView;
    return { ...p, store, files, selected, list, row, window,
      message: data => window.dispatchEvent(new window.MessageEvent("message", { data: JSON.parse(JSON.stringify(data)) })),
      click: async f => { row(f).click(); await p.settle(); },
      panel: () => list.querySelector(".lib-draft")?.textContent,
      act: async name => { list.querySelector(`[data-act="${name}"]`).click(); await p.settle(); } };
  }

  it("offers a matching draft as the drafter of the selected model and never selects it", async t => {
    const p = await draftPage(t);
    const { host, draft } = p.files;
    await p.click(draft);
    assert.match(p.panel(), /^Made for the selected model, .*Example.*Use as drafterClose$/);
    assert.equal(p.row(draft).getAttribute("aria-expanded"), "true");
    assert.ok(p.row(host).classList.contains("selected"), "the model stays highlighted");
    await p.act("draft-use");
    assert.equal(p.store.getState().selectedModelPath, host);
    assert.deepEqual([p.store.getState().loadSettings.draftModelPath, p.store.getState().loadSettings.speculativeMode], [draft, "dflash"]);
    assert.match(p.panel(), /^In use as the drafter of .*Example/);
    assert.ok(p.row(draft).querySelector(".in-use"));
    assert.equal(p.list.ownerDocument.activeElement, p.row(draft));
    await p.act("draft-close");
    assert.equal(p.panel(), undefined);
    assert.deepEqual(p.selected, []);
  });

  it("names the models a draft fits when the selected one is another, and follows the selection", async t => {
    const p = await draftPage(t);
    await p.click(p.files.other);
    assert.deepEqual(p.selected, [p.files.other]);
    await p.click(p.files.draft);
    assert.match(p.panel(), /cannot run on its own\. It does not fit the selected model, .*Other.*Select a model it fits first: .*Example/);
    assert.equal(p.list.querySelector('[data-act="draft-use"]'), null);
    await p.click(p.files.host);
    assert.match(p.panel(), /Use as drafter/);
    await p.click(p.files.stray);
    assert.match(p.panel(), /No model in your library matches it/);
    assert.equal(p.list.querySelectorAll(".lib-draft").length, 1);
    await p.click(p.files.stray);
    assert.equal(p.panel(), undefined, "a second click closes it");
  });

  it("warns about an attached drafter that is made for another model, and names the one a match replaces", async t => {
    const p = await draftPage(t);
    await p.store.updateLoadSettings({ draftModelPath: p.files.stray, speculativeMode: "dflash" });
    await p.host({ type: "ready" });
    await p.click(p.files.stray);
    assert.match(p.panel(), /^In use as the drafter of .*Example.*made for another model/);
    await p.click(p.files.draft);
    assert.match(p.panel(), /Replaces dflash-Unknown-9B-Q4_K\.gguf\./);
  });

  it("attaches nothing when the model changed since the offer, and explains a click that came before the headers were read", async t => {
    const p = await draftPage(t);
    const { host, other, draft } = p.files;
    const drafter = { draftModelPath: "", speculativeMode: p.store.getState().loadSettings.speculativeMode };
    await p.host({ type: "useLibraryDraft", path: draft, model: other, drafter });
    assert.equal(p.store.getState().loadSettings.draftModelPath, "");
    p.message({ type: "libraryFits", fits: {}, drafts: {} });
    await p.click(draft);
    assert.equal(p.sent.at(-1).type, "useLibraryModel");
    assert.deepEqual(p.selected, []);
    assert.equal(p.store.getState().selectedModelPath, host);
    assert.match(p.panel(), /Use as drafter/);
    assert.ok(p.row(host).classList.contains("selected"));
  });

  it("ignores an answer that comes after another click", async t => {
    const p = await draftPage(t);
    const { host, draft, stray } = p.files;
    await p.click(draft);
    const late = p.ui.posted.findLast(m => m.type === "libraryDraft");
    await p.act("draft-close");
    p.message(late);
    assert.equal(p.panel(), undefined, "stays closed");
    await p.click(stray);
    p.message(late);
    assert.equal(p.row(stray).getAttribute("aria-expanded"), "true");
    assert.equal(p.row(draft).getAttribute("aria-expanded"), "false");
    await p.act("draft-close");
    await p.click(draft);
    const open = p.ui.posted.findLast(m => m.type === "libraryDraft");
    await p.act("draft-close");
    p.row(host).click();
    p.message(open);
    assert.equal(p.panel(), undefined, "a click on a model counts too");
  });

  it("keeps a drafter chosen after the offer was made", async t => {
    const p = await draftPage(t);
    await p.click(p.files.draft);
    await p.store.updateLoadSettings({ draftModelPath: p.files.stray, speculativeMode: "dflash" });
    await p.act("draft-use");
    assert.equal(p.store.getState().loadSettings.draftModelPath, p.files.stray);
    assert.match(p.panel(), /Replaces dflash-Unknown-9B-Q4_K\.gguf\./, "and offers again");
    await p.act("draft-use");
    assert.equal(p.store.getState().loadSettings.draftModelPath, p.files.draft);
  });

  it("follows the drafting method, and a draft does not replace itself", async t => {
    const p = await draftPage(t);
    await p.click(p.files.draft);
    await p.act("draft-use");
    assert.match(p.panel(), /^In use/);
    for (const mode of ["off", "ngram"]) {
      const select = p.el("speculativeMode");
      select.value = mode;
      select.dispatchEvent(new p.window.Event("change", { bubbles: true }));
      await p.settle();
      assert.equal(p.store.getState().loadSettings.speculativeMode, mode);
      assert.match(p.panel(), /Use as drafter/);
      assert.doesNotMatch(p.panel(), /Replaces/);
      assert.equal(p.row(p.files.draft).querySelector(".in-use"), null);
    }
  });

  it("checks the file again after Refresh, and says when it cannot be read", async t => {
    const p = await draftPage(t);
    await p.click(p.files.draft);
    assert.match(p.panel(), /Use as drafter/);
    writeModel(p.files.draft, "dflash", 2048);
    p.el("libraryRefreshBtn").click();
    await p.settle();
    assert.match(p.panel(), /does not fit the selected model/);
    fs.writeFileSync(p.files.draft, Buffer.alloc(200 * 1024 * 1024));
    p.el("libraryRefreshBtn").click();
    await p.settle();
    assert.match(p.panel(), /cannot be read/);
  });

  it("returns the focus to the row after the menu entry", async t => {
    const p = await draftPage(t);
    p.row(p.files.draft).querySelector(".lib-more").click();
    await p.act("use-draft");
    assert.match(p.panel(), /Use as drafter/);
    assert.equal(p.list.ownerDocument.activeElement, p.row(p.files.draft));
  });

  it("asks for a model when none is selected", async t => {
    const p = await draftPage(t);
    await p.store.setState({ selectedModelPath: "", modelCapabilities: undefined });
    await p.host({ type: "ready" });
    await p.click(p.files.draft);
    assert.match(p.panel(), /^A draft cannot run on its own\. Select a model it fits first: .*Example/);
  });
});

describe("Model card placement rows", () => {
  it("moves the projector between Auto, a card and RAM, and keeps Advanced in step", async t => {
    const p = await page(t, { mmprojPath: "/m/mmproj-Test.gguf" });
    assert.equal(p.row("mmprojSeg"), "Auto* | 9070~ | 9060 XT | RAM");
    await p.click("mmprojSeg", "9060 XT");
    assert.equal(p.load().mmprojDevice, "Vulkan1");
    assert.equal(p.el("mmprojDevice").value, "Vulkan1");
    assert.equal(p.row("mmprojSeg"), "Auto | 9070 | 9060 XT* | RAM");
    assert.equal(p.el("modelReloadText").textContent, "Reload to apply · projector → 9060 XT");
    await p.click("mmprojSeg", "RAM");
    assert.equal(p.load().mmprojOffloadToGpu, false);
    assert.equal(p.el("modelReloadText").textContent, "Reload to apply · projector → RAM");
    await p.click("mmprojSeg", "Auto");
    assert.deepEqual([p.load().mmprojOffloadToGpu, p.load().mmprojDevice], [true, ""]);
    assert.equal(p.hidden("modelReloadBar"), true);
    p.el("mmprojDevice").value = "Vulkan0";
    p.el("mmprojDevice").dispatchEvent(new (p.el("mmprojDevice").ownerDocument.defaultView.Event)("change"));
    assert.equal(p.row("mmprojSeg"), "Auto | 9070* | 9060 XT | RAM");
  });

  it("turns a DFlash draft off and on without losing its method, model or card", async t => {
    const draft = "/m/dflash-Test-27B.gguf";
    const p = await page(t, { speculativeMode: "ngram-dflash", draftModelPath: draft, maxDraftTokens: 15 });
    assert.equal(p.el("draftMethodName").textContent, "N-gram + DFlash");
    assert.equal(p.row("draftSeg"), "Off | Auto* | 9070~ | 9060 XT | RAM");
    await p.click("draftSeg", "9060 XT");
    assert.equal(p.load().draftDevice, "Vulkan1");
    await p.click("draftSeg", "Off");
    assert.equal(p.load().speculativeMode, "off");
    assert.equal(p.load().draftModelPath, draft);
    assert.equal(p.row("draftSeg"), "Off* | Auto | 9070 | 9060 XT | RAM");
    assert.equal(p.el("draftMethodName").textContent, "N-gram + DFlash");
    assert.equal(p.el("modelReloadText").textContent, "Reload to apply · drafting → Off");
    await p.click("draftSeg", "RAM");
    assert.deepEqual([p.load().speculativeMode, p.load().draftDevice], ["ngram-dflash", "none"]);
    assert.match(p.el("modelReloadText").textContent, /drafting → N-gram \+ DFlash on RAM/);
    p.el("modelDiscardBtn").click();
    await p.settle();
    assert.deepEqual([p.load().speculativeMode, p.load().draftDevice], ["ngram-dflash", ""]);
    assert.equal(p.row("draftSeg"), "Off | Auto* | 9070~ | 9060 XT | RAM");
  });

  it("shows and saves the draft probability of the active method only", async t => {
    const p = await page(t, { speculativeMode: "dflash", draftModelPath: "/m/dflash-Test-27B.gguf" },
      { ...devices, draftSampling: true }, { ...caps, nextnPredictLayers: 1 });
    const change = async (id, value) => {
      p.el(id).value = value;
      p.el(id).dispatchEvent(new (p.el(id).ownerDocument.defaultView.Event)("change"));
      await p.settle();
    };
    const rows = () => ["specDflashPRow", "specDraftPRow"].map(p.hidden);
    const saved = () => [p.load().dflashProbability, p.load().draftProbability];
    assert.deepEqual(rows(), [false, true]);
    assert.equal(p.el("dflashProbability").value, "0");
    assert.equal(p.el("draftSampling").disabled, false);
    await change("dflashProbability", "0.3");
    assert.deepEqual(saved(), [0.3, 0]);
    await change("speculativeMode", "mtp");
    assert.deepEqual(rows(), [true, false]);
    assert.equal(p.el("draftProbability").value, "0");
    await change("draftProbability", "0.5");
    assert.deepEqual(saved(), [0.3, 0.5]);
  });

  it("sets 4 draft tokens for a Gemma assistant and 2 for a Qwen MTP file", async t => {
    for (const [file, tokens] of [["/m/mtp-gemma-4-12b-it.gguf", 4], ["/m/mtp-Qwen3.8-27B-Q4_0.gguf", 2]]) {
      const p = await page(t, { speculativeMode: "off", draftModelPath: file, maxDraftTokens: 15 });
      await p.click("draftSeg", "Auto");
      assert.deepEqual([p.load().speculativeMode, p.load().maxDraftTokens], ["mtp", tokens], file);
    }
  });

  it("marks both cards when a split model takes the draft with it", async t => {
    const p = await page(t, { splitMode: "layer", tensorSplit: "1,1", speculativeMode: "dflash", draftModelPath: "/m/dflash-Test-27B.gguf" });
    assert.equal(p.row("draftSeg"), "Off | Auto* | 9070~ | 9060 XT~ | RAM");
  });

  it("offers only On and Off for built-in MTP and n-gram", async t => {
    const p = await page(t, { speculativeMode: "mtp" }, devices, { ...caps, nextnPredictLayers: 1 });
    assert.equal(p.row("draftSeg"), "Off | On*");
    assert.equal(p.el("draftMethodName").textContent, "MTP · runs with the model");
    p.el("draftMethodBtn").click();
    await p.menu("N-gram");
    assert.equal(p.load().speculativeMode, "ngram");
    assert.equal(p.el("draftMethodName").textContent, "N-gram · no draft model needed");
    assert.equal(p.row("draftSeg"), "Off | On*");
    assert.equal(p.hidden("draftMenu"), true);
  });

  it("starts from + Add drafting, which asks for a draft model before DFlash", async t => {
    const p = await page(t, { speculativeMode: "off" });
    assert.equal(p.hidden("draftAttach"), true);
    assert.equal(p.hidden("addDraftBtn"), false);
    p.el("addDraftBtn").click();
    await p.menu("DFlash");
    assert.equal(p.sent.at(-1).type, "pickDraftModel");
    assert.equal(p.load().speculativeMode, "off");
    p.el("addDraftBtn").click();
    await p.menu("N-gram");
    assert.equal(p.load().speculativeMode, "ngram");
    assert.equal(p.hidden("draftAttach"), false);
  });

  it("falls back to GPU and RAM on builds without device flags, and keeps the saved card", async t => {
    const p = await page(t, { mmprojPath: "/m/mmproj-Test.gguf", mmprojDevice: "Vulkan1", speculativeMode: "dflash",
      draftModelPath: "/m/dflash-Test-27B.gguf", draftDevice: "Vulkan1" }, { ...core.NO_SERVER_FEATURES, probed: true });
    assert.equal(p.row("mmprojSeg"), "GPU* | RAM");
    assert.equal(p.row("draftSeg"), "Off | GPU* | RAM");
    await p.click("draftSeg", "RAM");
    assert.deepEqual([p.load().draftGpuOffload, p.load().draftDevice], [0, "Vulkan1"]);
    assert.equal(p.load().mmprojDevice, "Vulkan1");
  });

  it("lists three or more cards in a menu", async t => {
    const cards = [...gpus, { ...gpus[0], name: "AMD Radeon RX 9070 XT", index: 2, llamaDeviceId: "Vulkan2" }];
    const p = await page(t, { mmprojPath: "/m/mmproj-Test.gguf" }, devices, caps, cards);
    assert.equal(p.row("mmprojSeg"), "Auto* | 9070 ▾~ | RAM");
    [...p.el("mmprojSeg").children][1].click();
    const items = [...p.el("mmprojMenu").children];
    assert.deepEqual(items.map(b => b.firstChild.textContent), ["RX 9070", "RX 9060 XT", "RX 9070 XT"]);
    assert.equal(items[1].lastChild.textContent, "~16.0 GiB free");
    items[2].click();
    await p.settle();
    assert.equal(p.load().mmprojDevice, "Vulkan2");
    assert.equal(p.row("mmprojSeg"), "Auto | 9070 XT ▾* | RAM");
  });
});

describe("Model card profiles", () => {
  /** A real store on a temporary config, with two model files. */
  async function profilePage(t, prepare) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-profile-page-"));
    const config = new core.ConfigFile(path.join(dir, "config.json"));
    t.after(() => { config.dispose(); fs.rmSync(dir, { recursive: true, force: true }); });
    await config.setPreferences({ modelsDir: dir, installDir: path.join(dir, "install"), launchMode: "background" });
    const store = new core.SettingsStore(config);
    const cards = { now: gpus };
    store.detectCards = async (cpuOnly) => {
      const found = cpuOnly ? [] : cards.now;
      store.cards = core.toSavedCards(found);
      return { cpuOnly: !!cpuOnly, gpus: found };
    };
    const models = ["Alpha-7B-Q4_K_M", "Beta-7B-Q4_K_M"].map(name => {
      const file = path.join(dir, name + ".gguf");
      fs.writeFileSync(file, modelGguf(name));
      return file;
    });
    await store.applySelectedModel(models[0], { cpuOnly: false });
    if (prepare) await prepare(store);
    const p = await page(t, undefined, devices, caps, gpus, { store });
    p.ui.launched.launchMode = "externalTerminal";
    const started = () => {
      const state = store.getState();
      Object.assign(p.ui.launched, { modelPath: state.selectedModelPath, loadSettings: state.loadSettings, profile: store.getActiveProfile() });
      return p.host({ type: "ready" });
    };
    await started();
    const chips = () => [...p.el("cfgProfileChips").children].filter(c => !c.classList.contains("gone"));
    const set = async (id, value) => {
      p.el(id).value = value;
      p.el(id).dispatchEvent(new (p.el(id).ownerDocument.defaultView.Event)("change"));
      await p.settle();
    };
    return {
      ...p, store, models, cards, set, started,
      names: () => chips().map(c => c.querySelector("span").textContent + (c.classList.contains("active") ? "*" : "") + (c.querySelector(".cfg-dot") ? "•" : "")).join(" | "),
      pick: async name => { chips().find(c => c.querySelector("span").textContent === name).click(); await p.settle(); },
      press: async id => { p.el(id).click(); await p.settle(); },
      text: id => (p.hidden(id) ? "" : p.el(id).textContent),
      inMenu: async label => { [...p.el("cfgProfileMenu").children].find(b => b.firstChild.textContent === label).click(); await p.settle(); },
      name: value => { p.el("cfgProfileName").value = value; p.el("cfgProfileName").dispatchEvent(new (p.el("cfgProfileName").ownerDocument.defaultView.Event)("input")); },
      save: async value => {
        p.el("cfgProfileChips").lastElementChild.click();
        if (value) { p.el("cfgProfileName").value = value; }
        p.el("cfgProfileCommit").click();
        await p.settle();
      },
    };
  }
  /** Smallest GGUF header the metadata reader accepts. */
  function modelGguf(name) {
    const u32 = n => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
    const u64 = n => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; };
    const str = v => Buffer.concat([u64(Buffer.byteLength(v)), Buffer.from(v)]);
    const kv = { "general.architecture": "llama", "general.name": name, "llama.block_count": 32, "llama.context_length": 262144, "llama.embedding_length": 4096 };
    return Buffer.concat([u32(0x46554747), u32(3), u64(0), u64(Object.keys(kv).length),
      ...Object.entries(kv).flatMap(([k, v]) => [str(k), ...(typeof v === "string" ? [u32(8), str(v)] : [u32(4), u32(v)])]), Buffer.alloc(64)]);
  }

  it("saves an edit under a suggested name, switches both ways and offers the way back", async t => {
    const p = await profilePage(t);
    assert.equal(p.names(), "Auto* | + Save as profile");
    assert.match(p.text("cfgProfileInfo"), /^Recommended: 64k · KV q8\/q8 · .*not measured$/);
    await p.set("contextLength", "131072");
    assert.equal(p.names(), "Auto*• | + Save as profile");
    assert.equal(p.text("cfgProfileDiff"), "Edited: context window 64k → 128k");
    assert.equal(p.hidden("cfgProfileUpdate"), true);
    p.el("cfgProfileSave").click();
    assert.equal(p.el("cfgProfileName").value, "128k context");
    p.name(" auto ");
    assert.match(p.text("cfgProfileProblem"), /already used/);
    assert.equal(p.el("cfgProfileCommit").disabled, true);
    p.name("Long");
    await p.press("cfgProfileCommit");
    assert.equal(p.names(), "Auto | Long* | +");
    assert.equal(p.text("modelReloadText"), "Reload to apply Long · 1 change");

    await p.set("contextLength", "98304");
    assert.equal(p.el("cfgProfileUpdate").textContent, "Update Long");
    await p.pick("Auto");
    assert.equal(p.names(), "Auto* | Long | +");
    assert.equal(p.load().contextLength, 65536);
    assert.equal(p.el("contextLength").value, "65536");
    assert.equal(p.hidden("modelReloadBar"), true, "the server already runs these settings");
    assert.equal(p.text("cfgProfileNote").trim(), "Unsaved edits to Long set aside.Bring back");
    await p.press("cfgProfileUndo");
    assert.equal(p.names(), "Auto | Long*• | +");
    assert.equal(p.load().contextLength, 98304);
    await p.press("cfgProfileRevert");
    assert.equal(p.load().contextLength, 131072);
  });

  it("applies an edit that is not saved yet before it switches", async t => {
    const p = await profilePage(t, store => store.saveProfile("Agent", false));
    p.el("contextLength").value = "131072";
    p.el("contextLength").dispatchEvent(new (p.el("contextLength").ownerDocument.defaultView.Event)("change"));
    await p.pick("Auto");
    assert.equal(p.load().contextLength, 65536);
    assert.match(p.text("cfgProfileNote"), /Unsaved edits to Agent/);
    await p.set("contextLength", "32768");
    assert.equal(p.text("cfgProfileNote"), "", "the next edit ends the offer");
  });

  it("updates, renames, duplicates and deletes from the active chip", async t => {
    const p = await profilePage(t, store => store.saveProfile("Agent", false));
    await p.set("contextLength", "131072");
    await p.press("cfgProfileUpdate");
    assert.equal(p.names(), "Auto | Agent* | +");
    assert.match(p.text("cfgProfileNote"), /^Agent updated\./);
    p.el("cfgProfileChips").children[1].click();
    await p.inMenu("Rename…");
    assert.equal(p.el("cfgProfileName").value, "Agent");
    assert.equal(p.hidden("cfgProfileRequestRow"), true);
    assert.equal(p.el("cfgProfileCommit").disabled, false);
    p.name("Work");
    p.el("cfgProfileName").dispatchEvent(new (p.el("cfgProfileName").ownerDocument.defaultView.KeyboardEvent)("keydown", { key: "Enter" }));
    await p.settle();
    assert.equal(p.names(), "Auto | Work* | +");
    p.el("cfgProfileChips").children[1].click();
    await p.inMenu("Duplicate…");
    assert.equal(p.el("cfgProfileName").value, "Work copy");
    await p.press("cfgProfileCommit");
    assert.equal(p.names(), "Auto | Work | Work copy* | +");
    p.el("cfgProfileChips").children[2].click();
    await p.inMenu("Delete");
    assert.equal(p.names(), "Auto* | Work | +");
    await p.press("cfgProfileUndo");
    assert.equal(p.names(), "Auto | Work | Work copy* | +");
  });

  it("carries Chat Requests only when asked to, and needs no reload for them", async t => {
    const p = await profilePage(t);
    await p.set("temperature", "0.9");
    await p.save("Warm");
    await p.set("temperature", "0.2");
    assert.equal(p.text("cfgProfileDiff"), "Edited: temperature 0.9 → 0.2");
    await p.press("cfgProfileUpdate");
    await p.pick("Auto");
    assert.equal(p.el("temperature").value, "0.9");
    await p.pick("Warm");
    assert.equal(p.el("temperature").value, "0.2");
    assert.equal(p.hidden("modelReloadBar"), true);
    p.el("cfgProfileChips").lastElementChild.click();
    p.el("cfgProfileRequest").checked = false;
    p.name("Plain");
    await p.press("cfgProfileCommit");
    assert.equal(p.el("temperature").value, "0.9");
  });

  it("names the running profile and goes back to it with Discard", async t => {
    const p = await profilePage(t, async store => {
      await store.updateLoadSettings({ contextLength: 98304 });
      await store.saveProfile("Agent", false);
    });
    assert.match(p.el("srvModel").textContent, /· running Agent$/);
    await p.pick("Auto");
    assert.match(p.el("srvModel").textContent, /· running Agent$/);
    assert.equal(p.text("modelReloadText"), "Reload to apply Auto · 1 change");
    await p.press("modelDiscardBtn");
    assert.equal(p.names(), "Auto | Agent* | +");
    assert.equal(p.load().contextLength, 98304);
    assert.equal(p.hidden("modelReloadBar"), true);

    await p.store.applySelectedModel(p.models[1], { cpuOnly: false });
    await p.host({ type: "ready" });
    assert.equal(p.names(), "Auto* | + Save as profile");
    assert.match(p.text("modelReloadText"), /^Server runs .*Reload to run your selection\.$/);
    assert.match(p.el("srvModel").textContent, /· running Agent$/);
    await p.press("modelDiscardBtn");
    assert.equal(p.names(), "Auto | Agent* | +");
    assert.equal(p.ui.getState().selectedModelPath, p.models[0]);
  });

  it("says what a profile is missing, and forgets it on request", async t => {
    const p = await profilePage(t, async store => {
      const draft = path.join(path.dirname(store.configPath), "drafter.gguf");
      fs.writeFileSync(draft, "GGUF");
      await store.updateLoadSettings({ speculativeMode: "dflash", draftModelPath: draft });
      await store.saveProfile("Draft", false);
      await store.selectProfile("auto", { cpuOnly: false });
      fs.rmSync(draft);
    });
    await p.pick("Draft");
    const line = () => p.el("cfgProfileNotices").textContent;
    assert.equal(line(), "Draft model drafter.gguf was not found, so it is left out.Choose file…Remove from profile");
    assert.equal(p.names(), "Auto | Draft* | +");
    [...p.el("cfgProfileNotices").querySelectorAll("button")].at(-1).click();
    await p.settle();
    assert.equal(line(), "");
  });

  it("measures the running profile, not the selected one", async t => {
    const p = await profilePage(t, store => store.saveProfile("Agent", false));
    const reply = async (genTokPerSec, extra) => {
      p.ui.perf.now = { history: [{ finishedAt: Date.now() + 1000 * ++n, completionTokens: 200, genTokPerSec, ...extra }] };
      p.ui.provider.noteReplySpeed();
      p.ui.provider.noteReplySpeed();
      await new Promise(r => setTimeout(r, 60));
      await p.host({ type: "ready" });
    };
    let n = 0;
    await reply(33.2);
    assert.equal(p.text("cfgProfileSpeed"), "33 tok/s");
    await reply(90, { completionTokens: 3 });
    await reply(90, { outcome: "cancelled" });
    assert.equal(p.text("cfgProfileSpeed"), "33 tok/s");
    await p.pick("Auto");
    await p.set("contextLength", "8192");
    await reply(35);
    const speeds = p.store.getProfilesView().items.map(i => i.speed);
    assert.deepEqual(speeds, [undefined, 34.1]);
  });

  /** Two profiles that differ only in the strength of one adapter; Light (0.25) is saved last, Full is running. */
  async function loraProfiles(t, other = {}) {
    const p = await profilePage(t, async store => {
      const file = path.join(path.dirname(store.configPath), "style.gguf");
      const text = v => { const n = Buffer.alloc(8); n.writeBigUInt64LE(BigInt(v.length)); return Buffer.concat([n, Buffer.from(v)]); };
      const u32 = n => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
      const kv = { "general.architecture": "llama", "general.type": "adapter", "adapter.type": "lora" };
      fs.writeFileSync(file, Buffer.concat([Buffer.from("GGUF"), u32(3), Buffer.alloc(8), Buffer.from([3, 0, 0, 0, 0, 0, 0, 0]),
        ...Object.entries(kv).flatMap(([k, v]) => [text(k), u32(8), text(v)])]));
      await store.updateLoadSettings({ loraAdapters: [{ path: file, scale: 0.25, enabled: true }], ...other });
      await store.saveProfile("Light", false);
      await store.updateLoadSettings({ loraAdapters: [{ path: file, scale: 1, enabled: true }], contextLength: 65536 });
      await store.saveProfile("Full", false);
    });
    const errors = [];
    t.mock.method(require("vscode").window, "showErrorMessage", async message => { errors.push(message); });
    return { ...p, errors, scale: () => p.load().loraAdapters[0].scale, live: () => p.ui.launched.loadSettings.loraAdapters[0].scale };
  }

  it("does not call a profile running when the server refused its LoRA strengths", async t => {
    const p = await loraProfiles(t);
    p.ui.opts.loraFails = true;
    await p.pick("Light");
    assert.match(p.errors.join("\n"), /did not take the LoRA strengths, so the old ones stay: server said no/);
    assert.deepEqual([p.live(), p.scale()], [1, 1]);
    assert.equal(p.text("cfgProfileDiff"), "Edited: LoRA strength → changed");
    assert.match(p.el("srvModel").textContent, /running Light \(edited\)$/);
    p.ui.opts.loraFails = false;
    await p.press("cfgProfileRevert");
    assert.deepEqual([p.live(), p.scale()], [0.25, 0.25]);
    assert.match(p.el("srvModel").textContent, /running Light$/);
  });

  it("leaves refused LoRA strengths to the reload when one is needed anyway", async t => {
    const p = await loraProfiles(t, { contextLength: 32768 });
    p.ui.opts.loraFails = true;
    await p.pick("Light");
    assert.match(p.errors.join("\n"), /Reload applies them: server said no/);
    assert.deepEqual([p.live(), p.scale()], [1, 0.25]);
    assert.match(p.el("srvModel").textContent, /running Full$/);
    await p.set("contextLength", "65536");
    assert.match(p.el("srvModel").textContent, /running Full$/, "the strengths still differ");
  });

  it("discards on a CPU backend to the GPU settings of the running profile", async t => {
    const p = await profilePage(t, async store => {
      await store.updateLoadSettings({ gpuOffload: 5, draftDevice: "Vulkan0", contextLength: 32768 });
      await store.saveProfile("Fast", false);
      await store.updateLoadSettings({ gpuOffload: 15, draftDevice: "Vulkan1", contextLength: 98304 });
      await store.saveProfile("Long", false);
    });
    p.ui.opts.cpu = true;
    p.ui.launched.loadSettings = core.normalizeLoadSettingsForCpuBackend(p.load());
    await p.pick("Fast");
    await p.press("modelDiscardBtn");
    assert.deepEqual([p.load().gpuOffload, p.load().draftDevice, p.load().contextLength], [15, "Vulkan1", 98304]);
    assert.equal(p.names(), "Auto | Fast | Long* | +");
  });

  it("fills the focused control when the profile changes, and does not send its old value later", async t => {
    const p = await profilePage(t, async store => {
      await store.updateRequestSettings({ temperature: 0.2 });
      await store.updateLoadSettings({ contextLength: 98304 });
      await store.saveProfile("Cool", true);
      await store.selectProfile("auto", { cpuOnly: false });
      await store.updateRequestSettings({ temperature: 0.8 });
    });
    const cool = p.store.getProfilesView().items[1].id;
    for (const [field, value] of [["temperature", "0.2"], ["contextLength", "98304"]]) {
      p.el(field).focus();
      await p.store.selectProfile(cool, { cpuOnly: false });
      await p.host({ type: "ready" });
      assert.equal(p.el(field).value, value);
      await p.set("topP", field === "temperature" ? "0.7" : "0.6");
      await p.set("cpuThreads", "3");
      assert.deepEqual([p.ui.getState().requestSettings.temperature, p.load().contextLength], [0.2, 98304]);
      await p.store.selectProfile("auto", { cpuOnly: false });
      await p.host({ type: "ready" });
    }
  });

  it("keeps edits that are not saved yet through a refresh, and saves them", async t => {
    const p = await profilePage(t);
    const fire = (id, type) => p.el(id).dispatchEvent(new (p.el(id).ownerDocument.defaultView.Event)(type));
    p.el("overthinkingPenalty").checked = true;
    fire("overthinkingPenalty", "change");
    p.el("evalBatchSize").value = "4096";
    fire("evalBatchSize", "change");
    p.el("topP").focus();
    // Another page saves within the debounce.
    await p.store.updateRequestSettings({ temperature: 0.3, topP: 0.5 });
    await p.host({ type: "ready" });
    assert.equal(p.el("overthinkingPenalty").checked, true);
    const { overthinkingPenalty, temperature, topP } = p.ui.getState().requestSettings;
    assert.deepEqual([overthinkingPenalty, temperature, topP, p.load().evalBatchSize], [true, 0.3, 0.5, 4096], "the untouched focused field is not sent");

    // Discard and Reset still win over an edit of the last moment.
    p.el("contextLength").value = "131072";
    fire("contextLength", "change");
    await p.press("discardBtn");
    assert.deepEqual([p.load().contextLength, p.el("contextLength").value], [65536, "65536"]);
    p.el("temperature").value = "0.9";
    fire("temperature", "change");
    await p.press("resetRequestBtn");
    assert.equal(p.ui.getState().requestSettings.temperature, core.DEFAULT_REQUEST_SETTINGS.temperature);
    assert.equal(Number(p.el("temperature").value), core.DEFAULT_REQUEST_SETTINGS.temperature);
  });

  it("ignores an action for a model that is no longer selected, and has no row for remote servers", async t => {
    const p = await profilePage(t);
    await p.ui.send({ type: "saveProfile", model: "/m/other.gguf", name: "X", includeRequest: false });
    assert.equal(p.store.getProfilesView().items.length, 1);
    await p.store.setRemoteServer("http://10.0.0.5:8080");
    assert.equal(p.store.getProfilesView(), undefined);
  });

  it("switches and reloads from the command palette", async t => {
    const p = await profilePage(t, async store => {
      await store.saveProfile("Agent", false);
      await store.updateLoadSettings({ contextLength: 98304 });
      await store.saveProfile("Long", false);
    });
    const vscode = require("vscode");
    const calls = [];
    p.ui.provider.modelActions.launch = async kind => { calls.push(kind); };
    const pick = vscode.window.showQuickPick;
    t.after(() => { vscode.window.showQuickPick = pick; });
    let shownItems;
    const choose = label => { vscode.window.showQuickPick = async items => { shownItems = items; return items.find(i => i.label === label); }; };
    choose("Agent");
    await p.ui.provider.switchProfile();
    assert.deepEqual(shownItems.map(i => [i.label, i.description]), [["Auto", ""], ["Agent", ""], ["Long", "selected · running"]]);
    assert.match(shownItems[2].detail, /^96k · .* · not measured$/);
    assert.deepEqual(calls, ["reload"]);
    assert.equal(p.load().contextLength, 65536);
    await p.started();
    choose("Auto");
    await p.ui.provider.switchProfile();
    assert.deepEqual(calls, ["reload"], "the same load settings need no reload");
    choose("none");
    await p.ui.provider.switchProfile();
    assert.equal(p.store.getProfilesView().active, "auto");
  });
});

describe("SettingsViewProvider memory path", () => {
  for (const fail of [false, true]) {
    it(`finishes a library rescan and restores the refresh control (failure=${fail})`, async () => {
      const { provider, send, posted } = setup();
      let scans = 0;
      provider.pushState = async () => { scans++; if (fail) throw new Error("scan failed"); };
      await send({ type: "refreshLibrary" });
      assert.equal(scans, 1);
      assert.ok(posted.some(message => message.type === "libraryRefreshComplete"));
    });
  }
  beforeEach(() => {
    shown.length = 0;
    copilotChatInstalled = true;
  });

  it("state push says whether Copilot Chat is available", async () => {
    let t = setup();
    await t.send({ type: "ready" });
    assert.equal(t.posted.find((m) => m.type === "state").payload.copilotChatAvailable, true);
    copilotChatInstalled = false;
    t = setup();
    await t.send({ type: "ready" });
    assert.equal(t.posted.find((m) => m.type === "state").payload.copilotChatAvailable, false);
  });

  for (const [identity, family, defaultMode] of [
    [{ modelId: "opaque", modelName: "Spark-X2.6-4B" }, "Spark X2.6", "Think (High)"],
    [{ modelId: "opaque", modelAlias: "gpt-oss-20b" }, "GPT-OSS", "Think (Medium)"],
    [{ modelId: "opaque", modelAliases: ["glm-5.3-flash"] }, "GLM-5.3-Flash", "Think (Max)"],
    [{ modelId: "opaque", modelPath: "C:\\models\\GLM-5.3-Flash.gguf" }, "GLM-5.3-Flash", "Think (Max)"],
    [{ modelId: "LFM2.5-2.6B", modelPath: "/models/opaque.gguf" }, "LFM2.5 2.6B", "Think"],
  ]) {
    it(`shows the remote ${family} preset without borrowing the local selection`, async () => {
      const t = setup({}, { state: "limited", isLlamaCpp: false, ...identity });
      await t.send({ type: "ready" });
      const payload = t.posted.find(m => m.type === "state").payload;
      assert.equal(payload.modeSampling.familyLabel, family);
      assert.equal(payload.modeSampling.defaultMode, defaultMode);
      assert.equal(payload.memoryView, null);
    });
  }

  it("marks Apertus v1.5 as sampling-free so the sidebar keeps sampling editable", async () => {
    const t = setup({}, { state: "limited", isLlamaCpp: false, modelId: "opaque", modelAlias: "swiss-ai/Apertus-v1.5-8B" });
    await t.send({ type: "ready" });
    const mode = t.posted.find(m => m.type === "state").payload.modeSampling;
    assert.equal(mode.familyLabel, "Apertus v1.5");
    assert.equal(mode.defaultMode, "No Think");
    assert.equal(mode.samplingFree, true);
  });

  it("keeps curated sampling flagged as not sampling-free", async () => {
    const t = setup({}, { state: "limited", isLlamaCpp: false, modelId: "opaque", modelAlias: "gpt-oss-20b" });
    await t.send({ type: "ready" });
    assert.equal(t.posted.find(m => m.type === "state").payload.modeSampling.samplingFree, false);
  });

  it("keeps free sampling for an unknown remote model despite a recognized local model", async () => {
    const t = setup({}, { state: "limited", isLlamaCpp: false, modelId: "opaque" });
    await t.send({ type: "ready" });
    assert.equal(t.posted.find(m => m.type === "state").payload.modeSampling, null);
  });

  it("shows the loaded LFM3 recipe while Spark is pending reload", async () => {
    const t = setup();
    t.launched.modelPath = "/models/LFM3-1.7B.gguf";
    const state = t.getState();
    state.selectedModelPath = "/models/Spark-X2.6-1.7B.gguf";
    state.modelCapabilities = { ...caps, path: state.selectedModelPath, name: "Dense F32", architecture: "spark2_5" };
    await t.send({ type: "ready" });
    const mode = t.posted.find(m => m.type === "state").payload.modeSampling;
    assert.equal(mode.familyLabel, "LFM3 1.7B");
    assert.equal(mode.defaultMode, "Think (General)");
  });

  it("state push carries core's verdict for the saved settings", async () => {
    const t = setup();
    await t.send({ type: "ready" });
    const state = t.posted.find((m) => m.type === "state");
    const expected = core.computeMemoryView(caps, t.getState().loadSettings, gpus).view;
    assert.equal(state.payload.memoryView.level, expected.level);
    assert.equal(state.payload.memoryView.headline, expected.headline);
    assert.equal(state.payload.memory, undefined, "no second estimate object for the webview");
    assert.equal(state.payload.gpus[0].shortName, "RX 9070");
  });

  it("renders expert cache as a separate colored segment and legend, hiding it when off", async t => {
    const { JSDOM } = require("jsdom");
    const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
    const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true, url: "https://preview.invalid" });
    t.after(() => dom.window.close());
    dom.window.acquireVsCodeApi = () => ({ postMessage() {}, getState: () => null, setState() {} });
    dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
    const model = { ...caps, isMoe: true, expertCount: 128, expertUsedCount: 8, moeExpertShare: 0.9 };
    const ui = setup({ nCpuMoe: 48, moeCacheMiB: 4096 }, undefined,
      { ...core.NO_SERVER_FEATURES, probed: true, moeCache: true }, model);
    await ui.send({ type: "ready" });
    const payload = ui.posted.find(m => m.type === "state").payload;
    const paint = memoryView => dom.window.dispatchEvent(new dom.window.MessageEvent("message", {
      data: { type: "state", payload: { ...payload, memoryView } }
    }));
    paint(payload.memoryView);
    const doc = dom.window.document;
    assert.ok(doc.querySelector("#memDevices .seg-expertCache"));
    assert.match(doc.querySelector("#memDevices .seg-expertCache").title, /GPU expert cache/);
    assert.match(doc.getElementById("memLegend").textContent, /Expert cache 4/);
    const css = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.css"), "utf8");
    const style = doc.createElement("style"); style.textContent = css; doc.head.appendChild(style);
    assert.notEqual(dom.window.getComputedStyle(doc.querySelector(".mem-stack .seg-expertCache")).backgroundColor,
      dom.window.getComputedStyle(doc.querySelector(".mem-stack .seg-weights")).backgroundColor);
    paint(core.computeMemoryView(model, { ...ui.getState().loadSettings, moeCacheMiB: 0 }, gpus).view);
    assert.equal(doc.querySelector("#memDevices .seg-expertCache"), null);
    assert.doesNotMatch(doc.getElementById("memLegend").textContent, /Expert cache/);
  });

  for (const supported of [false, true]) {
    it(`accounts for expert caching only on a supporting binary (${supported}) and preserves saved choices`, async () => {
      const features = { probed: true, moeCache: supported, draftSampling: supported, draftUbatch: supported };
      const model = { ...caps, isMoe: true, expertCount: 128, expertUsedCount: 8, moeExpertShare: 0.9 };
      const t = setup({ nCpuMoe: 48, moeCacheMiB: 2048, draftSampling: "probabilistic", draftBatchSize: 64 },
        undefined, features, model);
      await t.send({ type: "ready" });
      const state = t.posted.find(m => m.type === "state").payload;
      assert.deepEqual(state.serverFeatures, features);
      const expected = core.computeMemoryView(model,
        { ...t.getState().loadSettings, moeCacheMiB: supported ? 2048 : 0 }, gpus, { withFixes: true }).view;
      assert.deepEqual(state.memoryView, expected);
      await t.send({ type: "estimate", seq: 15, payload: { moeCacheMiB: 4096 } });
      const live = t.posted.find(m => m.type === "memoryEstimate" && m.seq === 15);
      assert.deepEqual(live.view, core.computeMemoryView(model,
        { ...t.getState().loadSettings, moeCacheMiB: supported ? 4096 : 0 }, gpus, { withFixes: true }).view);
      assert.equal(t.getState().loadSettings.moeCacheMiB, 2048);
      assert.equal(t.getState().loadSettings.draftSampling, "probabilistic");
      assert.equal(t.getState().loadSettings.draftBatchSize, 64);
    });
  }

  it("resets the new controls with advanced settings", async () => {
    const t = setup({ moeCacheMiB: 4096, draftSampling: "greedy", draftBatchSize: 64,
      cacheRamMiB: 1024, mmprojDevice: "Vulkan1", draftDevice: "Vulkan1" });
    await t.send({ type: "resetAdvancedLoad" });
    assert.equal(t.getState().loadSettings.moeCacheMiB, 0);
    assert.equal(t.getState().loadSettings.draftSampling, "auto");
    assert.equal(t.getState().loadSettings.draftBatchSize, 0);
    assert.equal(t.getState().loadSettings.cacheRamMiB, undefined);
    assert.equal(t.getState().loadSettings.mmprojDevice, "");
    assert.equal(t.getState().loadSettings.draftDevice, "");
  });

  it("answers a live estimate for unsaved values with the same seq, without saving them", async () => {
    const t = setup();
    await t.send({ type: "ready" });
    await t.send({ type: "estimate", seq: 7, payload: { contextLength: 262144, cacheTypeK: "f16", cacheTypeV: "f16" } });
    const reply = t.posted.find((m) => m.type === "memoryEstimate");
    assert.equal(reply.seq, 7);
    const expected = core.computeMemoryView(
      caps,
      { ...t.getState().loadSettings, contextLength: 262144, cacheTypeK: "f16", cacheTypeV: "f16" },
      gpus,
      { withFixes: true }
    ).view;
    assert.equal(reply.view.level, expected.level);
    assert.deepEqual(reply.view.fixes.map((f) => f.id), expected.fixes.map((f) => f.id));
    assert.equal(t.getState().loadSettings.contextLength, 65536, "estimate must not persist");
  });

  it("fit preset searches with core fittingContextLength", async () => {
    const t = setup();
    await t.send({ type: "ready" });
    await t.send({ type: "applyLoadPatch", payload: { cacheTypeK: "q8_0", cacheTypeV: "q4_0" }, fitContext: true });
    const s = t.getState().loadSettings;
    assert.equal(s.cacheTypeV, "q4_0");
    const expected = core.fittingContextLength(caps, { ...s }, { gpus });
    assert.equal(s.contextLength, expected);
  });

  it("lists pending changes and discards them back to the launched settings", async () => {
    const t = setup();
    await t.send({ type: "ready" });
    await t.send({ type: "saveLoad", payload: { contextLength: 32768 }, silent: true });
    const patch = t.posted.filter((m) => m.type === "statusPatch").pop();
    assert.deepEqual(patch.payload.changes, [{ key: "contextLength", label: "context window", from: "64k", to: "32k" }]);
    await t.send({ type: "discardChanges" });
    assert.deepEqual(t.getState().loadSettings, core.normalizeLoadSettings(t.launched.loadSettings));
  });

  it("CPU backend: a context edit lists only the context, and discard keeps GPU preferences", async () => {
    const t = setup({ gpuOffload: 999, offloadKvCacheToGpu: true, mmprojOffloadToGpu: true }, undefined, core.NO_SERVER_FEATURES, caps, { cpu: true });
    await t.send({ type: "ready" });
    await t.send({ type: "saveLoad", payload: { contextLength: 16384 }, silent: true });
    const patch = t.posted.filter((m) => m.type === "statusPatch").pop();
    assert.deepEqual(patch.payload.changes.map((c) => c.key), ["contextLength"]);
    await t.send({ type: "discardChanges" });
    const s = t.getState().loadSettings;
    assert.equal(s.contextLength, 65536);
    assert.equal(s.gpuOffload, 999);
    assert.equal(s.offloadKvCacheToGpu, true);
    assert.equal(s.mmprojOffloadToGpu, true);
  });

  it("GPU backend still lists real GPU changes", async () => {
    const t = setup();
    await t.send({ type: "ready" });
    await t.send({ type: "saveLoad", payload: { gpuOffload: 10 }, silent: true });
    const patch = t.posted.filter((m) => m.type === "statusPatch").pop();
    assert.ok(patch.payload.changes.some((c) => c.key === "gpuOffload"));
  });

  it("Advanced tab: a silent save there refreshes the sidebar only; reopening reveals the same tab", async () => {
    const t = setup();
    await t.send({ type: "ready" });
    t.provider.openAdvancedPanel();
    const panel = lastPanel;
    assert.ok(panel.webview.html.includes("view-advanced"));
    assert.ok(t.posted.some((m) => m.type === "advancedPanel" && m.open === true));
    t.posted.length = 0;
    panel.posted.length = 0;
    await panel.handler({ type: "saveLoad", payload: { cpuThreads: 3 }, silent: true });
    assert.equal(t.getState().loadSettings.cpuThreads, 3);
    assert.ok(t.posted.some((m) => m.type === "state"), "sidebar gets the new values");
    assert.ok(!panel.posted.some((m) => m.type === "state"), "the tab being edited is not re-filled");
    t.provider.openAdvancedPanel();
    assert.equal(panel.revealed, 1);
    panel.dispose();
    assert.ok(t.posted.some((m) => m.type === "advancedPanel" && m.open === false));
  });

  it("partial saves merge instead of resetting other settings", async () => {
    const t = setup({ cacheTypeK: "q8_0" });
    await t.send({ type: "ready" });
    await t.send({ type: "saveLoad", payload: { contextLength: 16384 }, silent: true });
    assert.equal(t.getState().loadSettings.contextLength, 16384);
    assert.equal(t.getState().loadSettings.cacheTypeK, "q8_0");
  });

  it("spill confirmation uses the same verdict as the sidebar", async () => {
    const t = setup({ contextLength: 262144, cacheTypeK: "f16", cacheTypeV: "f16" });
    const ok = await t.provider.confirmIfMemorySpill();
    assert.equal(ok, false);
    const expected = core.computeMemoryView(caps, t.getState().loadSettings, gpus).view;
    assert.equal(shown[0].msg, expected.headline);
    assert.ok(shown[0].modal);
  });

  it("coalesces overlapping state pushes into one trailing push", async () => {
    const t = setup();
    await t.send({ type: "ready" });
    t.posted.length = 0;
    // Five callers while a push is running: the first push plus one trailing.
    await Promise.all([1, 2, 3, 4, 5].map(() => t.provider.pushState()));
    assert.equal(t.posted.filter((m) => m.type === "state").length, 2);
    // The trailing push sees state changed after the first push started.
    t.posted.length = 0;
    const first = t.provider.pushState();
    await t.send({ type: "saveLoad", payload: { contextLength: 16384 }, silent: true });
    const second = t.provider.pushState();
    await Promise.all([first, second]);
    const states = t.posted.filter((m) => m.type === "state");
    assert.equal(states.at(-1).payload.state.loadSettings.contextLength, 16384);
  });
});

describe("LoRA adapter controls", () => {
  const lora = { ...core.NO_SERVER_FEATURES, probed: true, lora: true };
  const adapters = [
    { path: "/l/sql-lora.gguf", scale: 0.8, enabled: true, bytes: 1024, fit: "match", message: "", activated: false, loaded: true },
    { path: "/l/new-lora.gguf", scale: 1, enabled: true, bytes: 2048, fit: "unknown-base", message: "The adapter does not name its base model.", activated: true, loaded: false },
  ];
  it("renders adapter rows and sends strength, on/off, remove and add", async t => {
    const { JSDOM } = require("jsdom");
    const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
    const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true, url: "https://preview.invalid" });
    t.after(() => dom.window.close());
    const sent = [];
    dom.window.acquireVsCodeApi = () => ({ postMessage: m => sent.push(m), getState: () => null, setState() {} });
    dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
    const ui = setup({}, undefined, lora);
    await ui.provider.pushState();
    const payload = ui.posted.filter(m => m.type === "state").at(-1).payload;
    const paint = patch => dom.window.dispatchEvent(new dom.window.MessageEvent("message", { data: { type: "state", payload: { ...payload, ...patch } } }));
    const el = id => dom.window.document.getElementById(id);
    const fire = (node, type) => node.dispatchEvent(new dom.window.Event(type, { bubbles: true }));
    paint({});
    assert.equal(el("loraAttach").classList.contains("hidden"), false);
    assert.equal(el("loraSum").textContent, "None");
    assert.equal(el("modelLineage").classList.contains("hidden"), true);
    el("pickLoraBtn").click();
    assert.equal(sent.at(-1).type, "pickLora");

    paint({ lora: { adapters, builtIn: null, lineage: null }, status: { ...payload.status, running: false } });
    assert.equal(el("loraSum").textContent, "2 of 2 on", "stopped server: nothing is active yet");
    paint({ lora: { adapters, builtIn: null, lineage: null }, status: { ...payload.status, running: true } });
    const rows = [...el("loraList").querySelectorAll(".lora-item")];
    assert.equal(rows.length, 2);
    assert.match(rows[0].textContent, /sql-lora\.gguf.*Active/);
    assert.match(rows[1].textContent, /Queued for reload/);
    assert.match(rows[1].textContent, /does not name its base model/);
    assert.match(rows[1].textContent, /trigger phrase/);
    assert.equal(el("loraSum").textContent, "1 active · 1 after reload");
    assert.match(el("loraHint").textContent, /Queued adapters take effect on reload/);

    const slider = rows[0].querySelector("input[type=range]");
    slider.value = "0.35";
    fire(slider, "input");
    assert.equal(rows[0].querySelector("output").textContent, "0.35");
    assert.notEqual(sent.at(-1).type, "setLora", "dragging does not post");
    fire(slider, "change");
    assert.deepEqual({ ...sent.at(-1) }, { type: "setLora", path: "/l/sql-lora.gguf", scale: 0.35 });
    const toggle = rows[0].querySelector("input[type=checkbox]");
    toggle.checked = false;
    fire(toggle, "change");
    assert.deepEqual({ ...sent.at(-1) }, { type: "setLora", path: "/l/sql-lora.gguf", enabled: false });
    slider.focus();
    paint({ lora: { adapters, builtIn: null, lineage: null }, status: { ...payload.status, running: true } });
    assert.equal(dom.window.document.activeElement, slider);
    assert.equal(slider.value, "0.8");
    assert.equal(rows[0].querySelector("output").textContent, "0.80");
    assert.equal(toggle.checked, true);
    rows[1].querySelector("[data-act=lora-remove]").click();
    assert.deepEqual({ ...sent.at(-1) }, { type: "removeLora", path: "/l/new-lora.gguf" });

    paint({ lora: { adapters: [], pendingRemovals: [{ path: adapters[0].path, scale: 0.8 }] } });
    assert.equal(el("loraSum").textContent, "1 active · 1 pending removal");
    assert.match(el("loraList").textContent, /sql-lora\.gguf.*Active at 0\.80 · Removed on reload/);
    assert.equal(el("loraList").querySelector("input,button"), null);
    paint({ lora: { adapters: [], pendingRemovals: [{ path: adapters[0].path, scale: 0 }] } });
    assert.equal(el("loraSum").textContent, "0 active · 1 pending removal");
    assert.match(el("loraList").textContent, /Off on server · Removed on reload/);

    paint({ lora: { adapters: [], builtIn: { count: 12, rank: 32 }, lineage: { finetune: "Storywriter", baseModelName: "Granite 8B" } } });
    assert.match(el("modelLineage").textContent, /12 built-in adapters · rank 32/);
    assert.match(el("modelLineage").textContent, /Based on Granite 8B \(Storywriter\).*cannot be detected/);
    paint({ serverFeatures: { ...core.NO_SERVER_FEATURES, probed: true } });
    assert.equal(el("pickLoraBtn").disabled, true);
    assert.match(el("loraHint").textContent, /no --lora option/);
    paint({ serverMode: "remote" });
    assert.equal(el("loraAttach").classList.contains("hidden"), true);
  });
  it("applies strength and on/off live, and lists only file changes for Reload", async () => {
    const saved = [{ path: "/l/a.gguf", scale: 1, enabled: true }];
    const ui = setup({ loraAdapters: saved }, undefined, lora);
    await ui.send({ type: "setLora", path: "/l/a.gguf", scale: 0.4 });
    await ui.send({ type: "setLora", path: "/l/a.gguf", enabled: false });
    assert.deepEqual(ui.getState().loadSettings.loraAdapters, [{ path: "/l/a.gguf", scale: 0.4, enabled: false }]);
    assert.deepEqual(ui.loraApplied.at(-1), [{ path: "/l/a.gguf", scale: 0.4, enabled: false }]);
    let payload = ui.posted.filter(m => m.type === "state").at(-1).payload;
    assert.equal(payload.changes.some(c => c.key === "loraAdapters"), false);
    assert.equal(payload.lora.adapters[0].loaded, true);
    await ui.send({ type: "removeLora", path: "/l/a.gguf" });
    payload = ui.posted.filter(m => m.type === "state").at(-1).payload;
    assert.deepEqual(payload.changes.filter(c => c.key === "loraAdapters"), [
      { key: "loraAdapters", label: "LoRA adapters", from: "a.gguf", to: "none" },
    ]);
    assert.deepEqual(payload.lora.pendingRemovals, [{ path: "/l/a.gguf", scale: 0 }]);
    await ui.send({ type: "discardChanges" });
    assert.deepEqual(ui.getState().loadSettings.loraAdapters, [{ path: "/l/a.gguf", scale: 0.4, enabled: false }]);
    assert.deepEqual(ui.loraApplied.at(-1), [], "Discard should not reapply launch-time strengths");
  });
  it("reports a removed adapter that still applies at its running strength", async () => {
    const saved = [{ path: "/l/a.gguf", scale: 0.45, enabled: true }];
    const ui = setup({ loraAdapters: saved }, undefined, lora);
    await ui.send({ type: "removeLora", path: "/l/a.gguf" });
    let state = ui.posted.findLast(m => m.type === "state").payload.lora;
    assert.deepEqual(state.adapters, []);
    assert.deepEqual(state.pendingRemovals, [{ path: "/l/a.gguf", scale: 0.45 }]);
    await ui.send({ type: "discardAttachments" });
    state = ui.posted.findLast(m => m.type === "state").payload.lora;
    assert.equal(state.adapters[0].scale, 0.45);
    assert.deepEqual(state.pendingRemovals, []);
  });
  it("matches Windows model and adapter paths with different casing", t => {
    const ui = setup();
    t.mock.property(process, "platform", "win32");
    const model = "C:/Models/Main.gguf";
    const caps = { path: model };
    const adapter = { path: "C:/Models/Adapter.gguf", scale: 0.45, enabled: true };
    const launched = { modelPath: model, loadSettings: { loraAdapters: [adapter] } };
    const state = loraAdapters => ({ selectedModelPath: model.toLowerCase(), loadSettings: { loraAdapters } });
    const saved = { ...adapter, path: adapter.path.toLowerCase() };
    assert.equal(ui.provider.loraPayload(state([saved]), caps, launched, false).adapters[0].loaded, true);
    assert.deepEqual(ui.provider.loraPayload(state([]), caps, launched, false).pendingRemovals, [
      { path: adapter.path, scale: 0.45 },
    ]);
  });
  it("discards attachment edits without reverting pending context or thread settings", async () => {
    const saved = [{ path: "/l/a.gguf", scale: 0.4, enabled: true }];
    const ui = setup({ loraAdapters: saved, mmprojPath: "/m/projector.gguf", plePath: "/m/ple.gguf" }, undefined, lora);
    await ui.send({ type: "removeLora", path: "/l/a.gguf" });
    await ui.provider.store.updateLoadSettings({ contextLength: 32768, mmprojPath: "", plePath: "" });
    await ui.send({ type: "discardAttachments", payload: { cpuThreads: 5 } });
    const settings = ui.getState().loadSettings;
    assert.deepEqual(settings.loraAdapters, saved);
    assert.deepEqual(ui.loraApplied.at(-1), saved);
    assert.equal(settings.mmprojPath, "/m/projector.gguf");
    assert.equal(settings.plePath, "/m/ple.gguf");
    assert.equal(settings.contextLength, 32768);
    assert.equal(settings.cpuThreads, 5);
  });

  it("undoes a change the running server did not take, and says so", async t => {
    const errors = t.mock.method(require("vscode").window, "showErrorMessage", async () => undefined);
    const saved = [{ path: "/l/a.gguf", scale: 1, enabled: true }];
    const ui = setup({ loraAdapters: saved }, undefined, lora, caps, { loraFails: true });
    await ui.send({ type: "setLora", path: "/l/a.gguf", enabled: false });
    assert.deepEqual(ui.getState().loadSettings.loraAdapters, saved, "the sidebar must not show an unapplied state");
    assert.match(errors.mock.calls.at(-1).arguments[0], /did not take the LoRA change, so it was undone: server said no/);
    const payload = ui.posted.filter(m => m.type === "state").at(-1).payload;
    assert.equal(payload.lora.adapters[0].enabled, true);
  });
  it("adds picked files once, and refuses unsupported builds and remote servers", async t => {
    const dialog = t.mock.method(require("vscode").window, "showOpenDialog", async () => [{ fsPath: "/l/a.gguf" }, { fsPath: "/l/b.gguf" }]);
    const ui = setup({ loraAdapters: [{ path: "/l/a.gguf", scale: 0.5, enabled: true }] }, undefined, lora);
    await ui.send({ type: "pickLora" });
    assert.deepEqual(ui.getState().loadSettings.loraAdapters, [
      { path: "/l/a.gguf", scale: 0.5, enabled: true }, { path: "/l/b.gguf", scale: 1, enabled: true },
    ]);
    const payload = ui.posted.filter(m => m.type === "state").at(-1).payload;
    assert.equal(payload.lora.adapters[1].loaded, false);
    assert.equal(payload.lora.adapters[1].fit, "invalid", "a missing file is reported on its row");
    const calls = dialog.mock.callCount();
    await assert.rejects(setup().provider.pickLora(), /no --lora option/);
    await assert.rejects(setup({}, { state: "ready" }).provider.pickLora(), /remote server/);
    assert.equal(dialog.mock.callCount(), calls);
  });
});

describe("more ports to look on", () => {
  it("saves typed ports from the sidebar link and looks again", async t => {
    const vs = require("vscode").window;
    let asked;
    t.mock.method(vs, "showInputBox", async (o) => { asked = o; return "9000, 8001 9000"; });
    const ui = setup();
    await ui.send({ type: "extraServerPorts" });
    assert.deepEqual(ui.provider.store.getConfig().get("extraServerPorts"), [9000, 8001]);
    assert.equal(asked.validateInput("8001, x"), '"x" is not a port number (1 to 65535).');
    assert.equal(asked.validateInput("8001"), undefined);
    t.mock.method(vs, "showInputBox", async () => undefined);
    await ui.send({ type: "extraServerPorts" });
    assert.deepEqual(ui.provider.store.getConfig().get("extraServerPorts"), [9000, 8001], "cancel keeps the list");
    t.mock.method(vs, "showInputBox", async () => "");
    await ui.send({ type: "extraServerPorts" });
    assert.deepEqual(ui.provider.store.getConfig().get("extraServerPorts"), []);
  });
});

it("knows which complete files of a repository are in the library, with or without a model beside them", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-hub-files-"));
  t.after(() => { fs.rmSync(dir, { recursive: true, force: true }); core.invalidateModelLibraryCache(); });
  const add = (repo, ...names) => names.forEach((name) => {
    fs.mkdirSync(path.join(dir, repo), { recursive: true });
    fs.writeFileSync(path.join(dir, repo, name), "GGUF");
    fs.truncateSync(path.join(dir, repo, name), 200 * 1024 * 1024);
  });
  add("acme__Whole", "Foo-Q4_K_M-00001-of-00002.gguf", "Foo-Q4_K_M-00002-of-00002.gguf");
  add("acme__Broken", "Bar-Q4_K_M-00001-of-00002.gguf");
  add("acme__Parts", "mmproj-F16.gguf");
  const ui = setup();
  await ui.provider.store.getConfig().update("modelsDir", dir);
  core.invalidateModelLibraryCache();
  const library = await ui.provider.libraryPayload("", { running: false });
  const mine = library.hubFiles.filter((f) => f.path.startsWith(dir)).map((f) => [f.repo, f.file, f.label]);
  assert.deepEqual(mine.sort(), [
    ["acme/Parts", "mmproj-F16.gguf", "mmproj"],
    ["acme/Whole", "Foo-Q4_K_M-00001-of-00002.gguf", "Foo-Q4_K_M"],
  ]);
  // A cache that is not scanned: only the opened model leads to the projector beside it.
  const cache = path.join(dir, "..", path.basename(dir) + "-cache");
  t.after(() => fs.rmSync(cache, { recursive: true, force: true }));
  const snapshot = path.join(cache, "models--acme--Opened", "snapshots", "0123abc");
  fs.mkdirSync(snapshot, { recursive: true });
  for (const name of ["Baz-Q4_K_M.gguf", "mmproj-F16.gguf"]) {
    fs.writeFileSync(path.join(snapshot, name), "GGUF");
    fs.truncateSync(path.join(snapshot, name), 200 * 1024 * 1024);
  }
  const opened = await ui.provider.libraryPayload(path.join(snapshot, "Baz-Q4_K_M.gguf"), { running: false });
  assert.deepEqual(opened.hubFiles.filter((f) => f.repo === "acme/Opened").map((f) => f.file).sort(), ["Baz-Q4_K_M.gguf", "mmproj-F16.gguf"]);
  const broken = library.groups.flatMap((g) => g.quants).find((q) => q.path.includes("Broken"));
  assert.match(broken.hubUrl, /\/acme\/Broken$/, "an incomplete model still links to its repository");
});

it("opens a link with its query still encoded", async (t) => {
  const env = require("vscode").env;
  const opened = [];
  env.openExternal = async (target) => { opened.push(target); return true; };
  t.after(() => { delete env.openExternal; });
  const ui = setup();
  const url = "https://huggingface.co/models?library=gguf&search=c%2B%2B+%26+co";
  await ui.send({ type: "openExternal", url });
  await ui.send({ type: "openExternal", url: "file:///etc/passwd" });
  assert.deepEqual(opened, [url]);
});

/** The built sidebar page, with a search for "glimmer" answered. */
async function searchPage(t, repos) {
  const { JSDOM } = require("jsdom");
  const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
  const dom = new JSDOM(html, { runScripts: "outside-only" });
  t.after(() => dom.window.close());
  const sent = [];
  dom.window.acquireVsCodeApi = () => ({ postMessage: m => sent.push(m), getState: () => null, setState() {} });
  dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
  const doc = dom.window.document;
  const post = data => dom.window.dispatchEvent(new dom.window.MessageEvent("message", { data }));
  const ui = setup();
  await ui.provider.pushState();
  const state = structuredClone(ui.posted.findLast(m => m.type === "state"));
  state.payload.library.groups = [{ id: "g", title: "Local", detail: "", source: "Llama AIO", owned: true, companions: [],
    quants: [{ path: "/m/local.gguf", label: "Q4", sizeBytes: 1, sizeLabel: "1 B", shardCount: 1, shardPaths: ["/m/local.gguf"], owned: true }] }];
  state.payload.library.hubFiles = [{ repo: "acme/m0", file: "d.gguf", path: "/m/d.gguf", label: "Q4" }];
  post(state);
  const filter = doc.getElementById("libraryFilter");
  filter.value = "glimmer";
  filter.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "Enter" }));
  const hit = id => ({ id, url: `https://huggingface.co/${id}`, badge: "mit", needsConfirm: false, summary: "", licenseUrl: "" });
  const reply = (ids, extra) => post({ type: "libraryHfResults", requestId: sent.findLast(m => m.type === "searchLibraryHf").requestId,
    query: "glimmer", offset: 0, more: true, pageUrl: "", repos: ids.map(hit), ...extra });
  reply(repos);
  return { doc, post, reply, sent, more: () => doc.querySelector('[data-act="hf-more"]') };
}

it("keeps the keyboard focus while further search results load", async (t) => {
  const page = await searchPage(t, ["acme/m0", "acme/m1"]);
  const focus = () => [page.doc.activeElement.getAttribute("data-act"), page.doc.activeElement.getAttribute("data-repo") || page.doc.activeElement.getAttribute("data-url")];
  page.more().focus(); page.more().click();
  assert.deepEqual(focus(), ["hf-more", null], "still there while loading");
  page.reply(["acme/m2"], { offset: 2 });
  assert.deepEqual(focus(), ["hf-repo", "acme/m2"]);
  page.more().focus(); page.more().click();
  page.doc.querySelectorAll(".lib-hit-open")[1].focus();
  page.reply(["acme/m3"], { offset: 3 });
  assert.deepEqual(focus(), ["hf-open", "https://huggingface.co/acme/m1"], "the user moved on");
  page.more().focus(); page.more().click();
  page.post({ type: "libraryHfError", requestId: page.sent.findLast(m => m.type === "searchLibraryHf").requestId, query: "glimmer", message: "HF HTTP 500" });
  assert.deepEqual(focus(), ["hf-more", null], "ready to try again");
});

it("keeps the focus and an open draft list when the library is refreshed", async (t) => {
  const page = await searchPage(t, ["acme/m0"]);
  const refresh = drafts => page.post({ type: "libraryFits", fits: {}, ratios: {}, drafts, budgetLabel: "" });
  page.doc.querySelector(".lib-hit-main").click();
  const files = { type: "libraryHfFiles", requestId: page.sent.findLast(m => m.type === "listLibraryHfFiles").requestId, modelId: "acme/m0",
    companionOnly: false, companionHint: "", files: [{ path: "a.gguf", label: "a.gguf", detail: "", drafts: [{ path: "d2.gguf", size: 1 }] }] };
  page.post(files);
  page.doc.querySelector(".lib-dflash").open = true;
  page.doc.querySelector(".lib-dflash summary").focus();
  page.post(files); // The second pass, with measured sizes.
  assert.equal(page.doc.querySelector(".lib-dflash").open, true);
  assert.equal(page.doc.activeElement, page.doc.querySelector(".lib-dflash summary"));

  page.doc.querySelector('[data-act="hf-back"]').click();
  page.doc.querySelector('[data-act="hf-back"]').click();
  const filter = page.doc.getElementById("libraryFilter");
  filter.value = "";
  refresh({});
  const more = page.doc.querySelector(".lib-more");
  assert.ok(more, "a local model is listed");
  more.focus();
  refresh({ "/m/other.gguf": true });
  assert.notEqual(page.doc.querySelector(".lib-more"), more, "the list was rendered again");
  assert.equal(page.doc.activeElement, page.doc.querySelector(".lib-more"), "not the row around it");
});

it("renames an owned file to draft when that is found out during a search", async (t) => {
  const page = await searchPage(t, ["acme/m0"]);
  const mark = () => page.doc.querySelector(".lib-own").textContent;
  assert.equal(mark(), "✓ In library · Q4");
  page.post({ type: "libraryFits", fits: {}, ratios: {}, drafts: { "/m/d.gguf": true }, budgetLabel: "" });
  assert.equal(mark(), "✓ In library · draft");
});

it("pages a sorted Hugging Face search and links each result", async () => {
  const ui = setup();
  const all = Array.from({ length: 10 }, (_, i) => ({ id: `acme/m${i}`, downloads: 1, likes: i, tags: ["license:mit"], lastModified: "2026-12-30T00:00:00.000Z" }));
  const asked = [];
  ui.provider.hf = () => ({
    searchGgufModels: async (...args) => { asked.push(args); return all.slice(0, args[1]); },
    enrichLicenses: async (models) => { asked.push(models.length); return new Map(); },
  });
  const search = async (extra) => {
    await ui.send({ type: "searchLibraryHf", query: " glimmer ", requestId: 1, ...extra });
    return ui.posted.findLast(m => m.type === "libraryHfResults");
  };
  const first = await search({ sort: "likes", offset: 0 });
  assert.equal(first.repos.length, 8);
  assert.equal(first.more, true);
  assert.match(first.pageUrl, /\/models\?library=gguf&search=glimmer&sort=likes$/);
  assert.equal(first.repos[0].url, core.huggingfaceModelPage("acme/m0"));
  assert.equal(first.repos[3].likes, 3);
  assert.equal(first.repos[0].updated, "2026-12-30T00:00:00.000Z");
  const second = await search({ sort: "likes", offset: 8 });
  assert.deepEqual(second.repos.map(r => r.id), ["acme/m8", "acme/m9"]);
  assert.equal(second.offset, 8);
  assert.equal(second.more, false);
  await search({ sort: "name&x=1", offset: -3 });
  assert.deepEqual(asked, [["glimmer", 9, "likes"], 8, ["glimmer", 17, "likes"], 2, ["glimmer", 9, "downloads"], 8]);
});

it("falls back to labeled total RAM when free GPU memory is unavailable", async t => {
  const ui = setup();
  t.mock.method(os, "totalmem", () => 16 * 1024 ** 3);
  t.mock.method(os, "freemem", () => 0);
  ui.provider.hf = () => ({
    listGgufFiles: async () => [{ path: "model-Q4_K_M.gguf", size: 2 * 1024 ** 3, url: "" }],
  });
  await ui.send({ type: "listLibraryHfFiles", modelId: "owner/model", requestId: 1 });
  const reply = ui.posted.findLast(m => m.type === "libraryHfFiles");
  assert.equal(reply.usesRam, true);
  assert.match(reply.capacityLabel, /total system RAM/);
  assert.equal(reply.files[0].fit, "fits");
});

it("preserves a connection draft and shows explicit scan results while the local server runs", async t => {
  const { JSDOM } = require("jsdom");
  const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
  const dom = new JSDOM(html, { runScripts: "outside-only" });
  t.after(() => dom.window.close());
  const sent = [];
  dom.window.acquireVsCodeApi = () => ({ postMessage: m => sent.push(m), getState: () => null, setState() {} });
  dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
  const el = id => dom.window.document.getElementById(id);
  const post = data => dom.window.dispatchEvent(new dom.window.MessageEvent("message", { data }));
  const ui = setup();
  await ui.provider.pushState();
  post(ui.posted.findLast(m => m.type === "state"));
  post({ type: "openConnect" });
  el("remoteUrlInput").value = "http://127.0.0.1:9123";
  el("remoteKeyInput").value = "temporary-test-key";
  el("remoteKeyInput").focus();
  post({ type: "openConnect" });
  assert.equal(el("remoteUrlInput").value, "http://127.0.0.1:9123");
  assert.equal(el("remoteKeyInput").value, "temporary-test-key");
  el("extraPortsBtn").click();
  const requestId = sent.at(-1).requestId;
  assert.equal(sent.at(-1).type, "extraServerPorts");
  post({ type: "connectScan", requestId, servers: [{ url: "http://127.0.0.1:9124" }] });
  assert.equal(el("foundServers").classList.contains("hidden"), false);
  el("foundServersList").querySelector("button").click();
  assert.equal(el("remoteUrlInput").value, "http://127.0.0.1:9124");
  assert.equal(el("remoteKeyInput").value, "");

  el("connectCancelBtn").click();
  post({
    type: "statusPatch",
    payload: { starting: true, changes: [{ key: "model", from: "first.gguf", to: "second.gguf" }] },
  });
  assert.equal(el("modelReloadBar").classList.contains("hidden"), false);
  assert.match(el("modelReloadText").textContent, /loading first\.gguf/);
  assert.equal(el("modelReloadBtn").disabled, true);
});

it("keeps draft API keys bound to their origin during preview and connect", async t => {
  const { JSDOM } = require("jsdom");
  const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
  const dom = new JSDOM(html, { runScripts: "outside-only" });
  t.after(() => dom.window.close());
  const sent = [];
  dom.window.acquireVsCodeApi = () => ({ postMessage: m => sent.push(m), getState: () => null, setState() {} });
  const setTimeout = dom.window.setTimeout.bind(dom.window);
  let scheduledProbe;
  t.mock.method(dom.window, "setTimeout", (callback, delay, ...args) => {
    if (delay === 600) {
      scheduledProbe = callback;
      return 0;
    }
    return setTimeout(callback, delay, ...args);
  });
  dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
  const el = id => dom.window.document.getElementById(id);
  const post = data => dom.window.dispatchEvent(new dom.window.MessageEvent("message", { data }));
  const input = (id, value) => {
    const field = el(id);
    field.value = value;
    field.dispatchEvent(new dom.window.Event("input", { bubbles: true }));
  };
  post({ type: "openConnect" });
  const url = "remoteUrlInput";
  const key = "remoteKeyInput";
  assert.equal(el(key).disabled, true);

  input(url, "LOCALHOST:18080/path");
  input(key, "disposable-fixture-key");
  scheduledProbe();
  assert.equal(sent.at(-1).apiKey, "disposable-fixture-key");

  input(url, "http://localhost:18080/other-path");
  scheduledProbe();
  assert.equal(sent.at(-1).apiKey, "disposable-fixture-key");

  input(url, "http://localhost:18087");
  assert.equal(el(key).value, "");
  assert.match(el("remoteKeyHint").textContent, /Server address changed/);
  scheduledProbe();
  assert.equal(sent.at(-1).apiKey, "");
  el("connectBtn").click();
  assert.equal(sent.at(-1).type, "connectRemote");
  assert.equal(sent.at(-1).apiKey, "");

  input(key, "new-origin-key");
  input(url, "http://[");
  assert.equal(el(key).disabled, true);
  assert.equal(el(key).value, "");

  input(url, "https://localhost:18087");
  input(key, "https-key");
  scheduledProbe();
  post({ type: "remoteProbe", requestId: sent.at(-1).requestId, label: "Reachable · model ready" });
  el("connectBtn").click();
  assert.equal(sent.at(-1).apiKey, "https-key");
  assert.equal(sent.at(-1).keyOrigin, "https://localhost:18087");
  assert.equal(el(key).value, "https-key");
  assert.match(el("probeList").textContent, /Reachable/);
  post({ type: "remoteConnected" });
  assert.equal(el(key).value, "");
  assert.equal(el("probeList").textContent, "");
});

it("rejects a draft key for the wrong origin before making an HTTP preview request", async t => {
  const seen = [];
  const endpoint = http.createServer((req, res) => {
    if (req.url === "/health") seen.push(req.headers.authorization);
    res.setHeader("Content-Type", "application/json");
    res.end(req.url === "/v1/models" ? '{"data":[]}' : '{}');
  });
  await new Promise(resolve => endpoint.listen(0, "127.0.0.1", resolve));
  t.after(() => new Promise(resolve => endpoint.close(resolve)));
  const origin = `http://127.0.0.1:${endpoint.address().port}`;
  const ui = setup();
  ui.provider.attachApiKeyStore({ load: async () => "stored-for-target" });
  const probe = { type: "testRemote", url: origin, apiKey: "draft", requestId: 1 };
  await ui.send({ ...probe, keyOrigin: "http://127.0.0.1:1" });
  await ui.send({ ...probe, keyOrigin: origin });
  assert.deepEqual(seen, ["Bearer stored-for-target", "Bearer draft"]);
});

it("only stores an origin-matched draft key after the Connect prompt is accepted", async t => {
  const ui = setup();
  const provider = ui.provider;
  const writes = [];
  provider.attachApiKeyStore({ load: async () => undefined, set: async (...entry) => writes.push(entry) });
  provider.store.setRemoteServer = async () => undefined;
  provider.processManager.remote.reset = () => undefined;
  provider.processManager.remote.refresh = async () => undefined;
  provider.rememberRemoteModel = () => undefined;
  provider.pushState = async () => undefined;
  let choice;
  t.mock.method(require("vscode").window, "showWarningMessage", async () => choice);
  const origin = "http://127.0.0.1:9123";
  const connect = { type: "connectRemote", url: origin, apiKey: "draft", keyOrigin: origin };
  await ui.send(connect);
  assert.deepEqual(writes, []);
  assert.equal(ui.posted.some(m => m.type === "remoteConnected"), false);
  choice = "Keep running";
  await ui.send({ ...connect, keyOrigin: "http://127.0.0.1:1" });
  assert.deepEqual(writes, []);
  await ui.send(connect);
  assert.deepEqual(writes, [[origin, "draft"]]);
  assert.equal(ui.posted.at(-1).type, "remoteConnected");
});

describe("local server scan and the port list", () => {
  function held(ui) {
    const calls = [];
    ui.provider.discoverLocalServers = (_skip, ports) => {
      let resolve;
      const promise = new Promise((r) => { resolve = r; });
      calls.push({ ports: [...ports], resolve });
      return promise;
    };
    return calls;
  }
  const stopped = { running: false, starting: false };
  const srv = (port) => [{ url: `http://127.0.0.1:${port}`, port, name: "OpenAI-compatible server" }];

  for (const order of ["old scan finishes first", "new scan finishes first"]) {
    it(`a scan started before the ports changed never fills the cache (${order})`, async () => {
      const ui = setup();
      const calls = held(ui);
      const config = ui.provider.store.getConfig();
      const first = ui.provider.localServersForSidebar(stopped);
      await config.update("extraServerPorts", [9123]);
      const second = ui.provider.localServersForSidebar(stopped);
      assert.deepEqual(calls.map((c) => c.ports), [[], [9123]], "the new list is looked at at once");
      if (order === "old scan finishes first") {
        calls[0].resolve(srv(1111)); calls[1].resolve(srv(9123));
      } else {
        calls[1].resolve(srv(9123)); await second; calls[0].resolve(srv(1111));
      }
      await Promise.all([first, second]);
      assert.deepEqual(await ui.provider.localServersForSidebar(stopped), srv(9123));
      assert.equal(calls.length, 2, "the cached result for the current list is reused");
    });
  }

  it("allows explicit discovery while in remote mode without scanning on status polls", async () => {
    const ui = setup({}, { state: "ready" });
    await ui.provider.store.getConfig().update("extraServerPorts", [9123]);
    const calls = held(ui);
    assert.deepEqual(await ui.provider.localServersForSidebar(stopped), []);
    assert.equal(calls.length, 0);
    const explicit = ui.provider.localServersForSidebar(stopped, false, true);
    assert.deepEqual(calls.map(c => c.ports), [[9123]]);
    calls[0].resolve(srv(9123));
    assert.deepEqual(await explicit, srv(9123));
  });

  it("removing every added port drops what they found", async () => {
    const ui = setup();
    const calls = held(ui);
    const config = ui.provider.store.getConfig();
    await config.update("extraServerPorts", [9123]);
    const first = ui.provider.localServersForSidebar(stopped);
    calls[0].resolve(srv(9123));
    await first;
    await config.update("extraServerPorts", []);
    const after = ui.provider.localServersForSidebar(stopped);
    assert.deepEqual(calls.map((c) => c.ports), [[9123], []]);
    calls[1].resolve([]);
    assert.deepEqual(await after, []);
  });
});

describe("attachment pickers search the library", () => {
  const lora = { ...core.NO_SERVER_FEATURES, probed: true, lora: true };
  function library(t) {
    const dir = fs.mkdtempSync(path.join(require("os").tmpdir(), "llama-aio-pick-"));
    core.invalidateModelLibraryCache();
    t.after(() => { core.invalidateModelLibraryCache(); fs.rmSync(dir, { recursive: true, force: true }); });
    // Minimal GGUF v3 header with string metadata only.
    const gguf = kv => {
      const u32 = n => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
      const u64 = n => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; };
      const text = v => Buffer.concat([u64(Buffer.byteLength(v)), Buffer.from(v)]);
      const entries = Object.entries(kv);
      return Buffer.concat([Buffer.from("GGUF"), u32(3), u64(0), u64(entries.length),
        ...entries.flatMap(([k, v]) => [text(k), u32(8), text(v)])]);
    };
    const adapter = (name, arch) => {
      const file = path.join(dir, name);
      fs.writeFileSync(file, gguf({ "general.architecture": arch, "general.type": "adapter", "adapter.type": "lora" }));
      return file;
    };
    return { dir, adapter };
  }
  const mine = (items, dir) => items.filter(i => i.candidate && i.candidate.path.startsWith(dir));

  it("offers adapters found in the model folders and adds the chosen one without a file dialog", async t => {
    const { dir, adapter } = library(t);
    const good = adapter("sql-lora.gguf", caps.architecture);
    const wrong = adapter("other-family-lora.gguf", "some-other-arch");
    const dialog = t.mock.method(require("vscode").window, "showOpenDialog");
    let offered;
    t.mock.method(require("vscode").window, "showQuickPick", async (items, options) => {
      offered = { items, options };
      return items.find(i => i.candidate && i.candidate.path === good);
    });
    const ui = setup({}, undefined, lora, caps, { modelsDir: dir });
    await ui.send({ type: "pickLora" });
    assert.deepEqual(ui.getState().loadSettings.loraAdapters, [{ path: good, scale: 1, enabled: true }]);
    assert.equal(dialog.mock.callCount(), 0);
    const rows = mine(offered.items, dir);
    assert.deepEqual(rows.map(i => [i.label, i.candidate.usable]), [["sql-lora.gguf", true], ["other-family-lora.gguf", false]]);
    assert.ok(offered.items.indexOf(rows[1]) > offered.items.findIndex(i => i.label === "Cannot be used with this model"));
    assert.equal(offered.items.at(-1).browse, true, "Browse stays available");
    assert.match(offered.options.placeHolder, /found in your model folders/);
    assert.ok(wrong);

    // Opening the picker again marks the adapter as already added; choosing it changes nothing.
    t.mock.method(require("vscode").window, "showQuickPick", async items => {
      offered = { items };
      return items.find(i => i.candidate && i.candidate.path === good);
    });
    await ui.send({ type: "pickLora" });
    assert.match(mine(offered.items, dir)[0].label, /^\$\(check\) sql-lora\.gguf$/);
    assert.match(mine(offered.items, dir)[0].description, /Already added/);
    assert.equal(ui.getState().loadSettings.loraAdapters.length, 1);
  });

  it("explains instead of adding when an unusable file is chosen, and does nothing when dismissed", async t => {
    const { dir, adapter } = library(t);
    const wrong = adapter("other-family-lora.gguf", "some-other-arch");
    const ui = setup({}, undefined, lora, caps, { modelsDir: dir });
    t.mock.method(require("vscode").window, "showQuickPick", async items => items.find(i => i.candidate && i.candidate.path === wrong));
    const before = shown.length;
    await ui.send({ type: "pickLora" });
    assert.deepEqual(ui.getState().loadSettings.loraAdapters, []);
    assert.match(shown.slice(before).at(-1).msg, /other-family-lora\.gguf cannot be used with this model.*some-other-arch/);
    t.mock.method(require("vscode").window, "showQuickPick", async () => undefined);
    const dialog = t.mock.method(require("vscode").window, "showOpenDialog");
    await ui.send({ type: "pickLora" });
    assert.equal(dialog.mock.callCount(), 0);
    assert.deepEqual(ui.getState().loadSettings.loraAdapters, []);
  });

  it("says when nothing was found and still offers Browse, for LoRA and PLE", async t => {
    const { dir } = library(t);
    const prompts = [];
    t.mock.method(require("vscode").window, "showQuickPick", async (items, options) => {
      prompts.push({ options, mine: mine(items, dir), browse: items.some(i => i.browse) });
      return undefined;
    });
    await setup({}, undefined, lora, caps, { modelsDir: dir }).provider.pickLora();
    await setup({}, undefined, { ...core.NO_SERVER_FEATURES, externalPle: "--ple" }, caps, { modelsDir: dir }).provider.pickPle();
    assert.equal(prompts.length, 2);
    for (const p of prompts) {
      assert.deepEqual(p.mine, []);
      assert.equal(p.browse, true);
    }
  });
});

describe("onboarding test message", () => {
  const vscode = require("vscode");

  function mockTestModel(t, select) {
    t.mock.property(vscode, "lm", { selectChatModels: select });
    t.mock.property(vscode, "LanguageModelChatMessage", { User: text => text });
    t.mock.property(vscode, "LanguageModelTextPart", class { constructor(value) { this.value = value; } });
    t.mock.property(vscode, "CancellationTokenSource", class {
      listeners = new Set();
      token = {
        isCancellationRequested: false,
        onCancellationRequested: listener => {
          this.listeners.add(listener);
          return { dispose: () => this.listeners.delete(listener) };
        },
      };
      cancel() {
        this.token.isCancellationRequested = true;
        for (const listener of this.listeners) listener();
      }
      dispose() { this.listeners.clear(); }
    });
  }

  function captureResults() {
    const results = [];
    const provider = Object.create(SettingsViewProvider.prototype);
    provider.post = result => results.push(result);
    provider.pushState = async () => {};
    return { provider, results };
  }

  it("targets the running model with pending settings and enables Finish thinking when the ID arrives late", async t => {
    mockTestModel(t, async () => []);
    const { provider, results } = captureResults();
    const http = require("node:http");
    let complete;
    let control;
    let request;
    const server = http.createServer(async (req, res) => {
      let body = "";
      for await (const chunk of req) body += chunk;
      if (req.url.endsWith("/control")) {
        control = JSON.parse(body);
        res.setHeader("Content-Type", "application/json");
        res.end(JSON.stringify({ success: true }));
        complete();
        return;
      }
      request = JSON.parse(body);
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      res.write('data: {"choices":[{"delta":{"reasoning_content":"Working"}}]}\n\n');
      res.write('data: {"id":"chatcmpl-test","choices":[{"delta":{}}]}\n\n');
      complete = () => res.end('data: {"id":"chatcmpl-test","choices":[{"delta":{"content":"Four"}}]}\n\ndata: [DONE]\n\n');
    });
    await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
    t.after(() => { server.closeAllConnections(); server.close(); });
    provider.store = {
      isRemote: () => false, getEndpoint: () => `http://127.0.0.1:${server.address().port}`,
      getState: () => ({ selectedModelPath: "/m/pending.gguf", requestSettings: { maxTokens: 400 }, loadSettings: { contextLength: 4096 } }),
      getSlotContextSize: settings => settings.contextLength,
    };
    provider.processManager = {
      isHttpReady: async () => true,
      getStatus: () => ({ configDirty: true }),
      getLaunchedConfig: () => ({ modelPath: "/m/test.gguf", loadSettings: { contextLength: 1024 } }),
    };
    let thinking;
    const startedThinking = new Promise(resolve => { thinking = resolve; });
    provider.post = result => {
      results.push(result);
      if (result.canFinishThinking) thinking();
    };
    const run = provider.runTestMessage("Two plus two?", true);
    await Promise.race([startedThinking, run]);
    assert.equal(request.reasoning_control, true);
    assert.equal(request.model, "/m/test.gguf");
    assert.equal(request.max_tokens, 256);
    assert.deepEqual(results.slice(1).map(result => result.canFinishThinking), [false, true]);
    await provider.finishTestThinking();
    await run;
    assert.deepEqual(control, { id: "chatcmpl-test", model: "/m/test.gguf", action: "reasoning_end" });
    assert.equal(results.at(-1).text, "Four");
  });

  it("offers retry when the stream returns no displayable text", async t => {
    mockTestModel(t, async () => [{
      sendRequest: async () => ({ stream: [new vscode.LanguageModelTextPart("   ")] }),
    }]);
    const { provider, results } = captureResults();
    await provider.runTestMessage("Hello");
    assert.deepEqual(results.map(r => r.status), ["running", "error"]);
    assert.match(results.at(-1).error, /returned no text/);
  });

  for (const action of ["cancel", "timeout"]) {
    it(`can retry after ${action} while an older model lookup is still pending`, async t => {
      let resolveOld;
      const old = new Promise(resolve => { resolveOld = resolve; });
      const sendRequest = t.mock.fn(async () => ({
        stream: [new vscode.LanguageModelTextPart("New reply")],
      }));
      const model = { sendRequest };
      let lookups = 0;
      mockTestModel(t, async () => lookups++ === 0 ? old : [model]);
      const { provider, results } = captureResults();
      if (action === "timeout") t.mock.timers.enable({ apis: ["setTimeout"] });

      const first = provider.runTestMessage("First");
      if (action === "timeout") t.mock.timers.tick(180_000);
      else provider.testCancel.cancel();
      await first;
      assert.equal(results.at(-1).status, action === "timeout" ? "error" : "cancelled");
      if (action === "timeout") assert.match(results.at(-1).error, /within 3 minutes/);

      await provider.runTestMessage("Second");
      assert.equal(results.at(-1).text, "New reply");
      resolveOld([model]);
      await old;
      assert.equal(sendRequest.mock.callCount(), 1, "cancelled lookup must not send the old prompt");
    });
  }

  it("waits for the old stream to end before starting a retry", async t => {
    let finishStream;
    const oldStream = new Promise(resolve => { finishStream = resolve; });
    const sendRequest = t.mock.fn(async ([prompt]) => ({
      stream: prompt === "First" ? (async function* () {
        await oldStream;
        yield new vscode.LanguageModelTextPart("Old reply");
      })() : [new vscode.LanguageModelTextPart("New reply")],
    }));
    mockTestModel(t, async () => [{ sendRequest }]);
    const { provider, results } = captureResults();
    const first = provider.runTestMessage("First");
    await new Promise(resolve => setImmediate(resolve));
    provider.testCancel.cancel();
    await first;
    const retry = provider.runTestMessage("Retry");
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(sendRequest.mock.callCount(), 1);
    finishStream();
    await retry;
    assert.equal(sendRequest.mock.callCount(), 2);
    assert.equal(results.at(-1).text, "New reply");
  });

  it("does not bring onboarding back when a dismissed test finishes", async t => {
    let select;
    const lookup = new Promise(resolve => { select = resolve; });
    mockTestModel(t, () => lookup);
    const { provider, results } = captureResults();
    const test = provider.runTestMessage("First");
    await provider.handleMessage({ type: "dismissSetup" });
    select([]);
    await test;
    assert.deepEqual(results.map(r => r.status), ["running"]);
    assert.equal(provider.lastTestResult, undefined);
  });

  it("shows the reply without an editable prompt and can send another test after onboarding completes", async t => {
    const { JSDOM } = require("jsdom");
    const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
    const dom = new JSDOM(html, { runScripts: "outside-only" });
    t.after(() => dom.window.close());
    const sent = [];
    dom.window.acquireVsCodeApi = () => ({ postMessage: m => sent.push(m), getState: () => null, setState() {} });
    dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
    const el = id => dom.window.document.getElementById(id);
    const post = data => dom.window.dispatchEvent(new dom.window.MessageEvent("message", { data }));
    const result = (status, extra) => post({ type: "testResult", status, ...extra });
    const ui = setup();
    await ui.provider.pushState();
    const state = ui.posted.findLast(m => m.type === "state");
    post(state);

    const primary = el("setupPrimaryBtn");
    const input = el("setupTestInput");
    assert.equal(primary.dataset.action, "test");
    primary.click();
    assert.equal(primary.dataset.action, "cancelTest");
    assert.equal(input.disabled, true);
    post({ ...state, payload: { ...state.payload, onboardingDone: true } });
    result("done", { text: "Hello!" });
    assert.equal(el("setupTestPrompt").classList.contains("hidden"), true);
    assert.match(el("setupTestReply").textContent, /Hello!/);
    assert.equal(primary.dataset.action, "openChat");

    el("setupSecondary").querySelector('[data-setup="composeTest"]').click();
    assert.equal(el("setupTestPrompt").classList.contains("hidden"), false);
    assert.equal(dom.window.document.activeElement, input);
    input.value = "   ";
    input.dispatchEvent(new dom.window.Event("input"));
    assert.equal(primary.disabled, true);
    input.value = "Try again";
    input.dispatchEvent(new dom.window.Event("input"));
    primary.click();
    assert.equal(sent.at(-1).text, "Try again");
    result("error", { error: "No reply" });
    assert.equal(primary.textContent, "Try again");
    assert.equal(input.disabled, false);
    primary.click();
    result("cancelled");
    assert.equal(primary.dataset.action, "test");
    assert.equal(input.disabled, false);
    assert.match(el("setupTestReply").textContent, /Test cancelled/);
    result("done", { text: "Second reply" });
    el("setupSecondary").querySelector('[data-setup="dismiss"]').click();
    result("done", { text: "Result sent before the host handled dismiss" });
    assert.equal(el("setupBox").classList.contains("hidden"), true);
  });
});

describe("sidebar launch and llama.cpp auto-update", () => {
  for (const kind of ["start", "reload"]) {
    it(`routes sidebar ${kind} through the shared launch flow with pending settings applied first`, async () => {
      const calls = [];
      const ui = setup({}, undefined, core.NO_SERVER_FEATURES, caps, {
        actions: {
          launch: async (k, prepare) => {
            calls.push({ kind: k, before: ui.getState().loadSettings.contextLength });
            await prepare();
            calls.push({ after: ui.getState().loadSettings.contextLength });
            return true;
          },
        },
      });
      await ui.send({ type: kind, payload: { contextLength: 12345 } });
      assert.equal(calls.length, 2);
      assert.equal(calls[0].kind, kind);
      // The shared flow (build check, claim) runs prepare, so settings land inside it.
      assert.notEqual(calls[0].before, 12345);
      assert.equal(calls[1].after, 12345);
    });
  }

  it("stores the auto-update preference and runs an update right away when switched on", async () => {
    let updates = 0;
    const ui = setup({}, undefined, core.NO_SERVER_FEATURES, caps, {
      actions: { autoUpdateLlamaCpp: async () => { updates++; } },
    });
    await ui.send({ type: "setAutoUpdateLlamaCpp", payload: { enabled: true } });
    assert.equal(updates, 1);
    assert.equal(ui.posted.filter(m => m.type === "state").at(-1).payload.autoUpdateLlamaCpp, true);
    await ui.send({ type: "setAutoUpdateLlamaCpp", payload: { enabled: false } });
    assert.equal(updates, 1, "switching off does not update");
    assert.equal(ui.posted.filter(m => m.type === "state").at(-1).payload.autoUpdateLlamaCpp, false);
  });

  it("renders the checkbox in the real sidebar bundle and posts changes", async t => {
    const { JSDOM } = require("jsdom");
    const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
    const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true, url: "https://preview.invalid" });
    t.after(() => dom.window.close());
    const sent = [];
    dom.window.acquireVsCodeApi = () => ({ postMessage: m => sent.push(m), getState: () => null, setState() {} });
    dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
    const ui = setup({}, undefined, core.NO_SERVER_FEATURES, caps, { actions: { autoUpdateLlamaCpp: async () => undefined } });
    await ui.provider.pushState();
    const payload = ui.posted.filter(m => m.type === "state").at(-1).payload;
    const box = dom.window.document.getElementById("autoUpdateLlamaCpp");
    assert.ok(box, "checkbox exists in the llama.cpp card");
    assert.ok(box.closest("#backendCard"));
    dom.window.dispatchEvent(new dom.window.MessageEvent("message", { data: { type: "state", payload: { ...payload, autoUpdateLlamaCpp: true } } }));
    assert.equal(box.checked, true);
    box.checked = false;
    box.dispatchEvent(new dom.window.Event("change"));
    assert.deepEqual(JSON.parse(JSON.stringify(sent.at(-1))), { type: "setAutoUpdateLlamaCpp", payload: { enabled: false } });
  });
});

describe("retrying a failed download", () => {
  it("requests the file again once, and nothing for other states", async t => {
    const asked = [];
    let finish;
    const self = {
      retryingDownloads: new Set(),
      runLibraryDownload: (...args) => { asked.push(args); return new Promise(r => { finish = r; }); },
    };
    const retry = id => SettingsViewProvider.prototype.retryDownload.call(self, id);
    let state = "error";
    t.mock.method(core.downloadManager, "list", () => [{ id: "dl-1", state, modelId: "org/repo", filePath: "a.gguf" }]);
    const first = retry("dl-1");
    await retry("dl-1");
    assert.deepEqual(asked, [["org/repo", "a.gguf"]], "a double click asks once");
    finish(); await first;
    state = "paused";
    await retry("dl-1");
    await retry("unknown");
    assert.equal(asked.length, 1);
    state = "gated";
    void retry("dl-1");
    assert.equal(asked.length, 2, "after adding a token");
    finish();
  });
});

describe("requests for a sidebar that is not listening yet", () => {
  const types = ui => ui.posted.map(m => m.type).filter(type => type === "openConnect" || type === "focusLibrary");

  it("waits for the page before opening the connect form or the library", async () => {
    const ui = setup();
    ui.provider.openConnectForm();
    ui.provider.focusLibrary({ downloads: true });
    await new Promise(r => setImmediate(r));
    assert.deepEqual(types(ui), [], "the page would have missed both");
    await ui.send({ type: "ready" });
    assert.deepEqual(types(ui).sort(), ["focusLibrary", "openConnect"]);
    ui.provider.openConnectForm();
    assert.equal(types(ui).length, 3, "sent at once to a page that listens");
  });

  it("does not take the Advanced tab's page for the sidebar's", async () => {
    const ui = setup();
    ui.provider.openAdvancedPanel();
    await lastPanel.handler({ type: "ready" });
    ui.provider.openConnectForm();
    assert.deepEqual(types(ui), []);
    assert.equal(lastPanel.posted.some(m => m.type === "openConnect"), false);
    await ui.send({ type: "ready" });
    assert.deepEqual(types(ui), ["openConnect"]);
    lastPanel.dispose();
  });

  it("waits again after the sidebar was hidden, which discards its page", async () => {
    const ui = setup();
    await ui.send({ type: "ready" });
    ui.setVisible(false);
    ui.provider.openConnectForm();
    ui.setVisible(true);
    assert.deepEqual(types(ui), []);
    await ui.send({ type: "ready" });
    assert.deepEqual(types(ui), ["openConnect"]);
  });
});

describe("llama.cpp install state in a reopened sidebar", () => {
  const onReady = async ui => {
    ui.posted.length = 0;
    await ui.send({ type: "ready" });
    return ui.posted.filter(m => m.type === "llamaInstall").map(m => m.payload);
  };

  it("shows a running or failed install again, until it is dismissed", async () => {
    const ui = setup();
    assert.deepEqual(await onReady(ui), []);
    const running = { status: "running", phase: "download", percent: 40, total: 10, received: 4 };
    ui.provider.postLlamaInstall(running);
    assert.deepEqual(await onReady(ui), [running]);
    await ui.send({ type: "dismissLlamaInstall" });
    assert.deepEqual(await onReady(ui), [running], "a running install cannot be dismissed");
    ui.provider.postLlamaInstall({ status: "error", error: "offline" });
    assert.deepEqual(await onReady(ui), [{ status: "error", error: "offline" }]);
    await ui.send({ type: "dismissLlamaInstall" });
    assert.deepEqual(await onReady(ui), []);
    ui.provider.postLlamaInstall({ status: "done" });
    assert.deepEqual(await onReady(ui), []);
  });
});

describe("server card", () => {
  const open = async (t, ui) => {
    const { JSDOM } = require("jsdom");
    const html = fs.readFileSync(path.join(__dirname, "../src/webview/sidebar.html"), "utf8").replace(/\{\{\w+\}\}/g, "");
    const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true, url: "https://preview.invalid" });
    t.after(() => dom.window.close());
    const sent = [];
    dom.window.acquireVsCodeApi = () => ({ postMessage: m => sent.push(m), getState: () => null, setState() {} });
    dom.window.eval(fs.readFileSync(path.join(__dirname, "../out/webview/sidebar.js"), "utf8"));
    const post = data => dom.window.dispatchEvent(new dom.window.MessageEvent("message", { data: JSON.parse(JSON.stringify(data)) }));
    let read = 0;
    /** Deliver everything the provider posted since the last call, in order. */
    const deliver = () => { while (read < ui.posted.length) post(ui.posted[read++]); };
    const el = id => dom.window.document.getElementById(id);
    await ui.provider.pushState();
    deliver();
    return { sent, post, deliver, el, status: () => el("statusText").textContent };
  };

  it("keeps showing a reload while the old server still answers and generates", async t => {
    const ui = setup();
    const page = await open(t, ui);
    assert.equal(page.status(), "Server ready");
    const running = ui.pm.getStatus;
    ui.pm.getStatus = () => ({ ...running(), starting: true, startMessage: "Preparing to reload…" });
    await ui.provider.postStatusNow();
    page.deliver();
    assert.equal(page.status(), "Reloading…");
    assert.equal(page.el("stopBtn").classList.contains("hidden"), false, "Stop is there to cancel it");
    assert.equal(page.el("stopBtn").disabled, false);
    ui.provider.postBootProgress("Loading model…");
    page.deliver();
    assert.equal(page.status(), "Loading model…");
    page.post({ type: "perfPatch", payload: { perf: { generating: true }, perfLines: [], hasLastContext: false, hasLastResponse: false } });
    assert.equal(page.status(), "Loading model…", "a reply from the old server does not end the reload");
    await ui.provider.pushState();
    page.deliver();
    assert.equal(page.status(), "Reloading…", "nor does a full refresh");
    ui.pm.getStatus = running;
    await ui.provider.postStatusNow();
    page.deliver();
    assert.equal(page.status(), "Server ready");
  });

  it("says that the last start failed, and why", async t => {
    const ui = setup();
    ui.pm.isHttpReady = async () => false;
    const stopped = { running: false, starting: false, endpoint: "http://127.0.0.1:8742", message: "Not running", configDirty: false };
    ui.pm.getStatus = () => stopped;
    const page = await open(t, ui);
    assert.equal(page.status(), "Stopped");
    ui.pm.getStatus = () => ({ ...stopped, failure: "Model file not found: /m/a.gguf" });
    for (const update of ["postStatusNow", "pushState"]) {
      await ui.provider[update]();
      page.deliver();
      assert.equal(page.status(), "Start failed", update);
      assert.match(page.el("statusMeta").textContent, /Model file not found/);
      assert.equal(page.el("statusDot").className, "dot error");
    }
    ui.pm.getStatus = () => stopped;
    await ui.provider.postStatusNow();
    page.deliver();
    assert.equal(page.status(), "Stopped");
  });
});
