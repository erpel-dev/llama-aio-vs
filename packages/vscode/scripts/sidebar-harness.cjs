#!/usr/bin/env node
/*
 * Serve the real Llama AIO sidebar (SettingsViewProvider.getHtml + its message
 * handler) in a normal browser, with fake VS Code services. Used for visual and
 * behavioural checks of the webview without launching VS Code.
 *
 *   npx tsc -p packages/vscode/tsconfig.json --outDir packages/vscode/out-harness
 *   node packages/vscode/esbuild.mjs --webview
 *   node packages/vscode/scripts/sidebar-harness.cjs [--out out-harness] [--port 4817]
 *
 * Seeds state read-only from ~/.llama-aio-vs/config.json when present. GPUs come
 * from the real detector (sysfs / nvidia-smi); nothing is written to the user config.
 *
 * POST /scenario {"name": "running"|"stopped"|"dirty"|"spill"|"cpu"} resets state.
 * GET  /debug returns the last messages exchanged.
 * --features modern --ple-choice /path/to/ple.gguf exercises the PLE picker.
 */
const Module = require("module");
const http = require("http");
const path = require("path");
const fs = require("fs");
const os = require("os");

const args = process.argv.slice(2);
const argOf = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : dflt;
};
const outDir = path.resolve(__dirname, "..", argOf("--out", "out-harness"));
const port = Number(argOf("--port", "4817"));

const vscodeMock = {
  window: {
    showWarningMessage: async () => undefined,
    showInformationMessage: async () => undefined,
    showErrorMessage: async (m) => console.error("[showErrorMessage]", m),
    showOpenDialog: async () => argOf("--ple-choice", "") ? [{ fsPath: argOf("--ple-choice", "") }] : undefined,
    withProgress: async (_o, fn) => fn({ report() {} }),
    showTextDocument: async () => undefined,
    createOutputChannel: () => ({ appendLine() {}, append() {}, show() {}, clear() {}, dispose() {} }),
  },
  workspace: { openTextDocument: async () => ({}), getConfiguration: () => ({ get: () => undefined }) },
  commands: { executeCommand: async () => undefined },
  env: { openExternal: async () => true, clipboard: { writeText: async () => undefined } },
  extensions: { getExtension: () => (process.env.HARNESS_NO_COPILOT ? undefined : {}) },
  Uri: {
    parse: (s) => ({ toString: () => s }),
    file: (s) => ({ fsPath: s }),
    joinPath: (base, ...parts) => ({ fsPath: path.join(base.fsPath, ...parts) }),
  },
  ProgressLocation: { Notification: 15 },
  ViewColumn: { Active: -1 },
  EventEmitter: class {
    constructor() {
      this.event = () => ({ dispose() {} });
    }
    fire() {}
    dispose() {}
  },
};
const origResolve = Module._resolveFilename;
Module._resolveFilename = function (request, ...rest) {
  if (request === "vscode") {
    return "vscode";
  }
  return origResolve.call(this, request, ...rest);
};
require.cache.vscode = { id: "vscode", filename: "vscode", loaded: true, exports: vscodeMock };

const core = require("@llama-aio/core");
const { SettingsViewProvider } = require(path.join(outDir, "settingsView.js"));

const home = os.homedir();
let seed = {};
try {
  seed = JSON.parse(fs.readFileSync(path.join(home, ".llama-aio-vs", "config.json"), "utf8")).state || {};
} catch {
  seed = {};
}
const modelPath = argOf("--model", seed.selectedModelPath || "");
const vulkanBinary = path.join(home, ".llama-aio-vs", "llama.cpp", "vulkan", "bin", "llama-server");
const realBinary = fs.existsSync(vulkanBinary) ? vulkanBinary : "";

function freshState(overrides = {}) {
  let caps;
  try {
    caps = modelPath ? core.readModelCapabilities(modelPath) : undefined;
  } catch {
    caps = undefined;
  }
  return {
    selectedModelPath: modelPath,
    modelCapabilities: caps,
    modelMaxContext: caps?.maxContextLength,
    loadSettings: { ...core.DEFAULT_LOAD_SETTINGS, ...(seed.loadSettings || {}), ...overrides },
    requestSettings: { ...core.DEFAULT_REQUEST_SETTINGS, ...(seed.requestSettings || {}) },
  };
}

let state = freshState();
const config = new Map([["launchMode", "externalTerminal"]]);
let running = true;
let cpuBackend = false;
let launched = snapshot();

function snapshot() {
  return {
    modelPath: state.selectedModelPath,
    loadSettings: JSON.parse(JSON.stringify(state.loadSettings)),
    launchMode: config.get("launchMode"),
    startedAt: new Date(Date.now() - 42 * 60_000).toISOString(),
  };
}

const REMOTE_URL = "https://gpu-box.lan:8443";
let remoteMode = false;
let openConnectOnLoad = false;
let remoteInfo = null;
let remoteLabel = "gpu-box";

function remoteFixture(kind) {
  const model = {
    url: kind === "unreachable" ? "http://192.168.0.5:8282" : kind === "loading" ? "http://10.0.4.9:8080" : REMOTE_URL,
    checkedAt: Date.now(),
    rttMs: kind === "unreachable" ? undefined : 6,
    isLlamaCpp: kind !== "limited",
    modelId: "qwythos-9b-mythos-5-1m-mtp-Q8_0.gguf",
    modelSizeBytes: Math.round(9.5 * 1024 ** 3),
    modelParams: 9e9,
    trainedContext: 1048576,
    slotContext: kind === "limited" || kind === "auth" || kind === "loading" ? undefined : 65536,
    totalSlots: kind === "limited" || kind === "auth" || kind === "loading" ? undefined : 2,
    modelPath: kind === "loading" || kind === "auth" ? undefined : "/srv/models/qwythos-9b-mythos-5-1m-mtp-Q8_0.gguf",
    buildInfo: kind === "auth" || kind === "limited" || kind === "loading" ? undefined : "b10517-abc",
    vision: kind === "connected",
    state: kind === "connected" ? "ready" : kind === "busy" ? "busy" : kind,
    probes: [{ path: "/health", ok: kind !== "unreachable", detail: kind }],
    error:
      kind === "auth"
        ? { kind: "auth", message: "The server rejected the request (401). It needs an API key." }
        : kind === "unreachable"
          ? { kind: "refused", message: "Connection refused." }
          : kind === "loading"
            ? { kind: "loading", message: "The server is still loading the model." }
            : undefined,
  };
  if (kind === "busy") {
    model.url = "https://llm.team.example";
    model.modelId = "Granid-3.1-32B-Q4_K_M.gguf";
    model.modelPath = "/srv/models/Granid-3.1-32B-Q4_K_M.gguf";
    model.slotContext = 32768;
    model.totalSlots = 4;
    model.buildInfo = "b10488";
    model.vision = false;
    model.rttMs = 21;
    model.slotsBusy = 4;
    model.slotsTotal = 4;
    model.requestsProcessing = 4;
    model.requestsDeferred = 3;
    model.serverGenTokPerSec = 61;
    model.serverPromptTokPerSec = 1900;
  }
  if (kind === "strata-empty" || kind === "strata-ready") {
    Object.assign(model, {
      url: "http://127.0.0.1:47831", state: kind === "strata-empty" ? "no-model" : "limited",
      isLlamaCpp: false, modelId: "unsloth-ud-iq4_xs", modelName: "Qwen3.8-Flash-Next (Unsloth) UD-IQ4_XS",
      slotContext: undefined, servedContext: kind === "strata-empty" ? 262144 : 65536,
      lastKnownModel: kind === "strata-empty", totalSlots: undefined, modelPath: undefined, buildInfo: undefined,
      probes: [{ path: "/v1/models", ok: kind === "strata-ready", detail: kind === "strata-empty" ? "no model listed" : "unsloth-ud-iq4_xs" }],
    });
  }
  return model;
}

const store = {
  getState: () => state,
  getConfig: () => ({ get: (k) => config.get(k), update: async (k, v) => void config.set(k, v) }),
  updateLoadSettings: async (p) => {
    state = { ...state, loadSettings: { ...state.loadSettings, ...p } };
    if (Object.hasOwn(p, "plePath") && state.selectedModelPath) {
      try {
        state.modelCapabilities = core.readEffectiveModelCapabilities(state.selectedModelPath, state.loadSettings.plePath);
      } catch (e) {
        state.modelCapabilities = { ...state.modelCapabilities, fileSizeBytes: undefined, pleOverrideError: String(e.message || e) };
      }
    }
  },
  updateRequestSettings: async (p) => {
    state = { ...state, requestSettings: { ...state.requestSettings, ...p } };
  },
  // In-memory twin of SettingsStore.migrateLegacyGpuOrder (never writes the real config).
  migrateLegacyGpuOrder: async (gpus) => {
    if (state.gpuOrderRevision >= 1 || gpus.length < 2 || !gpus.every((g) => g.llamaDeviceId)) {
      return false;
    }
    const L = state.loadSettings;
    let patch = gpus.every((g) => g.legacyIndex !== undefined) ? core.remapLegacyGpuOrder(L, gpus) : undefined;
    if (!patch && (L.mainGpu || 0) === 0 && core.parseTensorSplit(L.tensorSplit).length < 2) {
      const best = core.preferredMainGpu(gpus);
      patch = best > 0 ? { mainGpu: best } : undefined;
    }
    state = { ...state, gpuOrderRevision: 1, loadSettings: { ...L, ...(patch || {}) } };
    return !!patch;
  },
  applySelectedModel: async (p) => {
    const prev = state.selectedModelPath;
    state = { ...state, selectedModelPath: p, modelCapabilities: core.readModelCapabilities(p) };
    config.set("recentModels", [...new Set([p, prev, ...(config.get("recentModels") || [])].filter(Boolean))].slice(0, 8));
    return state;
  },
  attachMatchingDflash: async (file) => {
    core.validateDflashDraft(state.modelCapabilities, core.readModelCapabilities(file));
    await store.updateLoadSettings({ draftModelPath: file, speculativeMode: "dflash" });
    return true;
  },
  // Without saved profiles: the profile tests use a real SettingsStore.
  getProfilesView: () => undefined,
  getActiveProfile: () => undefined,
  getProfileName: (_model, launched) => launched.name,
  ensureAutoProfile: async () => false,
  restoreLaunched: async (load) => store.updateLoadSettings(load),
  isPromptReplacementsEnabled: () => true,
  isWikipediaLookupEnabled: () => false,
  isDuplicateToolCallGuardEnabled: () => false,
  getEndpoint: () => (remoteMode ? (remoteInfo && remoteInfo.url) || REMOTE_URL : "http://127.0.0.1:8742"),
  getSlotContextSize: (l) => l.contextLength,
  isRemote: () => remoteMode,
  getServerPreferences: () => ({
    mode: remoteMode ? "remote" : "local",
    remoteUrl: remoteMode ? (remoteInfo && remoteInfo.url) || REMOTE_URL : "",
    remoteLabel: remoteMode ? remoteLabel : "",
    lastRemoteModelId: remoteInfo && remoteInfo.modelId ? remoteInfo.modelId : "",
    plainHttpConfirmed: [],
  }),
  getServerTarget: () =>
    remoteMode
      ? { mode: "remote", baseUrl: (remoteInfo && remoteInfo.url) || REMOTE_URL, label: remoteLabel }
      : { mode: "local", baseUrl: "http://127.0.0.1:8742", label: "this machine" },
  setServerMode: async (mode) => {
    remoteMode = mode === "remote";
  },
  setRemoteServer: async () => {
    remoteMode = true;
  },
  setLastRemoteModelId: async () => undefined,
  isPlainHttpConfirmed: () => true,
  confirmPlainHttp: async () => undefined,
};

const sameConfig = () =>
  JSON.stringify(launched.loadSettings) === JSON.stringify(state.loadSettings) &&
  launched.launchMode === config.get("launchMode") &&
  launched.modelPath === state.selectedModelPath;

const processManager = {
  // Like ProcessManager: the running server's launch settings move with the saved ones.
  migrateLegacyGpuOrder: async (gpus) => {
    if (!(await store.migrateLegacyGpuOrder(gpus))) {
      return false;
    }
    const remapped = core.remapLegacyGpuOrder(launched.loadSettings, gpus);
    if (remapped) {
      launched = { ...launched, loadSettings: { ...launched.loadSettings, ...remapped } };
    }
    return true;
  },
  refreshStatus: async () => processManager.getStatus(),
  getStatus: () =>
    remoteMode
      ? {
          mode: "remote",
          running: !!(remoteInfo && (remoteInfo.state === "ready" || remoteInfo.state === "busy" || remoteInfo.state === "limited")),
          endpoint: remoteInfo ? remoteInfo.url : REMOTE_URL,
          message: "remote",
          configDirty: false,
          remote: remoteInfo,
        }
      : {
          running,
          starting: false,
          pid: running ? 8992 : undefined,
          endpoint: "http://127.0.0.1:8742",
          message: running ? "Running (pid 8992)" : "Stopped",
          modelPath: running ? launched.modelPath : undefined,
          configDirty: running && !sameConfig(),
        },
  remote: {
    current: () => (remoteMode ? remoteInfo : undefined),
    nextRetryAt: () => (remoteInfo && remoteInfo.state === "unreachable" ? Date.now() + 30_000 : undefined),
    reset() {},
    refresh: async () => remoteInfo,
  },
  isHttpReady: async () => running,
  // The real binary gives llama.cpp's device order via --list-devices (read-only probe).
  resolveBinary: () => realBinary,
  getServerFeatures: async () => {
    // Explicit fixtures for exercising guards without a GPU or an installed build.
    const fixture = argOf("--features", "");
    if (fixture === "modern") return { probed: true, moeCache: true, draftSampling: true, draftUbatch: true, cacheRam: true, mmprojDevice: true, draftDevice: true, externalPle: "--shard" };
    if (fixture === "old") return { ...core.NO_SERVER_FEATURES, probed: true };
    return realBinary ? core.probeLlamaServerFeatures({ binary: realBinary, command: realBinary,
      prefixArgs: [], env: core.withBinaryDirEnv(realBinary) }) : { ...core.NO_SERVER_FEATURES };
  },
  isCpuBackend: () => cpuBackend,
  effectiveLaunchMode: () => "background",
  launchModeFallbackReason: () => undefined,
  getLaunchedConfig: () => (running ? launched : undefined),
  claimLaunch: () => ({ id: 1 }),
  releaseLaunch() {},
  start: async () => {
    running = true;
    launched = snapshot();
    return { message: "Server ready" };
  },
  stop: async () => {
    running = false;
  },
};

const installer = {
  getInstalledInfo: () => ({ activeBackend: cpuBackend ? "cpu" : "vulkan", tag: "b11163", binaryVersion: "version: 11163" }),
  getInstalledInfoCached() {
    return this.getInstalledInfo();
  },
  getUiBackendOptions: () => [
    { id: "vulkan", label: "Vulkan", installed: true, installedTag: "b11163", active: !cpuBackend, available: true },
    { id: "rocm", label: "ROCm", installed: false, active: false, available: true },
    { id: "cpu", label: "CPU", installed: cpuBackend, installedTag: cpuBackend ? "b11163" : undefined, active: cpuBackend, available: true },
    { id: "path", label: "PATH", installed: false, active: false, available: true },
  ],
  resolveActiveUiBackend: () => (cpuBackend ? "cpu" : "vulkan"),
  peekUpdateCheck: () => ({ latestTag: "b11165", installedTag: "b11163", updateAvailable: true, checkFailed: false, pending: false }),
  getUpdateCheck: async () => ({ latestTag: "b11165", installedTag: "b11163", updateAvailable: true, checkFailed: false, pending: false }),
};

const now = Date.now();
const gens = [39.8, 38.9, 37.5, 36.9, 37.8, 41.2, 37.4, 36.2, 35.9];
const prompts = [150, 190, 120, 130, 125, 100, 160, 330, 365];
const history = gens
  .map((g, i) => ({
    genTokPerSec: g,
    promptTokPerSec: prompts[i],
    cacheHitPct: 90 + (i % 5),
    finishedAt: now - (gens.length - i) * 90_000,
    completionTokens: 300 + i * 20,
    durationMs: 60_000,
  }))
  .reverse();
const perfSnap = {
  generating: false,
  genTokPerSec: 35.9,
  promptTokPerSec: 365,
  cacheHitPct: 94.6,
  draftAcceptancePct: 96.7,
  completionTokens: 419,
  startedAt: now - 162_600,
  finishedAt: now,
  speculativeMode: "mtp",
  promptTokens: 61000,
  contextLimit: 81664,
  contextPct: 74.7,
  contextLevel: "ok",
  contextBreakdown: {
    segments: [
      { key: "tools", label: "Tools", tokens: 22400 },
      { key: "system", label: "System", tokens: 3100 },
      { key: "history", label: "History", tokens: 4200 },
      { key: "toolResults", label: "Tool results", tokens: 30700 },
      { key: "request", label: "Request", tokens: 600 },
      { key: "free", label: "Free", tokens: 20664 },
    ],
    usedTokens: 61000,
    limitTokens: 81664,
  },
  history,
};
const perf = {
  get: () => perfSnap,
  detailLines: () => ["Last: 35.9 tok/s"],
  hasLastRequestContext: () => true,
  hasLastResponseTrace: () => true,
  setSpeculativeMode() {},
  setTarget() {},
  getTarget() { return undefined; },
  formatLastRequestContext: () => "",
  formatLastResponseTrace: () => "",
};

const modelActions = new Proxy(
  {},
  {
    get: (_t, name) => async (...a) => {
      log.push({ dir: "action", name: String(name) });
      if (name === "selectModel" && a[0]) {
        await store.applySelectedModel(a[0]);
        await provider.pushState();
      }
    },
  }
);

const log = [];
const clients = new Set();
let lastStateMessage = null;
let handler = async () => undefined;
const webview = {
  options: {},
  html: "",
  cspSource: "",
  // The page loads out/webview/sidebar.{css,js} from this server.
  asWebviewUri: (u) => ({ toString: () => `/webview/${path.basename(u.fsPath)}` }),
  postMessage: (m) => {
    if (m.type === "state") lastStateMessage = m;
    log.push({ dir: "toWebview", type: m.type, seq: m.seq });
    const data = `data: ${JSON.stringify(m)}\n\n`;
    for (const res of clients) {
      res.write(data);
    }
    return Promise.resolve(true);
  },
  onDidReceiveMessage: (h) => {
    handler = h;
    return { dispose() {} };
  },
};

const webviewDir = path.resolve(__dirname, "..", "out", "webview");
const provider = new SettingsViewProvider(
  { fsPath: path.resolve(__dirname, "..") },
  store,
  processManager,
  installer,
  perf,
  async () => {
    running = true;
    launched = snapshot();
  },
  modelActions,
  () => undefined,
  { get: () => undefined, update: async () => undefined }
);
provider.resolveWebviewView({ webview, onDidDispose: () => ({ dispose() {} }), onDidChangeVisibility: () => ({ dispose() {} }), visible: true }, {}, {});

const shim = `<script>
  window.__sent = [];
  window.__errs = [];
  window.addEventListener('error', (e) => window.__errs.push(e.message + ' @' + e.lineno + ':' + e.colno));
  window.acquireVsCodeApi = () => ({
    postMessage: (m) => { window.__sent.push(m); fetch('/msg', { method: 'POST', body: JSON.stringify(m) }); },
    getState: () => { try { return JSON.parse(sessionStorage.getItem('vsstate') || 'null'); } catch { return null; } },
    setState: (s) => { sessionStorage.setItem('vsstate', JSON.stringify(s)); return s; },
  });
  window.__received = [];
  const es = new EventSource('/events');
  es.onmessage = (e) => {
    const data = JSON.parse(e.data);
    window.__received.push(data.type);
    window.dispatchEvent(new MessageEvent('message', { data }));
    if (location.search.indexOf('shot=1') >= 0) es.close();
  };
  if (location.search.indexOf('shot=1') >= 0) setTimeout(() => es.close(), 400);
</script>`;

function pageHtml() {
  let html = webview.html;
  html = html.replace(/<meta http-equiv="Content-Security-Policy"[^>]*>/, "");
  html = html.replace("<head>", `<head>${shim}<style>body{max-width:${argOf("--width", "360")}px;margin:0 auto;border-left:1px solid #333;border-right:1px solid #333;min-height:100vh}</style>`);
  const boot = [];
  if (lastStateMessage) boot.push(lastStateMessage);
  if (openConnectOnLoad) boot.push({ type: "openConnect" });
  if (boot.length) {
    const calls = boot
      .map((m) => `window.dispatchEvent(new MessageEvent('message', { data: ${JSON.stringify(m)} }));`)
      .join("");
    html = html.replace(
      "</body>",
      `<script>document.addEventListener('DOMContentLoaded', () => { ${calls} });</script></body>`
    );
  }
  // VS Code theme variables the webview relies on.
  html = html.replace(
    "</head>",
    `<style>:root{--vscode-sideBar-background:#181818;--vscode-foreground:#cccccc;--vscode-descriptionForeground:#9d9d9d;--vscode-input-background:#252526;--vscode-input-foreground:#cccccc;--vscode-input-border:#3c3c3c;--vscode-button-background:#0e639c;--vscode-button-foreground:#fff;--vscode-button-secondaryBackground:#3a3d41;--vscode-button-secondaryForeground:#fff;--vscode-textLink-foreground:#3794ff;--vscode-font-family:"Segoe UI",system-ui,sans-serif}</style></head>`
  );
  return html;
}

function applyScenario(name) {
  cpuBackend = false;
  remoteMode = false;
  remoteInfo = null;
  remoteLabel = "gpu-box";
  openConnectOnLoad = name === "connect";
  config.set("launchMode", "externalTerminal");
  state = freshState();
  running = name !== "stopped" && !name.startsWith("remote") && name !== "connect";
  launched = snapshot();
  if (name.startsWith("remote-")) {
    remoteMode = true;
    if (name === "remote-busy") remoteLabel = "team box";
    remoteInfo = remoteFixture(name.slice("remote-".length));
    perfSnap.speculativeMode = undefined;
  } else {
    perfSnap.speculativeMode = "mtp";
  }
  if (name === "dirty") {
    state = { ...state, loadSettings: { ...state.loadSettings, contextLength: 65536, cacheTypeV: "q4_0" } };
  } else if (name === "spill") {
    state = freshState({ contextLength: 262144, cacheTypeK: "f16", cacheTypeV: "f16" });
    launched = snapshot();
  } else if (name === "model") {
    // Server still runs an older pick; the sidebar selection has moved on.
    const other = core.listLocalModelEntries({ get: () => undefined }).find((e) => e.path !== state.selectedModelPath);
    if (other) {
      launched = { ...snapshot(), modelPath: other.path };
      config.set("recentModels", [state.selectedModelPath, other.path]);
    }
  } else if (name === "cpu") {
    cpuBackend = true;
    state = freshState({ contextLength: 32768 });
    launched = snapshot();
  }
}

const server = http.createServer(async (req, res) => {
  if (req.url === "/" || req.url?.startsWith("/?")) {
    res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
    res.end(pageHtml());
    return;
  }
  if (req.url?.startsWith("/webview/")) {
    const file = path.join(webviewDir, path.basename(req.url.split("?")[0]));
    const type = file.endsWith(".css") ? "text/css" : file.endsWith(".js") ? "text/javascript" : "application/json";
    fs.readFile(file, (err, data) => {
      res.writeHead(err ? 404 : 200, { "content-type": type });
      res.end(err ? "" : data);
    });
    return;
  }
  if (req.url === "/events") {
    res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache", connection: "keep-alive" });
    res.write(": ok\n\n");
    clients.add(res);
    req.on("close", () => clients.delete(res));
    // "ready" usually arrives before the stream is open; push once it is.
    setTimeout(() => void provider.pushState(), 50);
    return;
  }
  if (req.method === "POST" && (req.url === "/msg" || req.url === "/scenario")) {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", async () => {
      try {
        const msg = JSON.parse(body || "{}");
        if (req.url === "/scenario") {
          applyScenario(msg.name || "running");
          await provider.pushState();
        } else {
          log.push({ dir: "fromWebview", type: msg.type, seq: msg.seq });
          await handler(msg);
        }
        res.writeHead(204);
        res.end();
      } catch (e) {
        console.error(e);
        res.writeHead(500);
        res.end(String(e));
      }
    });
    return;
  }
  if (req.method === "POST" && req.url === "/coreEstimate") {
    // Core estimate for arbitrary settings, to compare against what the page shows.
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      const patch = JSON.parse(body || "{}");
      const settings = { ...state.loadSettings, ...patch };
      const gpus = cpuBackend ? [] : core.detectGpus(false, realBinary);
      const { estimate, view } = core.computeMemoryView(state.modelCapabilities, settings, gpus, { cpuOnly: cpuBackend });
      const perGpu = (estimate?.charts.gpus || []).map((c) => ({ gpu: c.gpuIndex, total: c.totalBytes }));
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ perGpu, ram: estimate?.charts.ram.totalBytes, willSpill: estimate?.willSpill, level: view?.level }));
    });
    return;
  }
  if (req.url === "/debug") {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ state: state.loadSettings, launched: launched.loadSettings, running, log: log.slice(-60) }, null, 1));
    return;
  }
  res.writeHead(404);
  res.end();
});
server.listen(port, "127.0.0.1", () => {
  console.log(`sidebar harness on http://127.0.0.1:${port}/ (model: ${path.basename(modelPath) || "none"})`);
});
