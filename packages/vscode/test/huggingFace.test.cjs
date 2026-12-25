// Hugging Face download paths of the extension (library picker, starter, Resume)
// against a local HTTP fixture. Runs the compiled modules with a stub `vscode`.
//   npm test -w llama-aio-vs
const assert = require("node:assert/strict");
const { describe, it, before, after, beforeEach } = require("node:test");
const Module = require("module");
const path = require("path");
const fs = require("node:fs");
const os = require("node:os");
const http = require("node:http");
const { createHash } = require("node:crypto");

// Real SettingsStore instances below keep their config under a temp home.
const home = fs.mkdtempSync(path.join(os.tmpdir(), "llama-aio-hf-home-"));
process.env.HOME = home;
process.env.USERPROFILE = home;

const warnings = [];
const origResolve = Module._resolveFilename;
Module._resolveFilename = function (request, ...rest) {
  return request === "vscode" ? "vscode" : origResolve.call(this, request, ...rest);
};
require.cache.vscode = require.cache.vscode || {
  id: "vscode",
  filename: "vscode",
  loaded: true,
  exports: {
    window: {
      showWarningMessage: async (msg) => { warnings.push(msg); return undefined; },
      showInformationMessage: async () => undefined,
      showErrorMessage: async (msg) => { warnings.push(msg); return undefined; },
      setStatusBarMessage: () => undefined,
    },
    workspace: {},
    commands: { executeCommand: async () => undefined },
    env: {},
    UIKind: { Desktop: 1, Web: 2 },
    extensions: { getExtension: () => undefined },
    QuickPickItemKind: { Separator: -1, Default: 0 },
    Uri: { file: (fsPath) => ({ fsPath }), joinPath: (base, ...parts) => ({ fsPath: path.join(base.fsPath, ...parts) }) },
    ProgressLocation: {},
    ViewColumn: {},
    EventEmitter: class {},
  },
};

const core = require("@llama-aio/core");
const out = path.join(__dirname, "..", "out-harness");
const { repoDflashDrafts, discoverDflashDrafts, fetchDflashDraft, estimateDraftChoices, downloadGgufSelection, downloadStarterModel } = require(path.join(out, "huggingFace.js"));
const { SettingsViewProvider } = require(path.join(out, "settingsView.js"));

const sha = (s) => createHash("sha256").update(s).digest("hex");

/** Header-only GGUF v3 naming a llama model; all bytes are ASCII, so it travels as a string. */
function miniGgufText(arch = "llama", numbers = {}) {
  const u32 = (n) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
  const u64 = (n) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; };
  const str = (v) => Buffer.concat([u64(Buffer.byteLength(v)), Buffer.from(v)]);
  return Buffer.concat([
    u32(0x46554747), u32(3), u64(0), u64(1 + Object.keys(numbers).length),
    str("general.architecture"), u32(8), str(arch),
    ...Object.entries(numbers).flatMap(([key, n]) => [str(key), u32(4), u32(n)]),
    Buffer.alloc(64),
  ]).toString("latin1");
}

/** Serves `files` (repo path → body) with Range support and records every GET. */
let server;
let origin;
let files = {};
const requests = [];
before(async () => {
  server = http.createServer((req, res) => {
    const rel = decodeURIComponent(new URL(req.url, "http://x").pathname.replace(/^\/[^/]+\/[^/]+\/resolve\/main\//, ""));
    requests.push({ path: rel, range: req.headers.range });
    const body = files[rel];
    if (body === undefined) {
      res.writeHead(404);
      res.end();
      return;
    }
    const m = /^bytes=(\d+)-$/.exec(req.headers.range || "");
    if (m) {
      const start = Number(m[1]);
      const part = body.slice(start);
      res.writeHead(206, {
        "Content-Length": Buffer.byteLength(part),
        "Content-Range": `bytes ${start}-${body.length - 1}/${body.length}`,
      });
      res.end(part);
      return;
    }
    res.writeHead(200, { "Content-Length": Buffer.byteLength(body) });
    res.end(body);
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  origin = `http://127.0.0.1:${server.address().port}`;
  process.env.HF_ENDPOINT = origin;
});
after(() => server.close());

let modelsDir;
let loadSettings;
let selected;
const config = {
  get: (key, fallback) => (key === "modelsDir" ? modelsDir : key === "extraModelDirs" ? [] : fallback),
  update: async () => undefined,
};
const store = {
  getConfig: () => config,
  getState: () => ({ loadSettings }),
  updateLoadSettings: async (patch) => { loadSettings = { ...loadSettings, ...patch }; },
  applySelectedModel: async (dest) => { selected.push(dest); },
};

function hfFor(modelId, listing) {
  return {
    listGgufFiles: async (id) => {
      assert.equal(id, modelId);
      return listing;
    },
    localDestFor: (id, filePath) => path.join(modelsDir, id.replace("/", "__"), ...filePath.split("/")),
  };
}

/** Repo listing entries (size + digest + URL) for the bodies in `files`. */
function listingFor(modelId, names) {
  return names.map((name) => ({
    path: name,
    size: Buffer.byteLength(files[name]),
    sha256: sha(files[name]),
    url: `${origin}/${modelId}/resolve/main/${name}`,
  }));
}

beforeEach(() => {
  modelsDir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-aio-hf-"));
  loadSettings = {};
  selected = [];
  files = {};
  requests.length = 0;
  warnings.length = 0;
});

describe("Resume of an interrupted split GGUF", () => {
  it("resumes a later shard from its saved offset through the sidebar handler", async () => {
    const modelId = "fixture/split";
    files = { "M-Q4-00001-of-00002.gguf": "first-shard", "M-Q4-00002-of-00002.gguf": "second-shard-body" };
    const listing = listingFor(modelId, Object.keys(files));
    const repoDir = path.join(modelsDir, "fixture__split");
    fs.mkdirSync(repoDir, { recursive: true });
    fs.writeFileSync(path.join(repoDir, "M-Q4-00001-of-00002.gguf"), files["M-Q4-00001-of-00002.gguf"]);
    fs.writeFileSync(path.join(repoDir, "M-Q4-00002-of-00002.gguf.partial"), "sec");

    const provider = Object.create(SettingsViewProvider.prototype);
    provider.store = store;
    provider.hf = () => hfFor(modelId, listing);
    provider.modelActions = { selectModel: async (dest) => { selected.push(dest); } };
    provider.pushState = async () => undefined;
    await provider.resumePartialDownloads();

    assert.deepEqual(warnings, [], "no error shown");
    assert.deepEqual(requests, [{ path: "M-Q4-00002-of-00002.gguf", range: "bytes=3-" }]);
    assert.equal(fs.readFileSync(path.join(repoDir, "M-Q4-00002-of-00002.gguf"), "utf8"), files["M-Q4-00002-of-00002.gguf"]);
    assert.equal(fs.existsSync(path.join(repoDir, "M-Q4-00002-of-00002.gguf.partial")), false);
    assert.deepEqual(selected, [path.join(repoDir, "M-Q4-00001-of-00002.gguf")], "selects the model, not the shard");
  });

  it("runs once for several interrupted shards of the same model", async () => {
    const modelId = "fixture/split";
    files = { "M-Q4-00001-of-00002.gguf": "first-shard", "M-Q4-00002-of-00002.gguf": "second-shard-body" };
    const listing = listingFor(modelId, Object.keys(files));
    const repoDir = path.join(modelsDir, "fixture__split");
    fs.mkdirSync(repoDir, { recursive: true });
    fs.writeFileSync(path.join(repoDir, "M-Q4-00001-of-00002.gguf.partial"), "fir");
    fs.writeFileSync(path.join(repoDir, "M-Q4-00002-of-00002.gguf.partial"), "sec");

    const provider = Object.create(SettingsViewProvider.prototype);
    provider.store = store;
    provider.hf = () => hfFor(modelId, listing);
    provider.modelActions = { selectModel: async (dest) => { selected.push(dest); } };
    provider.pushState = async () => undefined;
    await provider.resumePartialDownloads();

    assert.deepEqual(warnings, []);
    assert.deepEqual(requests.map((r) => r.range).sort(), ["bytes=3-", "bytes=3-"]);
    assert.equal(selected.length, 1);
  });
});

describe("Resume of an interrupted companion", () => {
  it("resumes the interrupted projector even when the language model prefers another", async () => {
    const modelId = "fixture/vision";
    files = {
      "Vision-Q4_K_M.gguf": "language-model-body",
      "mmproj-Vision-Q4_0.gguf": "q4-projector-body",
      "mmproj-Vision-F16.gguf": "f16-projector-body",
    };
    const listing = listingFor(modelId, Object.keys(files));
    const repoDir = path.join(modelsDir, "fixture__vision");
    fs.mkdirSync(repoDir, { recursive: true });
    fs.writeFileSync(path.join(repoDir, "Vision-Q4_K_M.gguf.partial"), "lang");
    fs.writeFileSync(path.join(repoDir, "mmproj-Vision-Q4_0.gguf.partial"), "q4-p");

    const provider = Object.create(SettingsViewProvider.prototype);
    provider.store = store;
    provider.hf = () => hfFor(modelId, listing);
    provider.modelActions = { selectModel: async (dest) => { selected.push(dest); } };
    provider.pushState = async () => undefined;
    await provider.resumePartialDownloads();

    assert.deepEqual(warnings, []);
    for (const name of Object.keys(files)) {
      assert.equal(fs.readFileSync(path.join(repoDir, name), "utf8"), files[name], name);
      assert.equal(fs.existsSync(path.join(repoDir, `${name}.partial`)), false, `${name}.partial left behind`);
    }
    const ranges = Object.fromEntries(requests.map((r) => [r.path, r.range]));
    assert.equal(ranges["mmproj-Vision-Q4_0.gguf"], "bytes=4-", "Q4 projector resumed from its offset");
    assert.equal(ranges["Vision-Q4_K_M.gguf"], "bytes=4-");
    assert.equal(requests.filter((r) => r.path === "mmproj-Vision-F16.gguf").length, 1, "preferred projector fetched once");
    assert.deepEqual(selected, [path.join(repoDir, "Vision-Q4_K_M.gguf")]);
  });

  it("merges a resumed companion with the same file queued by its language model", async () => {
    const modelId = "fixture/vision";
    files = { "Vision-Q4_K_M.gguf": "language-model-body", "mmproj-Vision-F16.gguf": "f16-projector-body" };
    const listing = listingFor(modelId, Object.keys(files));
    const repoDir = path.join(modelsDir, "fixture__vision");
    fs.mkdirSync(repoDir, { recursive: true });
    fs.writeFileSync(path.join(repoDir, "Vision-Q4_K_M.gguf.partial"), "lang");
    fs.writeFileSync(path.join(repoDir, "mmproj-Vision-F16.gguf.partial"), "f16-");

    const provider = Object.create(SettingsViewProvider.prototype);
    provider.store = store;
    provider.hf = () => hfFor(modelId, listing);
    provider.modelActions = { selectModel: async (dest) => { selected.push(dest); } };
    provider.pushState = async () => undefined;
    await provider.resumePartialDownloads();

    assert.deepEqual(warnings, []);
    assert.equal(requests.filter((r) => r.path === "mmproj-Vision-F16.gguf").length, 1, "one transfer for one file");
    assert.equal(fs.readFileSync(path.join(repoDir, "mmproj-Vision-F16.gguf"), "utf8"), files["mmproj-Vision-F16.gguf"]);
  });
});

describe("Split vision projectors", () => {
  it("downloads every part of a companion-only split mmproj before attaching it", async () => {
    const modelId = "fixture/projector";
    files = { "mmproj-f16-00001-of-00002.gguf": "projector-one", "mmproj-f16-00002-of-00002.gguf": "projector-two" };
    const listing = listingFor(modelId, Object.keys(files));
    const result = await downloadGgufSelection(hfFor(modelId, listing), store, modelId, "mmproj-f16-00001-of-00002.gguf");
    assert.equal(result, undefined);
    assert.deepEqual(requests.map((r) => r.path).sort(), Object.keys(files));
    const repoDir = path.join(modelsDir, "fixture__projector");
    for (const name of Object.keys(files)) {
      assert.equal(fs.readFileSync(path.join(repoDir, name), "utf8"), files[name]);
    }
    assert.equal(loadSettings.mmprojPath, path.join(repoDir, "mmproj-f16-00001-of-00002.gguf"));
  });

  it("does not attach a split companion when one part fails", async () => {
    const modelId = "fixture/projector";
    files = { "mmproj-f16-00001-of-00002.gguf": "projector-one", "mmproj-f16-00002-of-00002.gguf": "projector-two" };
    const listing = listingFor(modelId, Object.keys(files));
    delete files["mmproj-f16-00002-of-00002.gguf"];
    await assert.rejects(downloadGgufSelection(hfFor(modelId, listing), store, modelId, "mmproj-f16-00001-of-00002.gguf"));
    assert.equal(loadSettings.mmprojPath, undefined);
  });

  it("fetches every part of a split mmproj alongside a language model", async () => {
    const modelId = "fixture/vision";
    files = {
      "Vision-Q4_K_M.gguf": "language-model",
      "mmproj-f16-00001-of-00002.gguf": "projector-one",
      "mmproj-f16-00002-of-00002.gguf": "projector-two",
    };
    const listing = listingFor(modelId, Object.keys(files));
    const dest = await downloadGgufSelection(hfFor(modelId, listing), store, modelId, "Vision-Q4_K_M.gguf");
    const repoDir = path.join(modelsDir, "fixture__vision");
    assert.equal(dest, path.join(repoDir, "Vision-Q4_K_M.gguf"));
    assert.deepEqual(requests.map((r) => r.path).sort(), Object.keys(files).sort());
    assert.deepEqual(warnings, []);
    for (const name of Object.keys(files)) {
      assert.equal(fs.readFileSync(path.join(repoDir, name), "utf8"), files[name]);
    }
  });

  it("keeps an incomplete automatic projector out of model selection", async () => {
    const modelId = "fixture/vision";
    const projector = "x".repeat(1024 * 1024);
    files = {
      "Vision-Q4_K_M.gguf": miniGgufText(),
      "mmproj-f16-00001-of-00002.gguf": projector,
      "mmproj-f16-00002-of-00002.gguf": projector,
    };
    const listing = listingFor(modelId, Object.keys(files));
    delete files["mmproj-f16-00002-of-00002.gguf"];
    const dest = await downloadGgufSelection(hfFor(modelId, listing), store, modelId, "Vision-Q4_K_M.gguf");
    const repoDir = path.join(modelsDir, "fixture__vision");
    assert.equal(dest, path.join(repoDir, "Vision-Q4_K_M.gguf"));
    assert.equal(fs.statSync(path.join(repoDir, "mmproj-f16-00001-of-00002.gguf")).size, projector.length);
    assert.equal(fs.existsSync(path.join(repoDir, "mmproj-f16-00002-of-00002.gguf")), false);
    assert.match(warnings.join("\n"), /companion file failed/);

    const real = new core.SettingsStore(new core.ConfigFile());
    const state = await real.applySelectedModel(dest, { attachMmproj: true, recommendDefaults: false });
    assert.equal(state.selectedModelPath, dest);
    assert.equal(state.loadSettings.mmprojPath || "", "", "half a split projector must not be attached");
  });
});

describe("Starter model", () => {
  it("re-downloads a truncated local copy instead of reusing it", async () => {
    const { repoId, filePath } = core.STARTER_MODEL;
    files = { [filePath]: "seventeen bytes!!" };
    assert.equal(files[filePath].length, 17);
    const listing = listingFor(repoId, [filePath]);
    const hf = hfFor(repoId, listing);
    const dest = hf.localDestFor(repoId, filePath);
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.writeFileSync(dest, "x");
    const got = await downloadStarterModel(hf, store);
    assert.equal(got, dest);
    assert.equal(requests.filter((r) => r.path === filePath).length, 1);
    assert.equal(fs.readFileSync(dest, "utf8"), files[filePath]);
    assert.deepEqual(selected, [dest]);
  });

  it("refuses to reuse a local copy it cannot verify when the listing fails", async () => {
    const { repoId, filePath } = core.STARTER_MODEL;
    files = { [filePath]: "seventeen bytes!!" };
    const hf = { ...hfFor(repoId, []), listGgufFiles: async () => { throw new Error("listing offline"); } };
    const dest = hf.localDestFor(repoId, filePath);
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.writeFileSync(dest, "x");
    await assert.rejects(downloadStarterModel(hf, store), /cannot be verified.*|listing offline/s);
    assert.deepEqual(requests, [], "no transfer started");
    assert.deepEqual(selected, [], "nothing selected");
    assert.equal(fs.readFileSync(dest, "utf8"), "x", "existing file left alone");
  });

  it("still downloads a fresh starter when the listing fails and nothing is on disk", async () => {
    const { repoId, filePath } = core.STARTER_MODEL;
    files = { [filePath]: "seventeen bytes!!" };
    const hf = { ...hfFor(repoId, []), listGgufFiles: async () => { throw new Error("listing offline"); } };
    const got = await downloadStarterModel(hf, store);
    assert.equal(fs.readFileSync(got, "utf8"), files[filePath]);
    assert.deepEqual(selected, [got]);
  });
});

describe("DFlash discovery and memory", () => {
  const target = "Muse-Glimmer-1.5-30B";
  const repo = "fixture/" + target + "-GGUF";
  const draft = "dflash-" + target + "-Q4_K_M.gguf";
  const main = target + "-UD-IQ3_XXS.gguf";
  const GiB = 1024 ** 3;
  const model = { name: target, path: main, architecture: "muse-glimmer", embeddingLength: 6656,
    blockCount: 52, fileSizeBytes: 10 * GiB, attentionHeadCount: 52, attentionHeadCountKv: 8, maxContextLength: 131072 };
  const caps = { ...model, path: draft, architecture: "dflash", blockCount: 5, fileSizeBytes: GiB };
  it("matches Meta's parenthesized quant and only offers complete drafts for that checkpoint", () => {
    const name = "Muse Glimmer 1.5 30B INT4 (Q4_K)";
    const meta = target + "-INT4-Q4_K.gguf";
    assert.equal(core.dflashTarget({ ...model, name, path: meta }), target);
    const paths = [meta, "dflash-" + meta, "DFlash/" + target + "-Q8_0.gguf",
      "dflash-Muse-Glimmer-1.0-30B-Q4.gguf", "dflash-" + target + "-Q8_0-00001-of-00002.gguf"];
    const choices = repoDflashDrafts(paths.map((path, i) => ({ path, size: 100 + i, url: "" })));
    assert.deepEqual(choices(core.dflashModelName(meta)).map(f => f.path), paths.slice(1, 3));
    assert.deepEqual(choices("Muse-Glimmer-1.5-3B"), []);
    core.validateDflashDraft({ ...model, name }, { ...caps, path: "dflash-" + meta });
  });

  it("queues only the chosen DFlash shards alongside the normal companions and keeps drafting opt-in", async () => {
    const first = draft.replace(".gguf", "-00001-of-00002.gguf");
    const second = first.replace("00001", "00002");
    const projector = "mmproj-f16.gguf";
    files = { [main]: "model", [first]: "part1", [second]: "part2", [projector]: "projector",
      ["dflash-" + target + "-Q8_0.gguf"]: "other" };
    const hf = hfFor(repo, listingFor(repo, Object.keys(files)));
    await assert.rejects(downloadGgufSelection(hf, store, repo, main, { path: first, size: 99 }), /draft changed/);
    await assert.rejects(downloadGgufSelection(hf, store, repo, main, { path: projector, size: 9 }), /draft changed/);
    assert.deepEqual(requests, []);
    const dest = await downloadGgufSelection(hf, store, repo, main, { path: first, size: 10 });
    assert.equal(dest, hf.localDestFor(repo, main));
    assert.deepEqual(requests.map(r => r.path).sort(), [main, projector, first, second].sort());
    assert.equal(loadSettings.speculativeMode, undefined);
  });

  it("supports downloading just the model or just the draft from a mixed repo", async () => {
    files = { [main]: "model", [draft]: "draft" };
    const hf = hfFor(repo, listingFor(repo, Object.keys(files)));
    assert.equal(await downloadGgufSelection(hf, store, repo, main), hf.localDestFor(repo, main));
    assert.deepEqual(requests.map(r => r.path), [main]);
    assert.equal(await downloadGgufSelection(hf, store, repo, draft), undefined);
    assert.deepEqual(requests.map(r => r.path), [main, draft]);
    assert.deepEqual(loadSettings, {});
  });

  it("only downloads the matching draft, preserves the target and reuses the local file", async () => {
    files = { [draft]: miniGgufText("dflash"), [main]: miniGgufText(), "mmproj-f16.gguf": "projector",
      "dflash-Muse-Glimmer-1.0-30B-Q4.gguf": "old", "dflash-Muse-Glimmer-1.5-3B-Q4.gguf": "small",
      "dflash-Muse-Glimmer-1.5-30B-Q8_0-00001-of-00002.gguf": "incomplete" };
    const listing = listingFor(repo, Object.keys(files));
    assert.deepEqual(core.languageGgufFiles(listing).map(f => f.path), [main]);
    const hf = { ...hfFor(repo, listing), listLocalModels: () => [], searchGgufModels: async () => [{ id: repo }],
      getModelLicense: async () => ({ needsConfirm: false }), probeDraft: async () => caps };
    const { choices } = await discoverDflashDrafts(hf, store, model);
    assert.deepEqual(choices.map(c => c.path), [draft]);
    const real = new core.SettingsStore(new core.ConfigFile());
    const before = await real.setState({ selectedModelPath: main, modelCapabilities: model,
      loadSettings: { ...core.DEFAULT_LOAD_SETTINGS, speculativeMode: "ngram-dflash" } });
    const file = await fetchDflashDraft(hf, store, model, choices[0]);
    assert.deepEqual(requests.map(r => r.path), [draft]);
    assert.equal(await real.attachMatchingDflash(file, before), true);
    assert.equal(real.getState().loadSettings.draftModelPath, file);
    assert.equal(real.getState().loadSettings.speculativeMode, "ngram-dflash");
    assert.equal(real.getState().selectedModelPath, main);
    await real.setState({ selectedModelPath: "other.gguf" });
    assert.equal(await real.attachMatchingDflash(file, before), false);
    hf.listLocalModels = () => [file];
    const local = await discoverDflashDrafts(hf, store, model);
    assert.deepEqual(local.choices.map(c => c.path), [file]);
    assert.equal(local.choices[0].repo, undefined);
  });

  it("finds a base model's draft in a folder beside a fine-tune, says so, and prefers an exact one", async t => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "dflash-folders-"));
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));
    const tuned = path.join(root, "disk", "tuned", target + "-Uncensored-IQ2_M.gguf");
    const beside = path.join(root, "disk", "official", draft);
    const exact = path.join(root, "library", "dflash-" + target + "-Uncensored-Q4_0.gguf");
    for (const file of [tuned, beside, exact]) {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(file, miniGgufText("dflash", { "dflash.block_count": 5, "dflash.embedding_length": 6656 }), "latin1");
    }
    const hf = { ...hfFor(repo, []), listLocalModels: () => [exact], searchGgufModels: async () => [] };
    const tunedModel = { ...model, name: undefined, path: tuned };
    const { choices } = await discoverDflashDrafts(hf, store, tunedModel);
    assert.deepEqual(choices.map(c => [c.path, c.madeFor]), [[exact, undefined], [beside, target]]);
  });

  it("rejects conflicting metadata even with a matching filename", () => {
    for (const mismatch of [{ architecture: "llama" }, { embeddingLength: 1024 },
      { baseModelName: "Qwen3.8 27B" }, { dflashTargetLayers: [2, 52] }]) {
      assert.throws(() => core.validateDflashDraft(model, { ...caps, ...mismatch }));
    }
  });

  it("suggests the other card for the draft before splitting the main model", () => {
    const choices = [{ repo, path: draft, size: 8 * GiB, caps: { ...caps, fileSizeBytes: 8 * GiB } }];
    const settings = { ...core.DEFAULT_LOAD_SETTINGS, splitMode: "none", mainGpu: 1, gpuOffload: 52,
      contextLength: 4096, draftGpuOffload: 99, tensorSplit: "10,90" };
    const cards = ["RX 9060 XT", "RX 9070 XT"].map((name, index) => ({
      index, name, totalBytes: 18 * GiB, llamaDeviceId: "Vulkan" + index,
    }));
    const run = (draftDevice, supported = true) => estimateDraftChoices(choices, model,
      { ...settings, draftDevice }, cards, false, supported);
    const auto = run("");
    assert.equal(auto.recommended, -1);
    assert.deepEqual(auto.rows[0].alternative, { device: "Vulkan0", label: "RX 9060 XT" });
    assert.match(auto.rows[0].detail, /main model stays on RX 9070 XT/);
    assert.doesNotMatch(auto.rows[0].detail, /layer splitting/);
    assert.equal(run("Vulkan0").recommended, 0);
    assert.equal(run("Vulkan1").rows[0].alternative, undefined);
    assert.equal(run("", false).rows[0].alternative, undefined);
  });

  it("includes KV, replaces the selected draft, and refuses unknown or spilling placements", () => {
    const choices = [20, 1, 2].map(n => ({ repo, path: draft, size: n * GiB, caps: { ...caps, fileSizeBytes: n * GiB } }));
    choices.push({ repo, path: draft, size: 123 });
    const settings = { ...core.DEFAULT_LOAD_SETTINGS, splitMode: "none", mainGpu: 0, gpuOffload: 99, contextLength: 4096, draftGpuOffload: 99, draftModelPath: "old.gguf" };
    const gpu = (index, size) => ({ index, name: "test", totalBytes: size * GiB, llamaDeviceId: "Vulkan" + index });
    const gpus = [gpu(0, 24), gpu(1, 4)];
    const run = (patch, cards = gpus) => estimateDraftChoices(choices, model, { ...settings, ...patch }, cards, false);
    const result = run({ draftDevice: "Vulkan1" });
    assert.equal(result.recommended, 1);
    assert.ok(result.rows[1].bytes > GiB);
    assert.equal(result.rows[0].level, "spill");
    assert.equal(result.rows[3].level, "unknown");
    assert.equal(run({}, []).recommended, -1);
    assert.equal(run({ draftDevice: "Vulkan1" }, [gpu(0, 24), gpu(1, 1)]).recommended, -1);
    assert.equal(run({ draftDevice: "none" }).rows[1].bytes, 0);
    assert.ok(run({ contextLength: 32768 }).rows[1].bytes > result.rows[1].bytes);
  });
});
