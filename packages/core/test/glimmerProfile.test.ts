import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import { ConfigFile } from "../src/config";
import { SettingsStore } from "../src/settings";
import { LlamaInstaller } from "../src/llamaInstaller";
import { listDflashDraftFiles } from "../src/modelLibrary";
import { glimmerDraft, glimmerProfile, supportsGlimmerVision } from "../src/glimmerProfile";
import { denseCaps, GiB, loadSettings, miniGguf } from "./helpers";
import { DEFAULT_LOAD_SETTINGS } from "../src/types";

const model = denseCaps({
  path: "/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", name: "Muse Glimmer 1.5 30B INT4 (Q4_K)",
  architecture: "muse-glimmer", fileType: 14, blockCount: 52, embeddingLength: 6656,
  vocabSize: 202048, ffnLength: 19968, maxContextLength: 1048576,
  embeddingShares: { input: 0.048, output: 0.048 }, layerWeightShares: Array(52).fill(0.904 / 52),
  fileSizeBytes: 15686273440, attentionHeadCount: 32, attentionHeadCountKv: 2,
  slidingWindow: 2048, slidingWindowPattern: Array.from({ length: 52 }, (_, i) => i % 4 !== 3),
});
const draft = denseCaps({
  path: "/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", architecture: "dflash",
  blockCount: 5, embeddingLength: 6656, fileSizeBytes: 1883980192, fileType: 15,
  slidingWindow: 2048, slidingWindowPattern: [true, true, true, true, true], attentionHeadCount: 32,
  dflashTargetLayers: [2, 14, 26, 38, 50],
});
const cards = ["AMD Radeon RX 9060 XT", "AMD Radeon RX 9070 XT"].map((name, i) => ({
  name, source: "test", totalBytes: 15.92 * GiB, llamaDeviceId: "ROCm" + i,
}));

describe("Glimmer 1.5 30B INT4 profile", () => {
  it("places the draft and 70% on the 9070 in either device order, with CPU vision", () => {
    for (const main of [0, 1]) {
      const gpus = cards.map((g, i) => ({ ...g, name: cards[main === i ? 1 : 0].name }));
      const s = glimmerProfile(model, draft, loadSettings({ mmprojPath: "vision.gguf" }), gpus);
      assert.ok(s);
      assert.equal(s.mainGpu, main);
      assert.equal(s.tensorSplit, main ? "30,70" : "70,30");
      assert.equal(s.draftDevice, "ROCm" + main);
      assert.equal(s.mmprojPath, "vision.gguf");
      assert.equal(s.mmprojOffloadToGpu, false);
      assert.deepEqual([s.contextLength, s.maxConcurrentPredictions, s.evalBatchSize, s.physicalBatchSize],
        [131072, 1, 4096, 512]);
      assert.deepEqual([s.speculativeMode, s.draftModelPath, s.maxDraftTokens, s.dflashProbability],
        ["dflash", draft.path, 15, 0]);
    }
  });

  it("falls back on different quants, devices or inadequate memory", () => {
    for (const other of [{ fileType: 12 }, { fileSizeBytes: 32 * GiB }, { maxContextLength: 65536 }]) {
      assert.equal(glimmerProfile({ ...model, ...other }, draft, loadSettings(), cards), undefined);
    }
    for (const other of [{ totalBytes: 8 * GiB }, { name: "RX 7600" }, { llamaDeviceId: "Vulkan0" }]) {
      assert.equal(glimmerProfile(model, draft, loadSettings(), [{ ...cards[0], ...other }, cards[1]]), undefined);
    }
  });

  it("checks the installed vision implementation and sibling draft metadata", t => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "glimmer-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const binary = path.join(dir, "llama-server");
    const lib = path.join(dir, "libmtmd.so.1");
    fs.writeFileSync(lib, "muse-glimmer");
    assert.equal(supportsGlimmerVision(binary), false);
    fs.writeFileSync(lib, "muse-glimmer-1.5");
    assert.equal(supportsGlimmerVision(binary), true);
    const target = { ...model, path: path.join(dir, path.basename(model.path)) };
    const file = path.join(dir, path.basename(draft.path));
    assert.equal(glimmerDraft(target, ""), undefined);
    for (const last of [49, 50]) {
      fs.writeFileSync(file, miniGguf({
        "general.architecture": { type: "string", value: "dflash" },
        "general.file_type": { type: "u32", value: 15 },
        "dflash.block_count": { type: "u32", value: 5 },
        "dflash.embedding_length": { type: "u32", value: 6656 },
        "dflash.target_layers": { type: "u32[]", value: [2, 14, 26, 38, last] },
      }));
      assert.equal(glimmerDraft(target, "")?.path, last === 50 ? file : undefined);
    }
    assert.equal(glimmerDraft(target, "other.gguf"), undefined);
  });

  it("finds the benchmarked draft in another folder", t => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "glimmer-folders-"));
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));
    const write = (file: string, lastLayer = 50) => {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(file, miniGguf({
        "general.architecture": { type: "string", value: "dflash" },
        "general.file_type": { type: "u32", value: 15 },
        "general.base_model.0.name": { type: "string", value: "Muse Glimmer 1.5 30B" },
        "dflash.block_count": { type: "u32", value: 5 },
        "dflash.embedding_length": { type: "u32", value: 6656 },
        "dflash.target_layers": { type: "u32[]", value: [2, 14, 26, 38, lastLayer] },
      }));
      return file;
    };
    const disk = path.join(root, "disk");
    const target = { ...model, path: path.join(disk, "models", "glimmer", path.basename(model.path)) };
    fs.mkdirSync(path.dirname(target.path), { recursive: true });
    fs.writeFileSync(target.path, "GGUF");
    write(path.join(disk, "models", "other", "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"), 49);
    assert.equal(glimmerDraft(target, ""), undefined, "a different draft is not the benchmarked one");
    const library = write(path.join(root, "library", "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"));
    assert.equal(glimmerDraft(target, "", () => [library])?.path, library);
    const beside = write(path.join(disk, "drafts", "glimmer-draft.gguf"));
    assert.equal(glimmerDraft(target, "", () => [library])?.path, beside, "nearest first, whatever its name");
    assert.equal(glimmerDraft(target, library)?.path, library, "the selected draft wins");
    const link = path.join(disk, "models", "glimmer", "dflash-link.gguf");
    fs.symlinkSync(beside, link);
    assert.deepEqual(listDflashDraftFiles(target.path, [library, beside]).filter(f => f === beside || f === link), [link]);
  });
});

it("selects compatible installed ROCm on Auto and preserves subsequent manual edits",
  { skip: process.platform !== "linux" }, async t => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "meta-models__Muse-Glimmer-auto-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const config = new ConfigFile(path.join(dir, "config.json"));
    await config.setPreferences({ backend: "auto", installDir: dir });
    const store = new SettingsStore(config);
    const installer = new LlamaInstaller(store);
    const bin = path.join(dir, "rocm", "bin");
    fs.mkdirSync(bin, { recursive: true });
    fs.writeFileSync(path.join(bin, "llama-server"), "");
    fs.writeFileSync(path.join(bin, "libmtmd.so.1"), "muse-glimmer-1.5");
    const main = path.join(dir, path.basename(model.path));
    const sibling = path.join(dir, path.basename(draft.path));
    const vision = path.join(dir, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
    for (const file of [main, sibling, vision]) fs.writeFileSync(file, "GGUF");
    fs.truncateSync(vision, 2 * 1024 ** 2);
    t.mock.method(require("../src/gpuInfo"), "detectGpusAsync", async () => cards);
    t.mock.method(require("../src/ggufMetadata"), "readModelCapabilities", (file: string) =>
      ({ ...(file === main ? model : draft), path: file, shardsFound: 1, shardCount: 1 }));
    const { loadSettings: s } = await store.applySelectedModel(main);
    assert.equal(installer.resolveActiveUiBackend(), "rocm");
    assert.equal(installer.resolveActiveUiBackend("vulkan"), "vulkan");
    assert.equal(s.draftModelPath, sibling);
    assert.equal(s.mmprojPath, vision);
    assert.equal(s.tensorSplit, "30,70");
    await store.updateLoadSettings({ evalBatchSize: 1024 });
    assert.equal((await store.applySelectedModel(main)).loadSettings.evalBatchSize, 1024);
  });

it("restores general defaults for benchmark-only values when leaving Glimmer",
  { skip: process.platform !== "linux" }, async t => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "meta-models__Muse-Glimmer-leave-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const config = new ConfigFile(path.join(dir, "config.json"));
    await config.setPreferences({ backend: "auto", installDir: dir });
    const store = new SettingsStore(config);
    const bin = path.join(dir, "rocm", "bin");
    fs.mkdirSync(bin, { recursive: true });
    fs.writeFileSync(path.join(bin, "llama-server"), "");
    fs.writeFileSync(path.join(bin, "libmtmd.so.1"), "muse-glimmer-1.5");
    const main = path.join(dir, path.basename(model.path));
    const sibling = path.join(dir, path.basename(draft.path));
    const other = path.join(dir, "Qwen3-8B-Q4_K_M.gguf");
    for (const file of [main, sibling, other]) fs.writeFileSync(file, "GGUF");
    t.mock.method(require("../src/gpuInfo"), "detectGpusAsync", async () => cards);
    t.mock.method(require("../src/ggufMetadata"), "readModelCapabilities", (file: string) =>
      file === other
        ? denseCaps({ path: file, name: "Qwen3 8B", fileSizeBytes: 5 * GiB, shardsFound: 1, shardCount: 1 })
        : { ...(file === main ? model : draft), path: file, shardsFound: 1, shardCount: 1 });
    const glimmer = (await store.applySelectedModel(main)).loadSettings;
    assert.equal(glimmer.dflashProbability, 0);
    assert.equal(glimmer.draftProbability, DEFAULT_LOAD_SETTINGS.draftProbability, "the MTP threshold is not touched");
    assert.equal(glimmer.contextCheckpoints, 0);
    // A deliberate edit belongs to Glimmer: it stays there and is back with the model.
    await store.updateLoadSettings({ cacheReuse: 512 });
    const next = (await store.applySelectedModel(other)).loadSettings;
    assert.equal(next.speculativeMode, "off");
    assert.equal(next.draftModelPath, "");
    assert.equal(next.draftProbability, DEFAULT_LOAD_SETTINGS.draftProbability);
    assert.equal(next.contextCheckpoints, DEFAULT_LOAD_SETTINGS.contextCheckpoints);
    assert.equal(next.unifiedKvCache, DEFAULT_LOAD_SETTINGS.unifiedKvCache);
    assert.equal(next.mmprojOffloadToGpu, DEFAULT_LOAD_SETTINGS.mmprojOffloadToGpu);
    assert.equal(next.cacheRamMiB, DEFAULT_LOAD_SETTINGS.cacheRamMiB);
    assert.equal(next.cacheReuse, DEFAULT_LOAD_SETTINGS.cacheReuse);
    const back = (await store.applySelectedModel(main)).loadSettings;
    assert.equal(back.cacheReuse, 512);
    assert.equal(back.draftModelPath, sibling);
  });

it("re-reads stored capabilities that predate measured vocabulary and Glimmer shares", async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "glimmer-stale-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const config = new ConfigFile(path.join(dir, "config.json"));
  const store = new SettingsStore(config);
  const file = path.join(dir, path.basename(model.path));
  fs.writeFileSync(file, "GGUF");
  const { vocabSize: _v, embeddingShares: _e, layerWeightShares: _l, ...old } = model;
  await store.setState({ selectedModelPath: file, modelCapabilities: { ...old, path: file, guardKeys: [] } });
  let fresh: typeof model = { ...model, path: file, guardKeys: [] };
  const read = t.mock.method(require("../src/ggufMetadata"), "readModelCapabilities", () => fresh);
  assert.equal(await store.refreshCapabilitiesIfStale(), true);
  assert.equal(store.getState().modelCapabilities?.vocabSize, model.vocabSize);
  assert.deepEqual(store.getState().modelCapabilities?.embeddingShares, model.embeddingShares);
  assert.equal(await store.refreshCapabilitiesIfStale(), false);
  // A GGUF that never yields a vocabulary is read, but not rewritten on every start.
  const plain = denseCaps({ path: file, guardKeys: [] });
  delete plain.vocabSize;
  await store.setState({ modelCapabilities: plain });
  fresh = plain;
  const calls = read.mock.callCount();
  assert.equal(await store.refreshCapabilitiesIfStale(), false);
  assert.equal(read.mock.callCount(), calls + 1);
});
