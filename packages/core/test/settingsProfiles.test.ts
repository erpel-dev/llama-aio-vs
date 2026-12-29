import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it, type TestContext } from "node:test";
import { ConfigFile, profilesPath } from "../src/config";
import type { GpuMemoryInfo } from "../src/gpuInfo";
import { normalizeLoadSettingsForCpuBackend, SettingsStore } from "../src/settings";
import {
  describeLoadSettings, normalizeProfileData, profileChanges, profileNameProblem, profileSpeed, resolveSavedSettings,
  suggestProfileName, type SavedCard,
} from "../src/settingsProfiles";
import { DEFAULT_LOAD_SETTINGS, DEFAULT_REQUEST_SETTINGS, type LlamaLoadSettings } from "../src/types";
import { miniGguf } from "./helpers";

const GiB = 1024 ** 3;
const load = (patch: Partial<LlamaLoadSettings> = {}): LlamaLoadSettings => ({ ...DEFAULT_LOAD_SETTINGS, ...patch });
const gpu = (id: string, name: string, gib = 16): GpuMemoryInfo => ({ totalBytes: gib * GiB, usedBytes: 0, name, source: "test", llamaDeviceId: id });
const CARDS = [gpu("Vulkan0", "RX 9060 XT"), gpu("Vulkan1", "RX 9070 XT")];

async function setup(t: TestContext, gpus: GpuMemoryInfo[] = CARDS) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-profiles-"));
  const file = path.join(dir, "config.json");
  const config = new ConfigFile(file);
  t.after(() => { config.dispose(); fs.rmSync(dir, { recursive: true, force: true }); });
  await config.setPreferences({ backend: "path", installDir: path.join(dir, "install"), modelsDir: dir });
  const found = { gpus };
  t.mock.method(require("../src/gpuInfo"), "detectGpusAsync", async () => found.gpus);
  const model = (name: string) => {
    const target = path.join(dir, name, name + ".gguf");
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.writeFileSync(target, miniGguf({
      "general.architecture": { type: "string", value: "llama" },
      "llama.block_count": { type: "u32", value: 32 },
      "llama.context_length": { type: "u32", value: 262144 },
      "llama.embedding_length": { type: "u32", value: 4096 },
    }));
    return target;
  };
  const store = new SettingsStore(config);
  return { dir, file, config, store, found, model, a: model("a"), b: model("b"), opts: { cpuOnly: false } };
}
const view = (store: SettingsStore) => store.getProfilesView()!;
const current = (store: SettingsStore) => store.getState().loadSettings;

describe("settings per model", () => {
  it("starts a new model from the recommendation and brings the old one back as it was left", async (t) => {
    const { store, a, b, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    assert.deepEqual(view(store).changes, []);
    const fresh = current(store);
    await store.updateLoadSettings({ cpuThreads: 3, evalBatchSize: 4096, cacheTypeV: "q4_0", contextLength: 98304, mainGpu: 0, tensorSplit: "60,40", splitMode: "layer" });
    const tuned = current(store);

    await store.applySelectedModel(b, opts);
    assert.deepEqual({ ...current(store) }, { ...fresh }, "nothing tuned for another model is inherited");
    await store.updateLoadSettings({ contextLength: 32768 });
    await store.applySelectedModel(a, opts);
    assert.deepEqual(current(store), tuned);
    assert.deepEqual(view(store).changes.map(c => c.key).sort(), ["cacheTypeV", "contextLength", "cpuThreads", "evalBatchSize", "mainGpu", "tensorSplit"]);
    await store.applySelectedModel(b, opts);
    assert.equal(current(store).contextLength, 32768);
  });

  it("gives a new version in another folder the settings, profiles and chat template of the old one", async (t) => {
    const { store, a, b, model, config, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    await store.updateLoadSettings({ contextLength: 98304, cpuThreads: 3, chatTemplateSource: "builtin", chatTemplateName: "chatml" });
    await store.saveProfile("Long context", false);
    await store.updateLoadSettings({ cpuThreads: 5 });
    const tuned = current(store);
    // While it is selected: its settings are the live ones.
    const copy = model("copy");
    await store.copyModelSettings(a, copy);
    assert.equal(store.getState().selectedModelPath, a, "copying selects nothing");
    await store.applySelectedModel(copy, opts);
    assert.deepEqual(current(store), tuned);
    assert.deepEqual(config.getProfiles().models[path.resolve(copy)]?.profiles.map(p => p.name), ["Long context"]);
    assert.equal(config.get().app.chatTemplates[path.resolve(copy)]?.name, "chatml");
    // And when another model is selected.
    await store.applySelectedModel(b, opts);
    const second = model("second");
    await store.copyModelSettings(copy, second);
    await store.applySelectedModel(second, opts);
    assert.deepEqual(current(store), tuned);
    // A model nobody configured has nothing to copy.
    await store.copyModelSettings(model("untouched"), model("other"));
    assert.equal(config.getProfiles().models[path.resolve(model("other"))], undefined);
  });

  it("starts on the strongest card", async (t) => {
    const { store, a, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    assert.equal(current(store).mainGpu, 1);
  });

  it("recommends afresh for a model whose settings were not touched", async (t) => {
    const { store, a, b, found, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    await store.applySelectedModel(b, opts);
    found.gpus = [CARDS[0]!];
    await store.applySelectedModel(a, opts);
    assert.equal(current(store).mainGpu, 0);
    assert.deepEqual(view(store).changes, []);
  });

  it("does not count layers written as a number as an edit", async (t) => {
    const { store, a, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    await store.updateLoadSettings({ gpuOffload: 32 });
    assert.deepEqual(view(store).changes, []);
    await store.updateLoadSettings({ gpuOffload: 31 });
    assert.equal(view(store).changes.length, 1);
  });

  it("shows settings from before profiles as edits, without changing them", async (t) => {
    const { config, store, a, opts } = await setup(t);
    await config.setState({ selectedModelPath: a, loadSettings: load({ contextLength: 8192 }) });
    assert.deepEqual(view(store).changes, []);
    assert.equal(await store.ensureAutoProfile(opts), true);
    assert.equal(current(store).contextLength, 8192);
    assert.ok(view(store).changes.some(c => c.key === "contextLength" && c.from === "64k" && c.to === "8k"));
    assert.equal(await store.ensureAutoProfile(opts), false);
  });
});

describe("saved profiles", () => {
  it("saves, switches, edits, updates, reverts, renames and deletes", async (t) => {
    const { store, a, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    await store.updateLoadSettings({ contextLength: 98304 });
    const agent = await store.saveProfile("  Agent ", false);
    assert.equal(agent.name, "Agent");
    assert.equal(view(store).active, agent.id);
    assert.deepEqual(view(store).items.map(i => i.name), ["Auto", "Agent"]);
    assert.deepEqual(view(store).changes, []);
    await assert.rejects(store.saveProfile("agent", false), /already used/);
    await assert.rejects(store.saveProfile("AUTO", false), /already used/);
    await assert.rejects(store.saveProfile(" ", false), /Enter a name/);

    await store.updateLoadSettings({ contextLength: 131072 });
    const picked = await store.selectProfile("auto", opts);
    assert.equal(picked!.edited, true);
    assert.equal(current(store).contextLength, 65536);
    assert.equal(await store.restoreProfiles(picked!.before), true);
    assert.equal(view(store).active, agent.id);
    assert.equal(current(store).contextLength, 131072);

    await store.revertProfile();
    assert.equal(current(store).contextLength, 98304);
    await store.updateLoadSettings({ contextLength: 131072 });
    const before = await store.updateProfile();
    assert.deepEqual(view(store).changes, []);
    await store.selectProfile("auto", opts);
    assert.equal((await store.selectProfile(agent.id, opts))!.edited, false);
    assert.equal(current(store).contextLength, 131072);
    await store.restoreProfiles(before!);
    await store.revertProfile();
    assert.equal(current(store).contextLength, 98304, "undoing an update restores the saved values");

    await store.renameProfile(agent.id, "Work");
    assert.equal(view(store).activeName, "Work");
    const removed = await store.deleteProfile(agent.id, opts);
    assert.equal(view(store).active, "auto");
    assert.equal(current(store).contextLength, 65536);
    await store.restoreProfiles(removed!);
    assert.equal(view(store).activeName, "Work");
    assert.equal(await store.selectProfile("gone", opts), undefined);
  });

  it("keeps profiles and the active one per model", async (t) => {
    const { store, a, b, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    const p = await store.saveProfile("Agent", false);
    await store.updateLoadSettings({ contextLength: 8192 });
    await store.applySelectedModel(b, opts);
    assert.deepEqual(view(store).items.map(i => i.id), ["auto"]);
    await store.saveProfile("Agent", false);
    await store.applySelectedModel(a, opts);
    assert.equal(view(store).active, p.id);
    assert.deepEqual(view(store).changes.map(c => c.key), ["contextLength"]);
    assert.equal(await store.restoreProfiles((await store.selectProfile("auto", opts))!.before), true);
  });

  it("uses a profile's own Chat Requests and puts the general ones back", async (t) => {
    const { store, a, b, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    await store.updateRequestSettings({ temperature: 0.7 });
    assert.deepEqual(view(store).changes, [], "general Chat Requests are not part of Auto");
    const own = await store.saveProfile("Own", true);
    await store.updateRequestSettings({ temperature: 0.1 });
    assert.deepEqual(view(store).changes.map(c => `${c.label} ${c.from} ${c.to}`), ["temperature 0.7 0.1"]);
    await store.updateProfile();
    const temperature = () => store.getState().requestSettings.temperature;
    await store.selectProfile("auto", opts);
    assert.equal(temperature(), 0.7);
    await store.updateRequestSettings({ temperature: 0.9 });
    await store.selectProfile(own.id, opts);
    assert.equal(temperature(), 0.1);
    await store.applySelectedModel(b, opts);
    assert.equal(temperature(), 0.9, "another model gets the general ones");
    await store.applySelectedModel(a, opts);
    assert.equal(temperature(), 0.1);
    await store.saveProfile("Plain", false);
    assert.equal(temperature(), 0.9);
    await store.selectProfile(own.id, opts);
    await store.deleteProfile(own.id, opts);
    assert.equal(temperature(), 0.9);
  });

  it("leaves a missing draft out, says so, and keeps it in the profile", async (t) => {
    const { dir, store, a, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    const draft = path.join(dir, "draft.gguf");
    fs.writeFileSync(draft, "GGUF");
    await store.updateLoadSettings({ speculativeMode: "dflash", draftModelPath: draft });
    const p = await store.saveProfile("Draft", false);
    await store.selectProfile("auto", opts);
    fs.renameSync(draft, draft + ".away");
    await store.selectProfile(p.id, opts);
    assert.equal(current(store).draftModelPath, "");
    assert.deepEqual(view(store).notices.map(n => n.kind), ["draft"]);
    assert.deepEqual(view(store).changes, []);
    await store.updateLoadSettings({ contextLength: 8192 });
    await store.updateProfile();
    fs.renameSync(draft + ".away", draft);
    await store.selectProfile(p.id, opts);
    assert.equal(current(store).draftModelPath, draft);
    assert.equal(current(store).contextLength, 8192);
    assert.deepEqual(view(store).notices, []);

    fs.rmSync(draft);
    await store.selectProfile(p.id, opts);
    await store.forgetMissing("draft");
    assert.deepEqual(view(store).notices, []);
    await store.selectProfile(p.id, opts);
    assert.deepEqual(view(store).notices, [], "it is no longer part of the profile");
    assert.deepEqual(view(store).changes, []);
  });

  it("measures speed only for replies with exactly the saved settings", async (t) => {
    const { store, a, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    await store.saveProfile("Agent", false);
    const ref = store.getActiveProfile()!;
    assert.equal(ref.edited, false);
    for (const speed of [30, 34, 90]) await store.recordProfileSpeed(a, ref, speed);
    const speed = () => view(store).items[1]!.speed;
    assert.equal(speed(), 34);
    await store.updateLoadSettings({ contextLength: 8192 });
    assert.equal(store.getActiveProfile()!.edited, true);
    await store.recordProfileSpeed(a, store.getActiveProfile()!, 5);
    assert.equal(speed(), 34);
    await new Promise(r => setTimeout(r, 5));
    await store.updateProfile();
    assert.equal(speed(), undefined);
    await store.recordProfileSpeed(a, ref, 30);
    assert.equal(speed(), undefined, "the running server still has the old settings");
  });

  it("goes back to the profile the server was started with", async (t) => {
    const { store, a, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    await store.updateLoadSettings({ contextLength: 98304 });
    await store.saveProfile("Agent", false);
    await store.updateLoadSettings({ cpuThreads: 2 });
    const launched = store.getActiveProfile()!;
    const running = current(store);
    await store.selectProfile("auto", opts);
    await store.restoreLaunched(running, launched, opts);
    assert.equal(view(store).activeName, "Agent");
    assert.deepEqual(current(store), running);
    assert.deepEqual(view(store).changes.map(c => c.key), ["cpuThreads"]);
  });

  it("keeps a chat template picked in a profile out of Auto", async (t) => {
    const { store, a, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    await store.saveProfile("Tools", false);
    await store.updateLoadSettings({ chatTemplateSource: "builtin", chatTemplateName: "chatml" });
    await store.selectProfile("auto", opts);
    assert.equal(current(store).chatTemplateSource, "model");
    await store.updateLoadSettings({ chatTemplateSource: "builtin", chatTemplateName: "chatml" });
    await store.revertProfile();
    assert.equal(current(store).chatTemplateSource, "model");
    await store.selectProfile("auto", opts);
    assert.equal(current(store).chatTemplateSource, "model");
  });
});

describe("profiles.json", () => {
  it("records the cards when saving after a restart, so the profile follows them to another backend", async (t) => {
    const { config, store, found, a, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    // The same calls as at the start of VS Code, for a model that has its Auto.
    const reopen = async () => {
      const next = new SettingsStore(config);
      await next.applySelectedModel(a);
      await next.ensureAutoProfile(opts);
      return next;
    };
    let next = await reopen();
    await next.updateLoadSettings({ mmprojDevice: "Vulkan1", splitMode: "layer", tensorSplit: "70,30", mainGpu: 0 });
    const saved = await next.saveProfile("Split", false, opts);
    assert.deepEqual(saved.cards, [{ id: "Vulkan0", name: "RX 9060 XT" }, { id: "Vulkan1", name: "RX 9070 XT" }]);
    next = await reopen();
    await next.updateLoadSettings({ contextLength: 98304 });
    await next.updateProfile(opts);

    // The other backend lists the same cards in reverse.
    found.gpus = [gpu("ROCm0", "RX 9070 XT"), gpu("ROCm1", "RX 9060 XT")];
    next = await reopen();
    await next.selectProfile(saved.id, opts);
    const { mmprojDevice, tensorSplit, mainGpu } = current(next);
    assert.deepEqual([mmprojDevice, tensorSplit, mainGpu], ["ROCm0", "30,70", 1]);
    assert.deepEqual(view(next).notices, []);
  });

  it("keeps the old card list while a device of the previous backend is still set, and on a CPU backend", async (t) => {
    const { store, found, a, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    await store.updateLoadSettings({ mmprojDevice: "Vulkan1" });
    found.gpus = [gpu("ROCm0", "RX 9070 XT"), gpu("ROCm1", "RX 9060 XT")];
    const old = await store.saveProfile("Old", false, opts);
    assert.deepEqual(old.cards?.map(c => c.id), ["Vulkan0", "Vulkan1"]);
    const cpu = await store.saveProfile("On CPU", false, { cpuOnly: true });
    assert.ok(cpu.cards?.length);
    await store.selectProfile(old.id, opts);
    assert.equal(current(store).mmprojDevice, "ROCm0");
  });

  it("does not carry a draft to a model with other sizes, whatever the names say", async (t) => {
    const { dir, store, opts } = await setup(t);
    const write = (name: string, arch: string, width: number, layers: number, extra = {}) => {
      const file = path.join(dir, name.replace(/\.gguf$/, ""), name);
      fs.mkdirSync(path.dirname(file));
      fs.writeFileSync(file, miniGguf({
        "general.architecture": { type: "string", value: arch },
        [arch + ".block_count"]: { type: "u32", value: layers },
        [arch + ".context_length"]: { type: "u32", value: 262144 },
        [arch + ".embedding_length"]: { type: "u32", value: width },
        ...extra,
      }));
      return file;
    };
    const drafts = [
      write("dflash-Example-8B.gguf", "dflash", 4096, 2, { "dflash.target_layers": { type: "u32[]", value: [2, 30] } }),
      write("small.gguf", "dflash", 4096, 2, { "dflash.target_layers": { type: "u32[]", value: [2, 30] } }),
    ];
    for (const [i, draft] of drafts.entries()) {
      const first = write(`Example-8B-v${i}.gguf`.replace("-v0", ""), "llama", 4096, 32);
      const same = write(`Example-8B-Tuned${i}.gguf`, "llama", 4096, 32);
      for (const [next, kept] of [[same, true], [write(`Example-8B-Narrow${i}.gguf`, "llama", 3072, 32), false],
        [write(`Example-8B-Short${i}.gguf`, "llama", 4096, 24), false], [write(`Untitled${"x".repeat(i)}.gguf`, "llama", 3072, 32), false]] as const) {
        await store.applySelectedModel(first, opts);
        await store.updateLoadSettings({ speculativeMode: "dflash", draftModelPath: draft });
        await store.applySelectedModel(next, opts);
        assert.deepEqual([current(store).draftModelPath, current(store).speculativeMode], kept ? [draft, "dflash"] : ["", "off"],
          `${path.basename(draft)} on ${path.basename(next)}`);
      }
    }
  });

  it("recommends a model's own draft again after another model was in between", async (t) => {
    const { dir, store, a, b, opts } = await setup(t);
    const draft = path.join(dir, "dflash-a.gguf");
    fs.writeFileSync(draft, miniGguf({ "general.architecture": { type: "string", value: "dflash" }, "dflash.block_count": { type: "u32", value: 2 },
      "dflash.embedding_length": { type: "u32", value: 4096 }, "dflash.target_layers": { type: "u32[]", value: [2, 30] } }));
    await store.applySelectedModel(a, opts);
    await store.updateLoadSettings({ speculativeMode: "dflash", draftModelPath: draft });
    await store.selectProfile("auto", opts);
    assert.deepEqual([current(store).draftModelPath, view(store).changes], [draft, []]);
    await store.applySelectedModel(b, opts);
    await store.updateLoadSettings({ speculativeMode: "off", draftModelPath: "" });
    await store.applySelectedModel(a, opts);
    assert.deepEqual([current(store).draftModelPath, current(store).speculativeMode, view(store).changes], [draft, "dflash", []]);
  });

  it("keeps missing adapters and a missing chat template in the profile on Update", async (t) => {
    const { dir, store, a, opts } = await setup(t);
    const lora = path.join(dir, "style.gguf");
    const other = path.join(dir, "other.gguf");
    const template = path.join(dir, "tools.jinja");
    const adapter = miniGguf({ "general.architecture": { type: "string", value: "llama" }, "general.type": { type: "string", value: "adapter" }, "adapter.type": { type: "string", value: "lora" } });
    fs.writeFileSync(lora, adapter);
    fs.writeFileSync(other, adapter);
    fs.writeFileSync(template, "{{ x }}");
    await store.applySelectedModel(a, opts);
    const saved = { loraAdapters: [{ path: lora, scale: 0.3, enabled: false }], chatTemplateSource: "file" as const, chatTemplateFile: template };
    await store.updateLoadSettings(saved);
    const p = await store.saveProfile("Style", false, opts);
    const away = () => { fs.renameSync(lora, lora + ".away"); fs.renameSync(template, template + ".away"); };
    const back = () => { fs.renameSync(lora + ".away", lora); fs.renameSync(template + ".away", template); };
    away();
    await store.selectProfile(p.id, opts);
    assert.deepEqual(view(store).notices.map(n => n.kind), ["lora", "template"]);
    await store.updateLoadSettings({ contextLength: 98304 });
    await store.updateProfile(opts);
    await store.updateLoadSettings({ loraAdapters: [{ path: other, scale: 1, enabled: true }] });
    await store.updateProfile(opts);
    back();
    await store.selectProfile(p.id, opts);
    assert.deepEqual(current(store).loraAdapters, [{ path: other, scale: 1, enabled: true }, saved.loraAdapters[0]]);
    assert.deepEqual([current(store).chatTemplateSource, current(store).chatTemplateFile, current(store).contextLength], ["file", template, 98304]);

    // Removed or replaced on purpose, they stay away.
    await store.updateLoadSettings({ loraAdapters: [], chatTemplateSource: "model", chatTemplateFile: "" });
    await store.updateProfile(opts);
    await store.selectProfile("auto", opts);
    await store.selectProfile(p.id, opts);
    assert.deepEqual([current(store).loraAdapters, current(store).chatTemplateSource], [[], "model"]);
    await store.updateLoadSettings(saved);
    await store.updateProfile(opts);
    away();
    await store.selectProfile(p.id, opts);
    await store.forgetMissing("lora", opts);
    await store.forgetMissing("template", opts);
    await store.updateProfile(opts);
    back();
    await store.selectProfile(p.id, opts);
    assert.deepEqual([current(store).loraAdapters, current(store).chatTemplateSource], [[], "model"]);
  });

  it("restores the GPU settings of the profile a CPU server was started with", async (t) => {
    const { store, a, opts } = await setup(t);
    await store.applySelectedModel(a, opts);
    await store.updateLoadSettings({ gpuOffload: 15, draftDevice: "Vulkan1", contextLength: 98304 });
    await store.saveProfile("Long", false, opts);
    const launched = store.getActiveProfile();
    const ran = normalizeLoadSettingsForCpuBackend(current(store));
    await store.updateLoadSettings({ gpuOffload: 5, draftDevice: "Vulkan0", contextLength: 32768 });
    const fast = await store.saveProfile("Fast", false, opts);
    const cpu = { cpuOnly: true, cpuBackend: true };
    await store.restoreLaunched(ran, launched, cpu);
    const { gpuOffload, draftDevice, contextLength } = current(store);
    assert.deepEqual([gpuOffload, draftDevice, contextLength], [15, "Vulkan1", 98304]);
    assert.deepEqual([view(store).activeName, view(store).changes], ["Long", []]);
    // Staying on the profile, its unsaved GPU edits are kept.
    await store.updateLoadSettings({ gpuOffload: 9, contextLength: 8192 });
    await store.restoreLaunched(ran, launched, cpu);
    assert.deepEqual([current(store).gpuOffload, current(store).contextLength], [9, 98304]);
    assert.ok(fast);
  });

  it("survives an older version that rewrites config.json, and reaches other windows", async (t) => {
    const { file, store, config, a, opts } = await setup(t);
    assert.equal(fs.existsSync(profilesPath(file)), false);
    await store.applySelectedModel(a, opts);
    await store.saveProfile("Agent", false);
    const raw = JSON.parse(fs.readFileSync(file, "utf8"));
    assert.equal("profiles" in raw, false);
    fs.writeFileSync(file, JSON.stringify({ version: 1, app: raw.app, state: raw.state }));
    const other = new ConfigFile(file);
    t.after(() => other.dispose());
    const second = new SettingsStore(other);
    assert.equal(second.getProfilesView(0)!.activeName, "Agent");
    await second.saveProfile("Second", false);
    await store.updateLoadSettings({ contextLength: 8192 });
    assert.deepEqual(view(store).items.map(i => i.name), ["Auto", "Agent", "Second"]);
    assert.equal(config.getProfiles().models[path.resolve(a)]!.profiles.length, 2);
  });

  it("keeps a copy of a file it cannot read", async (t) => {
    const { file, a, opts } = await setup(t);
    fs.writeFileSync(profilesPath(file), "{ broken");
    t.mock.method(console, "warn", () => undefined);
    const config = new ConfigFile(file);
    t.after(() => config.dispose());
    const store = new SettingsStore(config);
    await store.applySelectedModel(a, opts);
    assert.equal(fs.readFileSync(profilesPath(file) + ".bak", "utf8"), "{ broken");
    assert.ok(JSON.parse(fs.readFileSync(profilesPath(file), "utf8")).models[path.resolve(a)]);
  });

  it("drops unusable entries", () => {
    const data = normalizeProfileData({ models: {
      "/m/a.gguf": { active: "gone", base: { load: {} }, profiles: [
        { id: "x", name: "A", load: {} }, { id: "x", name: "same id", load: {} }, { id: "y", name: "a", load: {} }, { id: "auto", name: "B", load: {} }, { id: "z", name: "no load" }, null] },
      "/m/b.gguf": 5,
    } });
    const memory = data.models[path.resolve("/m/a.gguf")]!;
    assert.deepEqual(memory.profiles.map(p => p.name), ["A", "a 2"]);
    assert.equal(memory.active, "auto");
    assert.equal(memory.base, undefined);
    assert.equal(Object.keys(data.models).length, 1);
    assert.deepEqual(normalizeProfileData("x"), { models: {} });
  });

  it("forgets the longest unused models, never one with profiles", () => {
    const models = Object.fromEntries(Array.from({ length: 70 }, (_, i) => [`/m/${i}.gguf`, { usedAt: i, profiles: i ? [] : [{ id: "x", name: "A", load: {} }] }]));
    const kept = Object.keys(normalizeProfileData({ models }).models);
    assert.equal(kept.length, 61);
    assert.ok(kept.includes(path.resolve("/m/0.gguf")) && !kept.includes(path.resolve("/m/5.gguf")));
  });
});

describe("resolveSavedSettings", () => {
  const cards: SavedCard[] = [{ id: "Vulkan0", name: "RX 9060 XT" }, { id: "Vulkan1", name: "RX 9070 XT" }];
  const saved = { load: load({ draftDevice: "Vulkan0", mmprojDevice: "Vulkan1", mainGpu: 1, tensorSplit: "30,70", splitMode: "layer" }), cards };

  it("follows the card, not its ID", () => {
    const { load: now, notices } = resolveSavedSettings(saved, [{ id: "ROCm0", name: "RX 9070 XT" }, { id: "ROCm1", name: "RX 9060 XT" }]);
    assert.deepEqual([now.draftDevice, now.mmprojDevice, now.mainGpu, now.tensorSplit], ["ROCm1", "ROCm0", 0, "70,30"]);
    assert.deepEqual(notices, []);
  });
  it("places the parts of an absent card automatically and names it", () => {
    const { load: now, notices } = resolveSavedSettings(saved, [{ id: "Vulkan0", name: "RX 9070 XT" }]);
    assert.deepEqual([now.draftDevice, now.mmprojDevice, now.mainGpu, now.tensorSplit], ["", "Vulkan0", 0, ""]);
    assert.match(notices[0]!.text, /^RX 9060 XT is not in this computer/);
  });
  it("tells two equal cards apart by their order", () => {
    const twins = [{ id: "CUDA0", name: "RTX 5060" }, { id: "CUDA1", name: "RTX 5060" }];
    const { load: now } = resolveSavedSettings({ load: load({ draftDevice: "CUDA1", mainGpu: 1 }), cards: twins },
      [{ id: "Vulkan0", name: "RTX 5060" }, { id: "Vulkan1", name: "RTX 5060" }]);
    assert.deepEqual([now.draftDevice, now.mainGpu], ["Vulkan1", 1]);
  });
  it("keeps everything when cards are unknown, or only renamed by a driver", () => {
    assert.deepEqual(resolveSavedSettings(saved, []).load, saved.load);
    assert.deepEqual(resolveSavedSettings(saved, cards.map(c => ({ ...c, name: "AMD " + c.name }))).load, saved.load);
  });
  it("leaves CPU and Auto placement alone", () => {
    const { load: now } = resolveSavedSettings({ load: load({ draftDevice: "none" }), cards }, [{ id: "ROCm0", name: "RX 9070 XT" }]);
    assert.equal(now.draftDevice, "none");
  });
});

it("describes settings and suggests a free name", () => {
  assert.equal(describeLoadSettings(load({ contextLength: 98304, splitMode: "layer", speculativeMode: "ngram-dflash" }), 2), "96k · KV q8/q8 · both GPUs · n-gram + DFlash");
  assert.equal(describeLoadSettings(load({ cacheTypeK: "f16", cacheTypeV: "iq4_nl", splitMode: "none", speculativeMode: "off" }), 2), "64k · KV f16/iq4_nl · 1 GPU · no drafting");
  assert.equal(describeLoadSettings(load({ tensorSplit: "0,100", splitMode: "layer" }), 2).includes("1 GPU"), true);
  assert.equal(describeLoadSettings(load(), 1).includes("GPU"), false);
  const name = (patch: Partial<LlamaLoadSettings>, names: string[] = []) => suggestProfileName(load(patch), profileChanges({ load: load() }, { load: load(patch) }),
    names.map((n, i) => ({ id: "p" + i, name: n, load: load(), rev: 0, speeds: [] })), 2);
  assert.equal(name({ contextLength: 131072 }), "128k context");
  assert.equal(name({ contextLength: 131072 }, ["128K Context"]), "128k context 2");
  assert.equal(name({ splitMode: DEFAULT_LOAD_SETTINGS.splitMode === "none" ? "layer" : "none" }), DEFAULT_LOAD_SETTINGS.splitMode === "none" ? "Both GPUs" : "One GPU");
  assert.equal(name({ speculativeMode: "ngram" }), "With n-gram");
  assert.equal(name({ cpuThreads: 1 }), "My settings");
  assert.equal(profileNameProblem("x".repeat(80), []), undefined);
  assert.equal(profileSpeed([10, 20]), 15);
  assert.equal(profileSpeed([]), undefined);
  assert.equal(profileChanges({ load: load(), request: DEFAULT_REQUEST_SETTINGS }, { load: load(), request: { ...DEFAULT_REQUEST_SETTINGS, overthinkingPenalty: true } })[0]!.to, "on");
});
