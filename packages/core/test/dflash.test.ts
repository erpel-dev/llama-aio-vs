import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import { ConfigFile } from "../src/config";
import { SettingsStore } from "../src/settings";
import { dflashFit, dflashModelName, dflashTarget, dflashTargets, matchesDflashName, validateDflashDraft } from "../src/dflash";
import { denseCaps, miniGguf } from "./helpers";

describe("DFlash target identity", () => {
  it("matches a draft named after the file when general.name omits the size", () => {
    const model = { name: "Llama 3.1", path: "/m/Llama-3.1-8B-Instruct-Q4_K_M.gguf" };
    assert.equal(dflashTarget(model), "Llama-3.1");
    assert.deepEqual(dflashTargets(model), ["Llama-3.1", "Llama-3.1-8B-Instruct"]);
    assert.equal(matchesDflashName(dflashTargets(model), "Llama-3.1-8B-Instruct-DFlash-Q4_K_M.gguf"), true);
    assert.equal(matchesDflashName(dflashTargets(model), "Llama-3.1-70B-Instruct-DFlash-Q4_K_M.gguf"), false);
  });

  it("keeps a renamed local file matched through its metadata name", () => {
    const model = { name: "Qwen3 8B", path: "/m/my-model.gguf" };
    assert.deepEqual(dflashTargets(model), ["Qwen3-8B", "my-model"]);
    assert.equal(matchesDflashName(dflashTargets(model), "dflash-Qwen3-8B-Q8_0.gguf"), true);
  });

  it("does not repeat the same identity", () => {
    assert.deepEqual(dflashTargets({ name: "Qwen3 8B", path: "Qwen3-8B-Q4_K_M.gguf" }), ["Qwen3-8B"]);
  });

  it("strips MXFP4 and ternary quant suffixes", () => {
    for (const quant of ["MXFP4", "MXFP4_MOE", "TQ1_0", "Q4_0_4_4", "UD-Q4_K_XL"]) {
      assert.equal(dflashModelName(`Qwen3-8B-DFlash-${quant}.gguf`), "Qwen3-8B", quant);
    }
  });

  it("validates against either identity, but still checks the base model", () => {
    const model = denseCaps({ name: "Llama 3.1", path: "/m/Llama-3.1-8B-Instruct-Q4_K_M.gguf", embeddingLength: 4096, blockCount: 32 });
    const draft = denseCaps({ path: "/m/Llama-3.1-8B-Instruct-DFlash-Q4_K_M.gguf", architecture: "dflash",
      embeddingLength: 4096, blockCount: 5, shardsFound: 1, shardCount: 1 });
    validateDflashDraft(model, draft);
    validateDflashDraft(model, { ...draft, baseModelName: "Llama 3.1 8B Instruct" });
    assert.throws(() => validateDflashDraft(model, { ...draft, baseModelName: "Qwen3 8B" }), /different target/);
  });

  // Names and headers as published for Muse Glimmer on Hugging Face.
  const fit = (model: string, draft: string, header: { name?: string; baseModelName?: string } = {}, more = {}) =>
    dflashFit({ path: "/m/" + model, ...more }, { path: "/d/" + draft, ...header });
  const base = { baseModelName: "Muse Glimmer 1.5 30B" };

  it("lets the header identify a draft with any file name", () => {
    const model = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
    assert.equal(fit(model, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), "exact");
    assert.equal(fit(model, "DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L1a.gguf", base), "exact");
    assert.equal(fit(model, "draft.gguf", base), "exact");
    assert.equal(fit(model, "draft.gguf", { name: "Muse Glimmer 1.5 30B Assistant" }), "exact");
    assert.equal(fit(model, "acme__Muse-Glimmer-1.5-30B-DFlash-GGUF/dflash-kquant.gguf"), "exact");
    assert.equal(fit(model, "models--acme--Muse-Glimmer-1.5-30B-DFlash2-GGUF/snapshots/abc/draft.gguf"), "exact");
    assert.equal(fit(model, "draft.gguf"), undefined);
  });

  it("offers a base model's draft for its fine-tunes and quantization recipes, but not for another model", () => {
    for (const variant of ["GSQ-RCO-IQ3_S", "Uncensored-IQ2_M", "Unbound-INT4-Q4_K"]) {
      const model = `Muse-Glimmer-1.5-30B-${variant}.gguf`;
      assert.equal(fit(model, "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf", base), "base", variant);
      assert.equal(fit(model, "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"), "base", variant);
      assert.equal(fit(model, "dflash-Muse-Glimmer-30B-Q4_K.gguf"), undefined, "other version");
    }
    assert.equal(fit("renamed.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf", {}, base), "base", "the model names its base");
    assert.equal(fit("X-8B-Coder.gguf", "dflash-X-8B-Coder.gguf", { baseModelName: "X 8B" }), "exact", "made for the fine-tune");
    assert.equal(fit("X-8B.gguf", "dflash-X-8B-Coder.gguf"), undefined, "a fine-tune's draft is not offered for its base");
    assert.equal(fit("Qwen3-30B-A3B-Q4_K_M.gguf", "dflash-Qwen3-30B.gguf"), undefined, "dense and MoE differ");
    assert.equal(fit("Llama-3.1-8B-Q4_K_M.gguf", "dflash-Llama-3.1.gguf"), undefined, "no size, no base name");
  });

  it("keeps a renamed draft for another quant of its model, and drops it for a different model", async t => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dflash-switch-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const write = (name: string, arch: string, blocks: number, extra = {}) => {
      const file = path.join(dir, name.replace(/\.gguf$/, ""), name);
      fs.mkdirSync(path.dirname(file));
      fs.writeFileSync(file, Buffer.concat([miniGguf({
        "general.architecture": { type: "string", value: arch },
        [arch + ".block_count"]: { type: "u32", value: blocks },
        [arch + ".embedding_length"]: { type: "u32", value: 6656 },
        ...extra,
      }), Buffer.alloc(2 * 1024 * 1024)]));
      return file;
    };
    const first = write("Muse-Glimmer-1.5-30B-IQ3_M.gguf", "muse-glimmer", 52);
    const second = write("Muse-Glimmer-1.5-30B-Q5_K_M.gguf", "muse-glimmer", 52);
    const older = write("Muse-Glimmer-30B-Q4_K_M.gguf", "muse-glimmer", 52);
    const baseName = { "general.base_model.0.name": { type: "string", value: "Muse Glimmer 1.5 30B" } };
    for (const name of ["DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L1a.gguf", "small-one.gguf"]) {
      const draft = write(name, "dflash", 5, baseName);
      // Each draft starts from a fresh config: a model otherwise comes back with its own last draft.
      const config = new ConfigFile(path.join(dir, name + ".json"));
      t.after(() => config.dispose());
      const store = new SettingsStore(config);
      await store.applySelectedModel(first, { recommendDefaults: false });
      await store.updateLoadSettings({ speculativeMode: "dflash", draftModelPath: draft });
      await store.applySelectedModel(second, { recommendDefaults: false });
      assert.equal(store.getState().loadSettings.draftModelPath, draft, name);
      await store.applySelectedModel(older, { recommendDefaults: false });
      assert.equal(store.getState().loadSettings.draftModelPath, "", name);
    }
  });

  it("needs matching sizes before trusting a base name", () => {
    const model = denseCaps({ name: undefined, path: "/m/Muse-Glimmer-1.5-30B-Uncensored-IQ2_M.gguf", embeddingLength: 6656, blockCount: 52 });
    const draft = denseCaps({ name: undefined, path: "/d/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", architecture: "dflash",
      embeddingLength: 6656, blockCount: 5, shardsFound: 1, shardCount: 1 });
    validateDflashDraft(model, draft);
    assert.throws(() => validateDflashDraft(model, { ...draft, embeddingLength: undefined }), /different target/);
    assert.throws(() => validateDflashDraft(model, { ...draft, embeddingLength: 4096 }), /embedding width/);
  });
});
