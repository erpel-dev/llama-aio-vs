import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { dflashModelName, dflashTarget, dflashTargets, matchesDflashName, validateDflashDraft } from "../src/dflash";
import { denseCaps } from "./helpers";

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
});
