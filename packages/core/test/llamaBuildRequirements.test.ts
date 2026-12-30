import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import { invalidateModelCapabilitiesCache, readModelCapabilities } from "../src/ggufMetadata";
import {
  checkModelBuildSupport,
  describeBuildRequirement,
  diagnoseModelLoadFailure,
  LLAMA_BUILD_GUARD_KEYS,
  llamaBuildNumber,
  modelBuildRequirement,
} from "../src/llamaBuildRequirements";
import { miniGgufWithTensors } from "./helpers";

describe("llamaBuildNumber", () => {
  it("reads release tags and both --version formats", () => {
    assert.equal(llamaBuildNumber({ tag: "b13002" }), 13002);
    assert.equal(llamaBuildNumber({ binaryVersion: "version: 1.1.1-dev (build 13002, commit e339c7d31)" }), 13002);
    assert.equal(llamaBuildNumber({ binaryVersion: "version: 12900 (abc1234)" }), 12900);
    // The release tag wins over a binary probe.
    assert.equal(llamaBuildNumber({ tag: "b12969", binaryVersion: "version: 1 (x)" }), 12969);
  });

  it("returns undefined when no build number is present", () => {
    assert.equal(llamaBuildNumber(undefined), undefined);
    assert.equal(llamaBuildNumber({ tag: "local" }), undefined);
    assert.equal(llamaBuildNumber({ binaryVersion: "version: 0 (unknown)" }), undefined);
    assert.equal(llamaBuildNumber({ binaryVersion: "llama-server custom fork" }), undefined);
  });
});

describe("modelBuildRequirement", () => {
  it("identifies Qwen4 by its pre-tokenizer although qwen4exp is an older architecture", () => {
    assert.equal(modelBuildRequirement({ architecture: "qwen4exp", tokenizerPre: "qwen4" })?.minBuild, 12969);
    // Flash-Next shares the architecture but not the tokenizer.
    assert.equal(modelBuildRequirement({ architecture: "qwen4exp", tokenizerPre: "qwen35" }), undefined);
  });

  it("covers each architecture added in the window, from the official GGUF metadata", () => {
    const cases: Array<[Parameters<typeof modelBuildRequirement>[0], number]> = [
      [{ architecture: "glm-loop" }, 13688],
      [{ architecture: "quark" }, 13559],
      [{ architecture: "nemochonk", tokenizerPre: "tekken-num3" }, 13445],
      [{ architecture: "aion" }, 13433],
      [{ architecture: "clef2" }, 13298],
      [{ architecture: "ergo", tokenizerPre: "default" }, 12938],
      [{ architecture: "clef-omni" }, 12920],
      [{ architecture: "minicpm5_moe", tokenizerPre: "minicpm5" }, 12847],
      [{ architecture: "raon1", tokenizerPre: "raon" }, 12758],
      [{ architecture: "hy_v4_flash", tokenizerPre: "hy_v4" }, 12755],
      [{ architecture: "moshi" }, 12619],
      [{ architecture: "inkling2_loop" }, 12600],
      [{ architecture: "domynedge", tokenizerPre: "domyn-edge" }, 12568],
      // Official Bienenelfe-Mini GGUF; the 1.1 GGUF keeps the pre-rename name.
      [{ architecture: "bienenelfe1", tokenizerPre: "qwen2" }, 13172],
      [{ architecture: "kolibri1", tokenizerPre: "qwen2" }, 11709],
      // Official Muse Glimmer 1.5 GGUF; third-party 1.5 and all 1.0 GGUFs say llama4.
      [{ architecture: "muse-glimmer", tokenizerPre: "inkling2" }, 12406],
      [{ architecture: "muse-glimmer", tokenizerPre: "llama4" }, 10353],
    ];
    for (const [model, build] of cases) assert.equal(modelBuildRequirement(model)?.minBuild, build, JSON.stringify(model));
  });

  it("asks a Kolibri-era build to update before loading a bienenelfe1 GGUF", () => {
    const support = checkModelBuildSupport({ architecture: "bienenelfe1" }, { tag: "b13171" });
    assert.equal(support.status, "too-old");
    assert.match(describeBuildRequirement(support as Extract<typeof support, { status: "too-old" }>),
      /Aleph Alpha Bienenelfe needs llama\.cpp b13172 or newer \(ggml-org\/llama\.cpp#34301\); the installed build is b13171\./);
    assert.equal(checkModelBuildSupport({ architecture: "kolibri1" }, { tag: "b13171" }).status, "ok");
  });

  it("asks for Inkling 2's tokenizer before loading Meta's Glimmer 1.5 GGUF", () => {
    const official = { architecture: "muse-glimmer", tokenizerPre: "inkling2" };
    const support = checkModelBuildSupport(official, { tag: "b12405" });
    assert.equal(support.status, "too-old");
    assert.match(describeBuildRequirement(support as Extract<typeof support, { status: "too-old" }>),
      /Muse Glimmer 1\.5 \/ Inkling 2 tokenizer needs llama\.cpp b12406 or newer \(ggml-org\/llama\.cpp#32217\)/);
    // b12406 → 5c008e000 (#32217). b10353 is the first tag after 62bf73d25 (#26841).
    assert.equal(checkModelBuildSupport(official, { tag: "b12406" }).status, "ok");
    assert.equal(checkModelBuildSupport({ architecture: "muse-glimmer", tokenizerPre: "llama4" }, { tag: "b12405" }).status, "ok");
    assert.equal(checkModelBuildSupport({ architecture: "muse-glimmer" }, { tag: "b10353" }).status, "ok");
    assert.equal(checkModelBuildSupport({ architecture: "muse-glimmer" }, { tag: "b10352" }).status, "too-old");
  });

  it("puts each Bienenelfe boundary on the tag that points at its support commit", () => {
    // b13172 → a9760f820 (#34301, the rename); b11709 → 62318cd57 (#30673).
    for (const [architecture, minimum] of [["bienenelfe1", 13172], ["kolibri1", 11709]] as const) {
      assert.equal(checkModelBuildSupport({ architecture }, { tag: `b${minimum}` }).status, "ok", architecture);
      assert.equal(checkModelBuildSupport({ architecture }, { tag: `b${minimum - 1}` }).status, "too-old", architecture);
    }
  });

  it("identifies Apertus v1.5 by its new metadata key", () => {
    assert.equal(modelBuildRequirement({ architecture: "apertus", tokenizerPre: "tekken", guardKeys: ["apertus.vocab_size_out"] })?.minBuild, 12898);
    assert.equal(modelBuildRequirement({ architecture: "apertus", tokenizerPre: "tekken", guardKeys: [] }), undefined);
    assert.ok(LLAMA_BUILD_GUARD_KEYS.has("apertus.vocab_size_out"));
  });

  it("takes the strictest match and ignores case", () => {
    assert.equal(modelBuildRequirement({ architecture: "RAON1", tokenizerPre: "qwen4" })?.minBuild, 12969);
    assert.equal(modelBuildRequirement({ architecture: "llama", tokenizerPre: "llama-bpe" }), undefined);
    assert.equal(modelBuildRequirement(undefined), undefined);
  });
});

describe("checkModelBuildSupport", () => {
  const qwen4 = { architecture: "qwen4exp", tokenizerPre: "qwen4" };

  it("flags a build older than the requirement", () => {
    const support = checkModelBuildSupport(qwen4, { tag: "b12900" });
    assert.equal(support.status, "too-old");
    assert.match(describeBuildRequirement(support as Extract<typeof support, { status: "too-old" }>),
      /Qwen4-35B-A3B needs llama\.cpp b12969 or newer \(ggml-org\/llama\.cpp#33626\); the installed build is b12900\./);
  });

  it("says when the number comes from --version rather than a release tag", () => {
    const support = checkModelBuildSupport(qwen4, { binaryVersion: "version: 1.1.0-dev (build 938, commit 45b89626)" });
    assert.equal(support.status, "too-old");
    assert.match(describeBuildRequirement(support as Extract<typeof support, { status: "too-old" }>),
      /the installed llama-server reports build 938 \(a source build from a shallow clone/);
  });

  it("accepts the first supporting release and anything newer", () => {
    assert.equal(checkModelBuildSupport(qwen4, { tag: "b12969" }).status, "ok");
    assert.equal(checkModelBuildSupport(qwen4, { binaryVersion: "version: 1.1.1-dev (build 13002, commit e339c7d31)" }).status, "ok");
  });

  it("does not block when the build cannot be identified or the model has no requirement", () => {
    assert.equal(checkModelBuildSupport(qwen4, { tag: "local" }).status, "unknown-build");
    assert.equal(checkModelBuildSupport({ architecture: "llama" }, { tag: "b100" }).status, "ok");
  });
});

describe("readModelCapabilities guard fields", () => {
  it("keeps tokenizer.ggml.pre and guard keys while still skipping tokenizer arrays", (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-build-guard-"));
    t.after(() => { invalidateModelCapabilitiesCache(); fs.rmSync(dir, { recursive: true, force: true }); });
    const file = path.join(dir, "apertus.gguf");
    fs.writeFileSync(file, miniGgufWithTensors({
      "general.architecture": { type: "string", value: "apertus" },
      "apertus.block_count": { type: "u32", value: 2 },
      "apertus.vocab_size_out": { type: "u32", value: 131072 },
      "tokenizer.ggml.pre": { type: "string", value: "tekken" },
      "tokenizer.ggml.tokens": { type: "string[]", value: ["a", "b"] },
    }, [{ name: "output.weight", bytes: 64 }]));
    const caps = readModelCapabilities(file);
    assert.equal(caps.tokenizerPre, "tekken");
    assert.deepEqual(caps.guardKeys, ["apertus.vocab_size_out"]);
    assert.equal(checkModelBuildSupport(caps, { tag: "b12800" }).status, "too-old");
  });
});

describe("diagnoseModelLoadFailure", () => {
  it("recognizes the error from an old build loading Qwen4", () => {
    const log = [
      "llama_model_loader: loaded meta data with 52 key-value pairs",
      "llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'",
      "common_init_from_params: failed to load model '/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'",
    ].join("\n");
    const d = diagnoseModelLoadFailure(log)!;
    assert.equal(d.confidence, "definite");
    assert.match(d.summary, /tokenizer \("qwen4"\)/);
    assert.match(d.evidence, /unknown pre-tokenizer type: 'qwen4'/);
  });

  it("recognizes unknown architectures and projectors as definite", () => {
    assert.equal(diagnoseModelLoadFailure("error loading model: unknown model architecture: 'hy_v4_flash'")?.confidence, "definite");
    assert.match(diagnoseModelLoadFailure("clip_init: unknown projector type: apertus_v15")!.summary, /apertus_v15/);
  });

  it("marks tensor mismatches as likely", () => {
    for (const line of [
      "llama_model_load: error loading model: done_getting_tensors: wrong number of tensors; expected 1023, got 980",
      "llama_model_load: error loading model: missing tensor 'blk.0.hc_attn_norm.weight'",
      "load_tensors: tensor 'output.weight' has wrong shape; expected  4096, 266752, got  4096, 131072",
    ]) assert.equal(diagnoseModelLoadFailure(line)?.confidence, "likely", line);
  });

  it("ignores unrelated failures", () => {
    assert.equal(diagnoseModelLoadFailure("ggml_vulkan: Device memory allocation of size 123 failed.\nout of memory"), undefined);
    assert.equal(diagnoseModelLoadFailure(""), undefined);
  });
});
