import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { denseCaps } from "./helpers";
import {
  applyModeToRequestBody,
  buildModeConfigurationSchema,
  isGemma4Family,
  isGlimmerFamily,
  isGlimmer15Family,
  isQwen38Family,
  isQwen4expFamily,
  quickestModeName,
  resolveModeParams,
  resolveModelModes,
  explainModelModes,
  explainRemoteModelModes,
  resolveRemoteModelModes,
  resolveServerModelModes,
} from "../src/modelModes";

type ModelCapabilitiesArg = Parameters<typeof explainModelModes>[0];

describe("Copilot CLI reasoning compatibility", () => {
  const allowed = new Set(["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"]);
  for (const id of ["Nanbeige4.3-33B", "Nanbeige4.3-3B", "Qwen3.8-Flash-Next", "Qwen3.8-27B", "Qwen3.6-35B", "Muse-Glimmer-30B", "gemma-4-12B-it"]) {
    it(`keeps every ${id} preset through the CLI effort filter and maps it back`, () => {
      const set = resolveModelModes(undefined, id)!;
      const property = buildModeConfigurationSchema(set).properties.reasoningEffort as {
        enum: string[]; enumItemLabels: string[]; default: string;
      };
      assert.deepEqual(property.enum.filter(value => allowed.has(value)), property.enum);
      assert.equal(new Set(property.enum).size, property.enum.length);
      assert.equal(resolveModeParams(set, { reasoningEffort: property.default }).modeName, set.defaultMode);
      for (const [index, value] of property.enum.entries()) {
        const name = property.enumItemLabels[index];
        const selected = resolveModeParams(set, { reasoningEffort: value });
        assert.equal(selected.modeName, name);
        assert.deepEqual(selected.params, set.modes[name]);
        assert.deepEqual(resolveModeParams(set, { reasoningEffort: name }), selected);
      }
    });
  }
});

describe("isQwen38Family", () => {
  it("matches Qwen3.8 filenames and ids", () => {
    assert.equal(isQwen38Family("Qwen3.8-27B-UD-Q4_K_XL.gguf"), true);
    assert.equal(isQwen38Family("unsloth/qwen3.8-27b-gguf"), true);
    assert.equal(isQwen38Family("qwen-3.8-27b"), true);
    assert.equal(isQwen38Family("qwen38"), true);
    assert.equal(isQwen38Family("qwen3_8"), true);
  });

  it("does not match Qwen3 8B, Qwen3.6, or Flash-Next", () => {
    assert.equal(isQwen38Family("Qwen3-8B-Q4_K_M.gguf"), false);
    assert.equal(isQwen38Family("qwen3-8b"), false);
    assert.equal(isQwen38Family("Qwen3.6-27B.gguf"), false);
    assert.equal(isQwen38Family("qwen3"), false);
    assert.equal(isQwen38Family("Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf"), false);
    assert.equal(isQwen38Family("qwen4exp"), false);
  });
});

describe("isQwen4expFamily", () => {
  it("matches architecture and Flash-Next filenames", () => {
    assert.equal(isQwen4expFamily("qwen4exp"), true);
    assert.equal(isQwen4expFamily("qwen4_exp"), true);
    assert.equal(isQwen4expFamily("qwen4-exp"), true);
    assert.equal(isQwen4expFamily("Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf"), true);
    assert.equal(isQwen4expFamily("unsloth/qwen3.8-flash-next-gguf"), true);
    assert.equal(isQwen4expFamily("qwen38-flash-next"), true);
  });

  it("does not match dense Qwen3.8 or unrelated Flash models", () => {
    assert.equal(isQwen4expFamily("Qwen3.8-27B-UD-Q4_K_XL.gguf"), false);
    assert.equal(isQwen4expFamily("Qwen3-8B-Q4_K_M.gguf"), false);
    assert.equal(isQwen4expFamily("DeepSeek-V4-Flash"), false);
    assert.equal(isQwen4expFamily("qwen3"), false);
  });
});

describe("isGlimmerFamily", () => {
  it("matches architecture and Muse-Glimmer filenames", () => {
    assert.equal(isGlimmerFamily("muse-glimmer"), true);
    assert.equal(isGlimmerFamily("Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"), true);
    assert.equal(isGlimmerFamily("muse glimmer 30b"), true);
  });

  it("does not match unrelated names", () => {
    assert.equal(isGlimmerFamily("gemma4"), false);
    assert.equal(isGlimmerFamily("qwen3"), false);
  });
});

describe("isGlimmer15Family", () => {
  it("matches 1.5 names in published and Radiance spellings", () => {
    for (const name of ["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "Muse Glimmer 1.5 30B INT4 (Q4_K)",
      "meta-models/Muse-Glimmer-1.5-30B-GGUF", "museglimmer-1.5-30b-iq4r.rad", "museglimmer15-30b-iq8r-dflash.rad",
      "Muse_Glimmer_1_5_30B"]) {
      assert.equal(isGlimmer15Family(name), true, name);
    }
  });

  it("does not match 1.0, sizes or longer versions", () => {
    for (const name of ["Muse-Glimmer-30B", "muse-glimmer", "Muse Glimmer Hf", "Muse-Glimmer-15B-test.gguf",
      "Muse-Glimmer-1.55-30B", "Muse-Glimmer-1.5.1-30B", "Mako-Glimmer-1.5-30B"]) {
      assert.equal(isGlimmer15Family(name), false, name);
    }
  });
});

describe("isGemma4Family", () => {
  it("matches Gemma 4 architecture and filenames", () => {
    assert.equal(isGemma4Family("gemma4"), true);
    assert.equal(isGemma4Family("gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"), true);
    assert.equal(isGemma4Family("unsloth/gemma-4-31B-it-GGUF"), true);
  });

  it("does not match Gemma 2/3 or MTP sidecars", () => {
    assert.equal(isGemma4Family("gemma3"), false);
    assert.equal(isGemma4Family("gemma-3-12b-it.gguf"), false);
    assert.equal(isGemma4Family("gemma2"), false);
    assert.equal(isGemma4Family("mtp-gemma-4-12B-it.gguf"), false);
    assert.equal(isGemma4Family("gemma-4-12B-it-Q4_0-MTP.gguf"), false);
    assert.equal(isGemma4Family("gemma4-assistant"), false);
  });
});

describe("resolveModelModes", () => {
  it("recognizes Strata 0.2 setup IDs, including Swift's shortened base-model name", () => {
    const ids = [
      "qwen3.8-flash-next-q2_0", "qwen3.8-flash-next-iq3_xxs",
      "qwen3.8-flash-next-coder-iq3_s", "qwen3.8-flash-next-unsloth-ud-q4_k_xl",
      "qwen3.8-flash-next-gyro-gyro-m", "qwen3.8-flash-next-nvfp4-nvfp4",
      "swift-1.5-iq3_s", "ukisai/Swift-1.5", "qwen3_8_flash_next_q2_0",
      "qwen3-8-flash-next-q2_0", "Qwen 3.8 Flash Next",
    ];
    for (const id of ids) {
      const set = resolveModelModes(undefined, id);
      assert.equal(set?.familyLabel, "Qwen3.8 Flash-Next", id);
      assert.equal(set?.modes["Think (XHigh)"].chat_template_kwargs?.reasoning_effort, "xhigh", id);
    }
    assert.equal(resolveModelModes(undefined, "qwen3.6-35b-a3b-ud-q4_k_xl")?.defaultMode, "Think (Coding)");
    for (const id of ["swift-1.50", "swift-2.0", "strata", "local-model"]) {
      assert.equal(resolveModelModes(undefined, id), undefined, id);
    }
  });

  it("gives Qwen3.8 XHigh/Medium/Low modes from the GGUF path", () => {
    const set = resolveModelModes(
      denseCaps({
        architecture: "qwen3",
        name: "Qwen3.8 27B",
        path: "/models/Qwen3.8-27B-Q4_K_M.gguf",
      }),
      "Qwen3.8-27B"
    );
    assert.ok(set);
    assert.equal(set.familyLabel, "Qwen3.8");
    assert.equal(set.defaultMode, "Think (XHigh)");
    assert.deepEqual(Object.keys(set.modes), [
      "Think (XHigh)",
      "Think (Medium)",
      "Think (Low)",
      "No Think",
    ]);
    assert.equal(set.modes["Think (XHigh)"].chat_template_kwargs?.reasoning_effort, "xhigh");
    assert.equal(set.modes["Think (Medium)"].chat_template_kwargs?.reasoning_effort, "medium");
    assert.equal(set.modes["Think (Low)"].chat_template_kwargs?.reasoning_effort, "low");
    assert.equal(set.modes["No Think"].chat_template_kwargs?.enable_thinking, false);
  });

  it("gives Flash-Next the same effort ladder with a distinct family label", () => {
    const set = resolveModelModes(
      denseCaps({
        architecture: "qwen4exp",
        name: "Qwen3.8 Flash-Next",
        path: "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf",
      }),
      "Qwen3.8-Flash-Next"
    );
    assert.ok(set);
    assert.equal(set.familyLabel, "Qwen3.8 Flash-Next");
    assert.equal(set.defaultMode, "Think (XHigh)");
    assert.equal(set.modes["Think (XHigh)"].chat_template_kwargs?.reasoning_effort, "xhigh");
    assert.equal(set.modes["Think (Low)"].chat_template_kwargs?.reasoning_effort, "low");
    assert.equal(set.modes["No Think"].chat_template_kwargs?.enable_thinking, false);
    // Architecture alone (no Flash-Next in the filename) still matches.
    const archOnly = resolveModelModes(denseCaps({ architecture: "qwen4exp" }));
    assert.equal(archOnly?.familyLabel, "Qwen3.8 Flash-Next");
  });

  it("gives Qwen4-35B-A3B its own XHigh/High/Low ladder despite the qwen4exp architecture", () => {
    const cases: Array<[Parameters<typeof resolveModelModes>[0], string | undefined]> = [
      // Unsloth split shard 1 (model + MTP head); GGUF general.name has no spaces.
      [denseCaps({ architecture: "qwen4exp", name: "Qwen4-35B-A3B",
        path: "/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" }), undefined],
      // ggml-org single file; general.name uses spaces.
      [denseCaps({ architecture: "qwen4exp", name: "Qwen4 35B A3B",
        path: "/models/Qwen4-35B-A3B-Q4_K_M.gguf" }), undefined],
      [undefined, "ggml-org/Qwen4-35B-A3B-GGUF"],
      [undefined, "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL"],
      [undefined, "Qwen/Qwen4-35B-A3B"],
      [undefined, "qwen4_35b_a3b"],
    ];
    for (const [caps, id] of cases) {
      const set = resolveModelModes(caps, id);
      assert.equal(set?.familyLabel, "Qwen4 35B-A3B", id ?? caps?.path);
    }
    const set = resolveModelModes(undefined, "Qwen4-35B-A3B")!;
    assert.equal(set.defaultMode, "Think (High)");
    assert.equal(set.preserveReasoning, true);
    assert.deepEqual(Object.keys(set.modes), ["Think (XHigh)", "Think (High)", "Think (Low)", "No Think"]);
    // The template rejects Flash-Next's Medium effort.
    assert.equal(set.modes["Think (Medium)"], undefined);
    for (const [mode, effort] of [["Think (XHigh)", "xhigh"], ["Think (High)", "high"], ["Think (Low)", "low"]]) {
      assert.deepEqual(set.modes[mode].chat_template_kwargs,
        { enable_thinking: true, preserve_thinking: true, reasoning_effort: effort });
      assert.equal(set.modes[mode].temperature, 1.0);
      assert.equal(set.modes[mode].top_p, 0.95);
      assert.equal(set.modes[mode].top_k, 20);
      assert.equal(set.modes[mode].presence_penalty, 0.0);
    }
    // Explicit `off` overrides a server-wide --reasoning-effort default; the
    // template raises on enable_thinking=false with any other effort.
    assert.deepEqual(set.modes["No Think"].chat_template_kwargs, { enable_thinking: false, reasoning_effort: "off" });
    assert.equal(quickestModeName(set), "No Think");
    // Advertised levels never include `off`; No Think must survive the probe.
    const probed = resolveServerModelModes(set, { reasoning_effort_levels: ["low", "high", "xhigh"] })!;
    assert.deepEqual(Object.keys(probed.modes), ["Think (XHigh)", "Think (High)", "Think (Low)", "No Think"]);
    assert.equal(probed.defaultMode, "Think (High)");
    assert.equal(set.modes["No Think"].temperature, 0.7);
    assert.equal(set.modes["No Think"].top_p, 0.8);
    assert.equal(set.modes["No Think"].presence_penalty, 1.5);
    // Later variants and fine-tunes may publish other samplers: no curated
    // profile at all, and in particular no qwen4exp (Flash-Next) fallback,
    // whose Medium mode the Qwen4 template rejects.
    const variants = ["Qwen4-35B-A3B-Thinking-2607", "Qwen4-35B-A3B-Instruct", "Qwen/Qwen4-35B-A3B-Coder",
      "my-Qwen4-35B-A3B-abliterated-Q4_K_M.gguf", "Qwen4-35B-A3B-QAT", "Qwen4-35B-A3B-QLoRA-Q4_K_M.gguf",
      "Qwen4 35B A3B Thinking", "Qwen4-35B-A3B-Q4_K_M-Thinking.gguf", "unsloth/Qwen4-35B-A3B-Instruct-GGUF:Q4_K_M"];
    const fileOf = (id: string) => id.split("/").pop()!.replace(/:.*$/, "").replace(/\.gguf$/, "");
    for (const id of variants) {
      const byId = explainModelModes(undefined, id);
      assert.equal(byId.profile, undefined, id);
      assert.equal(byId.via, "unverified", id);
      // A local GGUF: the architecture must not supply Flash-Next.
      const local = explainModelModes(denseCaps({ architecture: "qwen4exp", name: "Qwen4-35B-A3B", path: `/models/${fileOf(id)}.gguf` }));
      assert.equal(local.profile, undefined, `local ${id}`);
      assert.equal(local.via, "unverified", `local ${id}`);
      // A remote server that also advertises the bare qwen4exp tag.
      const remote = explainRemoteModelModes({ modelId: "qwen4exp", modelPath: `/models/${fileOf(id)}.gguf` });
      assert.equal(remote.profile, undefined, `remote ${id}`);
      assert.equal(remote.via, "unverified", `remote ${id}`);
      const remoteAlias = explainRemoteModelModes({ modelId: "qwen4exp", modelAliases: ["qwen4exp", id] });
      assert.equal(remoteAlias.profile, undefined, `remote alias ${id}`);
      assert.equal(remoteAlias.via, "unverified", `remote alias ${id}`);
    }
    // A variant named in GGUF metadata only also stops the architecture fallback.
    assert.equal(explainModelModes(denseCaps({ architecture: "qwen4exp", name: "Qwen4 35B A3B Thinking",
      path: "/models/model-Q4_K_M.gguf" })).via, "unverified");
    // Other sizes are not this checkpoint at all.
    assert.notEqual(resolveModelModes(undefined, "Qwen4-122B-A10B")?.familyLabel, "Qwen4 35B-A3B");
    // Every published layout and common GGUF spelling still matches.
    for (const id of ["ggml-org/Qwen4-35B-A3B-GGUF-old", "Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf",
      "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S",
      "/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-Q8_0.gguf",
      "Qwen4-35B-A3B-BF16.gguf", "Qwen4-35B-A3B.Q4_K_M.gguf", "Qwen4-35B-A3B_Q4_K_M.gguf",
      "Qwen4-35B-A3B-IQ2_XXS.gguf", "Qwen4-35B-A3B-Q4_0_4_4.gguf", "Qwen4 35B A3B", "qwen4_35b_a3b"]) {
      assert.equal(resolveModelModes(undefined, id)?.familyLabel, "Qwen4 35B-A3B", id);
    }
    // Same for a local GGUF whose metadata and file name agree.
    const localBase = explainModelModes(denseCaps({ architecture: "qwen4exp", name: "Qwen4 35B A3B",
      path: "/models/Qwen4-35B-A3B-Q4_K_M.gguf" }));
    assert.equal(localBase.profile?.familyLabel, "Qwen4 35B-A3B");
    assert.equal(localBase.nameSource, "file");
    // A renamed file keeps the metadata match, reported as such.
    const metadataOnly = explainModelModes(denseCaps({ architecture: "qwen4exp", name: "Qwen4-35B-A3B", path: "/models/q4.gguf" }));
    assert.equal(metadataOnly.profile?.familyLabel, "Qwen4 35B-A3B");
    assert.equal(metadataOnly.nameSource, "metadata");
    // Sidecars and the vision projector still get no chat profile.
    assert.equal(resolveModelModes(undefined, "mtp-Qwen4-35B-A3B-Q8_0.gguf"), undefined);
    assert.equal(resolveModelModes(undefined, "mmproj-Qwen4-35B-A3B-BF16.gguf"), undefined);
    // Flash-Next is unchanged.
    assert.equal(resolveModelModes(undefined, "Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf")?.familyLabel, "Qwen3.8 Flash-Next");
  });

  it("profiles the checkpoints whose llama.cpp support landed in late November 2026", () => {
    // Official GGUF identities: file name, GGUF general.name, architecture.
    const official: Array<[ModelCapabilitiesArg, string]> = [
      [denseCaps({ architecture: "ergo", name: "Amazon-FMR/Ergo", path: "/m/Ergo-MXFP4-00001-of-00007.gguf" }), "Amazon Ergo"],
      [denseCaps({ architecture: "minicpm5_moe", name: "MiniCPM5-15B-A2.5B-job1616654-iter000164",
        path: "/m/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" }), "MiniCPM5 15B-A2.5B"],
      [denseCaps({ architecture: "raon1", name: "Raon 1 Mini", path: "/m/raon-1-mini-Q4_K_M.gguf" }), "Raon-1 mini"],
      [denseCaps({ architecture: "hy_v4_flash", name: "Huggingface", path: "/m/Hy4-flash-Q4_K_M-00001-of-00002.gguf" }), "Hy4-flash"],
      [denseCaps({ architecture: "hy_v4_flash", name: "Huggingface", path: "/m/Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf" }), "Hy4-flash"],
    ];
    for (const [caps, family] of official) {
      const match = explainModelModes(caps);
      assert.equal(match.profile?.familyLabel, family, caps!.path);
      assert.equal(match.via, "name", caps!.path);
      assert.equal(match.nameSource, "file", caps!.path);
    }
    for (const [id, family] of [["Amazon-FMR/Ergo", "Amazon Ergo"], ["ggml-org/Ergo-GGUF", "Amazon Ergo"],
      ["Firworks/Ergo-IQ2_S-GGUF", "Amazon Ergo"], ["openbmb/MiniCPM5-15B-A2.5B", "MiniCPM5 15B-A2.5B"],
      ["KRAFTON/Raon-1-mini-gguf", "Raon-1 mini"], ["tencent/Hy4-flash", "Hy4-flash"], ["AngelSlim/Hy4-flash-GGUF", "Hy4-flash"],
      // bartowski-style `author_` prefixes are publishers, not fine-tunes.
      ["Qwen_Qwen4-35B-A3B-Q4_K_M.gguf", "Qwen4 35B-A3B"], ["tencent_Hy4-flash-Q4_K_M.gguf", "Hy4-flash"]] as const) {
      assert.equal(resolveModelModes(undefined, id)?.familyLabel, family, id);
    }
    // A renamed file still gets the profile from its architecture.
    assert.equal(explainModelModes(denseCaps({ architecture: "raon1", path: "/m/model.gguf" })).via, "architecture");
    assert.equal(resolveModelModes(denseCaps({ architecture: "ergo", path: "/m/model.gguf" }))?.familyLabel, "Amazon Ergo");

    // Named variants and fine-tunes are unverified, also over their architecture.
    for (const [caps, id] of [
      [denseCaps({ architecture: "ergo", path: "/m/Ergo-Abliterated-Q4_K_M.gguf" }), undefined],
      [denseCaps({ architecture: "raon1", path: "/m/Raon-1-mini-preview-Q4_K_M.gguf" }), undefined],
      [denseCaps({ architecture: "hy_v4_flash", path: "/m/Hy4-Flash-Maya-Q4_K_M.gguf" }), undefined],
      [undefined, "kindlingai/amazon-ergo-exlr8-k2-k3-k4"],
      [undefined, "openbmb/MiniCPM5-15B-A2.5B-SFT"],
    ] as const) {
      const match = explainModelModes(caps, id);
      assert.equal(match.profile, undefined, id ?? caps!.path);
      assert.equal(match.via, "unverified", id ?? caps!.path);
    }
    // Base checkpoints are excluded, and words that merely contain a name are unrelated.
    assert.equal(explainModelModes(undefined, "tencent/Hy4-flash-base").via, "excluded");
    assert.equal(explainModelModes(undefined, "Ergonomics-7B-Q4_K_M.gguf").via, "generic");
    assert.equal(explainModelModes(undefined, "openbmb/MiniCPM5-2B").profile?.familyLabel, "MiniCPM5 2B");
    // A training-job general.name does not turn the official file into a variant;
    // with no usable file name, the metadata decides.
    assert.equal(explainModelModes(denseCaps({ architecture: "minicpm5_moe", name: "MiniCPM5-15B-A2.5B-job1616654-iter000164",
      path: "/m/model.gguf" })).via, "unverified");
  });

  it("uses each new profile's published controls", () => {
    const ergo = resolveModelModes(undefined, "Amazon-FMR/Ergo")!;
    assert.deepEqual(Object.keys(ergo.modes), ["Think"]);
    assert.deepEqual(ergo.modes.Think.chat_template_kwargs, {});
    assert.equal(ergo.modes.Think.temperature, 1.0);
    assert.equal(ergo.modes.Think.top_p, 0.99);

    const minicpm = resolveModelModes(undefined, "openbmb/MiniCPM5-15B-A2.5B")!;
    assert.deepEqual(minicpm.modes.Think.chat_template_kwargs, { enable_thinking: true });
    assert.deepEqual([minicpm.modes.Think.temperature, minicpm.modes.Think.top_p, minicpm.modes.Think.min_p], [1.0, 0.95, 0]);
    assert.deepEqual([minicpm.modes["No Think"].temperature, minicpm.modes["No Think"].top_p,
      minicpm.modes["No Think"].top_k, minicpm.modes["No Think"].presence_penalty], [0.7, 0.8, 20, 1.5]);

    const raon = resolveModelModes(undefined, "KRAFTON/Raon-1-mini")!;
    assert.deepEqual(Object.keys(raon.modes), ["Think", "No Think"]);
    for (const mode of Object.values(raon.modes)) {
      assert.deepEqual([mode.temperature, mode.top_p, mode.top_k, mode.presence_penalty], [1.0, 0.95, 20, 1.5]);
    }

    const hy4 = resolveModelModes(undefined, "tencent/Hy4-flash")!;
    assert.equal(hy4.defaultMode, "Think (High)");
    assert.deepEqual(hy4.modes["Think (High)"].chat_template_kwargs, { reasoning_effort: "high" });
    assert.deepEqual(hy4.modes["No Think"].chat_template_kwargs, { reasoning_effort: "no_think" });
    assert.deepEqual([hy4.modes["No Think"].temperature, hy4.modes["No Think"].top_p], [0.9, 1.0]);
    assert.equal(quickestModeName(hy4), "No Think");
    // The server can only advertise standard levels; `no_think` must survive the probe.
    const probed = resolveServerModelModes(hy4, { reasoning_effort_levels: ["high"] })!;
    assert.deepEqual(Object.keys(probed.modes), ["Think (High)", "No Think"]);
    for (const set of [ergo, minicpm, raon, hy4]) assert.equal(set.preserveReasoning, true, set.familyLabel);
  });

  it("lets a remote Qwen4 checkpoint identity beat a bare qwen4exp alias", () => {
    const cases = [
      { modelAlias: "qwen4exp", modelPath: "/models/Qwen4-35B-A3B-Q4_K_M.gguf" },
      { modelAlias: "qwen4_exp", modelId: "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL" },
      { modelAlias: "QWEN4EXP", modelName: "Qwen4 35B A3B" },
    ];
    for (const info of cases) {
      assert.equal(resolveRemoteModelModes(info)?.familyLabel, "Qwen4 35B-A3B", JSON.stringify(info));
    }
    // A bare architecture alias still works when nothing more specific matches.
    assert.equal(resolveRemoteModelModes({ modelAlias: "qwen4exp", modelPath: "/models/opaque.gguf" })?.familyLabel,
      "Qwen3.8 Flash-Next");
    assert.equal(resolveRemoteModelModes({ modelAlias: "qwen4exp" })?.familyLabel, "Qwen3.8 Flash-Next");
    // llama-server --alias qwen4exp,unsloth/Qwen4-35B-A3B-GGUF with no usable path or label.
    const served = { modelId: "qwen4exp", modelAlias: "qwen4exp", modelAliases: ["qwen4exp", "unsloth/Qwen4-35B-A3B-GGUF"] };
    assert.equal(resolveRemoteModelModes(served)?.familyLabel, "Qwen4 35B-A3B");
    const servedNoThink = resolveRemoteModelModes(served)!.modes["No Think"].chat_template_kwargs;
    assert.equal(servedNoThink?.reasoning_effort, "off");
    // Order of the advertised list does not matter.
    assert.equal(resolveRemoteModelModes({ ...served, modelAliases: ["unsloth/Qwen4-35B-A3B-GGUF", "qwen4exp"] })?.familyLabel,
      "Qwen4 35B-A3B");
    // Only bare tags advertised: still the architecture fallback.
    assert.equal(resolveRemoteModelModes({ modelId: "qwen4exp", modelAliases: ["qwen4exp", "qwen4_exp"] })?.familyLabel,
      "Qwen3.8 Flash-Next");
    assert.equal(resolveRemoteModelModes({ modelId: "local", modelAliases: ["qwen4exp"] })?.familyLabel, "Qwen3.8 Flash-Next");
    // Contradicting specific aliases stay unverified rather than falling back to the bare tag.
    const mixed = explainRemoteModelModes({ modelId: "qwen4exp",
      modelAliases: ["Qwen4-35B-A3B", "Qwen3.8-Flash-Next"] });
    assert.equal(mixed.profile, undefined);
    assert.equal(mixed.via, "unverified");
    // The same bare-tag ordering applies to the other architecture-named families.
    for (const [tag, family] of [["gemma4", "Gemma 4"], ["gemma4_unified", "Gemma 4"]]) {
      // Alone, or with nothing more specific, the tag still selects its family.
      assert.equal(resolveRemoteModelModes({ modelId: tag })?.familyLabel, family, tag);
      assert.equal(resolveRemoteModelModes({ modelAlias: tag, modelPath: "/models/opaque.gguf" })?.familyLabel, family, tag);
      // Behaviour change: a specific path naming another family now wins over the tag.
      assert.equal(resolveRemoteModelModes({ modelAlias: tag, modelPath: "/models/Qwen4-35B-A3B-Q4_K_M.gguf" })?.familyLabel,
        "Qwen4 35B-A3B", tag);
      // Behaviour change: contradicting specific aliases are unverified instead of the tag's family.
      const contradicted = explainRemoteModelModes({ modelId: tag, modelAliases: ["Qwen4-35B-A3B", "Qwen3.8-Flash-Next"] });
      assert.equal(contradicted.profile, undefined, tag);
      assert.equal(contradicted.via, "unverified", tag);
    }
    // `muse-glimmer` is shared by Glimmer 1.0 and 1.5, which use different
    // controls, so the bare tag alone selects neither.
    for (const tag of ["muse-glimmer", "museglimmer", "muse_glimmer"]) {
      assert.equal(explainRemoteModelModes({ modelId: tag }).via, "generic", tag);
      assert.equal(resolveRemoteModelModes({ modelAlias: tag, modelPath: "/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" })?.familyLabel,
        "Glimmer 1.5", tag);
      assert.equal(resolveRemoteModelModes({ modelAlias: tag, modelPath: "/models/Muse-Glimmer-30B-Q4_K_M.gguf" })?.familyLabel,
        "Glimmer", tag);
      assert.equal(resolveRemoteModelModes({ modelAlias: tag, modelPath: "/models/Qwen4-35B-A3B-Q4_K_M.gguf" })?.familyLabel,
        "Qwen4 35B-A3B", tag);
    }
    // A descriptive alias keeps its precedence over the path.
    assert.equal(resolveRemoteModelModes({ modelAlias: "Qwen3.8-Flash-Next", modelPath: "/models/Qwen4-35B-A3B-Q4_K_M.gguf" })?.familyLabel,
      "Qwen3.8 Flash-Next");
  });

  it("keeps Qwen3.6 on Think General/Coding without reasoning_effort", () => {
    const set = resolveModelModes(
      denseCaps({ architecture: "qwen3", path: "/models/Qwen3.6-27B-Q4_K_M.gguf" }),
      "Qwen3.6-27B"
    );
    assert.ok(set);
    assert.equal(set.familyLabel, "Qwen3.5 / 3.6");
    assert.equal(set.defaultMode, "Think (Coding)");
    assert.equal(set.modes["Think (Coding)"].chat_template_kwargs?.reasoning_effort, undefined);
    assert.equal(set.modes["Think (Coding)"].temperature, 0.6);
  });

  it("does not treat Qwen3-8B as Qwen3.8", () => {
    const set = resolveModelModes(undefined, "Qwen3-8B-Q4_K_M.gguf");
    assert.ok(set);
    assert.equal(set.familyLabel, "Qwen3");
    assert.equal(set.modes.Think.temperature, 0.6);
    assert.equal(set.modes["No Think"].presence_penalty, 0);
    assert.equal(set.modes["Think (XHigh)"], undefined);
  });

  it("gives Glimmer Low/Medium/High/XHigh with no No Think", () => {
    const set = resolveModelModes(
      denseCaps({
        architecture: "muse-glimmer",
        name: "Muse Glimmer 30B",
        path: "/models/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
      }),
      "muse-glimmer-30B"
    );
    assert.ok(set);
    assert.equal(set.familyLabel, "Glimmer");
    assert.equal(set.defaultMode, "Think (High)");
    assert.deepEqual(Object.keys(set.modes), [
      "Think (XHigh)",
      "Think (High)",
      "Think (Medium)",
      "Think (Low)",
    ]);
    assert.equal(set.modes["Think (High)"].chat_template_kwargs?.reasoning_strength, "high");
    assert.equal(set.modes["Think (XHigh)"].top_k, 64);
    assert.equal(set.modes["No Think"], undefined);
  });

  it("gives Gemma 4 Think / No Think and Gemma 3 its own instruct recipe", () => {
    const gemma4 = resolveModelModes(
      denseCaps({
        architecture: "gemma4",
        path: "/models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf",
      }),
      "gemma-4-12B-it"
    );
    assert.ok(gemma4);
    assert.equal(gemma4.familyLabel, "Gemma 4");
    assert.equal(gemma4.defaultMode, "Think");
    assert.equal(gemma4.modes.Think.chat_template_kwargs?.enable_thinking, true);
    assert.equal(gemma4.modes["No Think"].chat_template_kwargs?.enable_thinking, false);
    assert.equal(gemma4.modes.Think.top_k, 64);

    assert.equal(
      resolveModelModes(denseCaps({ architecture: "gemma3", path: "/models/gemma-3-12b-it.gguf" }))?.familyLabel,
      "Gemma 3"
    );
    assert.equal(resolveModelModes(denseCaps({ architecture: "gemma3", path: "/models/gemma-3-12b-pt.gguf" })), undefined);
    assert.equal(resolveModelModes(undefined, "mtp-gemma-4-12B-it.gguf"), undefined);
  });
});

describe("applyModeToRequestBody", () => {
  it("puts Qwen3.8 reasoning_effort on chat_template_kwargs for llama-server", () => {
    const set = resolveModelModes(undefined, "Qwen3.8-27B");
    assert.ok(set);
    const { params } = resolveModeParams(set, { reasoningEffort: "Think (Medium)" });
    const body: Record<string, unknown> = { temperature: 0.2 };
    applyModeToRequestBody(body, params);
    assert.equal(body.temperature, 1.0);
    assert.deepEqual(body.chat_template_kwargs, {
      enable_thinking: true,
      preserve_thinking: true,
      reasoning_effort: "medium",
    });
    assert.equal(body.reasoning_effort, undefined);
  });

  it("does not put Flash-Next reasoning_effort at the top level of the request body", () => {
    const set = resolveModelModes(undefined, "Qwen3.8-Flash-Next");
    assert.ok(set);
    const { params } = resolveModeParams(set, { reasoningEffort: "Think (XHigh)" });
    const body: Record<string, unknown> = {};
    applyModeToRequestBody(body, params);
    assert.equal(
      (body.chat_template_kwargs as Record<string, unknown>).reasoning_effort,
      "xhigh"
    );
    assert.equal(body.reasoning_effort, undefined);
  });

  it("tells Glimmer 1.5 from 1.0 by name only", () => {
    const of = (caps: Parameters<typeof denseCaps>[0]) => {
      const match = explainModelModes(denseCaps({ architecture: "muse-glimmer", ...caps }));
      return [match.via, match.profile?.familyLabel].join(" ");
    };
    // Official GGUF metadata (meta-models/Muse-Glimmer-1.5-30B-GGUF, meta-models/Muse-Glimmer-30B-GGUF).
    assert.equal(of({ name: "Muse Glimmer 1.5 30B INT4 (Q4_K)", path: "/m/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", tokenizerPre: "inkling2" }), "name Glimmer 1.5");
    assert.equal(of({ name: "Muse Glimmer Hf", path: "/m/Muse-Glimmer-30B-Q4_K_M.gguf", tokenizerPre: "llama4" }), "name Glimmer");
    // Third-party 1.5 GGUFs keep 1.0's tokenizer; the file name or general.name decides.
    assert.equal(of({ name: "Hf_Src", path: "/m/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf", tokenizerPre: "llama4" }), "name Glimmer 1.5");
    assert.equal(of({ name: "Muse Glimmer 1.5 30B", path: "/m/model.gguf", tokenizerPre: "llama4" }), "name Glimmer 1.5");
    // Every published 1.5 name says 1.5; unversioned names are 1.0.
    assert.equal(of({ name: "Muse Glimmer 30B", path: "/m/model.gguf" }), "name Glimmer");
    // The architecture alone is either.
    assert.equal(of({ name: "Hf_Src", path: "/m/model.gguf" }), "generic ");
    assert.equal(of({ path: "/m/model.gguf", tokenizerPre: "inkling2" }), "generic ");
  });

  it("drops a bare Glimmer tag per identity before joining local identities", () => {
    const of = (caps: Parameters<typeof denseCaps>[0], modelId?: string) => {
      const match = explainModelModes(denseCaps({ architecture: "muse-glimmer", ...caps }), modelId);
      return [match.via, match.profile?.familyLabel].join(" ");
    };
    // Joined, these read `hf-src model.gguf muse-glimmer`: an unversioned (1.0) name.
    for (const tag of ["muse-glimmer", "museglimmer", "muse_glimmer", "local/muse-glimmer"]) {
      assert.equal(of({ name: "Hf_Src", path: "/m/model.gguf" }, tag), "generic ", tag);
    }
    assert.equal(of({ name: "muse-glimmer", path: "/m/model.gguf" }), "generic ");
    // Other identities still decide.
    assert.equal(of({ name: "Hf_Src", path: "/m/Muse-Glimmer-1.5-30B-Q4_K.gguf" }, "muse-glimmer"), "name Glimmer 1.5");
    assert.equal(of({ name: "Muse Glimmer 30B", path: "/m/model.gguf" }, "muse-glimmer"), "name Glimmer");
  });

  it("excludes Meta's standalone Glimmer -assistant drafters", () => {
    // DFlash-2 / DFlash drafters (DFlash2DraftModel, MuseGlimmerAssistantModel).
    for (const id of ["meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
      "meta-models/Muse-Glimmer-1.5-30B-assistant", "meta-models/Muse-Glimmer-30B-assistant",
      "SharkQuant/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw"]) {
      assert.equal(explainModelModes(undefined, id).via, "excluded", id);
      assert.equal(explainRemoteModelModes({ modelId: id }).via, "excluded", id);
    }
    // Their main checkpoints still match.
    for (const id of ["meta-models/Muse-Glimmer-1.5-30B-INT4", "meta-models/Muse-Glimmer-1.5-30B-NVFP4", "SharkQuant/Muse-Glimmer-1.5-30B-EXL3-5.0bpw"]) {
      assert.equal(resolveModelModes(undefined, id)?.familyLabel, "Glimmer 1.5", id);
    }
    assert.equal(resolveModelModes(undefined, "meta-models/Muse-Glimmer-30B")?.familyLabel, "Glimmer");
  });

  it("puts Glimmer 1.5 reasoning_effort on chat_template_kwargs, defaulting to XHigh", () => {
    const set = resolveModelModes(undefined, "Muse-Glimmer-1.5-30B")!;
    assert.equal(set.familyLabel, "Glimmer 1.5");
    assert.equal(set.defaultMode, "Think (XHigh)");
    assert.equal(set.preserveReasoning, undefined);
    const efforts = Object.values(set.modes).map(mode => mode.chat_template_kwargs);
    assert.deepEqual(efforts, [{ reasoning_effort: "xhigh" }, { reasoning_effort: "high" }, { reasoning_effort: "medium" }, { reasoning_effort: "low" }]);
    const { params } = resolveModeParams(set, { reasoningEffort: "Think (Low)" });
    const body: Record<string, unknown> = {};
    applyModeToRequestBody(body, params);
    assert.equal(body.top_k, 64);
    assert.equal(body.top_p, 0.95);
    assert.equal(body.temperature, 1);
    assert.deepEqual(body.chat_template_kwargs, { reasoning_effort: "low" });
    assert.equal(quickestModeName(set), "Think (Low)");
  });

  it("puts Glimmer reasoning_strength on chat_template_kwargs", () => {
    const set = resolveModelModes(undefined, "Muse-Glimmer-30B");
    assert.ok(set);
    const { params } = resolveModeParams(set, { reasoningEffort: "Think (Low)" });
    const body: Record<string, unknown> = {};
    applyModeToRequestBody(body, params);
    assert.equal(body.top_k, 64);
    assert.deepEqual(body.chat_template_kwargs, { reasoning_strength: "low" });
  });

  it("maps repetition_penalty onto repeat_penalty so modes override request defaults", () => {
    const body: Record<string, unknown> = { repeat_penalty: 1 };
    applyModeToRequestBody(body, { repetition_penalty: 1.1 });
    assert.equal(body.repeat_penalty, 1.1);
    assert.equal(body.repetition_penalty, undefined);
  });

  it("puts Gemma 4 enable_thinking on chat_template_kwargs", () => {
    const set = resolveModelModes(undefined, "gemma-4-12B-it");
    assert.ok(set);
    const { params } = resolveModeParams(set, { reasoningEffort: "No Think" });
    const body: Record<string, unknown> = {};
    applyModeToRequestBody(body, params);
    assert.equal(body.top_k, 64);
    assert.deepEqual(body.chat_template_kwargs, { enable_thinking: false });
  });
});

describe("quickestModeName", () => {
  const set = (modes: Record<string, Record<string, unknown>>, defaultMode = Object.keys(modes)[0]) =>
    ({ familyLabel: "t", defaultMode, modes: Object.fromEntries(Object.entries(modes).map(([k, v]) => [k, { chat_template_kwargs: v }])) });

  it("prefers a mode that turns thinking off", () => {
    assert.equal(quickestModeName(set({ Think: { enable_thinking: true }, "No Think": { enable_thinking: false } })), "No Think");
  });

  it("falls back to the lowest reasoning effort", () => {
    assert.equal(quickestModeName(set({ High: { reasoning_effort: "high" }, Low: { reasoning_effort: "low" }, Med: { reasoning_effort: "medium" } })), "Low");
  });

  it("keeps the default when no mode is quicker", () => {
    assert.equal(quickestModeName(set({ A: {}, B: {} }, "B")), "B");
  });

  it("picks No Think for real Qwen3.5 profiles", () => {
    const real = resolveModelModes(undefined, "qwen3.5-2b-q4_k_m");
    assert.ok(real);
    assert.equal(real.modes[quickestModeName(real)].chat_template_kwargs?.enable_thinking, false);
  });
});

describe("architecture survey profiles", () => {
  const family = (id: string, arch?: string) => {
    const match = arch
      ? explainModelModes(denseCaps({ architecture: arch, name: "Huggingface", path: `/m/${id}-Q4_K_M.gguf` }))
      : explainModelModes(undefined, id);
    return match.via === "name" ? match.profile?.familyLabel : match.via;
  };

  it("names one verified checkpoint family per llama.cpp architecture", () => {
    for (const [id, label] of [
      ["meta-llama/Llama-3.1-8B-Instruct", "Llama 3.x Instruct"], ["unsloth/Llama-3.3-70B-Instruct", "Llama 3.x Instruct"],
      ["Meta-Llama-3.1-8B-Instruct", "Llama 3.x Instruct"], ["meta-llama/Llama-4-Scout-17B-16E-Instruct", "Llama 4"],
      ["google/gemma-3-27b-it", "Gemma 3"], ["google/gemma-3-27b-it-qat-q4_0-gguf", "Gemma 3"],
      ["google/gemma-3n-E4B-it", "Gemma 3n"],
      ["Qwen/Qwen3-VL-8B-Instruct", "Qwen3-VL Instruct"], ["Qwen/Qwen3-VL-8B-Thinking", "Qwen3-VL Thinking (2B-8B)"],
      ["Qwen/Qwen3-VL-30B-A3B-Thinking", "Qwen3-VL Thinking (30B+)"], ["Qwen/Qwen3-Next-80B-A3B-Thinking", "Qwen3-Next Thinking"],
      ["microsoft/Phi-4-reasoning-plus", "Phi-4 Reasoning"], ["microsoft/Phi-4-mini-reasoning", "Phi-4 Mini Reasoning"],
      ["nvidia/Llama-3_3-Nemotron-Super-49B-v1_5", "Nemotron Super 49B v1.5"],
      ["nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "Nemotron 3 Super 120B"],
      ["nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16", "Nemotron 3.5 Bolt 74B"],
      ["tiiuae/Falcon-H1R-7B", "Falcon-H1R 7B"], ["CohereLabs/North-Mini-Code-1.0", "North Mini Code 1.0"],
      ["allenai/Olmo-3.1-32B-Think", "Olmo 3 Think"], ["allenai/Olmo-3-7B-Instruct", "Olmo 3 Instruct"],
      ["deepseek-ai/DeepSeek-V3.1", "DeepSeek V3.1"], ["moonshotai/Kimi-K2-Thinking", "Kimi K2 Thinking"],
      ["zai-org/GLM-4.7-Flash", "GLM-4.7-Flash"], ["zai-org/GLM-4.7", "GLM-4.7"], ["zai-org/GLM-5.2", "GLM-5.2"],
      ["LGAI-EXAONE/K-EXAONE-2.0-750B-A37B", "K-EXAONE"], ["inclusionAI/Ling-3.1-flash", "Ling-3.1-flash"],
      ["arcee-ai/Trinity-Large-Preview", "Trinity Large Preview"], ["poolside/Laguna-XS.2", "Laguna XS.2"], ["poolside/Laguna-S-2.1", "Laguna 2.1 (XS / S)"],
      ["baidu/ERNIE-4.5-0.3B-PT", "ERNIE-4.5 PT"], ["tencent/Hy3", "Hy3"], ["tencent/Hy4", "Hy4"],
      ["tencent/Hy4-flash", "Hy4-flash"], ["MiniMaxAI/MiniMax-M2.7", "MiniMax M2"], ["MiniMaxAI/MiniMax-M3", "MiniMax M3"],
      ["unsloth/Mistral-Small-3.2-24B-Instruct-2506", "Mistral Small 3.2"],
      ["mistralai/Ministral-3-14B-Reasoning-2512", "Ministral 3 14B Reasoning"],
      ["mistralai/Ministral-3-3B-Reasoning-2512", "Ministral 3 Reasoning (3B / 8B)"],
      ["mistralai/Mistral-Large-4-1T-A52B", "Mistral Large 4"], ["XiaomiMiMo/MiMo-V2.6-Pro-RL", "MiMo V2.5 / V2.6"],
      ["mistralai/NemoChonk-Nano-95B-A7B-Preview", "Mistral 5 Nano Preview"],
      ["mistralai/NemoChonk-Flash-422B-A24B-Preview", "Mistral 5 Flash Preview"],
      ["IFM/K2-Horizon-MoVA-36B-A4B", "K2-Horizon"], ["Aleph-Alpha/Bienenelfe-1", "Kolibri-1"],
      ["Aleph-Alpha/Bienenelfe-1.1", "Bienenelfe 1.1 / Mini"], ["Aleph-Alpha/Bienenelfe-Mini-GGUF:Q4_K_M", "Bienenelfe 1.1 / Mini"],
      ["openbmb/MiniCPM5-1B", "MiniCPM5 1B"], ["openbmb/MiniCPM5-2B", "MiniCPM5 2B"],
    ] as const) {
      assert.equal(family(id), label, id);
    }
    // Local GGUFs: publisher prefixes and split or quant suffixes keep the identity.
    assert.equal(family("bartowski_Kimi-K2-Instruct-0905", "deepseek2"), "Kimi K2 Instruct 0905");
    assert.equal(family("gemma-3-12b-it-UD", "gemma3"), "Gemma 3");
  });

  it("leaves fine-tunes, base models and unlisted sizes unverified", () => {
    for (const id of ["Llama-3.1-8B-Instruct-abliterated", "gemma-3-27b-it-uncensored", "Qwen3-VL-8B-Thinking-FP8-Dynamic-Distill",
      "GLM-4.7-Flash-REAP-23B", "MiniMax-M2.9", "DeepSeek-R1-0528-Qwen3-8B", "Hy4-Flash-Maya"]) {
      assert.equal(explainModelModes(undefined, id).via, "unverified", id);
    }
    assert.equal(explainModelModes(denseCaps({ architecture: "gemma3", path: "/m/gemma-3-12b-pt.gguf" })).profile, undefined);
    for (const file of ["Llama-3.1-405B-Instruct", "Llama-3.1-70B-Instruct"]) {
      assert.equal(explainModelModes(denseCaps({ architecture: "llama", path: `/m/${file}.gguf` })).profile, undefined, file);
    }
  });

  it("uses each family's published sampler and template controls", () => {
    const get = (id: string) => resolveModelModes(undefined, id)!;
    const llama = get("Llama-3.2-3B-Instruct");
    assert.deepEqual(Object.keys(llama.modes), ["No Think"]);
    assert.equal(llama.modes["No Think"].temperature, 0.6);
    assert.equal(llama.modes["No Think"].top_p, 0.9);
    assert.equal(get("gemma-3-4b-it").modes["No Think"].top_k, 64);
    assert.equal(get("Qwen3-VL-4B-Instruct").modes["No Think"].presence_penalty, 1.5);

    const super120 = get("NVIDIA-Nemotron-3-Super-120B-A12B-BF16");
    assert.deepEqual(Object.keys(super120.modes), ["Think", "Think (Low)", "No Think"]);
    assert.deepEqual(super120.modes["Think (Low)"].chat_template_kwargs, { enable_thinking: true, low_effort: true });
    assert.deepEqual(super120.modes.Think.chat_template_kwargs, { low_effort: false, enable_thinking: true });
    assert.deepEqual(get("NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16").modes["Think (Medium)"].chat_template_kwargs,
      { enable_thinking: true, medium_effort: true });
    // The 49B template only reads `/no_think` from the system prompt.
    assert.deepEqual(Object.keys(get("Llama-3_3-Nemotron-Super-49B-v1_5").modes), ["Think"]);

    assert.deepEqual(get("DeepSeek-V3.1").modes["No Think"].chat_template_kwargs, { thinking: false });
    assert.deepEqual(get("North-Mini-Code-1.0").modes.Think.chat_template_kwargs, { reasoning: true });
    assert.deepEqual(get("Seed-OSS-36B-Instruct").modes["No Think"].chat_template_kwargs, { thinking_budget: 0 });
    assert.deepEqual(get("Seed-OSS-36B-Instruct").modes.Think.chat_template_kwargs, { thinking_budget: -1 });
    assert.equal(get("Seed-OSS-36B-Instruct").modes.Think.temperature, 1.1);
    // Laguna's template defaults thinking off, so Think must say so explicitly.
    assert.deepEqual(get("Laguna-M.1").modes.Think.chat_template_kwargs, { enable_thinking: true });
    assert.equal(get("Laguna-XS-2.1").modes.Think.top_k, 20);

    const m3 = get("MiniMax-M3");
    assert.equal(m3.defaultMode, "Think (Adaptive)");
    assert.deepEqual(m3.modes["Think (Adaptive)"].chat_template_kwargs, { thinking_mode: "adaptive" });
    assert.equal(buildModeConfigurationSchema(m3).properties.reasoningEffort && true, true);

    const glm52 = get("GLM-5.2");
    assert.deepEqual(Object.keys(glm52.modes), ["Think (Max)", "Think (High)", "No Think"]);
    assert.equal(glm52.modes["Think (High)"].chat_template_kwargs?.reasoning_effort, "high");
    assert.equal(get("GLM-4.6").modes.Think.top_k, 40);

    const hy3 = get("Hy3");
    assert.equal(hy3.defaultMode, "No Think");
    assert.deepEqual(hy3.modes["Think (Low)"].chat_template_kwargs, { reasoning_effort: "low" });
    assert.equal(get("Hy4").defaultMode, "Think (High)");

    assert.deepEqual(get("Mistral-Small-4-119B-2603").modes["No Think"].chat_template_kwargs, { reasoning_effort: "none" });
    assert.equal(get("Mistral-Small-4-119B-2603").defaultMode, "No Think");
    assert.equal(get("Leanstral-1.5-119B-A6B").defaultMode, "Think (High)");
    assert.deepEqual(Object.keys(get("Mistral-Large-4-1T-A52B").modes), ["Think (High)", "Think (Medium)", "Think (Low)"]);
    assert.equal(get("Beam-1.0-501B-A23B").defaultMode, "Think (Max)");
    assert.deepEqual(get("Kolibri-1").modes["No Think"].chat_template_kwargs, { reasoning_effort: "none" });
    assert.deepEqual(get("Nanbeige4.2-3B").modes["No Think"].chat_template_kwargs, { preserve_thinking: true, enable_thinking: false });

    const metis = get("Metis-1.6-Logos");
    assert.equal(metis.modes.Think.repetition_penalty, 1.05);
    assert.equal(metis.modes["No Think"].temperature, 0.3);
    assert.equal(get("Trinity-Mini").modes["No Think"].min_p, 0.06);
  });

  it("resolves remote architecture tags only after every specific identity", () => {
    const remote = (info: Parameters<typeof explainRemoteModelModes>[0]) => {
      const match = explainRemoteModelModes(info);
      return [match.via, match.profile?.familyLabel, match.identityField].join(" ");
    };
    // `minimax-m2` spells both a checkpoint and the M2.x architecture tag.
    assert.equal(remote({ modelAlias: "minimax-m2", modelPath: "/models/MiniMax-M3-Q4_K_M.gguf" }), "name MiniMax M3 path");
    assert.equal(remote({ modelAlias: "minimax-m3", modelPath: "/models/MiniMax-M2.7-Q4_K_M.gguf" }), "name MiniMax M2 path");
    assert.equal(remote({ modelAlias: "minimax-m3", modelAliases: ["MiniMax-M2.7"] }), "name MiniMax M2 aliases");
    // An unverified specific identity blocks the bare tag.
    assert.equal(remote({ modelAlias: "minimax-m2", modelPath: "/models/MiniMax-M2.9-Q4_K_M.gguf" }), "unverified  path");
    assert.equal(remote({ modelAlias: "kolibri1", modelName: "Kolibri-1-abliterated" }), "unverified  name");
    // Alone, a bare tag uses that architecture's recipe.
    assert.equal(remote({ modelAlias: "minimax-m2" }), "name MiniMax M2 alias");
    // 1.0 and 1.1 GGUFs both say `kolibri1`, with different samplers.
    assert.equal(remote({ modelAlias: "kolibri1" }), "generic  ");
    assert.equal(remote({ modelAlias: "kolibri1", modelPath: "/models/Bienenelfe-1.1-Q4_0.gguf" }), "name Bienenelfe 1.1 / Mini path");
    assert.equal(remote({ modelAliases: ["k2-horizon"] }), "architecture K2-Horizon aliases");
    assert.equal(remote({ modelAlias: "xing4_0", modelPath: "/models/model.gguf" }), "architecture Xing4.0 29B-A4B alias");
    assert.equal(remote({ modelAlias: "k2-horizon", modelPath: "/models/K2-Horizon-7B-Q4_K_M.gguf" }), "name K2-Horizon path");
  });

  it("picks each family's direct-answer preset for quick checks", () => {
    for (const id of ["MiniMax-M3", "DeepSeek-V3.1", "North-Mini-Code-1.0", "Seed-OSS-36B-Instruct", "Hy3", "Kolibri-1",
      "Mistral-Small-4-119B-2603", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16"]) {
      assert.equal(quickestModeName(resolveModelModes(undefined, id)!), "No Think", id);
    }
    // No off switch: the lowest effort.
    assert.equal(quickestModeName(resolveModelModes(undefined, "Mistral-Large-4-1T-A52B")!), "Think (Low)");
    assert.equal(quickestModeName(resolveModelModes(undefined, "Beam-1.0-501B-A23B")!), "Think (Minimal)");
  });

  it("falls back by architecture only where one recipe covers every published checkpoint", () => {
    for (const [arch, label] of [["minimax-m2", "MiniMax M2"], ["minimax-m3", "MiniMax M3"], ["exaone-moe", "K-EXAONE"],
      ["zaya1", "ZAYA1 8B"], ["k2-horizon", "K2-Horizon"], ["beam", "Beam 1.0"],
      ["xing4_0", "Xing4.0 29B-A4B"], ["limite", "Limite 1B Violetto"], ["mistral-large4", "Mistral Large 4"],
      ["ricursive", "Ripple 65B Preview"], ["nemochonk", "Mistral 5 Preview"]] as const) {
      const match = explainModelModes(denseCaps({ architecture: arch, name: "Huggingface", path: "/m/model-Q4_K_M.gguf" }));
      assert.equal(match.via, "architecture", arch);
      assert.equal(match.profile?.familyLabel, label, arch);
    }
    // Shared architectures stay generic without a named checkpoint.
    for (const arch of ["llama", "gemma3", "seed_oss", "hy_v3", "olmo2", "laguna", "step35", "mistral3", "deepseek2",
      "kolibri1", "bienenelfe1"]) {
      assert.equal(explainModelModes(denseCaps({ architecture: arch, name: "Huggingface", path: "/m/model-Q4_K_M.gguf" })).profile,
        undefined, arch);
    }
  });
  it("tells Bienenelfe 1.1 / Mini from Kolibri-1 by the official GGUF names", () => {
    const of = (caps: Parameters<typeof denseCaps>[0]) => {
      const match = explainModelModes(denseCaps(caps));
      return [match.via, match.profile?.familyLabel].join(" ");
    };
    // Official GGUF metadata (Aleph-Alpha/Bienenelfe-Mini-GGUF, Aleph-Alpha/Bienenelfe-1.1-GGUF).
    assert.equal(of({ architecture: "bienenelfe1", name: "Bienenelfe-Mini", path: "/m/Bienenelfe-Mini-Q4_K_M.gguf" }), "name Bienenelfe 1.1 / Mini");
    assert.equal(of({ architecture: "kolibri1", name: "Kolibri 1.1", path: "/m/Bienenelfe-1.1-Q4_0.gguf" }), "name Bienenelfe 1.1 / Mini");
    // Renamed files fall back to general.name.
    assert.equal(of({ architecture: "bienenelfe1", name: "Bienenelfe-Mini", path: "/m/model.gguf" }), "name Bienenelfe 1.1 / Mini");
    assert.equal(of({ architecture: "kolibri1", name: "Kolibri 1.1", path: "/m/model.gguf" }), "name Bienenelfe 1.1 / Mini");
    assert.equal(of({ architecture: "kolibri1", name: "Kolibri 1", path: "/m/Kolibri-1-Q4_K_M.gguf" }), "name Kolibri-1");
    // A fine-tune file that kept the 1.1 general.name is still the Kolibri-1 variant it names.
    assert.equal(of({ architecture: "kolibri1", name: "Kolibri 1.1", path: "/m/Kolibri-1-abliterated-Q4_K_M.gguf" }), "unverified ");
    assert.equal(of({ architecture: "kolibri1", name: "Kolibri 1", path: "/m/Bienenelfe-1.1-abliterated-Q4_K_M.gguf" }), "unverified ");
    // Base is excluded; SFT is not the published chat recipe.
    assert.equal(of({ architecture: "bienenelfe1", path: "/m/Bienenelfe-Mini-Base-Q4_K_M.gguf" }), "excluded ");
    assert.equal(of({ architecture: "bienenelfe1", path: "/m/Bienenelfe-Mini-SFT-Q4_K_M.gguf" }), "unverified ");

    const mini = resolveModelModes(undefined, "Bienenelfe-Mini")!;
    assert.equal(mini.defaultMode, "Think (High)");
    assert.deepEqual(Object.keys(mini.modes), ["Think (High)", "Think (Medium)", "Think (Low)", "No Think"]);
    assert.equal(mini.modes["Think (High)"].top_p, 0.99);
    assert.equal(mini.modes["Think (High)"].top_k, 128);
    assert.deepEqual(mini.modes["No Think"].chat_template_kwargs, { reasoning_effort: "none" });
    assert.equal(mini.preserveReasoning, true);
    assert.equal(quickestModeName(mini), "No Think");
    assert.equal(resolveModelModes(undefined, "Kolibri-1")!.modes["Think (High)"].top_p, 0.97);
  });

  it("keeps an advertised Bienenelfe-Mini-SFT unverified beside a shorter Mini alias", () => {
    const of = (info: Parameters<typeof explainRemoteModelModes>[0]) => {
      const match = explainRemoteModelModes(info);
      return [match.via, match.identityField, match.identity].join(" ");
    };
    assert.equal(of({ modelId: "Aleph-Alpha/Bienenelfe-Mini-SFT", modelAliases: ["Bienenelfe-Mini"] }),
      "unverified id Aleph-Alpha/Bienenelfe-Mini-SFT");
    assert.equal(of({ modelAlias: "Bienenelfe-Mini-SFT", modelAliases: ["Bienenelfe-Mini"] }), "unverified alias Bienenelfe-Mini-SFT");
    assert.equal(of({ modelAliases: ["Bienenelfe-Mini", "Bienenelfe-Mini-SFT"] }), "unverified aliases Bienenelfe-Mini-SFT");
    // An unrelated id does not veto the alias.
    assert.equal(of({ modelId: "local-model", modelAliases: ["Bienenelfe-Mini"] }), "name aliases Bienenelfe-Mini");
  });
});
