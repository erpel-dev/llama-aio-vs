import assert from "node:assert/strict";
import { describe, it } from "node:test";
import catalogs from "./fixtures/remote-model-catalogs.json";
import type { ModelCapabilities } from "../src/ggufMetadata";
import { remoteModelIdentity } from "../src/remoteServer";
import { applyModeToRequestBody, mergeEffortCaps, reportedEffortCaps, resolveModelModes, resolveServerModelModes, resolveModeParams, resolveRemoteModelModes } from "../src/modelModes";

describe("pinned Strata and Project Maya catalog identities", () => {
  assert.equal(catalogs.rows.length, 39);
  for (const row of catalogs.rows) {
    it(`selects ${row.provider}/${row.installId} from standalone and proxied identities`, () => {
      const standalone = resolveRemoteModelModes(remoteModelIdentity({ id: row.servedId }));
      assert.equal(standalone?.familyLabel, row.profile);
      const proxied = resolveRemoteModelModes(remoteModelIdentity({ id: "my-private-model", alias_of: row.servedId }));
      assert.equal(proxied?.familyLabel, row.profile);
      assert.equal(resolveRemoteModelModes({ modelId: "my-private-model", modelAliases: [row.servedId] })?.familyLabel, row.profile);
      if (row.provider === "strata") {
        const label = "label" in row ? row.label : undefined;
        const desktop = resolveRemoteModelModes(remoteModelIdentity({
          id: `${row.installId}--2`, meta: { label, aliases: [row.servedId] },
        }));
        assert.equal(desktop?.familyLabel.replace(/ 1017$/, ""), row.profile);
        assert.deepEqual(desktop?.modes, standalone?.modes);
      }
      assert.ok(standalone);
      for (const mode of Object.keys(standalone.modes)) {
        const body: Record<string, unknown> = { model: row.servedId };
        applyModeToRequestBody(body, resolveModeParams(standalone, { reasoningEffort: mode }).params);
        assert.equal(body.model, row.servedId);
        if (row.family === "deepseek" || row.family === "deepseek41") {
          assert.equal(body.top_p, 1);
          assert.equal(body.temperature, 1);
          const kwargs = body.chat_template_kwargs as Record<string, unknown>;
          assert.equal(kwargs.enable_thinking, mode !== "No Think");
          assert.equal(kwargs.thinking_mode, undefined);
          if (mode !== "No Think") assert.ok([50, 75, 100].includes(kwargs.reasoning_effort as number));
        }
      }
    });
  }
  it("recognizes the three official IST-DAS tags without confusing arbitrary bpw filenames", () => {
    for (const bits of ["1.75", "2.00", "2.25"]) {
      assert.equal(resolveModelModes(undefined, `deepseek-v4.1-flash-ist-das-${bits}bpw`)?.familyLabel, "DeepSeek V4.1 Flash 1017");
    }
    for (const id of ["q2_0", "iq3_s", "Maya-M", "maya-m", "model-2.00bpw", "deepseek-v4.1-flash-ist-das-9.00bpw"]) {
      assert.equal(resolveModelModes(undefined, id), undefined, id);
    }
  });
  it("does not guess among conflicting aliases or override a canonical model identity", () => {
    const modelAliases = ["qwen3.8-flash-next", "glm-5.3-flash"];
    assert.equal(resolveRemoteModelModes({ modelId: "opaque", modelAliases }), undefined);
    assert.equal(resolveRemoteModelModes({ modelId: "glm-5.3-flash", modelAliases })?.familyLabel, "GLM-5.3-Flash");
  });

  // /v1/models of Strata Desktop 0.2.46: the id omits the size and the label repeats the family title.
  const strata = (id: string, label: string) => resolveRemoteModelModes(remoteModelIdentity({ id, meta: { label, aliases: [id] } }));
  it("recognizes Strata Desktop's labels for Mistral 5 Nano, Qwen4 and Hy4.1-Flash builds", () => {
    for (const build of ["GSQ-RCO-IQ3_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ2_XXS", "Ultra", "Compact"]) {
      const set = strata(`nemochonk-${build.toLowerCase()}`, `Mistral 5 Nano NemoChonk-Nano-95B-A7B ${build}`);
      assert.equal(set?.familyLabel, "Mistral 5 Nano Preview", build);
      assert.deepEqual(Object.keys(set!.modes), ["Think (Max)", "Think (High)", "Think (Low)"]);
    }
    for (const build of ["Compact", "Balanced", "Ultra", "UD-Q4_K_XL", "GSQ-RCO-IQ2_S", "GSQ-RCO-Q2_K_XL", "GSQ-RCO-Q3_K"]) {
      assert.equal(strata(`qwen4-35b-a3b-${build.toLowerCase()}`, `Qwen Qwen4-35B-A3B ${build}`)?.familyLabel, "Qwen4 35B-A3B", build);
    }
    const two = ["Think (High)", "No Think"];
    const four = ["Think (Max)", "Think (High)", "Think (Low)", "No Think"];
    for (const [build, modes] of [["GSQ-RCO-IQ2_XXS", two], ["GSQ-RCO-Q3_K_S", two], ["IQ3_S", two], ["IQ2_CH", four], ["IQ2_AH", four]] as const) {
      const set = strata(`hy4-flash-${build.toLowerCase()}`, `Tencent Hy4.1-Flash ${build}`);
      assert.deepEqual(Object.keys(set?.modes ?? {}), modes, build);
      assert.equal(set?.defaultMode, "Think (High)", build);
    }
    assert.equal(resolveModelModes(undefined, "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf")?.familyLabel, "Mistral 5 Nano Preview");
  });
  it("recognizes Strata's Ling-3.2-Air, DeepSeek 1214 and UkisAI (Swift) builds", () => {
    assert.equal(strata("ling-3.2-air-sq-96", "inclusionAI Ling-3.2-Air SQ-96")?.familyLabel, "Ling-3.2-air");
    assert.equal(strata("deepseek-v4.1-flash-gsq-rco-iq1_s", "DeepSeek-V4.1-Flash-1214 GSQ-RCO-IQ1_S")?.familyLabel, "DeepSeek V4.1 Flash 1214");
    assert.equal(strata("hy4-flash-q4_k_m", "Tencent Hy4.1-Flash Q4_K_M")?.familyLabel, "Hy4.1-flash");
    for (const build of ["GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S"]) {
      const set = strata(`qwen4-35b-a3b-ukisai-${build.toLowerCase()}`, `Qwen Qwen4-35B-A3B UkisAI-${build}`);
      assert.equal(set?.familyLabel, "Swift Qwen4 35B-A3B", build);
      assert.equal(set?.defaultMode, "Think (XHigh)", build);
    }
  });
  // Radiance serves a container under the name it declares, with `root` only for the operator.
  it("recognizes published Radiance containers with and without .rad", () => {
    for (const [name, family] of [
      ["qwen4-35b-a3b-iq2r-v4-df2-1215", "Qwen4 35B-A3B"], ["qwen4-35b-a3b-ktq-v1-m365-w4nlple-dflash2", "Qwen4 35B-A3B"],
      ["qwen4-35b-a3b-mx28-df2", "Qwen4 35B-A3B"], ["swift-qwen4-iq4r-v4-mtp", "Swift Qwen4 35B-A3B"],
      ["agent-venus-35b-a3b-iq4r-v4-df2", "Agent-Venus 35B-A3B"], ["agent-venus-125ba6b-bf16", "Agent-Venus 125B-A6B"],
      ["nemochonk-nano-iq3r-xs-df2", "Mistral 5 Nano Preview"], ["nemochonk-nano-mxfp4-iq8r-trunk-mtp", "Mistral 5 Nano Preview"],
      ["nemochonk-nano-95b-iq8r-4.71bpw-v1", "Mistral 5 Nano Preview"], ["nemochonk-nano-iq8r-iq3xxs", "Mistral 5 Nano Preview"],
      ["Muse-Glimmer-1.5-30B-IQ4R-V4-DFlash2", "Glimmer 1.5"], ["muse15-iq4r-s-v4-i8head", "Glimmer 1.5"],
      ["hy41-flash-iqr-4.66bpw-v1", "Hy4.1-flash"], ["hy4.1-flash-iq4r-v4-bf16ple-df21", "Hy4.1-flash"],
      ["deepseek41-iq2xxs", "DeepSeek V4.1 Flash"], ["deepseek41-1214-exl3", "DeepSeek V4.1 Flash 1214"],
      ["DeepSeek-V4.1-Flash-1214-1.75bpw-U6-INT8-4NL-DSpark-Vision-v2", "DeepSeek V4.1 Flash 1214"],
      ["glm54-iq3r-v4", "GLM-5.4"], ["cascade3-iq6r", "Nemotron Labs Cascade 3 30B"], ["matilda-quokka-1-40b-iq8r", "Matilda Quokka 1 40B"],
      ["inkling2-mini-i8-u6e-dflash2-vl", "Inkling 2 Mini"], ["ernie55-native-dspark", "ERNIE-5.5-Flash"],
      ["spark-x2.6-4b-radiance-iq8r-bf16-head-dspark", "Spark X2.6"], ["minicpm5-15b-a2.5b-iq4r-dspark", "MiniCPM5 15B-A2.5B"],
    ]) {
      assert.equal(resolveRemoteModelModes({ modelId: name })?.familyLabel, family, name);
      assert.equal(resolveRemoteModelModes({ modelId: name, modelCheckpoint: `/models/${name}.rad` })?.familyLabel, family, `${name}.rad`);
      assert.equal(resolveRemoteModelModes({ modelId: "chat", modelCheckpoint: `/models/${name}.rad` })?.familyLabel, family, `root ${name}.rad`);
    }
  });
  it("still refuses modified Radiance models, standalone drafters and bare architecture names", () => {
    for (const name of ["swift-qwen4-heretic-iq4r-v4-df2", "huihui-qwen4-35b-a3b-iq8r-df2", "qwen4-35b-a3b-unbound-v2-iq4r-v4-df2",
      "qwen4-35b-a3b-iq4r-v4-df2-mlfix-v32", "nemochonk-flash-422b-pruned-iq3r-4r-3.60bpw-v2", "nemochonk-nano-iq8r-s125-abliter8",
      "cascade3-30b-a3b-heretic-iq4r-v4-df2", "deepseek-v4.1-flash-1214-uncensored", "hemmingway-1.5-unlocked-iq4r-v4-df2",
      "hy4.1-flash-abliterated", "qwen4-35b-a3b-m365", "qwen4-35b-a3b-vl", "qwen4-35b-a3b-1215",
      "Muse-Glimmer-1.5-30B-DFlash2", "Muse-Glimmer-1.5-30B-IQ4R-DFlash2.gguf", "deepseek41", "muse15"]) {
      assert.equal(resolveRemoteModelModes({ modelId: name }), undefined, name);
    }
    // The served id names the fine-tune, the container only its base, or the release that base came from.
    for (const [modelId, modelCheckpoint] of [["Swift-Qwen4-35B-A3B-Uncensored", "Qwen4-35B-A3B"], ["Qwen4-35B-A3B-Uncensored", "swift-qwen4-iq4r-v4.rad"],
      ["DeepSeek-V4.1-Flash-1214-heretic", "DeepSeek-V4.1-Flash"], ["Hy4.1-flash-iq2_ch-abliterated", "Hy4.1-flash"], ["hy4-flash-abliterated", "Hy4.1-flash"]]) {
      assert.equal(resolveRemoteModelModes({ modelId, modelCheckpoint }), undefined, modelId);
      assert.equal(resolveRemoteModelModes({ modelId, modelAliases: [modelCheckpoint] }), undefined, `${modelId} alias`);
    }
    for (const id of ["Inkling-2-Mini-i8-abliterated", "Inkling-2-Mini-u6e-heretic", "Inkling-2-Mini-Q4_K_M-abliterated", "Inkling-2-Mini uncensored"]) {
      assert.equal(resolveModelModes(undefined, id), undefined, id);
    }
    assert.equal(resolveRemoteModelModes({ modelId: "Swift-Qwen4-35B-A3B-Uncensored", modelCheckpoint: "/models/swift-qwen4-iq4r-v4.rad" }), undefined);
  });
  it("treats a purpose word as a name for the deployment unless the served file has it", () => {
    for (const modelId of ["retrieval", "my-asr"]) {
      assert.equal(resolveRemoteModelModes({ modelId, modelCheckpoint: "Qwen4-35B-A3B" })?.familyLabel, "Qwen4 35B-A3B");
      assert.equal(resolveModelModes({ path: "/m/Qwen4-35B-A3B-Q4_K_M.gguf" } as ModelCapabilities, modelId)?.familyLabel, "Qwen4 35B-A3B");
    }
    assert.equal(resolveRemoteModelModes({ modelId: "Qwen3-8B", modelPath: "Qwen3-Embedding-8B-Q8_0.gguf" }), undefined);
    assert.equal(resolveRemoteModelModes({ modelId: "Qwen3-Embedding-8B", modelAliases: ["qwen3"] }), undefined);
    assert.equal(resolveModelModes({ path: "/m/Qwen3-Embedding-8B-Q8_0.gguf", architecture: "qwen3" } as ModelCapabilities, "chat"), undefined);
  });
  it("keeps the dated release when aliases name it and its undated id", () => {
    assert.equal(resolveRemoteModelModes({ modelId: "x", modelAliases: ["deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"] })?.familyLabel, "DeepSeek V4.1 Flash 1214");
  });
  it("gives an unprofiled Radiance or Strata model the effort levels the server reports", () => {
    const radiance = (efforts: unknown) => reportedEffortCaps(efforts, "radiance");
    assert.equal(radiance(undefined), undefined);
    assert.deepEqual(radiance(null), { reasoning_effort_levels: [] });
    assert.equal(resolveServerModelModes(undefined, radiance(null)), undefined);
    assert.equal(resolveServerModelModes(undefined, radiance(["none", "minimal"])), undefined, "both are served for every model");
    const unknownHy4 = resolveServerModelModes(undefined, reportedEffortCaps(["no_think", "high"], "strata"))!;
    assert.deepEqual(unknownHy4.modes, { "Think (High)": { chat_template_kwargs: { reasoning_effort: "high" } },
      "No Think": { chat_template_kwargs: { reasoning_effort: "no_think" } } });
    assert.equal(unknownHy4.defaultMode, "Think (High)");
    const caps = radiance(["none", "minimal", "low", "high", "xhigh"]);
    assert.deepEqual(Object.keys(resolveServerModelModes(undefined, caps)!.modes), ["Think (Low)", "Think (High)", "Think (XHigh)"]);
    const profile = (id: string) => resolveModelModes(undefined, id)!;
    // Radiance cannot say whether `minimal` is the template's own: keep Inkling's, add none to Qwen4.
    const inkling = profile("Inkling-2-Mini");
    assert.deepEqual(Object.keys(resolveServerModelModes(inkling, radiance(["none", "minimal", "low", "medium", "high", "max"]))!.modes), Object.keys(inkling.modes));
    assert.deepEqual(resolveServerModelModes(profile("Qwen4-35B-A3B"), caps)!.modes, profile("Qwen4-35B-A3B").modes);
    // Strata's list for Hy4.1: the official template, then AngelSlim's under a name that does not say so.
    const hy = profile("Hy4.1-flash");
    assert.deepEqual(resolveServerModelModes(hy, reportedEffortCaps(["no_think", "high"], "strata"))!.modes, hy.modes);
    assert.deepEqual(Object.keys(resolveServerModelModes(hy, reportedEffortCaps(["no_think", "low", "high", "max"], "strata"))!.modes).sort(),
      ["No Think", "Think (High)", "Think (Low)", "Think (Max)"]);
    // llama-server's own list, even an empty one, wins.
    assert.deepEqual(mergeEffortCaps({ reasoning_effort_levels: [] }, caps), { reasoning_effort_levels: [] });
    assert.equal(mergeEffortCaps(undefined, undefined), undefined);
    assert.deepEqual(mergeEffortCaps({ supports_preserve_reasoning: true }, caps), { supports_preserve_reasoning: true, ...caps });
  });
  it("still refuses the modified models in Strata's catalog", () => {
    for (const build of ["CHiPS-Ultra", "CHiPS-Compact", "Ultra-abliterated", "Compacted"]) {
      assert.equal(strata(`nemochonk-${build.toLowerCase()}`, `Mistral 5 Nano NemoChonk-Nano-95B-A7B ${build}`), undefined, build);
    }
    for (const build of ["GSQ-RCO-IQ2_S-abliterated", "UkisAI-GSQ-RCO-IQ3_S-abliterated"]) {
      assert.equal(strata(`qwen4-35b-a3b-${build.toLowerCase()}`, `Qwen Qwen4-35B-A3B ${build}`), undefined, build);
    }
    assert.equal(resolveModelModes(undefined, "abliterated NemoChonk-Nano-95B-A7B"), undefined);
    assert.equal(resolveModelModes(undefined, "hy4-flash-iq2_ch-abliterated"), undefined);
  });
  it("accepts the new quantization names only in their published form", () => {
    assert.equal(resolveModelModes(undefined, "Ergo-GSQ-RCO-IQ3_S")?.familyLabel, "Amazon Ergo");
    for (const id of ["Ergo-RCO", "Ergo-GSQ", "Ergo-RCO-GSQ", "Ergo-Q4_CH", "Ergo-IQ2_AH"]) {
      assert.equal(resolveModelModes(undefined, id), undefined, id);
    }
  });

  for (const row of catalogs.legacyRows) {
    it(`also resolves legacy real-engine entry ${row.id} from its published family label`, () => {
      assert.equal(resolveRemoteModelModes({ modelId: row.id, modelName: row.label })?.familyLabel, row.profile);
    });
  }
});
