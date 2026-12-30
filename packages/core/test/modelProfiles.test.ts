import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { denseCaps } from "./helpers";
import { adaptRequestToServer, explainModelModes, explainRemoteModelModes, resolveServerModelModes, applyModeToRequestBody, buildModeConfigurationSchema, quickestModeName, resolveModeParams, resolveModelModes, resolveLocalModelModes, resolveRemoteModelModes } from "../src/modelModes";

describe("reasoning discovery from server templates", () => {
  it("discovers only valid effort values without changing free sampling", () => {
    const set = resolveServerModelModes(undefined, { reasoning_effort_levels: ["low", "xhigh", "low", "invalid", 42] });
    assert.ok(set);
    assert.equal(set.defaultMode, "Think (XHigh)");
    assert.deepEqual(Object.keys(set.modes), ["Think (Low)", "Think (XHigh)"]);
    assert.deepEqual(resolveModeParams(set, { reasoningEffort: "low" }).params, { chat_template_kwargs: { reasoning_effort: "low" } });
    assert.equal(resolveServerModelModes(undefined, { reasoning_effort_levels: [] }), undefined);
    assert.equal(resolveServerModelModes(undefined, { reasoning_effort_levels: "high" }), undefined);
  });
  it("retains sampling, filters mismatched efforts, and preserves a template-default alias", () => {
    const qwen = resolveServerModelModes(resolveModelModes(undefined, "Qwen3.8-27B"), { reasoning_effort_levels: ["low", "xhigh"] })!;
    assert.equal(qwen.modes["Think (Medium)"], undefined);
    assert.equal(qwen.modes["Think (Low)"].top_k, 20);
    assert.equal(qwen.modes["No Think"].chat_template_kwargs?.enable_thinking, false);
    const glm = resolveServerModelModes(resolveModelModes(undefined, "GLM-5.3-Flash"), { reasoning_effort_levels: ["low", "high"] })!;
    assert.equal(glm.defaultMode, "Think (Max)");
    assert.deepEqual(glm.modes[glm.defaultMode].chat_template_kwargs, { clear_thinking: true, reasoning_effort: "max" });
    const gemma = resolveModelModes(undefined, "gemma-4-12B-it");
    assert.equal(resolveServerModelModes(gemma, { reasoning_effort_levels: [] }), gemma);
    const fallback = resolveModelModes(denseCaps({ architecture: "qwen35", name: "Renamed", path: "/models/opaque.gguf" }));
    const discovered = resolveServerModelModes(fallback, { reasoning_effort_levels: ["low", "medium", "xhigh"] })!;
    assert.ok(discovered.modes["Think (Low)"]);
    assert.equal(discovered.modes["Think (Coding)"], undefined);
    assert.equal(discovered.modes["Think (Low)"].temperature, fallback?.modes[fallback.defaultMode].temperature);
  });
});

// Contract expectations taken from the author recipes linked in docs/model-profiles.md.
const cases: Array<[string, string, string, string[]]> = [
  ["thinkingmachines/Inkling-2-Mini", "Inkling 2 Mini", "Think (High)",
    ["Think (Max)", "Think (High)", "Think (Medium)", "Think (Low)", "Think (Minimal)"]],
  ["GrootTeam/Groot-19B-A3B-261023", "Groot 19B-A3B", "Think (General)", ["Think (General)", "Think (Coding)", "No Think"]],
  ["bartowski/GrootTeam_Groot-19B-A3B-261023-IQ2_S.gguf", "Groot 19B-A3B", "Think (General)", ["Think (General)", "Think (Coding)", "No Think"]],
  ["Groot-65B-A6B-261023-Q4_K_M-00001-of-00004.gguf", "Groot 65B-A6B", "Think (XHigh)", ["Think (XHigh)", "Think (Medium)", "Think (Low)", "No Think"]],
  ["GrootTeam/Groot-238B-A18B-261023", "Groot 238B-A18B", "Think (Max)", ["Think (Max)", "Think (High)", "Think (Low)"]],
  ["Groot-280B-A16B-261023-UD-Q4_K_XL-00001-of-00009.gguf", "Groot 280B-A16B", "Think (High)", ["Think (Max)", "Think (High)", "Think (Low)", "No Think"]],
  ["Nanbeige/Nanbeige4.3-33B", "Nanbeige4.3 33B", "Think (Agent)", ["Think (Agent)", "Think (Chat)", "No Think"]],
  ["bartowski/Nanbeige_Nanbeige4.3-33B-GGUF", "Nanbeige4.3 33B", "Think (Agent)", ["Think (Agent)", "Think (Chat)", "No Think"]],
  ["Nanbeige4.3-33B-Q4_K_M.gguf", "Nanbeige4.3 33B", "Think (Agent)", ["Think (Agent)", "Think (Chat)", "No Think"]],
  ["Nanbeige/Nanbeige4.3-3B", "Nanbeige4.3 3B", "Think (Agent)", ["Think (Agent)", "Think (Chat)", "No Think"]],
  ["swiss-ai/Apertus-v1.5-8B", "Apertus v1.5", "No Think", ["Think", "No Think"]],
  ["swiss-ai/Apertus-v1.5-70B", "Apertus v1.5", "No Think", ["Think", "No Think"]],
  ["Nanbeige/Nanbeige4.3-3B-GGUF", "Nanbeige4.3 3B", "Think (Agent)", ["Think (Agent)", "Think (Chat)", "No Think"]],
  ["Nanbeige4.3-3B-Q6_K.gguf", "Nanbeige4.3 3B", "Think (Agent)", ["Think (Agent)", "Think (Chat)", "No Think"]],
  ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5 0.5B Instruct", "No Think", ["No Think"]],
  ["Qwen/Qwen2.5-3B-Instruct", "Qwen2.5 3B Instruct", "No Think", ["No Think"]],
  ["Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen2.5 Coder 0.5B", "No Think", ["No Think"]],
  ["qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", "Qwen2.5 Coder 1.5B", "No Think", ["No Think"]],
  ["Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf", "Tiel-Coder 35B-A3B", "Think", ["Think", "No Think"]],
  ["MiniCPM5-2B-GGUF", "MiniCPM5 2B", "Think", ["Think", "No Think"]],
  ["MiniCPM5 2.6B", "MiniCPM5 2B", "Think", ["Think", "No Think"]],
  ["HuggingFaceTB/SmolLM3-3B", "SmolLM3 3B", "Think", ["Think", "No Think"]],
  ["SmolLM3-3B-Q4_K_M.gguf", "SmolLM3 3B", "Think", ["Think", "No Think"]],
  ["SmolLM3-Q4_K_M.gguf", "SmolLM3 3B", "Think", ["Think", "No Think"]],
  ["microsoft/FrogNano-4B-2609", "FrogNano 4B 2609", "Think", ["Think", "No Think"]],
  ["Mellum2.1-12B-A2.5B-Thinking-GGUF", "Mellum 2.1 Thinking", "Think", ["Think"]],
  ["MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf", "MiMo V2.6 Distill Qwen 9B", "Think", ["Think"]],
  ["Underdog-Saluki-27B-1.0-IQ2-mix.gguf", "Underdog Saluki 27B", "Think", ["Think", "No Think"]],
  ["RecursiveSI/flint-int4-gguf", "Flint", "Think", ["Think"]],
  ["Sage-A1.5-Q4_K_M.gguf", "Sage A1.5", "Think", ["Think"]],
  ["GLM-5.3-Q4_K_M.gguf", "GLM-5.3", "Think (Max)", ["Think (Max)", "Think (High)", "Think (Low)"]],
  ["DeepSeek-V4.1-Flash-Q4_K_M.gguf", "DeepSeek V4.1 Flash", "Think (High)", ["Think (Max)", "Think (High)", "Think (Low)", "No Think"]],
  ["DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF", "DeepSeek V4.1 Flash 1017", "Think (High)", ["Think (Max)", "Think (High)", "Think (Low)", "No Think"]],
  ["XHToken/Spark-X2.5-1.7B-GGUF", "Spark X2.5", "Think", ["Think", "No Think"]],
  ["Spark-X2.5-4B-Q4_K_M.gguf", "Spark X2.5", "Think", ["Think", "No Think"]],
  ["Spark-X2.6-4B-Q4_K_M.gguf", "Spark X2.6", "Think (High)", ["Think (High)", "Think (Low)", "No Think"]],
  ["XHToken/Spark-X2.6-1.7B-GGUF", "Spark X2.6", "Think (High)", ["Think (High)", "Think (Low)", "No Think"]],
  ["openai/gpt-oss-20b", "GPT-OSS", "Think (Medium)", ["Think (High)", "Think (Medium)", "Think (Low)"]],
  ["gpt-oss-120b-MXFP4.gguf", "GPT-OSS", "Think (Medium)", ["Think (High)", "Think (Medium)", "Think (Low)"]],
  ["GLM-5.3-Flash-Q4_K_M.gguf", "GLM-5.3-Flash", "Think (Max)", ["Think (Max)", "Think (High)", "Think (Low)"]],
  ["Ornith-1.5-9B-Q4_K_M.gguf", "Ornith 1.5 (Qwen)", "Think (Coding)", ["Think (General)", "Think (Coding)", "No Think"]],
  ["Ornith-1.5-35B-A3B", "Ornith 1.5 (Qwen)", "Think (Coding)", ["Think (General)", "Think (Coding)", "No Think"]],
  ["Ornith-1.5-122B-GGUF", "Ornith 1.5 (Qwen)", "Think (Coding)", ["Think (General)", "Think (Coding)", "No Think"]],
  ["NVIDIA-Nemotron-3-Nano-4B-BF16", "Nemotron 3 Nano 4B", "Think (Coding)", ["Think (General)", "Think (Coding)", "No Think"]],
  ["Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf", "Nemotron 3 Nano 30B", "Think (Coding)", ["Think (General)", "Think (Coding)", "No Think"]],
  ["NVIDIA-Nemotron-3.5-Bolt-E4B-4GB", "Nemotron 3.5 Bolt E4B", "Think", ["Think", "No Think"]],
  ["LiquidAI/LFM2.5-230M-GGUF", "LFM2.5 Instruct", "No Think", ["No Think"]],
  ["LiquidAI/LFM2-350M-GGUF", "LFM2", "No Think", ["No Think"]],
  ["LFM2-700M-Q4_K_M.gguf", "LFM2", "No Think", ["No Think"]],
  ["LFM2-1.2B-Q4_K_M.gguf", "LFM2", "No Think", ["No Think"]],
  ["LFM2-2.6B-Q4_K_M.gguf", "LFM2", "No Think", ["No Think"]],
  ["LFM2.5-1.2B-Instruct-Q4_0.gguf", "LFM2.5 Instruct", "No Think", ["No Think"]],
  ["LFM2.5-2.6B-Q4_0.gguf", "LFM2.5 2.6B", "Think", ["Think"]],
  ["LFM2.5-24B-A2B-GGUF", "LFM2.5 24B-A2B", "Think", ["Think"]],
  ["LiquidAI/LFM3-1.7B", "LFM3 1.7B", "Think (General)", ["Think (General)", "Think (Math / STEM)", "No Think"]],
  ["LiquidAI/LFM3-VL-2B", "LFM3 VL 2B", "Think", ["Think", "No Think"]],
  ["LiquidAI/LFM3-Audio-2B", "LFM3 Audio 2B", "Default", ["Default"]],
  ["LFM3-Audio-2B-Q4_K_M.gguf", "LFM3 Audio 2B", "Default", ["Default"]],
  ["LFM3-VL-2B-Q4_K_M.gguf", "LFM3 VL 2B", "Think", ["Think", "No Think"]],
  ["LiquidAI/LFM3-Omni-2B", "LFM3 Omni 2B", "No Think", ["No Think"]],
  ["LFM3-Omni-2B-Q4_K_M.gguf", "LFM3 Omni 2B", "No Think", ["No Think"]],
  ["LFM3-1.7B-QAD-Q4_0.gguf", "LFM3 1.7B", "Think (General)", ["Think (General)", "Think (Math / STEM)", "No Think"]],
  ["LiquidAI/LFM3-1.7B-NVFP4", "LFM3 1.7B", "Think (General)", ["Think (General)", "Think (Math / STEM)", "No Think"]],
  ["LiquidAI/LFM3-1.7B-MLX-4bit", "LFM3 1.7B", "Think (General)", ["Think (General)", "Think (Math / STEM)", "No Think"]],
  ["Ternary-Bonsai-2-27B-PQ2_0.gguf", "Ternary Bonsai 2 27B", "Think (XHigh)", ["Think (XHigh)", "Think (Medium)", "No Think"]],
  ["Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", "Qwen3-Coder Instruct", "No Think", ["No Think"]],
  ["Qwen3-Coder-480B-A35B-Instruct", "Qwen3-Coder Instruct", "No Think", ["No Think"]],
  ["Qwen3-Coder-Next-Q4_K_M.gguf", "Qwen3-Coder-Next", "No Think", ["No Think"]],
  ["Qwen3-4B-Instruct-2507", "Qwen3 Instruct 2507", "No Think", ["No Think"]],
  ["Qwen3-4B-Thinking-2507", "Qwen3 Thinking 2507", "Think", ["Think"]],
  ["Qwen3-8B", "Qwen3", "Think", ["Think", "No Think"]],
  ["empero-ai/Qwen3.8-35B-A3B-Distill-GGUF", "Qwen3.8 Distill 35B-A3B", "Think", ["Think"]],
  ["Qwen3.6-35B-A3B", "Qwen3.5 / 3.6", "Think (Coding)", ["Think (General)", "Think (Coding)", "No Think"]],
  ["Qwen3.8-27B", "Qwen3.8", "Think (XHigh)", ["Think (XHigh)", "Think (Medium)", "Think (Low)", "No Think"]],
  ["gemma-4-12B-it", "Gemma 4", "Think", ["Think", "No Think"]],
  ["Muse-Glimmer-30B", "Glimmer", "Think (High)", ["Think (XHigh)", "Think (High)", "Think (Medium)", "Think (Low)"]],
  ["meta-models/Muse-Glimmer-1.5-30B-GGUF", "Glimmer 1.5", "Think (XHigh)", ["Think (XHigh)", "Think (High)", "Think (Medium)", "Think (Low)"]],
  ["mistralai/NemoChonk-Nano-95B-A7B-Preview", "Mistral 5 Nano Preview", "Think (High)", ["Think (Max)", "Think (High)", "Think (Low)"]],
  ["NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf", "Mistral 5 Nano Preview", "Think (High)", ["Think (Max)", "Think (High)", "Think (Low)"]],
  ["mistralai/NemoChonk-Flash-422B-A24B-Preview", "Mistral 5 Flash Preview", "Think (High)", ["Think (Max)", "Think (High)", "Think (Low)"]],
];

describe("author profile contracts and Copilot effort compatibility", () => {
  for (const [id, family, defaultMode, modes] of cases) {
    it(`advertises only supported modes for ${id} and applies both CLI and saved labels`, () => {
      const set = resolveModelModes(undefined, id);
      assert.ok(set, id);
      assert.equal(set.familyLabel, family);
      assert.equal(set.defaultMode, defaultMode);
      assert.deepEqual(Object.keys(set.modes), modes);
      const schema = buildModeConfigurationSchema(set).properties.reasoningEffort as { enum: string[]; default: string };
      assert.equal(new Set(schema.enum).size, modes.length);
      assert.ok(schema.enum.every(v => ["none", "minimal", "low", "medium", "high", "xhigh", "max"].includes(v)));
      assert.equal(resolveModeParams(set, { reasoningEffort: schema.default }).modeName, defaultMode);
      for (let n = 0; n < modes.length; n++) {
        const selected = resolveModeParams(set, { reasoningEffort: schema.enum[n] });
        assert.equal(selected.modeName, modes[n]);
        assert.deepEqual(resolveModeParams(set, { reasoningEffort: modes[n] }), selected);
        const body: Record<string, unknown> = { temperature: 0, top_p: 0.1, top_k: 1, min_p: 0.9,
          repeat_penalty: 2, presence_penalty: 2, frequency_penalty: 2,
          chat_template_kwargs: { reasoning_effort: "unsupported-stale-value" } };
        applyModeToRequestBody(body, selected.params);
        // A sampling-free profile leaves the request's own sampling untouched.
        assert.equal(body.frequency_penalty, set.samplingFree ? 2 : 0);
        assert.equal(body.top_k, set.samplingFree ? 1 : selected.params.top_k);
        assert.equal(body.reasoning_effort, undefined);
        assert.equal(body.repetition_penalty, undefined);
        assert.notEqual((body.chat_template_kwargs as Record<string, unknown>).reasoning_effort, "unsupported-stale-value");
      }
      assert.equal(resolveModeParams(set, { reasoningEffort: "invalid" }).modeName, defaultMode);
    });
  }
});

function params(id: string, mode?: string) {
  const set = resolveModelModes(undefined, id);
  assert.ok(set);
  return resolveModeParams(set, mode ? { reasoningEffort: mode } : undefined).params;
}

describe("model-specific sampler and reasoning differences", () => {
  it("matches Inkling 2 Mini in both GGUF layouts and on remote connections", () => {
    const root = "/models/Inkling-2-Mini-UD-IQ3_XXS.gguf";
    const mainline = "/models/Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf";
    for (const [path, architecture] of [[root, "inkling2"], [mainline, "inkling2_loop"]]) {
      assert.equal(resolveLocalModelModes(denseCaps({ path, architecture }), undefined, path)?.familyLabel, "Inkling 2 Mini");
    }
    assert.equal(resolveLocalModelModes(denseCaps({ path: "/models/custom.gguf", name: "Inkling 2 Mini" }), undefined)?.familyLabel,
      "Inkling 2 Mini");
    for (const identity of [{ modelId: "unsloth/Inkling-2-Mini-GGUF" }, { modelId: "Inkling-2-Mini:UD-IQ3_XXS" },
      { modelId: "opaque", modelPath: mainline }, { modelId: "opaque", modelAlias: "Inkling 2 Mini" }]) {
      assert.equal(resolveRemoteModelModes(identity)?.familyLabel, "Inkling 2 Mini");
    }
    for (const id of ["Inkling-2-Small", "Inkling-2-Mini-Base", "dspark-Inkling-2-Mini-Q8_0.gguf", "mmproj-Inkling-2-Mini-F16.gguf"]) {
      assert.equal(resolveModelModes(undefined, id), undefined, id);
    }
  });
  it("uses Inkling's sampling and effort in both normal and quick requests", () => {
    const profile = resolveModelModes(undefined, "Inkling-2-Mini")!;
    const discovered = resolveServerModelModes(profile, { reasoning_effort_levels: ["minimal", "low", "medium", "high", "max"] });
    assert.deepEqual(discovered, profile);
    assert.equal(profile.preserveReasoning, true);
    assert.equal(quickestModeName(profile), "Think (Minimal)");
    for (const [selection, effort] of [[undefined, "high"], ["minimal", "minimal"], ["Think (Max)", "max"]]) {
      const { params } = resolveModeParams(profile, { reasoningEffort: selection });
      const body = {};
      applyModeToRequestBody(body, params);
      assert.deepEqual(body, { temperature: 1, top_p: 1, top_k: 0, min_p: 0, repeat_penalty: 1,
        presence_penalty: 0, frequency_penalty: 0, chat_template_kwargs: { reasoning_effort: effort } });
    }
  });

  it("uses Groot-specific sampling and the correct template controls", () => {
    const small = params("Groot-19B-A3B-261023");
    assert.deepEqual([small.temperature, small.top_p, small.top_k, small.presence_penalty], [1, 0.95, 20, 1.5]);
    const coding = params("Groot-19B-A3B-261023", "Think (Coding)");
    assert.deepEqual([coding.temperature, coding.presence_penalty], [0.6, 0]);
    const medium = params("Groot-65B-A6B-261023", "Think (Medium)");
    assert.equal(medium.presence_penalty, 0);
    assert.equal(medium.chat_template_kwargs?.reasoning_effort, "medium");
    const glm = params("Groot-238B-A18B-261023", "Think (Low)");
    assert.deepEqual(glm.chat_template_kwargs, { clear_thinking: true, reasoning_effort: "low" });
    const deepseek = params("Groot-280B-A16B-261023", "Think (Max)");
    assert.deepEqual(deepseek.chat_template_kwargs, { enable_thinking: true, reasoning_effort: 100 });
    assert.equal(deepseek.top_p, 1);
  });
  it("uses distinct LFM3 vision and non-thinking omni recipes", () => {
    assert.deepEqual(params("LFM3-VL-2B", "high").chat_template_kwargs, { enable_thinking: true, preserve_thinking: false });
    assert.deepEqual(params("LFM3-VL-2B", "none").chat_template_kwargs, { enable_thinking: false, preserve_thinking: false });
    const omni = params("LFM3-Omni-2B");
    assert.deepEqual([omni.temperature, omni.top_k, omni.repetition_penalty], [0, 1, 1]);
    assert.deepEqual(omni.chat_template_kwargs, { enable_thinking: false, preserve_thinking: false });
    const audio = params("LFM3-Audio-2B");
    assert.deepEqual([audio.temperature, audio.top_k, audio.repetition_penalty], [0, 1, 1]);
    assert.deepEqual(audio.chat_template_kwargs, { preserve_thinking: false });
    assert.equal(resolveModelModes(undefined, "LFM3-Audio-2B")?.preserveReasoning, true);
  });
  it("applies SmolLM3's published settings and thinking toggle", () => {
    const think = params("SmolLM3-3B", "high"), off = params("SmolLM3-3B", "none");
    assert.deepEqual([think.temperature, think.top_p, think.top_k], [0.6, 0.95, -1]);
    assert.deepEqual(think.chat_template_kwargs, { enable_thinking: true });
    assert.deepEqual(off.chat_template_kwargs, { enable_thinking: false });
    assert.equal(resolveModelModes(undefined, "SmolLM3-3B-128K"), undefined);
  });
  it("uses the published LFM2 sampler only for the verified models", () => {
    for (const id of ["LFM2-350M", "LFM2-700M", "LFM2-1.2B", "LFM2-2.6B"]) {
      const p = params(id);
      assert.deepEqual([p.temperature, p.top_p, p.top_k, p.min_p, p.repetition_penalty], [0.3, 1, -1, 0.15, 1.05]);
    }
    assert.equal(resolveModelModes(undefined, "LFM2-1.2B-Base"), undefined);
    assert.equal(resolveModelModes(undefined, "LFM2-1.2B-Extract"), undefined);
  });
  for (const [id, topK] of [["Nanbeige4.3-33B", -1], ["Nanbeige4.3-3B", 20]] as const) it(`uses ${id}'s agent/chat recipes and binary thinking control`, () => {
    const set = resolveModelModes(undefined, `Nanbeige/${id}`)!;
    assert.equal(set.preserveReasoning, true);
    for (const [effort, temperature, thinking, preserve] of [
      ["high", 1, true, true], ["medium", 0.6, true, false], ["none", 0.6, false, false],
    ] as const) {
      const p = params(id, effort);
      assert.equal(p.temperature, temperature);
      assert.equal(p.top_p, 0.95);
      assert.equal(p.top_k, topK);
      assert.equal(p.min_p, 0);
      assert.equal(p.presence_penalty, 0);
      assert.equal(p.frequency_penalty, 0);
      assert.equal(p.repetition_penalty, 1);
      assert.deepEqual(p.chat_template_kwargs, { enable_thinking: thinking, preserve_thinking: preserve, tool_call_format: "xml" });
      assert.equal("reasoning_effort" in (p.chat_template_kwargs || {}), false, "agent/chat are recipes, not effort levels");
    }
  });
  it("maps DeepSeek's numeric budgets and keeps checkpoint-specific top-p", () => {
    for (const [mode, budget] of [["max", 100], ["high", 75], ["low", 50]] as const) {
      assert.deepEqual(params("DeepSeek-V4.1-Flash-1017", mode).chat_template_kwargs,
        { enable_thinking: true, reasoning_effort: budget });
    }
    assert.equal(params("DeepSeek-V4.1-Flash").top_p, 1);
    assert.equal(params("DeepSeek-V4.1-Flash-1017").top_p, 1);
    assert.deepEqual(params("DeepSeek-V4.1-Flash-1017", "none").chat_template_kwargs, { enable_thinking: false });
    assert.equal(resolveModelModes(undefined, "Flint")?.preserveReasoning, true);
    assert.equal(resolveModelModes(undefined, "DeepSeek-V4.1-Flash-1017")?.preserveReasoning, true);
    assert.equal(params("Underdog-Saluki-27B-1.0", "none").temperature, 0);
    assert.equal(params("Sage-A1.5").presence_penalty, 1.5);
  });
  it("keeps Spark version controls separate despite their shared architecture", () => {
    for (const mode of ["Think (High)", "Think (Low)", "No Think"]) {
      const p = params("Spark-X2.6-4B", mode);
      assert.equal(p.temperature, 1);
      assert.equal(p.top_p, 0.95);
      assert.equal(p.top_k, -1);
      assert.equal(p.min_p, 0);
      assert.equal(p.chat_template_kwargs?.enable_thinking, mode !== "No Think");
    }
    assert.equal(params("Spark-X2.6-4B", "low").chat_template_kwargs?.reasoning_effort, "low");
    assert.equal(params("Spark-X2.6-4B", "medium").chat_template_kwargs?.reasoning_effort, "high");
    assert.equal(params("Spark-X2.5-4B").chat_template_kwargs?.reasoning_effort, undefined);
    assert.equal(resolveModelModes(denseCaps({ architecture: "spark2_5", path: "/m/Spark-X2.6-4B.gguf" }))?.familyLabel, "Spark X2.6");
    for (const mode of ["high", "low", "none"]) {
      assert.deepEqual(params("XHToken/Spark-X2.6-1.7B", mode), params("Spark-X2.6-4B", mode));
    }
    assert.equal(resolveModelModes(undefined, "Spark-X2.6-1.7B")?.preserveReasoning, true);
  });

  it("uses LFM3's general/STEM recipes, binary thinking and current-turn reasoning policy", () => {
    const general = params("LFM3-1.7B", "high");
    const math = params("LFM3-1.7B", "medium");
    const off = params("LFM3-1.7B", "none");
    assert.deepEqual([general.temperature, general.top_p, general.top_k, general.repetition_penalty], [0.1, 1, 50, 1.1]);
    assert.deepEqual([math.temperature, math.top_p, math.top_k, math.repetition_penalty], [1, 0.95, 20, 1.1]);
    assert.deepEqual(off, { ...general, chat_template_kwargs: { enable_thinking: false, preserve_thinking: false } });
    assert.equal(resolveModelModes(undefined, "LFM3-1.7B")?.preserveReasoning, true);
    for (const p of [general, math, off]) {
      assert.equal(p.min_p, 0);
      assert.equal(p.presence_penalty, 0);
      assert.equal(p.frequency_penalty, 0);
      assert.equal(p.chat_template_kwargs?.preserve_thinking, false);
      assert.equal("reasoning_effort" in (p.chat_template_kwargs || {}), false);
    }
    assert.equal(resolveModelModes(denseCaps({ architecture: "lfm3", name: "LFM3 1.7B", path: "/m/renamed.gguf" }))?.familyLabel, "LFM3 1.7B");
  });

  it("retains MiniCPM5 reasoning separately across tool turns", () => {
    assert.equal(resolveModelModes(undefined, "MiniCPM5-2B")?.preserveReasoning, true);
  });

  it("uses the actual GPT-OSS and GLM effort vocabularies", () => {
    assert.deepEqual(params("gpt-oss-20b", "low").chat_template_kwargs, { reasoning_effort: "low" });
    assert.deepEqual(params("GLM-5.3-Flash", "max").chat_template_kwargs, { reasoning_effort: "max", clear_thinking: true });
    assert.equal(params("gpt-oss-20b", "none").chat_template_kwargs?.reasoning_effort, "medium");
  });

  it("uses the 3B Instruct author's recipe without changing the 0.5B starter", () => {
    const p = params("Qwen2.5-3B-Instruct");
    assert.deepEqual([p.temperature, p.top_p, p.top_k, p.repetition_penalty], [0.7, 0.8, 20, 1.05]);
    assert.equal(params("Qwen2.5-0.5B-Instruct").repetition_penalty, 1.1);
    assert.equal(resolveModelModes(undefined, "Qwen2.5-Coder-3B-Instruct"), undefined);
    assert.equal(resolveModelModes(undefined, "Qwen2.5-3B-Base"), undefined);
    assert.equal(params("Qwen2.5-Coder-0.5B-Instruct").repetition_penalty, 1.05);
    assert.equal(params("Qwen2.5-Coder-1.5B-Instruct").repetition_penalty, 1.1);
  });

  it("separates original Qwen3, later Qwen recipes, and Coder recipes", () => {
    assert.equal(params("Qwen3-8B").temperature, 0.6);
    assert.equal(params("Qwen3-8B", "none").presence_penalty, 0);
    assert.equal(params("Qwen3.5-9B", "high").presence_penalty, 1.5);
    assert.equal(params("Qwen3.6-35B-A3B", "medium").presence_penalty, 0);
    assert.equal(params("Qwen3-Coder-30B-A3B-Instruct").repetition_penalty, 1.05);
    assert.equal(params("Qwen3-Coder-Next").temperature, 1);
    assert.equal(params("Qwen3-Coder-Next").top_k, 40);
    assert.equal(params("Qwen3.8-35B-A3B-Distill").temperature, 0.6);
    assert.equal(params("Qwen3.8-35B-A3B-Distill").chat_template_kwargs?.reasoning_effort, undefined);
  });

  it("does not give every Nemotron or Liquid checkpoint the same sampler", () => {
    assert.equal(params("Nemotron-3-Nano-4B", "high").top_p, 0.95);
    assert.equal(params("Nemotron-3-Nano-30B-A3B", "high").top_p, 1);
    assert.equal(params("Nemotron-3.5-Bolt-E4B").top_k, 64);
    assert.equal(params("LFM2.5-2.6B").repetition_penalty, 1.1);
    assert.equal(params("LFM2.5-24B-A2B").repetition_penalty, 1.05);
    assert.equal(params("LFM2.5-1.2B-Instruct").temperature, 0.1);
  });

  it("gives Bonsai its own min-p and omits the unsupported Low mode", () => {
    assert.equal(params("Ternary-Bonsai-2-27B").min_p, 0.05);
    assert.equal(params("Ternary-Bonsai-2-27B", "none").min_p, 0);
    assert.equal(params("Ternary-Bonsai-2-27B", "low").chat_template_kwargs?.reasoning_effort, "xhigh");
  });
});

describe("profile identity boundaries", () => {
  it("keeps local pending selections separate from loaded model recipes", () => {
    const pending = denseCaps({ path: "/m/Spark-X2.6-1.7B.gguf", name: "Dense F32", architecture: "spark2_5" });
    assert.equal(resolveLocalModelModes(pending, "/m/LFM3-1.7B.gguf", "/m/LFM3-1.7B.gguf")?.familyLabel, "LFM3 1.7B");
    assert.equal(resolveLocalModelModes(pending, "opaque", "/m/unknown.gguf"), undefined);
    assert.equal(resolveLocalModelModes(pending, "LFM3-1.7B", "/m/LFM3-1.7B-Base.gguf"), undefined);
    assert.equal(resolveLocalModelModes(pending, pending.path)?.familyLabel, "Spark X2.6");
  });
  for (const [id, family] of cases) {
    const file = `publisher_${id.split("/").pop()}-Q4_K_M.gguf`;
    it(`recognizes publisher-prefixed ${id} across local and remote identities`, () => {
      assert.equal(resolveModelModes(undefined, file)?.familyLabel, family);
      for (const identity of [{ modelId: file }, { modelId: "opaque", modelPath: `C:\\models\\${file}` },
        { modelId: "opaque", modelAlias: file }, { modelId: "opaque", modelName: file }]) {
        assert.equal(resolveRemoteModelModes(identity)?.familyLabel, family);
      }
      assert.equal(resolveModelModes(undefined, file.replace(".gguf", "-draft.gguf")), undefined);
    });
  }
  it("preserves numeric underscores and rejects canonical draft/Base identities before request aliases", () => {
    assert.equal(resolveModelModes(undefined, "publisher_Qwen3_8-27B-Q4_K_M.gguf")?.familyLabel, "Qwen3.8");
    assert.equal(resolveModelModes(undefined, "publisher_Spark-X2_6-4B-Q4_K_M.gguf")?.familyLabel, "Spark X2.6");
    assert.equal(resolveModelModes(undefined, "publisher_Qwen3-8B-Q4_K_M.gguf")?.familyLabel, "Qwen3");
    for (const name of ["Qwen3.8-27B-Base", "draft-Qwen3.8-27B", "mmproj-Qwen3.8-27B"]) {
      assert.equal(resolveRemoteModelModes({ modelAlias: name, modelId: "Qwen3.8-27B" }), undefined);
      assert.equal(resolveRemoteModelModes({ modelAlias: "Qwen3.8-27B", modelPath: `/models/${name}.gguf`, modelId: "opaque" }), undefined);
    }
    assert.equal(resolveModelModes(denseCaps({ path: "/m/renamed.gguf", name: "MiniCPM5 2.6B" }))?.familyLabel, "MiniCPM5 2B");
    assert.equal(params("FrogNano-4B-2609").temperature, 0.6);
    assert.equal(params("FrogNano-4B-2609").repetition_penalty, 1);
    assert.deepEqual(params("FrogNano-4B-2609", "none").chat_template_kwargs, { enable_thinking: false });
    assert.equal(resolveModelModes(denseCaps({ architecture: "qwen35", path: "/m/FrogNano-4B-2610.gguf" })), undefined);
  });
  it("keeps main models with embedded MTP heads distinct from prediction sidecars", () => {
    assert.equal(resolveModelModes(undefined, "Qwen3.8-27B-iMatrix-NVFP4-MTP-GGUF")?.familyLabel, "Qwen3.8");
    assert.equal(resolveModelModes(undefined, "Qwen3.8-27B-MTP-Q4_K_M.gguf")?.familyLabel, "Qwen3.8");
    assert.equal(resolveModelModes(undefined, "Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF")?.familyLabel, "Qwen3.8");
  });
  it("keeps reasoning controls for the published full Swift GSQ-RCO MTP packages", () => {
    for (const quant of ["IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"]) {
      const filename = `Swift-1.5-Qwen3.8-27B-GSQ-RCO-${quant}-mtp.gguf`;
      for (const identity of [filename, `ukisai_${filename}`]) {
        const local = resolveLocalModelModes(denseCaps({ name: "Swift", architecture: "qwen35", path: `/models/${identity}` }), identity);
        const remote = resolveRemoteModelModes({ modelId: "opaque", modelName: "Swift", modelPath: `C:\\models\\${identity}` });
        for (const set of [local, remote]) {
          assert.equal(set?.familyLabel, "Qwen3.8");
          const effort = buildModeConfigurationSchema(set!).properties.reasoningEffort as { enum: string[] };
          assert.deepEqual(effort.enum, ["xhigh", "medium", "low", "none"]);
        }
        assert.equal(resolveRemoteModelModes({ modelId: identity })?.familyLabel, "Qwen3.8");
        for (const prefix of ["mtp-", "mmproj-", "draft-", "dflash2-"]) {
          assert.equal(resolveModelModes(undefined, prefix + identity), undefined);
        }
      }
    }
    assert.equal(resolveModelModes(undefined, "Swift-1.5-Qwen3.8-27B-Unverified-mtp.gguf"), undefined);
    assert.equal(resolveModelModes(undefined, "Swift-2.0-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"), undefined);
  });
  it("matches quant-tagged Nanbeige4.3 ids strictly and the official 3B GGUF's general.name", () => {
    for (const [id, family] of [["Nanbeige/Nanbeige4.3-3B-GGUF:Q4_K_M", "Nanbeige4.3 3B"],
      ["Nanbeige/Nanbeige4.3-33B-GGUF:Q4_K_M", "Nanbeige4.3 33B"]] as const) {
      assert.equal(resolveModelModes(undefined, id)?.familyLabel, family);
      for (const identity of [{ modelId: id }, { modelId: "opaque", modelAlias: id }, { modelId: id, modelPath: "/cache/blob.gguf" }]) {
        assert.equal(resolveRemoteModelModes(identity)?.familyLabel, family, JSON.stringify(identity));
      }
    }
    for (const id of ["Nanbeige4.3-3B-Q4_K_M-SFT.gguf", "Nanbeige4.3-33B-Q4_K_M-SFT.gguf", "Nanbeige/Nanbeige4.3-3B-GGUF:Q4_K_M-SFT"]) {
      assert.equal(resolveModelModes(undefined, id), undefined, id);
    }
    const official = { ...denseCaps(), architecture: "nanbeige", path: "/models/blob.gguf", name: "Nanbeige4.3 3B AA" };
    assert.equal(resolveLocalModelModes(official, official.path)?.familyLabel, "Nanbeige4.3 3B");
    assert.equal(resolveLocalModelModes({ ...official, name: "Nanbeige4.3 3B AB" }, official.path), undefined);
    // A file name that names another checkpoint still wins over the metadata alias.
    assert.equal(resolveLocalModelModes({ ...official, path: "/models/Nanbeige4.3-3B-SFT-Q4_K_M.gguf" },
      "/models/Nanbeige4.3-3B-SFT-Q4_K_M.gguf"), undefined);
  });
  it("recognizes the published Apertus v1.5 text-only GGUFs", () => {
    for (const id of ["apertus-v1.5-8b-text-q4_k_m.gguf", "Colby/apertus-v1.5-8b-text-Q4_K_M-GGUF",
      "katya228/Apertus-v1.5-70B-text-GGUF:Q4_K_M", "Apertus-v1.5-8B-Text-Q8_0.gguf"]) {
      assert.equal(resolveModelModes(undefined, id)?.familyLabel, "Apertus v1.5", id);
    }
    assert.equal(resolveRemoteModelModes({ modelId: "katya228/Apertus-v1.5-70B-text-GGUF:Q4_K_M",
      modelPath: "/cache/apertus-70b-Q4_K_M.gguf" })?.familyLabel, "Apertus v1.5");
    const text8b = { ...denseCaps(), architecture: "apertus", path: "/models/blob.gguf", name: "Apertus v1.5 8b Text" };
    assert.equal(resolveLocalModelModes(text8b, text8b.path)?.familyLabel, "Apertus v1.5");
    // The 70B file and general.name carry no version, so only its served id identifies it.
    const text70b = { ...denseCaps(), architecture: "apertus", path: "/models/apertus-70b-Q4_K_M.gguf", name: "Apertus 70B Text" };
    assert.equal(resolveLocalModelModes(text70b, text70b.path), undefined);
    for (const id of ["Apertus-v1.5-8B-text-SFT", "apertus-v1.5-8b-text-dpo-q4_k_m.gguf", "Apertus-v1.5-8B-Textual"]) {
      assert.equal(resolveModelModes(undefined, id), undefined, id);
    }
  });
  it("switches Apertus v1.5 thinking without touching sampling", () => {
    const set = resolveModelModes(undefined, "swiss-ai/Apertus-v1.5-8B")!;
    assert.equal(set.samplingFree, true);
    assert.deepEqual(set.modes, {
      Think: { chat_template_kwargs: { enable_thinking: true } },
      "No Think": { chat_template_kwargs: { enable_thinking: false } },
    });
    const body: Record<string, unknown> = { temperature: 0.3, top_p: 0.8, top_k: 7, min_p: 0.02, repeat_penalty: 1.1 };
    applyModeToRequestBody(body, set.modes.Think);
    assert.deepEqual(body, { temperature: 0.3, top_p: 0.8, top_k: 7, min_p: 0.02, repeat_penalty: 1.1,
      chat_template_kwargs: { enable_thinking: true } });
    for (const file of ["swiss-ai_Apertus-v1.5-8B-Q4_K_M.gguf", "Apertus-v1.5-70B-UD-Q4_K_XL-00001-of-00002.gguf",
      "Apertus-v1.5-8B-GGUF", "apertus-1.5-70b-q8_0.gguf"]) {
      assert.equal(resolveModelModes(undefined, file)?.familyLabel, "Apertus v1.5", file);
    }
    // The older Apertus releases keep their own pinned recipe.
    assert.equal(resolveModelModes(undefined, "swiss-ai/Apertus-8B-Instruct-2509")?.familyLabel, "Apertus Instruct");
    assert.equal(resolveRemoteModelModes({ modelId: "private-id", modelAlias: "swiss-ai/Apertus-v1.5-70B" })?.familyLabel,
      "Apertus v1.5");
  });
  for (const id of ["Spark-X2.7-4B", "LFM2.5-7B", "Ornith-1.5-31B", "Ornith-2.0-9B", "GLM-4.8-Flash",
    "LFM3-1.7B-Base", "LFM3-1.7B-Unverified", "LFM3-7B", "LFM3-VL-2B-Base", "LFM3-Audio-2B-Base", "LFM3-Omni-2B-Base",
    "Nanbeige4.3-33B-Base-Q4_K_M.gguf", "Nanbeige4.1-3B", "Nanbeige4.3-3B-Base", "Nanbeige4.3-3B0", "Nanbeige4.3-3B-Dflash2", "Nanbeige4.4-3B", "Nanbeige4.4-33B",
    "Apertus-v1.5-8B-base", "Apertus-v1.5-70B-SFT", "Apertus-v1.5-8B-DPO", "Apertus-v1.5-8B-RL", "Apertus-v1.5-80B", "Apertus-v1.6-8B",
    "Nanbeige4.3-33B0", "Nanbeige4.3-33B-Unverified", "mtp-Nanbeige4.3-33B.gguf", "Nanbeige4.3-33B-DSpark.gguf",
    "MiniCPM5-2B-DSpark-GGUF", "Mellum2.1-12B-A2.5B-Base", "DeepSeek-V4.1-Flash-1018", "GLM-5.5", "GLM-5.4-heretic", "MiniMax-M3.1", "Mage-VL",
    "Qwen3-Embedding-8B-Q8_0.gguf", "Qwen3-Reranker-4B", "qwen3-asr-1.7b", "qwen3-forcedaligner-0.6b", "Qwen3-VL-Embedding-2B",
    "gpt-oss-20b-Base", "Spark-X2.6-4B-Base", "mtp-Qwen3.8-27B.gguf", "mmproj-Qwen3.8.gguf",
    "Qwen3.8-Flash-Next-DFlash2", "/models/Qwen3.8/unknown.gguf", "C:\\models\\Qwen3.8\\unknown.gguf"]) {
    it(`does not invent a profile for ${id}`, () => assert.equal(resolveModelModes(undefined, id), undefined));
  }
  it("ignores other-model parent directories and gives named derivatives precedence over architecture", () => {
    assert.equal(resolveModelModes(denseCaps({ architecture: "unknown", path: "/models/Qwen3.8/unknown.gguf" })), undefined);
    assert.equal(resolveModelModes(denseCaps({ architecture: "qwen35", path: "/models/Ternary-Bonsai-2-27B.gguf" }))?.familyLabel, "Ternary Bonsai 2 27B");
    assert.equal(resolveModelModes(denseCaps({ architecture: "gemma4", path: "/models/Nemotron-3.5-Bolt-E4B.gguf" }))?.familyLabel, "Nemotron 3.5 Bolt E4B");
    assert.equal(resolveModelModes(denseCaps({ architecture: "dflash", path: "/models/Qwen3.8-27B.gguf" })), undefined);
    assert.equal(resolveModelModes(denseCaps({ architecture: "gemma4_unified", path: "/models/model.gguf" }))?.familyLabel, "Gemma 4");
    assert.equal(resolveModelModes(denseCaps({ architecture: "qwen3", path: "/models/Qwen3-Coder-Unknown.gguf" })), undefined);
    assert.equal(resolveModelModes(denseCaps({ architecture: "gemma4", path: "/models/Ornith-1.5-31B.gguf" })), undefined);
    assert.equal(resolveModelModes(denseCaps({ architecture: "spark2_5", path: "/models/Spark-X2.7-4B.gguf" })), undefined);
    assert.equal(resolveModelModes(denseCaps({ architecture: "spark2_5", name: "Dense F32", path: "/models/renamed.gguf" })), undefined);
    assert.equal(resolveRemoteModelModes({ modelId: "opaque", modelName: "Dense F32" }), undefined);
    assert.equal(resolveModelModes(denseCaps({ architecture: "lfm3", path: "/models/renamed.gguf" })), undefined);
    assert.equal(resolveModelModes(denseCaps({ architecture: "qwen35", path: "/models/LFM3-Omni-2B.gguf" }))?.familyLabel, "LFM3 Omni 2B");
    assert.equal(resolveModelModes(denseCaps({ architecture: "gemma4", path: "/models/gemma-4-12B-it-Q4_0-MTP.gguf" })), undefined);
    assert.equal(resolveModelModes(denseCaps({ architecture: "gemma4", path: "/models/gemma-4-12B-it-mmproj.gguf" })), undefined);
  });
});

describe("Mistral 5 (NemoChonk) Preview", () => {
  const MODES = ["Think (Max)", "Think (High)", "Think (Low)"];
  it("matches the official ids, published GGUFs, GGUF names and Radiance containers", () => {
    for (const [id, family] of [
      ["NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "Mistral 5 Nano Preview"],
      ["NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf", "Mistral 5 Nano Preview"],
      ["NemoChonk-Nano-95B-A7B-Preview-BF16-MXFP4-00001-of-00002.gguf", "Mistral 5 Nano Preview"],
      ["mistralai.NemoChonk-Nano-95B-A7B-Preview.f16.gguf.Q4_K_M.gguf-00001-of-00005.gguf", "Mistral 5 Nano Preview"],
      ["Serveurperso/NemoChonk-Nano-95B-A7B-Preview-GGUF", "Mistral 5 Nano Preview"],
      ["gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance", "Mistral 5 Nano Preview"],
      ["nemochonk-nano-native.rad", "Mistral 5 Nano Preview"],
      ["mistral-5-nano", "Mistral 5 Nano Preview"],
      ["NemoChonk-Flash-422B-A24B-Preview-Q4_K_M-00001-of-00008.gguf", "Mistral 5 Flash Preview"],
      ["NemoChonk-Flash-422B-A24B-Preview-MXFP4_MOE-00001-of-00007.gguf", "Mistral 5 Flash Preview"],
      ["Mistral 5 Flash Preview", "Mistral 5 Flash Preview"],
    ] as const) {
      assert.equal(resolveModelModes(undefined, id)?.familyLabel, family, id);
    }
    // GGUF general.name as the converters write it, behind an opaque file name.
    for (const name of ["NemoChonk Nano 95B A7B Preview", "Nemochonk Nano", "mistralai.NemoChonk Nano 95B A7B Preview"]) {
      assert.equal(resolveModelModes(denseCaps({ architecture: "nemochonk", name, path: "/m/model.gguf" }))?.familyLabel,
        "Mistral 5 Nano Preview", name);
    }
  });
  it("refuses fine-tunes, sidecars and unknown sizes", () => {
    for (const [id, variantOf] of [
      ["aurel92/NemoChonk-Nano-95B-A7B-Uncensored-Basalt", "Mistral 5 Nano Preview"],
      ["mrfakename/NemoChonk-Nano-95B-A7B-Preview-abliterated", "Mistral 5 Nano Preview"],
      ["AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF", "Mistral 5 Nano Preview"],
      ["Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn", "Mistral 5 Nano Preview"],
      ["NemoChonk-Nano-30B-A3B-Preview", "Mistral 5 Nano Preview"],
      ["nemochonk-flash-uncensored.rad", "Mistral 5 Flash Preview"],
    ] as const) {
      const match = explainModelModes(undefined, id);
      assert.deepEqual([match.via, match.variantOf, match.profile], ["unverified", variantOf, undefined], id);
    }
    // A named fine-tune keeps its own name even on the shared architecture.
    assert.equal(resolveModelModes(denseCaps({ architecture: "nemochonk", path: "/m/NemoChonk-Nano-95B-A7B-Uncensored-Q4_K_M.gguf" })),
      undefined);
    for (const id of ["mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf",
      "NemoChonk-Nano-95B-A7B-Preview-Base", "nemochonk-nanox", "mistral-50-nano"]) {
      assert.equal(resolveModelModes(undefined, id), undefined, id);
    }
  });
  it("falls back to the nemochonk architecture and its bare remote tag", () => {
    // loom-fun's GGUF reports the snapshot directory as its general.name.
    const match = explainModelModes(denseCaps({ architecture: "nemochonk", name: "9cd610c3", path: "/m/opaque.gguf" }));
    assert.deepEqual([match.via, match.profile?.familyLabel], ["architecture", "Mistral 5 Preview"]);
    assert.equal(resolveRemoteModelModes({ modelId: "chat", modelAliases: ["nemochonk"] })?.familyLabel, "Mistral 5 Preview");
    assert.equal(resolveRemoteModelModes({ modelId: "chat", modelAliases: ["nemochonk"],
      modelPath: "/m/NemoChonk-Flash-422B-A24B-Preview-Q4_K_M-00001-of-00008.gguf" })?.familyLabel, "Mistral 5 Flash Preview");
    assert.equal(resolveRemoteModelModes({ modelId: "chat", modelAliases: ["nemochonk"],
      modelName: "NemoChonk-Nano-95B-A7B-Uncensored" }), undefined);
  });
  it("spells the unfiltered top-k as 0 only for Radiance, which refuses -1", () => {
    const params = resolveModeParams(resolveModelModes(undefined, "nemochonk-nano-native.rad")!, undefined).params;
    for (const [servedBy, topK] of [["radiance", 0], ["vllm", -1], ["sglang", -1], [undefined, -1]] as const) {
      const body: Record<string, unknown> = {};
      applyModeToRequestBody(body, params);
      adaptRequestToServer(body, servedBy);
      assert.equal(body.top_k, topK, String(servedBy));
    }
    // A real cutoff is left alone.
    const qwen: Record<string, unknown> = { top_k: 20 };
    adaptRequestToServer(qwen, "radiance");
    assert.equal(qwen.top_k, 20);
  });
  it("sends Mistral efforts to vLLM as a top-level field, without chat_template_kwargs", () => {
    for (const [id, effort] of [["NemoChonk-Nano-95B-A7B-Preview", "high"], ["NemoChonk-Flash-422B-A24B-Preview", "high"],
      ["Mistral-Small-4-119B-2603", "none"], ["Mistral-Large-4-1T-A52B", "high"], ["Leanstral-1.5-119B-A6B", "high"]]) {
      const set = resolveModelModes(undefined, id)!;
      const { params } = resolveModeParams(set, undefined);
      for (const servedBy of ["vllm", "radiance", undefined]) {
        const body: Record<string, unknown> = {};
        applyModeToRequestBody(body, params);
        adaptRequestToServer(body, servedBy, set);
        assert.equal(body.reasoning_effort, servedBy === "vllm" ? effort : undefined, `${id} ${servedBy}`);
        assert.equal("chat_template_kwargs" in body, servedBy !== "vllm", `${id} ${servedBy}`);
      }
      assert.deepEqual(params.chat_template_kwargs, { reasoning_effort: effort }, "the shared profile is not modified");
    }
    // vLLM refuses even an empty object; other families keep their kwargs.
    const empty: Record<string, unknown> = { chat_template_kwargs: {} };
    adaptRequestToServer(empty, "vllm");
    assert.deepEqual(empty, {});
    const other: Record<string, unknown> = { chat_template_kwargs: { reasoning_effort: "high" } };
    adaptRequestToServer(other, "vllm", resolveModelModes(undefined, "GLM-5.3-Flash"));
    assert.deepEqual(other, { chat_template_kwargs: { reasoning_effort: "high" } });
  });
  it("sends the card's sampler and the three efforts the templates accept", () => {
    for (const id of ["NemoChonk-Nano-95B-A7B-Preview", "NemoChonk-Flash-422B-A24B-Preview", "nemochonk"]) {
      const set = id === "nemochonk"
        ? resolveModelModes(denseCaps({ architecture: id, path: "/m/opaque.gguf" }))!
        : resolveModelModes(undefined, id)!;
      assert.deepEqual(Object.keys(set.modes), MODES, id);
      assert.equal(set.defaultMode, "Think (High)");
      assert.equal(set.preserveReasoning, true);
      assert.equal(quickestModeName(set), "Think (Low)");
      for (const [mode, effort] of [["Think (Max)", "max"], ["Think (High)", "high"], ["Think (Low)", "low"]]) {
        const body: Record<string, unknown> = { temperature: 0.2, top_p: 0.5, top_k: 40, min_p: 0.1, repeat_penalty: 1.2 };
        applyModeToRequestBody(body, set.modes[mode]);
        assert.deepEqual(body, { temperature: 1, top_p: 1, top_k: -1, min_p: 0.005, repeat_penalty: 1,
          presence_penalty: 0, frequency_penalty: 0, chat_template_kwargs: { reasoning_effort: effort } }, `${id} ${mode}`);
      }
      // Copilot's `none` has no NemoChonk equivalent: the default applies.
      assert.equal(resolveModeParams(set, { reasoningEffort: "none" }).modeName, "Think (High)");
      // llama.cpp's template probe advertises exactly these levels.
      assert.deepEqual(Object.keys(resolveServerModelModes(set, { reasoning_effort_levels: ["low", "high", "max"] })!.modes).sort(),
        [...MODES].sort());
    }
  });
});

describe("Radiance .rad containers", () => {
  it("matches a served short alias by the container path in /props", () => {
    // Radiance 2.9 with `models: { qwen4-35b: { model: …/qwen4-35b-a3b-iq4r-v4.rad } }`.
    const served = { modelId: "qwen4-35b", modelAlias: "qwen4-35b",
      modelPath: "qwen4-35b-a3b-iq4r-v4.rad" };
    assert.equal(resolveRemoteModelModes(served)?.familyLabel, "Qwen4 35B-A3B");
    assert.equal(resolveLocalModelModes(undefined, "qwen4-35b",
      "/home/u/models/qwen4-35b-a3b-iq4r-v4/qwen4-35b-a3b-iq4r-v4.rad")?.familyLabel, "Qwen4 35B-A3B");
  });
  it("treats Radiance quant, drafter and packaging tags as publishing suffixes", () => {
    for (const [file, family] of [
      ["qwen4-35b-a3b-iq8r-df2.rad", "Qwen4 35B-A3B"],
      ["qwen4-35b-a3b-iqr-v4-protected.rad", "Qwen4 35B-A3B"],
      ["StillDeadcode/qwen4-35b-a3b-iq8r-rtn", "Qwen4 35B-A3B"],
      ["qwen3.8-next-flash-iqr-v4.rad", "Qwen3.8 Flash-Next"],
      ["qwen3.8-27b-iq8r-dflash.rad", "Qwen3.8"],
      ["glm53-flash-iqr-v4.rad", "GLM-5.3-Flash"],
      ["museglimmer-30b-iq4r-s-v4.rad", "Glimmer"],
      ["muse-glimmer-30b-iq8r-dflash.rad", "Glimmer"],
      ["museglimmer-1.5-30b-iq4r-s-v4.rad", "Glimmer 1.5"],
      ["spark-x26-4b-iq8r.rad", "Spark X2.6"],
      ["hy4-flash-iqr-v4.rad", "Hy4-flash"],
      ["raon-1-mini-df2-iq4r-v4.rad", "Raon-1 mini"],
      ["nanbeige4.3-33b-iq8r-df2.rad", "Nanbeige4.3 33B"],
      ["nemotron-3.5-bolt-74b-a9b-iq8r.rad", "Nemotron 3.5 Bolt 74B"],
    ] as const) {
      assert.equal(resolveRemoteModelModes({ modelId: "opaque", modelPath: file })?.familyLabel, family, file);
    }
  });
  it("profiles the other chat models Radiance publishes", () => {
    for (const [ids, family] of [
      [["ling-3.0-tiny-iq8r.rad", "inclusionAI/Ling-3.0-tiny", "Ling-3.0-tiny-Q4_K_M.gguf"], "Ling-3.0-tiny"],
      [["ernie-5.5-flash-iq8r-dspark-radiance.rad", "ernie55-iqr-v4.rad", "baidu/ERNIE-5.5-Flash-Preview"], "ERNIE-5.5-Flash"],
      [["hy-memory-30b-a3b-w4.rad", "tencent/Hy-Memory-30B-A3B", "Hy-Memory-30B-A3B-Q4_K_M.gguf"], "Hy-Memory 30B-A3B"],
    ] as const) {
      for (const id of ids) assert.equal(resolveRemoteModelModes({ modelId: "opaque", modelPath: id })?.familyLabel, family, id);
    }
    const ernie = resolveModelModes(undefined, "ernie55-iqr-v4.rad")!;
    assert.deepEqual(Object.keys(ernie.modes), ["Think (High)", "Think (Medium)", "Think (Low)", "No Think"]);
    assert.equal(ernie.defaultMode, "Think (High)");
    assert.deepEqual(ernie.modes["No Think"].chat_template_kwargs, { enable_thinking: false });
    assert.equal(ernie.modes["Think (Low)"].top_p, 0.95);
    const memory = resolveModelModes(undefined, "hy-memory-30b-a3b-w4.rad")!;
    assert.equal(memory.samplingFree, true);
    assert.equal(memory.defaultMode, "No Think");
    assert.deepEqual(memory.modes["No Think"], { chat_template_kwargs: { reasoning_effort: "no_think" } });
    assert.equal(resolveModelModes(undefined, "ling-3.0-tiny-iq8r.rad")!.modes.Think.top_k, 20);
    for (const id of ["ernie-5.5-flash-preview-abliterated", "ling-3.0-tiny-sft-iq8r.rad", "hy-memory-30b-a3b-instruct.rad"]) {
      assert.equal(resolveModelModes(undefined, id), undefined, id);
    }
  });
  it("still refuses fine-tunes, bare versions and standalone drafters", () => {
    for (const id of ["qwen4-35b-a3b-v2.rad", "qwen4-35b-a3b-s.rad", "qwen4-35b-a3b-uncensored-iq4r-v4.rad",
      "Qwen3.8-27B-DFlash-Q8_0.gguf", "qwen3.8-27b-dflash"]) {
      assert.equal(resolveRemoteModelModes({ modelId: "opaque", modelPath: id }), undefined, id);
    }
  });
});

describe("model identities reported by other local engines", () => {
  it("matches a served checkpoint behind an arbitrary served name", () => {
    for (const [identity, family] of [
      [{ modelId: "coder", modelCheckpoint: "Qwen/Qwen4-35B-A3B" }, "Qwen4 35B-A3B"],
      [{ modelId: "flashnext", modelCheckpoint: "/models/qwen3.8-next-flash-iqr-v4.rad" }, "Qwen3.8 Flash-Next"],
      [{ modelId: "user.mine", modelCheckpoint: "unsloth/Qwen3-8B-GGUF:Q4_1" }, "Qwen3"],
    ] as const) {
      assert.equal(explainRemoteModelModes(identity).identityField, "checkpoint", identity.modelId);
      assert.equal(resolveRemoteModelModes(identity)?.familyLabel, family, identity.modelId);
    }
    // A draft checkpoint still excludes the request alias it serves.
    assert.equal(explainRemoteModelModes({ modelId: "coder", modelCheckpoint: "z-lab/Qwen3.8-27B-DFlash" }).via, "excluded");
  });
  it("reads llama-swap display names, Lemonade runtime builds and QEngine's default name", () => {
    for (const [identity, family] of [
      [{ modelId: "coder", modelName: "Qwen4 35B-A3B (Q4_K_M)" }, "Qwen4 35B-A3B"],
      [{ modelId: "coder", modelName: "Qwen4-35B-A3B [UD-Q4_K_XL]" }, "Qwen4 35B-A3B"],
      [{ modelId: "Llama-3.2-1B-Instruct-NPU" }, "Llama 3.x Instruct"],
      [{ modelId: "Meta-Llama-3.1-8B-Instruct-HRX" }, "Llama 3.x Instruct"],
      [{ modelId: "deepseek-v4.1-flash-qengine" }, "DeepSeek V4.1 Flash"],
      [{ modelId: "Llama 3.2 1B Instruct" }, "Llama 3.x Instruct"],
    ] as const) {
      assert.equal(resolveRemoteModelModes(identity)?.familyLabel, family, JSON.stringify(identity));
    }
    for (const name of ["Qwen4 35B-A3B (abliterated)", "Llama-3.2-1B-Instruct-NPU-Uncensored", "Llama-3.2-1B-Instruct-Hybrid"]) {
      assert.equal(resolveRemoteModelModes({ modelId: "coder", modelName: name }), undefined, name);
    }
  });
});

describe("contradicting identities and suffix-token bounds", () => {
  it("lets a named fine-tune in any field veto the checkpoint it extends", () => {
    for (const [identity, field, variantOf] of [
      [{ modelId: "x", modelCheckpoint: "Qwen/Qwen4-35B-A3B", modelName: "Qwen4-35B-A3B-Uncensored" }, "name", "Qwen4 35B-A3B"],
      [{ modelId: "x", modelCheckpoint: "glm-5.3-flash", modelName: "GLM 5.3 Flash DPO" }, "name", "GLM-5.3-Flash"],
      [{ modelId: "x", modelPath: "qwen4-35b-a3b.rad", modelCheckpoint: "z-lab/Qwen4-35B-A3B-Distill" }, "checkpoint", "Qwen4 35B-A3B"],
      [{ modelId: "Qwen4-35B-A3B-abliterated", modelPath: "Qwen4-35B-A3B-Q4_K_M.gguf" }, "id", "Qwen4 35B-A3B"],
    ] as const) {
      const match = explainRemoteModelModes(identity);
      assert.deepEqual([match.via, match.identityField, match.variantOf, match.profile], ["unverified", field, variantOf, undefined],
        JSON.stringify(identity));
    }
    // Agreeing or merely unrecognised identities keep the recipe.
    assert.equal(resolveRemoteModelModes({ modelId: "qwen4-35b", modelAlias: "qwen4-35b",
      modelPath: "qwen4-35b-a3b-iq4r-v4.rad", modelCheckpoint: "/m/qwen4-35b-a3b-iq4r-v4.rad" })?.familyLabel, "Qwen4 35B-A3B");
    assert.equal(resolveRemoteModelModes({ modelId: "qwen3-coder-30b-iq1m", modelName: "Qwen3-Coder-30B-A3B-Instruct" })?.familyLabel,
      "Qwen3-Coder Instruct");
  });
  it("accepts only the storage tags Radiance and Lemonade publish", () => {
    for (const tag of ["i8", "i8a8", "i8g", "i8e", "i8vision", "hc8m", "keep12", "protected", "native", "yarn2", "npu", "hrx", "loom"]) {
      assert.equal(resolveModelModes(undefined, `Qwen4-35B-A3B-${tag}`)?.familyLabel, "Qwen4 35B-A3B", tag);
    }
    for (const tag of ["i8zzz", "tp4", "gpu", "cpu", "oga", "flm", "hybrid", "hc9m"]) {
      assert.equal(resolveModelModes(undefined, `Qwen4-35B-A3B-${tag}`), undefined, tag);
    }
  });
  it("matches GLM-5.3 and Spark X2.x strictly, in Radiance's spellings too", () => {
    for (const [id, family] of [["glm53-flash-iqr-v4.rad", "GLM-5.3-Flash"], ["unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL", "GLM-5.3-Flash"],
      ["GLM-5.3-Q4_K_M.gguf", "GLM-5.3"], ["spark-x26-4b-iq8r.rad", "Spark X2.6"], ["Spark-X2.6-1.7B-Q4_K_M.gguf", "Spark X2.6"],
      ["Spark-X2.5-4B-Q8_0.gguf", "Spark X2.5"], ["ernie55-iqr-v4.rad", "ERNIE-5.5-Flash"]] as const) {
      assert.equal(resolveModelModes(undefined, id)?.familyLabel, family, id);
    }
    for (const id of ["glm-53-Q4_K_M.gguf", "glm 53", "glm530", "glm53-flash-uncensored.rad", "glm-5.3-flash-uncensored-Q4_K_M.gguf",
      "spark-x26-4b-uncensored.rad", "spark-x26-4b-dpo.rad", "spark-x2.6-4b-uncensored-Q4_K_M.gguf", "xernie55", "ernie550", "ernie-5.5-iq8r.rad"]) {
      assert.equal(resolveModelModes(undefined, id), undefined, id);
    }
  });
});

describe("remote profile lookup shared with the sidebar", () => {
  it("recognizes Groot model IDs and paths even when remote IDs are opaque", () => {
    for (const [id, family] of [
      ["Groot-19B-A3B-261023", "Groot 19B-A3B"], ["Groot-65B-A6B-261023", "Groot 65B-A6B"],
      ["Groot-238B-A18B-261023", "Groot 238B-A18B"], ["Groot-280B-A16B-261023", "Groot 280B-A16B"],
    ]) {
      assert.equal(resolveRemoteModelModes({ modelId: id })?.familyLabel, family);
      assert.equal(resolveRemoteModelModes({ modelId: "opaque", modelPath: `/models/${id}-Q4_K_M.gguf` })?.familyLabel, family);
      assert.equal(resolveModelModes(undefined, `mtp-${id}-BF16.gguf`), undefined);
    }
  });
  it("uses aliases, portable filenames, labels, then IDs without local metadata", () => {
    for (const identity of [
      { modelAlias: "Nanbeige/Nanbeige4.3-33B" },
      { modelPath: "C:\\models\\Nanbeige_Nanbeige4.3-33B-Q4_K_M.gguf" },
      { modelName: "Nanbeige4.3 33B" },
      { modelAliases: ["Nanbeige4.3-33B"] },
    ]) assert.equal(resolveRemoteModelModes({ modelId: "private-id", ...identity })?.familyLabel, "Nanbeige4.3 33B");
    assert.equal(resolveRemoteModelModes({ modelId: "private-id", modelPath: "/models/Nanbeige4.3-3B-Q4_K_M.gguf" })?.familyLabel,
      "Nanbeige4.3 3B");
    assert.equal(resolveRemoteModelModes({ modelId: "opaque", modelName: "Spark-X2.6-4B" })?.familyLabel, "Spark X2.6");
    assert.equal(resolveRemoteModelModes({ modelId: "Spark-X2.6-4B", modelAlias: "gpt-oss-20b" })?.familyLabel, "GPT-OSS");
    assert.equal(resolveRemoteModelModes({ modelId: "Spark-X2.6-4B", modelPath: "C:\\models\\gpt-oss-20b.gguf" })?.familyLabel, "GPT-OSS");
    assert.equal(resolveRemoteModelModes({ modelId: "Spark-X2.6-4B", modelPath: "/models/opaque.gguf" })?.familyLabel, "Spark X2.6");
    assert.equal(resolveRemoteModelModes({ modelId: "opaque", modelPath: "C:\\models\\Spark-X2.6\\pack\\full" }), undefined);
    assert.equal(resolveRemoteModelModes(undefined), undefined);
  });
});
