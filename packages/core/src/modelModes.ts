/**
 * Copilot model modes (Think / No Think) via LanguageModelChatInformation.configurationSchema.
 * Mirrors fuzzifikation/vLLM-Copilot's reasoningEffort picker; params target llama-server
 * OpenAI-compatible chat completions (chat_template_kwargs + sampling).
 *
 * Author-recommended request presets. See docs/model-profiles.md for sources,
 * supported checkpoints, backend requirements, and verification limits.
 * Qwen3.8 dense: reasoning_effort (xhigh | medium | low) inside chat_template_kwargs.
 * Qwen3.8-Flash-Next (qwen4exp): same effort ladder; llama.cpp injects it via
 * chat_template_kwargs (not a top-level body field — that is vLLM-only).
 * Qwen4-35B-A3B (also qwen4exp): reasoning_effort xhigh | high | low; No Think
 * sends enable_thinking=false with reasoning_effort=off.
 * Muse Glimmer: reasoning_strength (low | medium | high | xhigh); thinking cannot be off.
 * Muse Glimmer 1.5: reasoning_effort (same levels, default xhigh); thinking cannot be off.
 * Gemma 4: enable_thinking on/off (template injects <|think|>); official top_k is 64.
 * Mistral 5 (NemoChonk): reasoning_effort max | high | low; no off switch.
 */

import type { ModelCapabilities } from "./ggufMetadata";
import type { RemoteServerInfo } from "./remoteServer";

export interface ModelModeParams {
  temperature?: number;
  top_p?: number;
  top_k?: number;
  min_p?: number;
  presence_penalty?: number;
  frequency_penalty?: number;
  repetition_penalty?: number;
  chat_template_kwargs?: Record<string, unknown>;
}

export interface ModelModeSet {
  /** Mode name → request overrides */
  modes: Record<string, ModelModeParams>;
  defaultMode: string;
  /** Short label for tooltips */
  familyLabel: string;
  /** Reasoning must survive assistant/tool turns on hosts with thinking parts. */
  preserveReasoning?: boolean;
  /** This model's template reads reasoning from assistant content rather than reasoning_content. */
  inlineReasoningHistory?: boolean;
  /**
   * Modes switch template kwargs only: no sampler is published, so requests
   * keep the user's Sampling settings and the sidebar leaves them editable.
   */
  samplingFree?: boolean;
  /**
   * vLLM renders this model through mistral_common (`--tokenizer-mode mistral`),
   * which takes `reasoning_effort` only as a top-level request field.
   */
  mistralTokenizer?: boolean;
}

export interface ChatTemplateCaps {
  reasoning_effort_levels?: unknown;
  /**
   * Effort words the server takes for every model (Radiance: `minimal`), so
   * they say nothing about this template. They keep a profile's mode, never add one.
   */
  reasoning_effort_always_accepted?: readonly string[];
  /** The effort word that turns thinking off (Hy4: `no_think`), when the server lists it. */
  reasoning_effort_off?: "no_think";
  supports_preserve_reasoning?: boolean;
}

const SERVER_EFFORTS = ["minimal", "low", "medium", "high", "xhigh", "max"];

/** Untrusted /props metadata. Empty/invalid lists cannot establish an effort picker. */
export function serverReasoningLevels(caps?: ChatTemplateCaps): string[] {
  if (!Array.isArray(caps?.reasoning_effort_levels)) return [];
  return SERVER_EFFORTS.filter(level => (caps.reasoning_effort_levels as unknown[]).includes(level));
}

/**
 * Levels reported outside llama-server's `chat_template_caps`, in that shape.
 * Radiance probes its template and lists the result on the model card
 * (`capabilities.reasoning_efforts`: `none`, `minimal`, then the levels the
 * template accepts; null when it takes any word). Strata lists Hy4's in /props
 * and in its engine metrics (`no_think`, `high`, and `low` / `max` for the
 * AngelSlim template). An empty list means known to have no levels, undefined not reported.
 */
export function reportedEffortCaps(efforts: unknown, servedBy: string | undefined): ChatTemplateCaps | undefined {
  const radiance = servedBy === "radiance";
  // Null is Radiance's answer for a template without fixed levels: known to have none.
  if (radiance && efforts === null) return { reasoning_effort_levels: [] };
  if (!Array.isArray(efforts)) return undefined;
  const always = radiance ? ["minimal"] : [];
  const levels = SERVER_EFFORTS.filter(level => efforts.includes(level) && !always.includes(level));
  return { reasoning_effort_levels: levels, ...(always.length ? { reasoning_effort_always_accepted: always } : {}),
    // Only Hy4's own word: Radiance's `none` may just mean the lowest level.
    ...(efforts.includes("no_think") ? { reasoning_effort_off: "no_think" as const } : {}) };
}

/** `/props` caps completed by levels the server reported elsewhere; llama-server's own list wins. */
export function mergeEffortCaps(caps: ChatTemplateCaps | undefined, reported: ChatTemplateCaps | undefined): ChatTemplateCaps | undefined {
  if (!Array.isArray(reported?.reasoning_effort_levels) || Array.isArray(caps?.reasoning_effort_levels)) return caps;
  return { ...reported, ...caps };
}

/** Discover template controls without inventing samplers or replacing numeric/strength controls. */
export function resolveServerModelModes(profile: ModelModeSet | undefined, caps?: ChatTemplateCaps): ModelModeSet | undefined {
  const levels = serverReasoningLevels(caps);
  if (!levels.length) return profile;
  // Template-specific values outside the standard ladder (Qwen4 `off`, Hy4
  // `no_think`) select No Think; the server probe never lists them.
  const isOff = (params: ModelModeParams) => {
    const effort = params.chat_template_kwargs?.reasoning_effort;
    return typeof effort === "string" && !SERVER_EFFORTS.includes(effort);
  };
  const effortEntries = Object.entries(profile?.modes ?? {}).filter(([, params]) =>
    typeof params.chat_template_kwargs?.reasoning_effort === "string" && !isOff(params));
  // Numeric budgets and reasoning_strength use different controls than this probe.
  if (Object.values(profile?.modes ?? {}).some(params =>
    typeof params.chat_template_kwargs?.reasoning_effort === "number" ||
    params.chat_template_kwargs?.reasoning_strength !== undefined)) return profile;
  const accepted = [...levels, ...(caps?.reasoning_effort_always_accepted ?? [])];
  const label = (level: string) => `Think (${level === "xhigh" ? "XHigh" : level[0].toUpperCase() + level.slice(1)})`;
  const modes: Record<string, ModelModeParams> = {};
  if (profile) {
    for (const [name, params] of Object.entries(profile.modes)) {
      // A binary architecture fallback may hide the actual template's effort
      // ladder (e.g. a renamed Qwen3.8 GGUF whose architecture is qwen35).
      if (!effortEntries.length && name !== "No Think") continue;
      const effort = params.chat_template_kwargs?.reasoning_effort;
      if (typeof effort !== "string" || isOff(params) || accepted.includes(effort)) modes[name] = params;
      else if (name === profile.defaultMode && effort === "max") {
        // The server probe omits levels identical to the template's unknown-value
        // fallback (e.g. GLM Max). Retain its verified recipe, including an
        // explicit effort so a server-wide default cannot silently replace it.
        modes[name] = params;
      }
    }
  }
  const recipe = (profile ? profile.modes[profile.defaultMode] : undefined) ?? effortEntries[0]?.[1] ?? {};
  for (const level of levels) {
    if (!Object.values(modes).some(params => params.chat_template_kwargs?.reasoning_effort === level)) {
      modes[label(level)] = { ...recipe, chat_template_kwargs: { ...recipe.chat_template_kwargs, reasoning_effort: level } };
    }
  }
  if (!profile && caps?.reasoning_effort_off) {
    modes["No Think"] = { chat_template_kwargs: { reasoning_effort: caps.reasoning_effort_off } };
  }
  return { ...profile, familyLabel: profile?.familyLabel ?? "Server reasoning",
    preserveReasoning: profile?.preserveReasoning ?? caps?.supports_preserve_reasoning === true,
    defaultMode: profile && modes[profile.defaultMode] ? profile.defaultMode : label(levels[levels.length - 1]), modes };
}

const QWEN_THINK_SAMPLING = {
  temperature: 1.0,
  top_p: 0.95,
  top_k: 20,
  min_p: 0.0,
  presence_penalty: 0.0,
  frequency_penalty: 0.0,
  repetition_penalty: 1.0,
} as const;

const QWEN_NO_THINK: ModelModeParams = {
  chat_template_kwargs: {
    enable_thinking: false,
  },
  temperature: 0.7,
  top_p: 0.8,
  top_k: 20,
  min_p: 0.0,
  presence_penalty: 1.5,
  frequency_penalty: 0.0,
  repetition_penalty: 1.0,
};

/** Qwen3.5/3.6 general and coding recipes differ from original Qwen3. */
const QWEN35_THINKING_MODES: ModelModeSet = {
  familyLabel: "Qwen3.5 / 3.6",
  defaultMode: "Think (Coding)",
  preserveReasoning: true,
  modes: {
    "Think (General)": {
      chat_template_kwargs: {
        enable_thinking: true,
        preserve_thinking: true,
      },
      ...QWEN_THINK_SAMPLING,
      presence_penalty: 1.5,
    },
    "Think (Coding)": {
      chat_template_kwargs: {
        enable_thinking: true,
        preserve_thinking: true,
      },
      temperature: 0.6,
      top_p: 0.95,
      top_k: 20,
      min_p: 0.0,
      presence_penalty: 0.0,
      frequency_penalty: 0.0,
      repetition_penalty: 1.0,
    },
    "No Think": QWEN_NO_THINK,
  },
};

const QWEN3_THINKING_MODES: ModelModeSet = {
  familyLabel: "Qwen3",
  defaultMode: "Think",
  preserveReasoning: true,
  modes: {
    Think: { ...QWEN_THINK_SAMPLING, temperature: 0.6, chat_template_kwargs: { enable_thinking: true } },
    "No Think": { ...QWEN_NO_THINK, presence_penalty: 0.0 },
  },
};

/**
 * Qwen3.8 family (vLLM-Copilot Qwen-Qwen3.8-27B.json) and Qwen3.8-Flash-Next
 * (Qwen-Qwen3.8-Flash-Next.json). Labels expose the template's reasoning_effort
 * values (xhigh / medium / low).
 *
 * vLLM-Copilot's presets only ship Deep (xhigh) + Balanced (medium). Low is an
 * official template level (unknown values raise), so Copilot can select it too.
 *
 * llama.cpp / Unsloth pass `reasoning_effort` inside chat_template_kwargs.
 * vLLM-Copilot puts it at the top level of the vLLM extra body — that does not
 * reach llama-server's Jinja context, so we keep it in kwargs here.
 */
const QWEN38_EFFORT_MODES: Record<string, ModelModeParams> = {
  "Think (XHigh)": {
    chat_template_kwargs: {
      enable_thinking: true,
      preserve_thinking: true,
      reasoning_effort: "xhigh",
    },
    ...QWEN_THINK_SAMPLING,
  },
  "Think (Medium)": {
    chat_template_kwargs: {
      enable_thinking: true,
      preserve_thinking: true,
      reasoning_effort: "medium",
    },
    ...QWEN_THINK_SAMPLING,
  },
  "Think (Low)": {
    chat_template_kwargs: {
      enable_thinking: true,
      preserve_thinking: true,
      reasoning_effort: "low",
    },
    ...QWEN_THINK_SAMPLING,
  },
  "No Think": QWEN_NO_THINK,
};

const QWEN38_THINKING_MODES: ModelModeSet = {
  familyLabel: "Qwen3.8",
  defaultMode: "Think (XHigh)",
  modes: QWEN38_EFFORT_MODES,
};

const QWEN4EXP_THINKING_MODES: ModelModeSet = {
  familyLabel: "Qwen3.8 Flash-Next",
  defaultMode: "Think (XHigh)",
  modes: QWEN38_EFFORT_MODES,
};

/** Gemma 4 / Muse Glimmer model-card sampling (top_k 64, not Qwen's 20). */
const GEMMA4_GLIMMER_SAMPLING = {
  min_p: 0.0,
  presence_penalty: 0.0,
  frequency_penalty: 0.0,
  repetition_penalty: 1.0,
  temperature: 1.0,
  top_p: 0.95,
  top_k: 64,
} as const;

/**
 * Muse Glimmer — thinking is always on; depth is reasoning_strength.
 * https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF
 */
const GLIMMER_THINKING_MODES: ModelModeSet = {
  familyLabel: "Glimmer",
  defaultMode: "Think (High)",
  modes: {
    "Think (XHigh)": {
      chat_template_kwargs: { reasoning_strength: "xhigh" },
      ...GEMMA4_GLIMMER_SAMPLING,
    },
    "Think (High)": {
      chat_template_kwargs: { reasoning_strength: "high" },
      ...GEMMA4_GLIMMER_SAMPLING,
    },
    "Think (Medium)": {
      chat_template_kwargs: { reasoning_strength: "medium" },
      ...GEMMA4_GLIMMER_SAMPLING,
    },
    "Think (Low)": {
      chat_template_kwargs: { reasoning_strength: "low" },
      ...GEMMA4_GLIMMER_SAMPLING,
    },
  },
};

/**
 * Muse Glimmer 1.5 — same sampler and architecture as 1.0, but its template
 * reads reasoning_effort and ignores 1.0's reasoning_strength, so the 1.0
 * profile would leave every mode at the template default (xhigh).
 * https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B
 */
const GLIMMER15_THINKING_MODES: ModelModeSet = {
  familyLabel: "Glimmer 1.5",
  defaultMode: "Think (XHigh)",
  modes: {
    "Think (XHigh)": {
      chat_template_kwargs: { reasoning_effort: "xhigh" },
      ...GEMMA4_GLIMMER_SAMPLING,
    },
    "Think (High)": {
      chat_template_kwargs: { reasoning_effort: "high" },
      ...GEMMA4_GLIMMER_SAMPLING,
    },
    "Think (Medium)": {
      chat_template_kwargs: { reasoning_effort: "medium" },
      ...GEMMA4_GLIMMER_SAMPLING,
    },
    "Think (Low)": {
      chat_template_kwargs: { reasoning_effort: "low" },
      ...GEMMA4_GLIMMER_SAMPLING,
    },
  },
};

/**
 * Gemma 4 — binary thinking via enable_thinking (no effort ladder).
 * Official sampling is the same with thinking on or off.
 */
const GEMMA4_THINKING_MODES: ModelModeSet = {
  familyLabel: "Gemma 4",
  defaultMode: "Think",
  preserveReasoning: true,
  modes: {
    Think: {
      chat_template_kwargs: { enable_thinking: true },
      ...GEMMA4_GLIMMER_SAMPLING,
    },
    "No Think": {
      chat_template_kwargs: { enable_thinking: false },
      ...GEMMA4_GLIMMER_SAMPLING,
    },
  },
};

// Disable undocumented samplers rather than inherit llama-server or user values
// that alter an author's recipe. top_k <= 0 disables top-k in llama.cpp; -1
// also works with vLLM/SGLang and is Spark's published generation default.
const OPEN_SAMPLING: ModelModeParams = {
  temperature: 1.0, top_p: 1.0, top_k: -1, min_p: 0.0,
  presence_penalty: 0.0, frequency_penalty: 0.0, repetition_penalty: 1.0,
};

function binaryModes(familyLabel: string, sampling: ModelModeParams): ModelModeSet {
  return {
    familyLabel, defaultMode: "Think",
    modes: {
      Think: { ...sampling, chat_template_kwargs: { enable_thinking: true } },
      "No Think": { ...sampling, chat_template_kwargs: { enable_thinking: false } },
    },
  };
}

function effortModes(
  familyLabel: string,
  efforts: readonly string[],
  defaultEffort: string,
  sampling: ModelModeParams,
  kwargs: Record<string, unknown> = {}
): ModelModeSet {
  const label = (effort: string) => `Think (${effort === "xhigh" ? "XHigh" : effort[0].toUpperCase() + effort.slice(1)})`;
  return {
    familyLabel, defaultMode: label(defaultEffort),
    modes: Object.fromEntries(efforts.map(effort => [label(effort), {
      ...sampling, chat_template_kwargs: { ...kwargs, reasoning_effort: effort },
    }])),
  };
}

function fixedMode(familyLabel: string, mode: "Think" | "No Think", sampling: ModelModeParams): ModelModeSet {
  return { familyLabel, defaultMode: mode, modes: { [mode]: { ...sampling, chat_template_kwargs: {} } } };
}

const SPARK_SAMPLING = { ...OPEN_SAMPLING, top_p: 0.95 };
const SPARK25_MODES = binaryModes("Spark X2.5", SPARK_SAMPLING);
const SPARK26_MODES = effortModes("Spark X2.6", ["high", "low"], "high", SPARK_SAMPLING, { enable_thinking: true });
SPARK26_MODES.preserveReasoning = true;
SPARK26_MODES.modes["No Think"] = { ...SPARK_SAMPLING, chat_template_kwargs: { enable_thinking: false } };

const GPT_OSS_MODES = effortModes("GPT-OSS", ["high", "medium", "low"], "medium", OPEN_SAMPLING);
// The GGUF maps Max and XHigh to the same effort (0.99). Match llama.cpp's
// template probe, which reports Max for that pair. The template defaults to High.
const INKLING_2_MINI_MODES = effortModes("Inkling 2 Mini", ["max", "high", "medium", "low", "minimal"], "high",
  { ...OPEN_SAMPLING, top_k: 0 });
INKLING_2_MINI_MODES.preserveReasoning = true;
const GLM53_MODES = effortModes("GLM-5.3-Flash", ["max", "high", "low"], "max",
  { ...OPEN_SAMPLING, top_p: 0.95 }, { clear_thinking: true });
const GLM53_FULL_MODES: ModelModeSet = { ...GLM53_MODES, familyLabel: "GLM-5.3" };

const MINICPM5_MODES = binaryModes("MiniCPM5 2B", { ...OPEN_SAMPLING, top_p: 0.95 });
MINICPM5_MODES.preserveReasoning = true;
const SMOLLM3_MODES = binaryModes("SmolLM3 3B", { ...OPEN_SAMPLING, temperature: 0.6, top_p: 0.95 });
SMOLLM3_MODES.preserveReasoning = true;
// FrogNano's author evaluates at temperature 0.6 and repeat penalty 1.
// Its inherited Qwen3.5 template supports the binary thinking switch.
const FROGNANO_MODES = binaryModes("FrogNano 4B 2609", { ...OPEN_SAMPLING, temperature: 0.6 });
/** Nanbeige4.3: author agent/chat recipes, not distinct reasoning depths. */
function nanbeige43Modes(familyLabel: string, topK: number): ModelModeSet {
  const base = { ...OPEN_SAMPLING, top_p: 0.95, top_k: topK };
  return {
    familyLabel, defaultMode: "Think (Agent)", preserveReasoning: true,
    modes: {
      "Think (Agent)": { ...base, temperature: 1,
        chat_template_kwargs: { enable_thinking: true, preserve_thinking: true, tool_call_format: "xml" } },
      "Think (Chat)": { ...base, temperature: 0.6,
        chat_template_kwargs: { enable_thinking: true, preserve_thinking: false, tool_call_format: "xml" } },
      // No separate off-mode sampler is published; use the chat recipe.
      "No Think": { ...base, temperature: 0.6,
        chat_template_kwargs: { enable_thinking: false, preserve_thinking: false, tool_call_format: "xml" } },
    },
  };
}
// 33B publishes no top-k; 3B's generation_config and GGUF card set top-k 20 for both recipes.
const NANBEIGE43_MODES = nanbeige43Modes("Nanbeige4.3 33B", -1);
const NANBEIGE43_3B_MODES = nanbeige43Modes("Nanbeige4.3 3B", 20);
const MELLUM21_MODES = fixedMode("Mellum 2.1 Thinking", "Think", {
  ...OPEN_SAMPLING, temperature: 0.6, top_p: 0.95, top_k: 20,
});
const MIMO26_DISTILL_MODES = fixedMode("MiMo V2.6 Distill Qwen 9B", "Think", {
  ...OPEN_SAMPLING, temperature: 0.6, top_p: 0.95, top_k: 20,
});
const FLINT_MODES: ModelModeSet = {
  ...fixedMode("Flint", "Think", { ...OPEN_SAMPLING, top_p: 0.95, top_k: 20 }),
  preserveReasoning: true,
};
const SAGE15_MODES: ModelModeSet = {
  familyLabel: "Sage A1.5", defaultMode: "Think",
  modes: { Think: { ...OPEN_SAMPLING, top_p: 0.95, top_k: 20, presence_penalty: 1.5,
    chat_template_kwargs: { enable_thinking: true, preserve_thinking: true } } },
};
const SALUKI_MODES: ModelModeSet = {
  familyLabel: "Underdog Saluki 27B", defaultMode: "Think",
  modes: {
    Think: { ...OPEN_SAMPLING, temperature: 0.6, top_p: 0.95, top_k: 20,
      chat_template_kwargs: { enable_thinking: true } },
    "No Think": { ...OPEN_SAMPLING, temperature: 0, top_p: 0.95, top_k: 20,
      chat_template_kwargs: { enable_thinking: false } },
  },
};
function deepSeek41Modes(familyLabel: string, topP: number): ModelModeSet {
  const sampling = { ...OPEN_SAMPLING, top_p: topP };
  return {
    familyLabel, defaultMode: "Think (High)", preserveReasoning: true,
    modes: {
      ...Object.fromEntries([["Max", 100], ["High", 75], ["Low", 50]].map(([name, budget]) => [
        `Think (${name})`, { ...sampling, chat_template_kwargs: { enable_thinking: true, reasoning_effort: budget } },
      ])),
      "No Think": { ...sampling, chat_template_kwargs: { enable_thinking: false } },
    },
  };
}
// Both cards permit top-p 1; Strata/Maya use this undated ID for 1017 too.
const DEEPSEEK41_MODES = deepSeek41Modes("DeepSeek V4.1 Flash", 1);
const DEEPSEEK41_1017_MODES = deepSeek41Modes("DeepSeek V4.1 Flash 1017", 1);
// 1214: generation_config 1/1; low | high | max mean budgets 50 / 75 / 100.
const DEEPSEEK41_1214_MODES = deepSeek41Modes("DeepSeek V4.1 Flash 1214", 1);

// GrootTeam's four releases use different templates and sampling recipes.
const GROOT19_MODES: ModelModeSet = {
  ...QWEN35_THINKING_MODES, familyLabel: "Groot 19B-A3B", defaultMode: "Think (General)",
};
const GROOT65_MODES: ModelModeSet = {
  ...QWEN4EXP_THINKING_MODES, familyLabel: "Groot 65B-A6B", preserveReasoning: true,
};
const GROOT238_MODES: ModelModeSet = {
  ...GLM53_MODES, familyLabel: "Groot 238B-A18B", preserveReasoning: true,
};
const GROOT280_MODES = deepSeek41Modes("Groot 280B-A16B", 1);

const QWEN_CODER_MODES = fixedMode("Qwen3-Coder Instruct", "No Think", {
  ...OPEN_SAMPLING, temperature: 0.7, top_p: 0.8, top_k: 20, repetition_penalty: 1.05,
});
const QWEN25_STARTER_MODES = fixedMode("Qwen2.5 0.5B Instruct", "No Think", {
  ...OPEN_SAMPLING, temperature: 0.7, top_p: 0.8, top_k: 20, repetition_penalty: 1.1,
});
const QWEN25_3B_MODES = fixedMode("Qwen2.5 3B Instruct", "No Think", {
  ...OPEN_SAMPLING, temperature: 0.7, top_p: 0.8, top_k: 20, repetition_penalty: 1.05,
});
const QWEN25_CODER_05B_MODES = fixedMode("Qwen2.5 Coder 0.5B", "No Think", {
  ...OPEN_SAMPLING, temperature: 0.7, top_p: 0.8, top_k: 20, repetition_penalty: 1.05,
});
const QWEN25_CODER_15B_MODES = fixedMode("Qwen2.5 Coder 1.5B", "No Think", {
  ...OPEN_SAMPLING, temperature: 0.7, top_p: 0.8, top_k: 20, repetition_penalty: 1.1,
});
const QWEN_CODER_NEXT_MODES = fixedMode("Qwen3-Coder-Next", "No Think", {
  ...OPEN_SAMPLING, top_p: 0.95, top_k: 40,
});
const QWEN3_INSTRUCT_MODES = fixedMode("Qwen3 Instruct 2507", "No Think", {
  ...OPEN_SAMPLING, temperature: 0.7, top_p: 0.8, top_k: 20,
});
const QWEN3_THINKING_ONLY_MODES = fixedMode("Qwen3 Thinking 2507", "Think", {
  ...OPEN_SAMPLING, temperature: 0.6, top_p: 0.95, top_k: 20,
});
// This distillation names the Qwen3.8 teacher, but retains a Qwen3.6 template.
// It has no reasoning_effort ladder; the author recommends .6/.95/20.
const QWEN38_DISTILL_MODES: ModelModeSet = {
  familyLabel: "Qwen3.8 Distill 35B-A3B", defaultMode: "Think",
  modes: { Think: { ...OPEN_SAMPLING, temperature: 0.6, top_p: 0.95, top_k: 20,
    chat_template_kwargs: { enable_thinking: true } } },
};

// These verified Ornith checkpoints use Qwen3.5 templates and recipes. Other
// sizes or revisions must not be assigned the same base family by brand alone.
const ORNITH15_MODES: ModelModeSet = { ...QWEN35_THINKING_MODES, familyLabel: "Ornith 1.5 (Qwen)" };
const TIEL_CODER_MODES = binaryModes("Tiel-Coder 35B-A3B", {
  ...OPEN_SAMPLING, temperature: 0.6, top_p: 0.95, top_k: 20,
});
TIEL_CODER_MODES.modes["No Think"] = QWEN_NO_THINK;

function nemotronNanoModes(familyLabel: string, reasoningTopP: number): ModelModeSet {
  return {
    familyLabel, defaultMode: "Think (Coding)",
    modes: {
      "Think (General)": { ...OPEN_SAMPLING, top_p: reasoningTopP, chat_template_kwargs: { enable_thinking: true } },
      "Think (Coding)": { ...OPEN_SAMPLING, temperature: 0.6, top_p: 0.95, chat_template_kwargs: { enable_thinking: true } },
      "No Think": { ...OPEN_SAMPLING, temperature: 0.6, top_p: 0.95, chat_template_kwargs: { enable_thinking: false } },
    },
  };
}
const NEMOTRON_NANO4_MODES = nemotronNanoModes("Nemotron 3 Nano 4B", 0.95);
const NEMOTRON_NANO30_MODES = nemotronNanoModes("Nemotron 3 Nano 30B", 1.0);
const NEMOTRON_BOLT_MODES = binaryModes("Nemotron 3.5 Bolt E4B", GEMMA4_GLIMMER_SAMPLING);

const LFM2_MODES = fixedMode("LFM2", "No Think", {
  ...OPEN_SAMPLING, temperature: 0.3, min_p: 0.15, repetition_penalty: 1.05,
});
const LFM25_INSTRUCT_MODES = fixedMode("LFM2.5 Instruct", "No Think", {
  ...OPEN_SAMPLING, temperature: 0.1, top_k: 50, repetition_penalty: 1.05,
});
const LFM25_DENSE_MODES = fixedMode("LFM2.5 2.6B", "Think", {
  ...OPEN_SAMPLING, temperature: 0.1, top_k: 50, repetition_penalty: 1.1,
});
LFM25_DENSE_MODES.preserveReasoning = true;
const LFM25_MOE_MODES = fixedMode("LFM2.5 24B-A2B", "Think", {
  ...OPEN_SAMPLING, temperature: 0.1, top_k: 50, repetition_penalty: 1.05,
});
// LFM3's General and Math/STEM settings are recipes, not reasoning depths.
// Keep the generation config's repeat penalty in both recipes. The template
// clears old reasoning while retaining the current assistant/tool turn.
const LFM3_GENERAL_SAMPLING = { ...OPEN_SAMPLING, temperature: 0.1, top_k: 50, repetition_penalty: 1.1 };
const LFM3_MODES: ModelModeSet = {
  familyLabel: "LFM3 1.7B", defaultMode: "Think (General)", preserveReasoning: true,
  modes: {
    "Think (General)": { ...LFM3_GENERAL_SAMPLING,
      chat_template_kwargs: { enable_thinking: true, preserve_thinking: false } },
    "Think (Math / STEM)": { ...LFM3_GENERAL_SAMPLING, temperature: 1, top_p: 0.95, top_k: 20,
      chat_template_kwargs: { enable_thinking: true, preserve_thinking: false } },
    "No Think": { ...LFM3_GENERAL_SAMPLING,
      chat_template_kwargs: { enable_thinking: false, preserve_thinking: false } },
  },
};
const LFM3_VL_MODES = binaryModes("LFM3 VL 2B", LFM3_GENERAL_SAMPLING);
LFM3_VL_MODES.preserveReasoning = true;
for (const mode of Object.values(LFM3_VL_MODES.modes)) {
  mode.chat_template_kwargs = { ...mode.chat_template_kwargs, preserve_thinking: false };
}
const LFM3_OMNI_MODES = fixedMode("LFM3 Omni 2B", "No Think", {
  ...OPEN_SAMPLING, temperature: 0, top_k: 1,
});
LFM3_OMNI_MODES.modes["No Think"]!.chat_template_kwargs = { enable_thinking: false, preserve_thinking: false };
// Audio's GGUF template does not expose a thinking switch; retain its native
// text generation behavior and separate any reasoning it chooses to emit.
const LFM3_AUDIO_MODES: ModelModeSet = {
  familyLabel: "LFM3 Audio 2B", defaultMode: "Default", preserveReasoning: true, inlineReasoningHistory: true,
  modes: { Default: { ...OPEN_SAMPLING, temperature: 0, top_k: 1,
    chat_template_kwargs: { preserve_thinking: false } } },
};
// Qwen4-35B-A3B reuses the qwen4exp GGUF architecture, but its template accepts
// only xhigh | high | low | off (Flash-Next's Medium raises) and defaults to High.
// Model card: thinking 1/.95/20; non-thinking .7/.8/20, presence 1.5. The
// template preserves earlier thinking by default. No Think states `off`
// explicitly: llama-server merges a `--reasoning-effort` default into the
// request kwargs, and the template rejects enable_thinking=false with any
// other effort.
const QWEN4_MODES = effortModes("Qwen4 35B-A3B", ["xhigh", "high", "low"], "high",
  QWEN_THINK_SAMPLING, { enable_thinking: true, preserve_thinking: true });
QWEN4_MODES.preserveReasoning = true;
QWEN4_MODES.modes["No Think"] = {
  ...QWEN_NO_THINK, chat_template_kwargs: { enable_thinking: false, reasoning_effort: "off" },
};
// Amazon Ergo: card recommends temperature 1.0, top-p .99 and states a fixed
// reasoning effort ("always reasons"); the template's default keeps thinking on.
const ERGO_MODES = fixedMode("Amazon Ergo", "Think", { ...OPEN_SAMPLING, top_p: 0.99 });
ERGO_MODES.preserveReasoning = true;
// MiniCPM5 15B-A2.5B general-task recipes: thinking 1/.95, min-p 0;
// non-thinking .7/.8/20, presence 1.5 (the creative-writing set is not offered).
const MINICPM5_MOE_MODES: ModelModeSet = {
  familyLabel: "MiniCPM5 15B-A2.5B", defaultMode: "Think", preserveReasoning: true,
  modes: {
    Think: { ...OPEN_SAMPLING, top_p: 0.95, chat_template_kwargs: { enable_thinking: true } },
    "No Think": QWEN_NO_THINK,
  },
};
// Raon-1 mini: 1/.95/20, presence 1.5 in both modes. Its effort levels are
// steering vectors only the Raon forks apply; upstream llama.cpp and the
// template see Think / No Think.
const RAON1_MINI_MODES = binaryModes("Raon-1 mini", {
  ...OPEN_SAMPLING, top_p: 0.95, top_k: 20, presence_penalty: 1.5,
});
RAON1_MINI_MODES.preserveReasoning = true;
// Tencent Hy4-flash: reasoning_effort high (default) | no_think; the template
// raises on any other value. Temperature .9, top-p 1.
const HY4_FLASH_SAMPLING: ModelModeParams = { ...OPEN_SAMPLING, temperature: 0.9 };
const HY4_FLASH_MODES: ModelModeSet = {
  familyLabel: "Hy4-flash", defaultMode: "Think (High)", preserveReasoning: true,
  modes: {
    "Think (High)": { ...HY4_FLASH_SAMPLING, chat_template_kwargs: { reasoning_effort: "high" } },
    "No Think": { ...HY4_FLASH_SAMPLING, chat_template_kwargs: { reasoning_effort: "no_think" } },
  },
};
// Hy4.1-flash: the same sampler, and a template with the same two values.
const HY41_FLASH_MODES: ModelModeSet = { ...HY4_FLASH_MODES, familyLabel: "Hy4.1-flash" };
// AngelSlim's Hy4.1-flash GGUFs embed a template that also takes low and max;
// the official, ISTA-DASLab and Xylolabs ones keep the two levels above.
const HY41_FLASH_ANGELSLIM_MODES: ModelModeSet = {
  ...HY4_FLASH_MODES, familyLabel: "Hy4.1-flash (AngelSlim)",
  modes: {
    "Think (Max)": { ...HY4_FLASH_SAMPLING, chat_template_kwargs: { reasoning_effort: "max" } },
    "Think (High)": HY4_FLASH_MODES.modes["Think (High)"],
    "Think (Low)": { ...HY4_FLASH_SAMPLING, chat_template_kwargs: { reasoning_effort: "low" } },
    "No Think": HY4_FLASH_MODES.modes["No Think"],
  },
};

// ---------------------------------------------------------------------------
// Architecture survey (llama.cpp master a105b192, December 5, 2026). One
// profile per verified checkpoint family: sampling from the author's model card
// or generation_config, controls from the author's template. Gated author
// repos (Meta, Google) use Unsloth's verbatim copies of their config files.
// ---------------------------------------------------------------------------
const sampling = (o: ModelModeParams): ModelModeParams => ({ ...OPEN_SAMPLING, ...o });
const thinkOnly = (label: string, o: ModelModeParams): ModelModeSet =>
  ({ ...fixedMode(label, "Think", sampling(o)), preserveReasoning: true });
const instructOnly = (label: string, o: ModelModeParams): ModelModeSet => fixedMode(label, "No Think", sampling(o));
/** Think / No Think through `enable_thinking`, same sampler unless `off` is given. */
function hybrid(label: string, on: ModelModeParams, off: ModelModeParams = on,
  extra: Record<string, unknown> = {}): ModelModeSet {
  return {
    familyLabel: label, defaultMode: "Think", preserveReasoning: true,
    modes: {
      Think: { ...sampling(on), chat_template_kwargs: { ...extra, enable_thinking: true } },
      "No Think": { ...sampling(off), chat_template_kwargs: { ...extra, enable_thinking: false } },
    },
  };
}

// Meta / Google generation_config (no thinking control in these templates).
const LLAMA3_INSTRUCT_MODES = instructOnly("Llama 3.x Instruct", { temperature: 0.6, top_p: 0.9 });
const LLAMA4_MODES = instructOnly("Llama 4", { temperature: 0.6, top_p: 0.9 });
const GEMMA3_MODES = instructOnly("Gemma 3", { top_p: 0.95, top_k: 64 });
const GEMMA3N_MODES = instructOnly("Gemma 3n", { top_p: 0.95, top_k: 64 });
// Qwen3-VL cards: VL recipes. Instruct .7/.8/20, presence 1.5; Thinking presence 0.
const QWEN3_VL_INSTRUCT_MODES = instructOnly("Qwen3-VL Instruct", { temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.5 });
const QWEN3_VL_THINKING_SMALL_MODES = thinkOnly("Qwen3-VL Thinking (2B-8B)", { top_p: 0.95, top_k: 20 });
const QWEN3_VL_THINKING_LARGE_MODES = thinkOnly("Qwen3-VL Thinking (30B+)", { temperature: 0.8, top_p: 0.95, top_k: 20 });
const QWEN3_NEXT_INSTRUCT_MODES = instructOnly("Qwen3-Next Instruct", { temperature: 0.7, top_p: 0.8, top_k: 20 });
const QWEN3_NEXT_THINKING_MODES = thinkOnly("Qwen3-Next Thinking", { temperature: 0.6, top_p: 0.95, top_k: 20 });
// Microsoft Phi-4 reasoning cards: "inference must use" .8/.95/50; mini .8/.95.
const PHI4_REASONING_MODES = thinkOnly("Phi-4 Reasoning", { temperature: 0.8, top_p: 0.95, top_k: 50 });
const PHI4_MINI_REASONING_MODES = thinkOnly("Phi-4 Mini Reasoning", { temperature: 0.8, top_p: 0.95 });
// NVIDIA: reasoning .6/.95. These templates switch reasoning off only for a
// `/no_think` system prompt and ignore `enable_thinking`, so Think is the profile.
const NEMOTRON_SUPER_49B_MODES = thinkOnly("Nemotron Super 49B v1.5", { temperature: 0.6, top_p: 0.95 });
const NEMOTRON_NANO_9B_V2_MODES = thinkOnly("Nemotron Nano 9B v2", { temperature: 0.6, top_p: 0.95 });
// Nemotron 3 / 3.5 cards: 1.0/.95 for every task; a reduced-effort switch.
// Every mode sets the effort key, so a server-side default cannot change Think.
function nemotronEffortModes(label: string, effortKey: "low_effort" | "medium_effort"): ModelModeSet {
  const set = hybrid(label, { top_p: 0.95 }, { top_p: 0.95 }, { [effortKey]: false });
  const name = effortKey === "low_effort" ? "Think (Low)" : "Think (Medium)";
  set.modes = { Think: set.modes.Think, [name]: { ...sampling({ top_p: 0.95 }),
    chat_template_kwargs: { enable_thinking: true, [effortKey]: true } }, "No Think": set.modes["No Think"] };
  return set;
}
const NEMOTRON3_SUPER_MODES = nemotronEffortModes("Nemotron 3 Super 120B", "low_effort");
const NEMOTRON3_PUZZLE_MODES = nemotronEffortModes("Nemotron Labs 3 Puzzle 75B", "low_effort");
const NEMOTRON3_ULTRA_MODES = nemotronEffortModes("Nemotron 3 Ultra 550B", "medium_effort");
const NEMOTRON35_BOLT74_MODES = nemotronEffortModes("Nemotron 3.5 Bolt 74B", "medium_effort");
const NEMOTRON35_LIGHTNING_MODES = hybrid("Nemotron 3.5 Lightning 30B", { top_p: 0.95 });
const FALCON_H1R_MODES = thinkOnly("Falcon-H1R 7B", { temperature: 0.6, top_p: 0.95 });
// Cohere: reasoning follows `reasoning` (on unless reasoning_effort is "none").
const NORTH_MINI_CODE_MODES: ModelModeSet = {
  familyLabel: "North Mini Code 1.0", defaultMode: "Think", preserveReasoning: true,
  modes: {
    Think: { ...sampling({ top_p: 0.95 }), chat_template_kwargs: { reasoning: true } },
    "No Think": { ...sampling({ top_p: 0.95 }), chat_template_kwargs: { reasoning: false } },
  },
};
const OLMO3_INSTRUCT_MODES = instructOnly("Olmo 3 Instruct", { temperature: 0.6, top_p: 0.95 });
const OLMO3_THINK_MODES = thinkOnly("Olmo 3 Think", { temperature: 0.6, top_p: 0.95 });
// DeepSeek V3.1: hybrid through the template's `thinking` flag (default off).
const DEEPSEEK_V31_MODES: ModelModeSet = {
  familyLabel: "DeepSeek V3.1", defaultMode: "Think", preserveReasoning: true,
  modes: {
    Think: { ...sampling({ temperature: 0.6, top_p: 0.95 }), chat_template_kwargs: { thinking: true } },
    "No Think": { ...sampling({ temperature: 0.6, top_p: 0.95 }), chat_template_kwargs: { thinking: false } },
  },
};
const DEEPSEEK_R1_0528_MODES = thinkOnly("DeepSeek R1 0528", { temperature: 0.6, top_p: 0.95 });
const KIMI_K2_THINKING_MODES = thinkOnly("Kimi K2 Thinking", {});
const KIMI_K2_INSTRUCT_MODES = instructOnly("Kimi K2 Instruct 0905", { temperature: 0.6 });
// Z.ai: GLM-4.7/-Flash and 5.1 1.0/.95; GLM-4.6 adds top-k 40; Z1 .6/.95/40.
const GLM47_FLASH_MODES = hybrid("GLM-4.7-Flash", { top_p: 0.95 });
const GLM47_MODES = hybrid("GLM-4.7", { top_p: 0.95 });
const GLM46_MODES = hybrid("GLM-4.6", { top_p: 0.95, top_k: 40 });
const GLM_Z1_MODES = thinkOnly("GLM-Z1 0414", { temperature: 0.6, top_p: 0.95, top_k: 40 });
const GLM51_MODES = hybrid("GLM-5.1", { top_p: 0.95 });
// GLM-5.2's template accepts reasoning_effort high, else max.
const GLM52_MODES = effortModes("GLM-5.2", ["max", "high"], "max", sampling({ top_p: 0.95 }), { enable_thinking: true });
GLM52_MODES.preserveReasoning = true;
// GLM-5.4: 1.0/.95; reasoning_effort low | high, anything else is Max. The
// template always opens <think> (no off switch) and keeps earlier reasoning
// unless clear_thinking is set.
const GLM54_MODES = effortModes("GLM-5.4", ["max", "high", "low"], "max", sampling({ top_p: 0.95 }), { clear_thinking: false });
GLM54_MODES.preserveReasoning = true;
GLM52_MODES.modes["No Think"] = { ...sampling({ top_p: 0.95 }), chat_template_kwargs: { enable_thinking: false } };
const BITNET_2B4T_MODES = instructOnly("BitNet b1.58 2B4T", { temperature: 0.6, top_p: 0.9 });
// LG: EXAONE 4.5 1.0/.95, presence 1.5; K-EXAONE 1.0/.95, presence 0.
const EXAONE45_MODES = hybrid("EXAONE 4.5 33B", { top_p: 0.95, presence_penalty: 1.5 });
const K_EXAONE_MODES = hybrid("K-EXAONE", { top_p: 0.95 });
// inclusionAI Ling 3.x: 3.0-flash .6/.95/20; 3.1-flash 1.0/.95/20.
const LING30_FLASH_MODES = hybrid("Ling-3.0-flash", { temperature: 0.6, top_p: 0.95, top_k: 20 });
const LING31_FLASH_MODES = hybrid("Ling-3.1-flash", { top_p: 0.95, top_k: 20 });
// Ling-3.2-air and the vision model Ling-3.0-flash-VL: generation_config
// 1.0/.95/20, enable_thinking on by default.
const LING32_AIR_MODES = hybrid("Ling-3.2-air", { top_p: 0.95, top_k: 20 });
const LING30_FLASH_VL_MODES = hybrid("Ling-3.0-flash-VL", { top_p: 0.95, top_k: 20 });
// Ling-3.0-tiny (7.9B-A1.3B): card and generation_config 1.0/.95/20 in both
// modes; enable_thinking, on by default.
const LING30_TINY_MODES = hybrid("Ling-3.0-tiny", { top_p: 0.95, top_k: 20 });
const DOTS_LLM1_MODES = instructOnly("dots.llm1.inst", { temperature: 0.7, top_p: 0.8 });
// Arcee: AFM .5/.95/50, repeat 1.1; Trinity Mini .15/.75/50, min-p .06;
// Large Preview .8/.8 (generation_config); Large Thinking .45–.6
// recommended, .6 in the card's example.
const AFM45_MODES = instructOnly("AFM-4.5B", { temperature: 0.5, top_p: 0.95, top_k: 50, repetition_penalty: 1.1 });
const TRINITY_MINI_MODES = instructOnly("Trinity Mini", { temperature: 0.15, top_p: 0.75, top_k: 50, min_p: 0.06 });
const TRINITY_LARGE_PREVIEW_MODES = instructOnly("Trinity Large Preview", { temperature: 0.8, top_p: 0.8 });
const TRINITY_LARGE_THINKING_MODES = thinkOnly("Trinity Large Thinking", { temperature: 0.6, top_p: 0.95, top_k: 50 });
// poolside Laguna generation_config; the template defaults thinking off.
const LAGUNA_XS2_MODES = hybrid("Laguna XS.2", {});
const LAGUNA_21_MODES = hybrid("Laguna 2.1 (XS / S)", { top_k: 20 });
const LAGUNA_M1_MODES = hybrid("Laguna M.1", {});
// Baidu ERNIE 4.5 generation_config.
const ERNIE45_THINKING_MODES = thinkOnly("ERNIE-4.5 21B-A3B Thinking", { temperature: 0.6, top_p: 0.95 });
const ERNIE45_PT_MODES = instructOnly("ERNIE-4.5 PT", { temperature: 0.8, top_p: 0.8 });
// ERNIE-5.5-Flash-Preview: generation_config 1.0/.95. The card: thinking on by
// default, reasoning_effort low | medium | high (default high), off with
// enable_thinking: false. Radiance's template (deploy/chat-templates) honours
// both and replays earlier turns' reasoning.
const ERNIE55_FLASH_MODES = effortModes("ERNIE-5.5-Flash", ["high", "medium", "low"], "high",
  sampling({ top_p: 0.95 }), { enable_thinking: true });
ERNIE55_FLASH_MODES.preserveReasoning = true;
ERNIE55_FLASH_MODES.modes["No Think"] = { ...sampling({ top_p: 0.95 }), chat_template_kwargs: { enable_thinking: false } };
// Tencent Hy3: reasoning_effort no_think (template default) | low | high; .9/1.
const HY3_MODES: ModelModeSet = {
  familyLabel: "Hy3", defaultMode: "No Think", preserveReasoning: true,
  modes: {
    "Think (High)": { ...HY4_FLASH_SAMPLING, chat_template_kwargs: { reasoning_effort: "high" } },
    "Think (Low)": { ...HY4_FLASH_SAMPLING, chat_template_kwargs: { reasoning_effort: "low" } },
    "No Think": { ...HY4_FLASH_SAMPLING, chat_template_kwargs: { reasoning_effort: "no_think" } },
  },
};
const HY4_MODES: ModelModeSet = { ...HY4_FLASH_MODES, familyLabel: "Hy4" };
// Tencent Hy-Memory-30B-A3B, a memory-writer model: its template takes
// reasoning_effort high | low | no_think (default no_think). The card and repo
// publish no sampler (no generation_config), so sampling stays the user's.
// Like Hy3's, the template replays earlier turns' reasoning_content.
const HY_MEMORY_MODES: ModelModeSet = {
  familyLabel: "Hy-Memory 30B-A3B", defaultMode: "No Think", samplingFree: true, preserveReasoning: true,
  modes: {
    "Think (High)": { chat_template_kwargs: { reasoning_effort: "high" } },
    "Think (Low)": { chat_template_kwargs: { reasoning_effort: "low" } },
    "No Think": { chat_template_kwargs: { reasoning_effort: "no_think" } },
  },
};
const LFM25_8B_MODES = thinkOnly("LFM2.5 8B-A1B", { temperature: 0.2, top_k: 80, repetition_penalty: 1.05 });
// Zyphra ZAYA1: general 1.0/.95; agent and code .6/.95 (top-k disabled).
const ZAYA1_MODES: ModelModeSet = {
  familyLabel: "ZAYA1 8B", defaultMode: "Think (General)", preserveReasoning: true,
  modes: {
    "Think (General)": { ...sampling({ top_p: 0.95 }), chat_template_kwargs: { enable_thinking: true } },
    "Think (Coding)": { ...sampling({ temperature: 0.6, top_p: 0.95 }), chat_template_kwargs: { enable_thinking: true } },
    "No Think": { ...sampling({ top_p: 0.95 }), chat_template_kwargs: { enable_thinking: false } },
  },
};
// ByteDance Seed-OSS: 1.1/.95; thinking_budget 0 answers directly, -1 (the
// template default, set explicitly against server defaults) is unlimited.
const SEED_OSS_MODES: ModelModeSet = {
  familyLabel: "Seed-OSS 36B", defaultMode: "Think", preserveReasoning: true,
  modes: {
    Think: { ...sampling({ temperature: 1.1, top_p: 0.95 }), chat_template_kwargs: { thinking_budget: -1 } },
    "No Think": { ...sampling({ temperature: 1.1, top_p: 0.95 }), chat_template_kwargs: { thinking_budget: 0 } },
  },
};
// Swiss AI Apertus: .8/.9. The template's deliberation switch is off by default
// and the cards never describe a reasoning mode, so the profile leaves it off.
const APERTUS_MODES = instructOnly("Apertus Instruct", { temperature: 0.8, top_p: 0.9 });
// Apertus v1.5: thinking is off by default and toggled with enable_thinking;
// the card says tool calling is unsupported while thinking, so No Think is the
// default. Its template and generation_config are gated and the public card
// names no sampler, so the modes leave sampling to the user's settings.
const APERTUS15_MODES: ModelModeSet = {
  familyLabel: "Apertus v1.5", defaultMode: "No Think", samplingFree: true,
  modes: {
    Think: { chat_template_kwargs: { enable_thinking: true } },
    "No Think": { chat_template_kwargs: { enable_thinking: false } },
  },
};
// MiniMax: M2.x always reasons (1.0/.95/40); M3 thinking_mode enabled /
// adaptive (template default) / disabled at 1.0/.95.
const MINIMAX_M2_MODES = thinkOnly("MiniMax M2", { top_p: 0.95, top_k: 40 });
const MINIMAX_M3_MODES: ModelModeSet = {
  familyLabel: "MiniMax M3", defaultMode: "Think (Adaptive)", preserveReasoning: true,
  modes: {
    Think: { ...sampling({ top_p: 0.95 }), chat_template_kwargs: { thinking_mode: "enabled" } },
    "Think (Adaptive)": { ...sampling({ top_p: 0.95 }), chat_template_kwargs: { thinking_mode: "adaptive" } },
    "No Think": { ...sampling({ top_p: 0.95 }), chat_template_kwargs: { thinking_mode: "disabled" } },
  },
};
// MiniMax-M3.1-Flash replaces thinking_mode with reasoning_effort (low … max)
// at 1.0/.95. Neither the card nor the template names a default level or an off
// switch, so High is this extension's choice.
const MINIMAX_M31_FLASH_MODES = effortModes("MiniMax M3.1 Flash", ["max", "xhigh", "high", "medium", "low"], "high",
  sampling({ top_p: 0.95 }));
MINIMAX_M31_FLASH_MODES.preserveReasoning = true;
// Mistral cards. Small 4's "none" may use 0.0–0.7; .7 is the card's reasoning value.
const MISTRAL_SMALL32_MODES = instructOnly("Mistral Small 3.2", { temperature: 0.15 });
const DEVSTRAL_SMALL2_MODES = instructOnly("Devstral Small 2", { temperature: 0.15 });
const MINISTRAL3_14B_REASONING_MODES = thinkOnly("Ministral 3 14B Reasoning", { top_p: 0.95 });
const MINISTRAL3_REASONING_MODES = thinkOnly("Ministral 3 Reasoning (3B / 8B)", { temperature: 0.7, top_p: 0.95 });
function mistralNoneHigh(label: string, o: ModelModeParams, defaultMode: string): ModelModeSet {
  return {
    familyLabel: label, defaultMode, preserveReasoning: true, mistralTokenizer: true,
    modes: {
      "Think (High)": { ...sampling(o), chat_template_kwargs: { reasoning_effort: "high" } },
      "No Think": { ...sampling(o), chat_template_kwargs: { reasoning_effort: "none" } },
    },
  };
}
const LEANSTRAL15_MODES = mistralNoneHigh("Leanstral 1.5", {}, "Think (High)");
const MISTRAL_SMALL4_MODES = mistralNoneHigh("Mistral Small 4", { temperature: 0.7 }, "No Think");
const MISTRAL_LARGE4_MODES = effortModes("Mistral Large 4", ["high", "medium", "low"], "high", sampling({ top_p: 0.95 }));
MISTRAL_LARGE4_MODES.preserveReasoning = true;
MISTRAL_LARGE4_MODES.mistralTokenizer = true;
// Mistral 5 (NemoChonk) Nano and Flash Preview: both cards give 1/1, min-p .005
// and reasoning_effort low | high | max (default high). There is no off switch:
// llama.cpp's and Radiance's templates raise on any other effort. Both replay
// earlier [THINK] blocks in the history, so reasoning is preserved.
function mistral5Modes(label: string): ModelModeSet {
  const set = effortModes(label, ["max", "high", "low"], "high", sampling({ min_p: 0.005 }));
  set.preserveReasoning = true;
  set.mistralTokenizer = true;
  return set;
}
const MISTRAL5_NANO_MODES = mistral5Modes("Mistral 5 Nano Preview");
const MISTRAL5_FLASH_MODES = mistral5Modes("Mistral 5 Flash Preview");
/** The `nemochonk` architecture fallback: Nano and Flash share the recipe and template. */
const MISTRAL5_MODES = mistral5Modes("Mistral 5 Preview");
const MIMO_V2_MODES = hybrid("MiMo V2.5 / V2.6", { top_p: 0.95 });
// StepFun Step-3.5-Flash: chat .6/.95; reasoning and agent 1.0/.95.
const STEP35_FLASH_MODES: ModelModeSet = {
  familyLabel: "Step-3.5-Flash", defaultMode: "Think (Agent)", preserveReasoning: true,
  modes: {
    "Think (Agent)": { ...sampling({ top_p: 0.95 }), chat_template_kwargs: {} },
    "Think (Chat)": { ...sampling({ temperature: 0.6, top_p: 0.95 }), chat_template_kwargs: {} },
  },
};
const NANBEIGE42_MODES = hybrid("Nanbeige4.2 3B", { temperature: 0.6, top_p: 0.95, top_k: 20 },
  { temperature: 0.6, top_p: 0.95, top_k: 20 }, { preserve_thinking: true });
// IFM K2-Horizon: "always high"; medium and low trade accuracy for speed.
const K2_HORIZON_MODES = effortModes("K2-Horizon", ["high", "medium", "low"], "high", sampling({ top_p: 0.95 }));
K2_HORIZON_MODES.preserveReasoning = true;
// Reflection Beam: generation_config .7/.99; effort ladder defaults to max.
const BEAM1_MODES = effortModes("Beam 1.0", ["max", "xhigh", "high", "medium", "low", "minimal"], "max",
  sampling({ temperature: 0.7, top_p: 0.99 }));
BEAM1_MODES.preserveReasoning = true;
// Aleph Alpha Kolibri / Bienenelfe: 1.0/.97/128; effort none | low | medium | high.
const KOLIBRI1_MODES = effortModes("Kolibri-1", ["high", "medium", "low"], "high",
  sampling({ top_p: 0.97, top_k: 128 }), { enable_thinking: true });
KOLIBRI1_MODES.preserveReasoning = true;
KOLIBRI1_MODES.modes["No Think"] = { ...sampling({ top_p: 0.97, top_k: 128 }), chat_template_kwargs: { reasoning_effort: "none" } };
// Bienenelfe 1.1 and Mini share one template and generation_config: 1.0/.99/128,
// same efforts. The official 1.1 GGUF still says `kolibri1` / "Kolibri 1.1";
// Mini's says `bienenelfe1` / "Bienenelfe-Mini".
const BIENENELFE11_MODES = effortModes("Bienenelfe 1.1 / Mini", ["high", "medium", "low"], "high",
  sampling({ top_p: 0.99, top_k: 128 }), { enable_thinking: true });
BIENENELFE11_MODES.preserveReasoning = true;
BIENENELFE11_MODES.modes["No Think"] = { ...sampling({ top_p: 0.99, top_k: 128 }), chat_template_kwargs: { reasoning_effort: "none" } };
const RIPPLE65_MODES = thinkOnly("Ripple 65B Preview", { top_p: 0.95 });
const LIMITE_MODES = instructOnly("Limite 1B Violetto", { temperature: 0.6, top_p: 0.95 });
const XING40_MODES = hybrid("Xing4.0 29B-A4B", { top_p: 0.95, repetition_penalty: 1.05 });
// Lernex Metis-1.6 Logos: thinking .8/.95/20, repeat 1.05; direct .3/.95/20.
const METIS16_LOGOS_MODES = hybrid("Metis-1.6 Logos", { temperature: 0.8, top_p: 0.95, top_k: 20, repetition_penalty: 1.05 },
  { temperature: 0.3, top_p: 0.95, top_k: 20 });
const MINICPM5_1B_MODES = hybrid("MiniCPM5 1B", { temperature: 0.9, top_p: 0.95 }, { temperature: 0.7, top_p: 0.95 });

// NVIDIA Nemotron-Labs-Cascade-3-30B-A3B: 1.0/.95 for both modes, earlier
// reasoning kept (the card's server default).
const CASCADE3_MODES = hybrid("Nemotron Labs Cascade 3 30B", { top_p: 0.95 }, { top_p: 0.95 },
  { truncate_history_thinking: false });
/** Fine-tunes on Qwen3.8's template (xhigh | medium | low, or off): 1.0/.95/20 in every mode. */
function qwen38TemplateModes(label: string): ModelModeSet {
  const recipe = sampling({ top_p: 0.95, top_k: 20 });
  const set = effortModes(label, ["xhigh", "medium", "low"], "xhigh", recipe, { enable_thinking: true, preserve_thinking: true });
  set.preserveReasoning = true;
  set.modes["No Think"] = { ...recipe, chat_template_kwargs: { enable_thinking: false } };
  return set;
}
const MATILDA_QUOKKA_MODES = qwen38TemplateModes("Matilda Quokka 1 40B");
const HEMMINGWAY15_MODES = qwen38TemplateModes("Hemmingway 1.5");
const AGENT_VENUS_125_MODES = qwen38TemplateModes("Agent-Venus 125B-A6B");
// Qwen4 fine-tunes whose own cards publish the recipe. Swift keeps Qwen4's
// template byte for byte, Agent-Venus changes only its default effort; both
// recommend XHigh at 1.0/.95/20.
const SWIFT_QWEN4_MODES: ModelModeSet = { ...QWEN4_MODES, familyLabel: "Swift Qwen4 35B-A3B", defaultMode: "Think (XHigh)" };
const AGENT_VENUS_35_MODES: ModelModeSet = {
  ...QWEN4_MODES, familyLabel: "Agent-Venus 35B-A3B", defaultMode: "Think (XHigh)",
  modes: { ...QWEN4_MODES.modes, "No Think": { ...sampling({ top_p: 0.95, top_k: 20 }),
    chat_template_kwargs: { enable_thinking: false, reasoning_effort: "off" } } },
};
// Terminus-1: greedy generation_config; Spark's effort levels high | low and an off switch.
const TERMINUS1_MODES = effortModes("Terminus 1", ["high", "low"], "high", sampling({ temperature: 0 }), { enable_thinking: true });
TERMINUS1_MODES.preserveReasoning = true;
TERMINUS1_MODES.modes["No Think"] = { ...sampling({ temperature: 0 }), chat_template_kwargs: { enable_thinking: false } };
// Quark 150M: trained on its own samples at temperature 1; the GGUF card runs it without thinking.
const QUARK_MODES: ModelModeSet = { ...hybrid("Quark 150M", {}), defaultMode: "No Think" };
// MiniCPM-o 5.5: generation_config .6/.95/20 with enable_thinking false.
const MINICPM_O55_MODES: ModelModeSet = {
  ...hybrid("MiniCPM-o 5.5", { temperature: 0.6, top_p: 0.95, top_k: 20 }), defaultMode: "No Think",
};
// Mage-VL-Cowork (computer use): the card's OSWorld recipe, .7/.8.
const MAGE_VL_COWORK_MODES = hybrid("Mage-VL Cowork", { temperature: 0.7, top_p: 0.8 });

interface NamedCheckpoint {
  name: RegExp;
  profile: ModelModeSet;
  /** An exact (lowercased) GGUF `general.name` that also identifies the checkpoint. */
  metadataName?: RegExp;
}

/** Checkpoints matched by {@link classifyCheckpointByFile} / {@link classifyCheckpointByMetadata}: base name plus publishing suffixes only. */
const NAMED_CHECKPOINTS: ReadonlyArray<NamedCheckpoint> = [
  // Swift before Qwen4, whose name it contains. Strata calls it UkisAI, after its
  // author: `Qwen Qwen4-35B-A3B UkisAI-GSQ-RCO-IQ3_S`; Radiance files drop the size.
  { name: /swift[-_ ]qwen4(?:[-_ ]35b[-_ ]a3b)?|(?:qwen (?=qwen))?qwen4[-_ ]35b[-_ ]a3b[-_ ](?:ukisai|swift)/, profile: SWIFT_QWEN4_MODES },
  { name: /agent[-_ ]venus[-_ ]35b[-_ ]?a3b/, profile: AGENT_VENUS_35_MODES },
  { name: /agent[-_ ]venus[-_ ]125b[-_ ]?a6b/, profile: AGENT_VENUS_125_MODES },
  // Strata labels it `Qwen Qwen4-35B-A3B …`; Compact, Balanced and Ultra are its own quantizations.
  { name: /(?:qwen (?=qwen))?qwen[-_ ]?4[-_ ]35b[-_ ]a3b(?:[-_ ](?:compact|balanced|ultra)(?=$|[-_ .:]))?/, profile: QWEN4_MODES },
  { name: /ergo/, profile: ERGO_MODES },
  { name: /minicpm[-_ ]?5[-_ ]15b[-_ ]a2[._]5b/, profile: MINICPM5_MOE_MODES },
  // `-text`: the published text-only GGUF conversions embed the same template.
  { name: /apertus[-_ ]v?1[._]5[-_ ](?:8b|70b)(?:[-_ ]text)?/, profile: APERTUS15_MODES },
  { name: /nanbeige[-_ ]?4[._]3[-_ ]33b/, profile: NANBEIGE43_MODES },
  // The official 3B GGUF reports `general.name = Nanbeige4.3 3B AA`.
  { name: /nanbeige[-_ ]?4[._]3[-_ ]3b/, profile: NANBEIGE43_3B_MODES, metadataName: /^nanbeige4\.3 3b aa$/ },
  { name: /raon[-_ ]?1[-_ ]mini/, profile: RAON1_MINI_MODES },
  // Only AngelSlim publishes these two mixes; the first match decides. Strata
  // serves Hy4.1 as `hy4-flash-*`, labelled `Tencent Hy4.1-Flash …`; Radiance
  // files also spell it `hy41-flash`.
  { name: /(?:tencent )?hy[-_ ]?4(?:[._]?1)?[-_ ]flash[-_ ]iq2[-_](?:ch|ah)/, profile: HY41_FLASH_ANGELSLIM_MODES },
  { name: /(?:tencent )?hy[-_ ]?4[._]?1[-_ ]flash/, profile: HY41_FLASH_MODES },
  { name: /hy[-_ ]?4[-_ ]flash/, profile: HY4_FLASH_MODES },
  // Architecture survey. A name that prefixes another (GLM-4.7 / -Flash,
  // Hy4 / -flash) is listed after it: the first match decides.
  // Llama 3.x sizes whose generation_config was read (3.1-70B's mirror is gated).
  { name: /(?:meta[-_ ])?llama[-_ ]?3[._](?:1[-_ ]8b|2[-_ ][13]b|3[-_ ]70b)[-_ ]instruct/, profile: LLAMA3_INSTRUCT_MODES },
  { name: /(?:meta[-_ ])?llama[-_ ]?4[-_ ](?:scout[-_ ]17b[-_ ]16e|maverick[-_ ]17b[-_ ]128e)[-_ ]instruct/, profile: LLAMA4_MODES },
  { name: /gemma[-_ ]?3[-_ ](?:1|4|12|27)b[-_ ]it(?:[-_ ]qat)?/, profile: GEMMA3_MODES },
  { name: /gemma[-_ ]?3n[-_ ]e[24]b[-_ ]it/, profile: GEMMA3N_MODES },
  { name: /qwen3[-_ ]?vl[-_ ](?:2b|4b|8b|32b|30b[-_ ]a3b|235b[-_ ]a22b)[-_ ]instruct/, profile: QWEN3_VL_INSTRUCT_MODES },
  { name: /qwen3[-_ ]?vl[-_ ](?:2b|4b|8b)[-_ ]thinking/, profile: QWEN3_VL_THINKING_SMALL_MODES },
  { name: /qwen3[-_ ]?vl[-_ ](?:32b|30b[-_ ]a3b|235b[-_ ]a22b)[-_ ]thinking/, profile: QWEN3_VL_THINKING_LARGE_MODES },
  { name: /qwen3[-_ ]next[-_ ]80b[-_ ]a3b[-_ ]instruct/, profile: QWEN3_NEXT_INSTRUCT_MODES },
  { name: /qwen3[-_ ]next[-_ ]80b[-_ ]a3b[-_ ]thinking/, profile: QWEN3_NEXT_THINKING_MODES },
  { name: /phi[-_ ]?4[-_ ]mini[-_ ]reasoning/, profile: PHI4_MINI_REASONING_MODES },
  { name: /phi[-_ ]?4[-_ ]reasoning(?:[-_ ]plus)?/, profile: PHI4_REASONING_MODES },
  { name: /llama[-_ ]3[._]3[-_ ]nemotron[-_ ]super[-_ ]49b[-_ ]v1[._]5/, profile: NEMOTRON_SUPER_49B_MODES },
  { name: /(?:nvidia[-_ ])?nemotron[-_ ]nano[-_ ]9b[-_ ]v2/, profile: NEMOTRON_NANO_9B_V2_MODES },
  { name: /(?:nvidia[-_ ])?nemotron[-_ ]3[-_ ]super[-_ ]120b[-_ ]a12b/, profile: NEMOTRON3_SUPER_MODES },
  { name: /(?:nvidia[-_ ])?nemotron[-_ ]labs[-_ ]3[-_ ]puzzle[-_ ]75b[-_ ]a9b/, profile: NEMOTRON3_PUZZLE_MODES },
  { name: /(?:nvidia[-_ ])?nemotron[-_ ]3[-_ ]ultra[-_ ]550b[-_ ]a55b/, profile: NEMOTRON3_ULTRA_MODES },
  { name: /(?:nvidia[-_ ])?nemotron[-_ ]3[._]5[-_ ]bolt[-_ ]74b[-_ ]a9b/, profile: NEMOTRON35_BOLT74_MODES },
  { name: /(?:nvidia[-_ ])?(?:nemotron[-_ ](?:labs[-_ ])?)?cascade[-_ ]?3(?:[-_ ]30b[-_ ]a3b)?/, profile: CASCADE3_MODES },
  { name: /(?:nvidia[-_ ])?nemotron[-_ ]3[._]5[-_ ]lightning[-_ ]30b[-_ ]a3b/, profile: NEMOTRON35_LIGHTNING_MODES },
  { name: /falcon[-_ ]h1r[-_ ]7b/, profile: FALCON_H1R_MODES },
  { name: /north[-_ ]mini[-_ ]code[-_ ]1[._]0/, profile: NORTH_MINI_CODE_MODES },
  { name: /olmo[-_ ]3(?:[._]1)?[-_ ](?:7|32)b[-_ ]instruct/, profile: OLMO3_INSTRUCT_MODES },
  { name: /olmo[-_ ]3(?:[._]1)?[-_ ](?:7|32)b[-_ ]think/, profile: OLMO3_THINK_MODES },
  { name: /deepseek[-_ ]v3[._]1/, profile: DEEPSEEK_V31_MODES },
  { name: /deepseek[-_ ]r1[-_ ]0528/, profile: DEEPSEEK_R1_0528_MODES },
  { name: /kimi[-_ ]k2[-_ ]thinking/, profile: KIMI_K2_THINKING_MODES },
  { name: /kimi[-_ ]k2[-_ ]instruct[-_ ]0905/, profile: KIMI_K2_INSTRUCT_MODES },
  { name: /glm[-_ ]4[._]7[-_ ]flash/, profile: GLM47_FLASH_MODES },
  { name: /glm[-_ ]4[._]7/, profile: GLM47_MODES },
  { name: /glm[-_ ]4[._]6/, profile: GLM46_MODES },
  { name: /glm[-_ ]z1[-_ ](?:9|32)b[-_ ]0414/, profile: GLM_Z1_MODES },
  { name: /glm(?:[-_ ]?5[._]4|54)/, profile: GLM54_MODES },
  { name: /glm[-_ ]5[._]2/, profile: GLM52_MODES },
  { name: /glm[-_ ]5[._]1/, profile: GLM51_MODES },
  { name: /bitnet[-_ ]b1[._]58[-_ ]2b[-_ ]4t/, profile: BITNET_2B4T_MODES },
  { name: /exaone[-_ ]4[._]5[-_ ]33b/, profile: EXAONE45_MODES },
  { name: /k[-_ ]exaone[-_ ](?:236b[-_ ]a23b|2[._]0[-_ ]750b[-_ ]a37b)/, profile: K_EXAONE_MODES },
  // Strata: `inclusionAI Ling-3.2-Air SQ-96`, its own quantization.
  { name: /(?:inclusionai )?ling[-_ ]3[._]2[-_ ]air(?:[-_ ]sq[-_]96)?/, profile: LING32_AIR_MODES },
  { name: /ling[-_ ]3[._]0[-_ ]flash[-_ ]vl/, profile: LING30_FLASH_VL_MODES },
  { name: /ling[-_ ]3[._]0[-_ ]flash/, profile: LING30_FLASH_MODES },
  { name: /ling[-_ ]3[._]1[-_ ]flash/, profile: LING31_FLASH_MODES },
  { name: /ling[-_ ]3[._]0[-_ ]tiny/, profile: LING30_TINY_MODES },
  { name: /dots[._]llm1[._]inst/, profile: DOTS_LLM1_MODES },
  { name: /afm[-_ ]4[._]5b/, profile: AFM45_MODES },
  { name: /trinity[-_ ]mini/, profile: TRINITY_MINI_MODES },
  { name: /trinity[-_ ]large[-_ ]thinking/, profile: TRINITY_LARGE_THINKING_MODES },
  { name: /trinity[-_ ]large[-_ ]preview/, profile: TRINITY_LARGE_PREVIEW_MODES },
  { name: /laguna[-_ ]xs[._]2/, profile: LAGUNA_XS2_MODES },
  { name: /laguna[-_ ](?:xs|s)[-_ ]?2[._]1/, profile: LAGUNA_21_MODES },
  { name: /laguna[-_ ]m[._]1/, profile: LAGUNA_M1_MODES },
  { name: /ernie[-_ ]4[._]5[-_ ]21b[-_ ]a3b[-_ ]thinking/, profile: ERNIE45_THINKING_MODES },
  { name: /ernie[-_ ]4[._]5[-_ ](?:0[._]3b|21b[-_ ]a3b|300b[-_ ]a47b)[-_ ]pt/, profile: ERNIE45_PT_MODES },
  { name: /hy[-_ ]memory[-_ ]30b[-_ ]a3b/, profile: HY_MEMORY_MODES },
  // Radiance spells the architecture `ernie55` (`ernie55-iqr-v4.rad`); it serves only the Flash Preview.
  // Strata's own quantizations are `SQ-10`, `SQ-15` and `SQ-20`.
  { name: /inkling[-_ ]?2[-_ ]mini(?:[-_ ]sq[-_](?:10|15|20)(?=$|[-_ .:]))?/, profile: INKLING_2_MINI_MODES },
  { name: /ernie(?:[-_ ]5[._]5[-_ ]flash|55(?:[-_ ]flash)?)(?:[-_ ]preview)?/, profile: ERNIE55_FLASH_MODES },
  // GLM-5.3 and Spark X2.x: strict, so a fine-tune (`glm53-flash-uncensored.rad`)
  // is a variant. Radiance spells them `glm53-flash` and `spark-x26-4b`. The
  // Flash entry precedes the full model, whose name prefixes it.
  { name: /glm(?:[-_ ]?5[._]3|53)[-_ ]flash/, profile: GLM53_MODES },
  { name: /glm(?:[-_ ]?5[._]3|53)/, profile: GLM53_FULL_MODES },
  { name: /spark[-_ ]?(?:x?2[._]6|x26)(?:[-_ ]\d+(?:[._]\d+)?b)?/, profile: SPARK26_MODES },
  { name: /spark[-_ ]?(?:x?2[._]5|x25)(?:[-_ ]\d+(?:[._]\d+)?b)?/, profile: SPARK25_MODES },
  { name: /hy[-_ ]?3/, profile: HY3_MODES },
  { name: /hy[-_ ]?4/, profile: HY4_MODES },
  { name: /lfm2[._]5[-_ ]8b[-_ ]a1b/, profile: LFM25_8B_MODES },
  { name: /zaya1[-_ ]8b/, profile: ZAYA1_MODES },
  { name: /seed[-_ ]oss[-_ ]36b[-_ ]instruct/, profile: SEED_OSS_MODES },
  { name: /apertus[-_ ](?:8b[-_ ]instruct[-_ ]2509|v1[._]1[-_ ]4b[-_ ]instruct)/, profile: APERTUS_MODES },
  { name: /minimax[-_ ]m2(?:[._][157])?/, profile: MINIMAX_M2_MODES },
  { name: /minimax[-_ ]m3[._]1[-_ ]flash/, profile: MINIMAX_M31_FLASH_MODES },
  { name: /minimax[-_ ]m3/, profile: MINIMAX_M3_MODES },
  { name: /mistral[-_ ]small[-_ ]3[._]2[-_ ]24b[-_ ]instruct[-_ ]2506/, profile: MISTRAL_SMALL32_MODES },
  { name: /devstral[-_ ]small[-_ ]2[-_ ]24b[-_ ]instruct[-_ ]2512/, profile: DEVSTRAL_SMALL2_MODES },
  { name: /ministral[-_ ]3[-_ ]14b[-_ ]reasoning[-_ ]2512/, profile: MINISTRAL3_14B_REASONING_MODES },
  { name: /ministral[-_ ]3[-_ ](?:3|8)b[-_ ]reasoning[-_ ]2512/, profile: MINISTRAL3_REASONING_MODES },
  { name: /leanstral[-_ ]1[._]5[-_ ]119b[-_ ]a6b/, profile: LEANSTRAL15_MODES },
  { name: /mistral[-_ ]small[-_ ]4[-_ ]119b[-_ ]2603/, profile: MISTRAL_SMALL4_MODES },
  { name: /mistral[-_ ]large[-_ ]4[-_ ]1t[-_ ]a52b/, profile: MISTRAL_LARGE4_MODES },
  // Mistral 5 (NemoChonk): strict, since fine-tunes (`-Uncensored`, `-abliterated`)
  // were published on release day. GGUF names may omit the size (`Nemochonk Nano`),
  // and the cards title them `Mistral 5 Nano` / `Mistral 5 Flash`.
  // Strata's label carries both names (`Mistral 5 Nano NemoChonk-Nano-95B-A7B GSQ-RCO-IQ3_S`)
  // beside an id without the size (`nemochonk-gsq-rco-iq3_s`); Ultra and Compact are its
  // own quantizations of the release.
  { name: /(?:mistral[-_ ]?5[-_ ]nano[-_ ](?=nemo))?(?:nemo[-_ ]?chonk|mistral[-_ ]?5)[-_ ]nano(?:[-_ ]95b(?:[-_ ]a7b)?)?(?:[-_ ]preview)?(?:[-_ ](?:ultra|compact)(?=$|[-_ .:]))?/, profile: MISTRAL5_NANO_MODES },
  { name: /(?:nemo[-_ ]?chonk|mistral[-_ ]?5)[-_ ]flash(?:[-_ ]422b[-_ ]a24b)?(?:[-_ ]preview)?/, profile: MISTRAL5_FLASH_MODES },
  { name: /mimo[-_ ]v2[._](?:5|6[-_ ](?:flash|pro)[-_ ](?:rl|mopd))/, profile: MIMO_V2_MODES },
  { name: /step[-_ ]3[._]5[-_ ]flash/, profile: STEP35_FLASH_MODES },
  { name: /nanbeige[-_ ]?4[._]2[-_ ]3b/, profile: NANBEIGE42_MODES },
  { name: /k2[-_ ]horizon[-_ ](?:7b|32b|mova[-_ ]36b[-_ ]a4b)/, profile: K2_HORIZON_MODES },
  { name: /beam[-_ ]1[._]0[-_ ]501b[-_ ]a23b/, profile: BEAM1_MODES },
  // Before Kolibri-1, which would otherwise claim "Kolibri 1.1" as its variant.
  { name: /(?:kolibri|bienenelfe)[-_ ]1[._]1|bienenelfe[-_ ]mini/, profile: BIENENELFE11_MODES },
  { name: /(?:kolibri|bienenelfe)[-_ ]1/, profile: KOLIBRI1_MODES },
  { name: /ripple[-_ ]65b[-_ ]preview/, profile: RIPPLE65_MODES },
  { name: /limite[-_ ]1b[-_ ]violetto/, profile: LIMITE_MODES },
  { name: /xing[-_ ]?4[._]0[-_ ]29b[-_ ]a4b/, profile: XING40_MODES },
  { name: /metis[-_ ]1[._]6[-_ ]logos/, profile: METIS16_LOGOS_MODES },
  { name: /minicpm[-_ ]?5[-_ ]1b/, profile: MINICPM5_1B_MODES },
  { name: /minicpm[-_ ]o[-_ ]5[._]5/, profile: MINICPM_O55_MODES },
  { name: /matilda[-_ ]quokka[-_ ]1(?:[-_ ]40b)?/, profile: MATILDA_QUOKKA_MODES },
  { name: /hemmingway[-_ ]1[._]5/, profile: HEMMINGWAY15_MODES },
  { name: /terminus[-_ ]1/, profile: TERMINUS1_MODES },
  { name: /quark[-_ ]150m[-_ ]1m[-_ ]rl/, profile: QUARK_MODES },
  { name: /mage[-_ ]vl[-_ ]cowork/, profile: MAGE_VL_COWORK_MODES },
  // Radiance file names that shorten the release. `deepseek41` alone is an
  // architecture, so something must follow it.
  { name: /deepseek(?:41(?:[-_ ]flash)?|[-_ ]v4[._]1[-_ ]flash)[-_ ]1214/, profile: DEEPSEEK41_1214_MODES },
  { name: /deepseek41(?:[-_ ]flash)?(?=[-_ .]\S)/, profile: DEEPSEEK41_MODES },
  { name: /muse15(?=[-_ .]\S)/, profile: GLIMMER15_THINKING_MODES },
];

const BONSAI2_MODES = effortModes("Ternary Bonsai 2 27B", ["xhigh", "medium"], "xhigh",
  { ...QWEN_THINK_SAMPLING, min_p: 0.05 }, { enable_thinking: true });
BONSAI2_MODES.modes["No Think"] = QWEN_NO_THINK;

/** Only actual model identity, excluding parent directories named for other models. */
/**
 * A bare `muse-glimmer` / `museglimmer` names neither Glimmer 1.0 nor 1.5,
 * which use different controls. Drop it per identity before the identities
 * are joined, so a served id `muse-glimmer` beside a renamed file cannot turn
 * the joined text into an unversioned (1.0) Glimmer name.
 */
function isBareGlimmerTag(value?: string): boolean {
  return !!value && /^muse[-_ ]?glimmer$/i.test((value.split(/[/\\]/).pop() ?? "").trim());
}

/** {@link haystack} for {@link namedProfile}: without bare Glimmer tags. */
function namedHaystack(caps?: ModelCapabilities, modelId?: string): string {
  const keep = (value?: string) => isBareGlimmerTag(value) ? undefined : value;
  return haystack(caps ? { ...caps, name: keep(caps.name), path: keep(caps.path) ?? "" } : undefined, keep(modelId));
}

function haystack(caps?: ModelCapabilities, modelId?: string): string {
  const basename = (value?: string) => value?.split(/[/\\]/).pop();
  return [caps?.name, basename(caps?.path), basename(modelId)].filter(Boolean).join(" ").toLowerCase()
    // GGUF publishers commonly prefix names with `author_`. Treat that as a
    // word boundary, while preserving numeric versions such as Qwen3_8.
    .replace(/(?<!\d)_|_(?!\d)/g, "-");
}

/**
 * One token of a GGUF publishing suffix: quant type, `UD`, `GGUF`, `MXFP4` (and
 * llama.cpp's `MXFP4_MOE` file type), a bundled `MTP` head, or ggml-org's `-old` rename.
 */
const CHECKPOINT_SUFFIX_TOKEN =
  /^(?:gguf|old|ud|mtp|bf16|f16|f32|fp8|fp16|mxfp4(?:_moe)?|nvfp4|[it]?q[1-8](?:_(?:\d+|k|s|m|l|xl|xs|xxs|nl))*)$/;
/**
 * Radiance `.rad` container tokens, from its data/recipes names and published
 * repos. Each names how the same weights are stored, never a retrained model:
 * - `rad`, `radiance`: the container or its publisher tag.
 * - IQR formats `iq2r`..`iq8r`, `iqr` and `iqr4` (docs/IQR.md); EXL3 trellis
 *   `exl3`; `ktq` (Knapsack Trellis Quant, EXL3-V3 with per-layer widths).
 * - Weight / activation widths: `w4a8`, `w4a16`, `w8a8`, `w4a8g`, codebook
 *   `w4nl64` / `w6nl` / `4nl`, `w5dn64`; asymmetric `u2`..`u8` (`u6e`: experts);
 *   GGUF-imported `q4k`, `q4kxl`, `iq3xxs`.
 * - int8 forms: `i8`, `int8`, `i8a8`, `i8a16`, `i8g` (grouped), `i8e` (experts), `i8vision`.
 * - Which tensors a format covers: `trunk`, `head`, `i8head`, `bf16trunk`,
 *   `bf16lite`, and the PLE table `bf16ple`, `i8ple`, `w4nlple`.
 * - BF16: `bf16dit`, `bf16x12`; `mxfp8`. Mixed 2-5 bit experts: `mx28`, `mx32`.
 * - Quantisers: `rtn`, `gptq`, `awq`, `autoround`.
 * - Bundled drafters: `df` / `df2` / `df21` (DFlash2), `dflash`, `dspark`.
 * - Recipe options: `protected` (high-energy experts left unquantised),
 *   `native` (the release's own encoding), `yarnN` (YaRN context scale),
 *   `keepN` (first N layers kept BF16), `hc8m` (hyper-connection mixing
 *   matrices in E4M3).
 */
const RADIANCE_SUFFIX_TOKEN =
  /^(?:rad|radiance|iq[1-8]?r|iqr\d|iq[1-4](?:xxs|xs|s|m)|mx[2-8]\d|exl[23]|ktq|i(?:nt)?8|i8(?:a8|a16|g|e|vision|head|ple)|w[2-8](?:a(?:8|16))?(?:g|nl|dn)?\d*|w4nlple|4nl|u[2-8]e?|q[2-8]k?(?:xl|[sml])?|bf16(?:ple|dit|trunk|lite|x\d+)?|trunk|head|mxfp8|rtn|gptq|awq|autoround|df\d{0,2}|dflash\d?|dspark\d?|protected|native|yarn\d+|keep\d+|hc8m)$/;
/**
 * Lemonade names a model after the backend recipe that serves the same
 * checkpoint (src/cpp/resources/server_models.json): `-NPU` ryzenai-llm,
 * `-ONNX` onnxruntime, `-Loom`, `-HRX` llamacpp-hrx, `-Strata`, `-vLLM`,
 * `-DS4`, `-Gufo`, `-Halogen`, `-TheNoise`.
 */
const RUNTIME_SUFFIX_TOKEN = /^(?:npu|onnx|loom|hrx|strata|vllm|ds4|gufo|halogen|thenoise)$/;
/**
 * Only after another suffix token: IQR / EXL3 versions (`iq4r-l-v4`, `exl3-v3`),
 * IQR sizes, KTQ's mean width (`ktq-v1-m365`: 3.65 bits), the tensor groups of a
 * split codebook (`iqr4-gu-w4nl-dn`) and a bundled picture reader.
 */
const RADIANCE_TRAILING_TOKEN = /^(?:v[1-4]|xs|xl|[sml]|m\d{3}|gu|dn|vision|vl)$/;
const SEPARATOR = /[-_ .:]/;

/**
 * Classify one identity (GGUF `general.name`, file path, or served/repo id)
 * against a checkpoint name. `base`: the checkpoint, optionally followed only
 * by publishing suffixes (quant type, `UD`, `GGUF`, split numbering, `:quant`
 * tag). `variant`: names the checkpoint plus anything else (-Thinking, -QAT,
 * a fine-tune prefix …), which may publish other samplers. Undefined when the
 * name does not appear as a whole word.
 */
function checkpointIdentity(identity: string | undefined, name: RegExp): "base" | "variant" | undefined {
  if (!identity) return undefined;
  const text = identity.toLowerCase().split(/[/\\]/).pop()!.trim();
  const hit = new RegExp(name.source).exec(text);
  if (!hit) return undefined;
  const after = text[hit.index + hit[0].length];
  if ((hit.index > 0 && !SEPARATOR.test(text[hit.index - 1])) || (after !== undefined && !SEPARATOR.test(after))) {
    return undefined; // Part of a longer word, e.g. "ergonomics".
  }
  // `Qwen_Qwen4-35B-A3B-Q4_K_M.gguf`: a publisher's `author_` prefix, not a fine-tune.
  // Re-uploads can chain them (`publisher_Nanbeige_Nanbeige4.3-33B`), and DevQuasar
  // writes `author.` (`mistralai.NemoChonk-Nano-95B-A7B-Preview.f16.gguf.Q4_K_M.gguf`).
  if (hit.index > 0 && !/^(?:[a-z0-9][a-z0-9.-]*[_.])+$/.test(text.slice(0, hit.index))) return "variant";
  const rest = text.slice(hit.index + hit[0].length)
    .replace(/\.(?:gguf|rad)$/, "")
    .replace(/[-_]\d{5}-of-\d{5}$/, "")
    // A bundled MTP head: `Q4_K_M_MTP_Q8_0` → `Q4_K_M MTP Q8_0`.
    .replace(/_mtp(?:_|$)/g, " mtp ")
    // ISTA-DASLab's quantization, only as the whole pair: `…-GSQ-RCO-IQ3_S`.
    .replace(/(^|[-\s.])gsq[-_]rco(?=$|[-\s.:])/g, "$1")
    // A measured size (`iq8r-4.71bpw`) and the date of a bundled DFlash2 drafter (`df2-1215`).
    .replace(/(^|[-_\s.])\d+(?:\.\d+)?bpw(?=$|[-_\s.:])/g, "$1")
    .replace(/((?:^|[-_\s.])(?:df|dflash)2)-1215(?=$|[-_\s.:])/g, "$1")
    // Display names bracket the quant: llama-swap's `Qwen4 35B-A3B (Q4_K_M)`.
    .replace(/[()[\]]/g, " ")
    .replace(/^_/, "");
  return rest.split(/[-\s:.]+/).filter(Boolean).every((token, i) => CHECKPOINT_SUFFIX_TOKEN.test(token)
    || RADIANCE_SUFFIX_TOKEN.test(token) || RUNTIME_SUFFIX_TOKEN.test(token)
    || (i > 0 && RADIANCE_TRAILING_TOKEN.test(token))) ? "base" : "variant";
}

type CheckpointMatch = { kind: "base" | "variant"; nameSource: "file" | "metadata" };

/**
 * Where the file name or id names the checkpoint, it decides; GGUF
 * `general.name` only when they do not (official GGUFs carry names such as
 * `MiniCPM5-15B-A2.5B-job1616654-iter000164` or `Huggingface`). The caller
 * tries the file name against every checkpoint before any metadata, so a
 * fine-tune file (`Kolibri-1-abliterated`) that kept its base `general.name`
 * ("Kolibri 1.1") is not claimed by a neighbouring checkpoint's metadata.
 */
function classifyCheckpointByFile(caps: ModelCapabilities | undefined, modelId: string | undefined,
  { name }: NamedCheckpoint): CheckpointMatch | undefined {
  const byFile = [caps?.path, modelId].map(identity => checkpointIdentity(identity, name));
  if (byFile.includes("variant")) return { kind: "variant", nameSource: "file" };
  if (byFile.includes("base")) return { kind: "base", nameSource: "file" };
  return undefined;
}

function classifyCheckpointByMetadata(caps: ModelCapabilities | undefined, _modelId: string | undefined,
  { name, metadataName }: NamedCheckpoint): CheckpointMatch | undefined {
  if (metadataName && caps?.name && metadataName.test(caps.name.trim().toLowerCase())) {
    return { kind: "base", nameSource: "metadata" };
  }
  const byMetadata = checkpointIdentity(caps?.name, name);
  return byMetadata ? { kind: byMetadata, nameSource: "metadata" } : undefined;
}

function namedProfile(h: string): ModelModeSet | undefined {
  const groot = /\bgroot[-_ ](19b[-_ ]a3b|65b[-_ ]a6b|238b[-_ ]a18b|280b[-_ ]a16b)[-_ ]261023(?=$|[.\s]|[-_](?:gguf|(?:ud[-_ ])?(?:iq|q|fp|bf|mxfp|nvfp)[\w.-]*)(?:$|[-_.\s]))/.exec(h);
  if (groot) {
    const size = groot[1].replace(/[-_ ]/g, "");
    return ({ "19ba3b": GROOT19_MODES, "65ba6b": GROOT65_MODES,
      "238ba18b": GROOT238_MODES, "280ba16b": GROOT280_MODES } as Record<string, ModelModeSet>)[size];
  }
  if (/\bqwen[-_ ]?2[._]5[-_ ]0[._]5b[-_ ]instruct(?:\b|_)/.test(h)) return QWEN25_STARTER_MODES;
  if (/\bqwen[-_ ]?2[._]5[-_ ]3b[-_ ]instruct(?:\b|_)/.test(h)) return QWEN25_3B_MODES;
  if (/\bqwen[-_ ]?2[._]5[-_ ]coder[-_ ]0[._]5b[-_ ]instruct(?:\b|_)/.test(h)) return QWEN25_CODER_05B_MODES;
  if (/\bqwen[-_ ]?2[._]5[-_ ]coder[-_ ]1[._]5b[-_ ]instruct(?:\b|_)/.test(h)) return QWEN25_CODER_15B_MODES;
  if (/\btiel[-_ ]coder[-_ ]35b[-_ ]a3b(?:\b|_)/.test(h)) return TIEL_CODER_MODES;
  if (/\bminicpm[-_ ]?5[-_ ]2(?:[._]6)?b(?:\b|_)/.test(h)) return MINICPM5_MODES;
  if (/\bsmollm3(?:[-_ ]3b)?(?=$|[.\s]|[-_](?:gguf|(?:iq|q|fp|bf)[\w.-]*)(?:$|[-_.\s]))/.test(h)) return SMOLLM3_MODES;
  if (/\bfrognano[-_ ]4b[-_ ]2609(?:\b|_)/.test(h)) return FROGNANO_MODES;
  if (/\bmellum[-_ ]?2[._]1[-_ ]12b[-_ ]a2[._]5b[-_ ]thinking(?:\b|_)/.test(h)) return MELLUM21_MODES;
  if (/\bmimo[-_ ]v2[._]6[-_ ]distill[-_ ]qwen[-_ ]9b(?:\b|_)/.test(h)) return MIMO26_DISTILL_MODES;
  if (/\b(?:underdog[-_ ])?saluki[-_ ]27b[-_ ]1[._]0(?:\b|_)/.test(h)) return SALUKI_MODES;
  if (/\bflint(?:$|[-_.\s])/.test(h)) return FLINT_MODES;
  if (/\bsage[-_ ]a1[._]5(?:\b|_)/.test(h)) return SAGE15_MODES;
  if (/\bdeepseek[-_ ]v4[._]1[-_ ]flash[-_ ]1017(?:\b|_)/.test(h)) return DEEPSEEK41_1017_MODES;
  if (/\bdeepseek[-_ ]v4[._]1[-_ ]flash[-_ ]ist[-_ ]das[-_ ](?:1[._]75|2[._](?:00|25))bpw(?:\b|_)/.test(h)) return DEEPSEEK41_1017_MODES;
  // QEngine's dsv4_app serves this checkpoint as `deepseek-v4.1-flash-qengine` (its --served-name default).
  if (/\bdeepseek[-_ ]v4[._]1[-_ ]flash(?=$|[.\s]|[-_](?:gguf|qengine|(?:ud[-_ ])?(?:iq|q|fp|bf|mxfp|gsq)[\w.-]*)(?:$|[-_.\s]))/.test(h)) return DEEPSEEK41_MODES;
  if (/\bqwen3[._]8[-_ ]35b[-_ ]a3b[-_ ]distill(?:\b|_)/.test(h)) return QWEN38_DISTILL_MODES;
  if (/\bgpt[-_ ]oss(?:\b|_)/.test(h)) return GPT_OSS_MODES;
  if (/\b(?:ternary[-_ ])?bonsai[-_ ]?2[-_ ]27b(?:\b|_)/.test(h)) return BONSAI2_MODES;
  if (/\bornith[-_ ]1[._]5[-_ ](?:9b|35b(?:[-_ ]a3b)?|122b)(?:\b|_)/.test(h)) return ORNITH15_MODES;
  if (/\bnemotron[-_ ]3[._]5[-_ ]bolt[-_ ]e4b(?:\b|_)/.test(h)) return NEMOTRON_BOLT_MODES;
  if (/\bnemotron[-_ ]3[-_ ]nano[-_ ]4b(?:\b|_)/.test(h)) return NEMOTRON_NANO4_MODES;
  if (/\bnemotron[-_ ]3[-_ ]nano[-_ ]30b[-_ ]a3b(?:\b|_)/.test(h)) return NEMOTRON_NANO30_MODES;
  if (/\blfm2[-_ ](?:350m|700m|1[._]2b|2[._]6b)(?=$|[.\s]|[-_](?:gguf|(?:iq|q|fp|bf)[\w.-]*)(?:$|[-_.\s]))/.test(h)) return LFM2_MODES;
  if (/\blfm2[._]5[-_ ]1[._]2b[-_ ]instruct(?:\b|_)/.test(h)) return LFM25_INSTRUCT_MODES;
  if (/\blfm2[._]5[-_ ]230m(?:\b|_)/.test(h)) return LFM25_INSTRUCT_MODES;
  if (/\blfm2[._]5[-_ ]2[._]6b(?:\b|_)/.test(h)) return LFM25_DENSE_MODES;
  if (/\blfm2[._]5[-_ ]24b[-_ ]a2b(?:\b|_)/.test(h)) return LFM25_MOE_MODES;
  if (/\blfm[-_ ]?3[-_ ]vl[-_ ]2b(?=$|[.\s]|[-_](?:gguf|qad|mlx|onnx|(?:ud[-_ ])?(?:iq|q|fp|bf|mxfp|nvfp)[\w.-]*)(?:$|[-_.\s]))/.test(h)) return LFM3_VL_MODES;
  if (/\blfm[-_ ]?3[-_ ]audio[-_ ]2b(?=$|[.\s]|[-_](?:gguf|mlx|onnx|(?:ud[-_ ])?(?:iq|q|fp|bf|mxfp|nvfp)[\w.-]*)(?:$|[-_.\s]))/.test(h)) return LFM3_AUDIO_MODES;
  if (/\blfm[-_ ]?3[-_ ]omni[-_ ]2b(?=$|[.\s]|[-_](?:gguf|mlx|onnx|(?:ud[-_ ])?(?:iq|q|fp|bf|mxfp|nvfp)[\w.-]*)(?:$|[-_.\s]))/.test(h)) return LFM3_OMNI_MODES;
  if (/\blfm[-_ ]?3[-_ ]1[._]7b(?=$|[.\s]|[-_](?:gguf|qad|mlx|onnx|(?:ud[-_ ])?(?:iq|q|fp|bf|mxfp|nvfp)[\w.-]*)(?:$|[-_.\s]))/.test(h)) return LFM3_MODES;
  if (/\bqwen3[-_ ]coder[-_ ]next(?:\b|_)/.test(h)) return QWEN_CODER_NEXT_MODES;
  if (/\bqwen3[-_ ]coder[-_ ](?:30b[-_ ]a3b|480b[-_ ]a35b)[-_ ]instruct(?:\b|_)/.test(h)) return QWEN_CODER_MODES;
  if (/\bqwen3[-_ ].*?[-_ ]instruct[-_ ]2507(?:\b|_)/.test(h)) return QWEN3_INSTRUCT_MODES;
  if (/\bqwen3[-_ ].*?[-_ ]thinking[-_ ]2507(?:\b|_)/.test(h)) return QWEN3_THINKING_ONLY_MODES;
  if (isQwen4expFamily(h)) return QWEN4EXP_THINKING_MODES;
  if (isQwen38Family(h)) return QWEN38_THINKING_MODES;
  if (isGlimmer15Family(h)) return GLIMMER15_THINKING_MODES;
  // Every published 1.5 name says 1.5, so an unversioned Glimmer name is 1.0.
  // Callers drop the bare architecture tag first ({@link namedHaystack}).
  if (isGlimmerFamily(h)) return GLIMMER_THINKING_MODES;
  if (isGemma4Family(h)) return GEMMA4_THINKING_MODES;
  if (/\bqwen[-_ ]?3[._][56](?=$|[-_.\s/\\])/.test(h)) return QWEN35_THINKING_MODES;
  if (/\bqwen3[-_ ]coder(?:\b|_)/.test(h)) return undefined;
  if (/\bqwen[-_ ]?3(?![._]\d)(?:\b|_)/.test(h)) return QWEN3_THINKING_MODES;
  return undefined;
}

/**
 * Qwen3.8-Flash-Next / qwen4exp — must run before {@link isQwen38Family}
 * because filenames contain `Qwen3.8`.
 */
export function isQwen4expFamily(hay: string): boolean {
  const h = hay.toLowerCase();
  // Strata's Swift 1.5 fine-tune IDs omit the base model name entirely.
  if (/\bswift[-_ ]1[._]5(?=$|[-_.\s/\\])/.test(h)) {
    // A dense Swift quant names its Qwen3.8-27B base explicitly. Only the
    // shortened Strata alias should imply Flash-Next.
    return !/qwen[-_ ]?3[._]8[-_ ]27b(?:\b|_)/.test(h);
  }
  if (/qwen4exp/.test(h) || /qwen4_exp/.test(h) || /qwen4-exp/.test(h)) {
    return true;
  }
  if (!/qwen/.test(h)) {
    return false;
  }
  return (
    /qwen[-_ ]?3[._-]8[-_. ]flash/.test(h) ||
    /qwen-?3\.8[-_.]?flash/.test(h) ||
    /qwen38[-_.]?flash/.test(h) ||
    /flash[-_]?next/.test(h) ||
    // Radiance's published container: `qwen3.8-next-flash-iqr-v4.rad`.
    /qwen[-_ ]?3[._-]?8[-_. ]next[-_. ]?flash/.test(h)
  );
}

/** Qwen3.8 dense family — not Qwen3-8B and not Flash-Next. */
export function isQwen38Family(hay: string): boolean {
  if (isQwen4expFamily(hay)) {
    return false;
  }
  const h = hay.toLowerCase();
  return /qwen3\.8/.test(h) || /qwen-?3\.8/.test(h) || /\bqwen38\b/.test(h) || /qwen3_8/.test(h);
}

/** Muse Glimmer (`general.architecture = muse-glimmer`; Radiance's plugin and recipes say `museglimmer`). */
export function isGlimmerFamily(hay: string): boolean {
  const h = hay.toLowerCase();
  return /\bmuse[-_ ]?glimmer\b/.test(h);
}

/** Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B`, `Muse Glimmer 1.5 30B`, `museglimmer-1.5`, `museglimmer15`). */
export function isGlimmer15Family(hay: string): boolean {
  const h = hay.toLowerCase();
  return /\bmuse[-_ ]?glimmer[-_ ]?(?:1[._]5|15)(?![\d.]*\d|b\b)/.test(h);
}

/** Gemma 4 language GGUFs — not Gemma 2/3, not the gemma4-assistant MTP sidecar. */
export function isGemma4Family(hay: string): boolean {
  const h = hay.toLowerCase();
  if (/gemma4-assistant|gemma4_assistant/.test(h)) {
    return false;
  }
  if (/\bmtp[-_]/.test(h) || /-mtp\.gguf/.test(h)) {
    return false;
  }
  return /\bgemma4(?:_unified)?\b/.test(h) || /gemma-4(?:\b|[._-])/.test(h);
}

/**
 * Resolve a curated mode set for the loaded model, or undefined when none apply.
 * Detection is intentionally narrow so we don't invent modes for every GGUF.
 */
export function resolveModelModes(
  caps?: ModelCapabilities,
  modelId?: string
): ModelModeSet | undefined {
  return explainModelModes(caps, modelId).profile;
}

/**
 * How a model was recognized: `name` = a curated profile matched the model's
 * name / file / id; `architecture` = only the GGUF architecture matched;
 * `excluded` = a draft / projector / base variant that must not get a chat
 * profile; `unverified` = a named variant without a verified profile;
 * `generic` = nothing matched, so Chat Requests sampling applies.
 */
export type ProfileMatchVia = "name" | "architecture" | "excluded" | "unverified" | "generic";

export interface ProfileMatch {
  profile?: ModelModeSet;
  via: ProfileMatchVia;
  /**
   * For `via: "name"` on a local model: whether the file name / id matched
   * (`file`) or only the GGUF `general.name` metadata did (`metadata`).
   */
  nameSource?: "file" | "metadata";
  /** Remote only: which advertised identity matched (alias, path, name, id, aliases). */
  identityField?: "alias" | "path" | "checkpoint" | "name" | "id" | "aliases";
  identity?: string;
  /**
   * For `via: "unverified"` from the strict checkpoint parser: the family of
   * the checkpoint this name extends (`Qwen4-35B-A3B-Uncensored` → Qwen4 35B-A3B).
   * Absent when the name is merely unrecognised (`qwen3-coder-30b-iq1m`).
   */
  variantOf?: string;
}

/**
 * Survey architectures with one verified recipe across their published
 * checkpoints. Remote servers can advertise these tags as model aliases; they
 * resolve only after every specific identity (see {@link explainRemoteModelModes}).
 */
const SURVEY_ARCHITECTURE_PROFILES: Readonly<Record<string, ModelModeSet>> = {
  "minimax-m2": MINIMAX_M2_MODES,
  "minimax-m3": MINIMAX_M3_MODES,
  "exaone-moe": K_EXAONE_MODES,
  zaya1: ZAYA1_MODES,
  "k2-horizon": K2_HORIZON_MODES,
  beam: BEAM1_MODES,
  xing4_0: XING40_MODES,
  limite: LIMITE_MODES,
  "mistral-large4": MISTRAL_LARGE4_MODES,
  ricursive: RIPPLE65_MODES,
  "glm-loop": GLM54_MODES,
  nemochonk: MISTRAL5_MODES,
};

/**
 * Checkpoints released on top of, or under the same served name as, another
 * profiled one. A name that modifies either (`Swift-Qwen4-35B-A3B-Uncensored`
 * beside a `Qwen4-35B-A3B` checkpoint) contradicts both.
 */
const PROFILE_LINEAGE: ReadonlyMap<string, string> = new Map([
  [SWIFT_QWEN4_MODES, QWEN4_MODES], [AGENT_VENUS_35_MODES, QWEN4_MODES],
  [HY41_FLASH_MODES, HY4_FLASH_MODES], [HY41_FLASH_ANGELSLIM_MODES, HY4_FLASH_MODES],
  [DEEPSEEK41_1017_MODES, DEEPSEEK41_MODES], [DEEPSEEK41_1214_MODES, DEEPSEEK41_MODES],
].map(([derived, root]) => [derived.familyLabel, root.familyLabel]));
const lineage = (label: string): string => PROFILE_LINEAGE.get(label) ?? label;

/** `resolveModelModes` with the reason; the single implementation of profile matching. */
export function explainModelModes(caps?: ModelCapabilities, modelId?: string): ProfileMatch {
  const h = haystack(caps, modelId);
  const arch = (caps?.architecture || "").toLowerCase();
  if (/^(?:dflash|gemma4[-_]assistant)$/.test(arch) || profileVariantExcluded(h)
    // With a file at hand, a served id such as `retrieval` may be only its purpose.
    || namesNonChatModel(caps?.path ? haystack(caps) : h)) return { via: "excluded" };
  // Strictly named checkpoints. A named variant stops here: neither the base
  // recipe nor the architecture fallback is verified for it (Qwen4 shares
  // qwen4exp with Flash-Next, whose Medium mode the Qwen4 template rejects).
  for (const classify of [classifyCheckpointByFile, classifyCheckpointByMetadata]) {
    for (const checkpoint of NAMED_CHECKPOINTS) {
      const match = classify(caps, modelId, checkpoint);
      if (match?.kind === "variant") return { via: "unverified", variantOf: checkpoint.profile.familyLabel };
      if (match) return { profile: checkpoint.profile, via: "name", nameSource: match.nameSource };
    }
  }
  const named = namedProfile(namedHaystack(caps, modelId));
  if (named) {
    // Same matcher, narrower input: does the file name / id alone match?
    const byFile = namedProfile(namedHaystack(caps?.path ? { path: caps.path } as ModelCapabilities : undefined, modelId));
    return { profile: named, via: "name", nameSource: byFile === named ? "file" : "metadata" };
  }
  // An explicitly named, unverified variant must not inherit a misleading
  // profile just because its base architecture is supported.
  if (/\b(?:frognano|spark[-_ ]?x?\d|ornith[-_ ]\d|lfm(?:2[._]\d|[-_ ]?3)|nemotron[-_ ]\d|(?:ternary[-_ ])?bonsai[-_ ]?\d|qwen3[-_ ]coder|mage[-_ ]vl|llava[-_ ]onevision)/.test(h)) return { via: "unverified" };
  const byArch = (profile: ModelModeSet): ProfileMatch => ({ profile, via: "architecture" });
  if (/^gpt[-_]oss$/.test(arch)) return byArch(GPT_OSS_MODES);
  if (arch === "qwen4exp" || arch === "qwen4_exp") return byArch(QWEN4EXP_THINKING_MODES);
  // Architectures that, so far, have one published checkpoint each.
  if (arch === "ergo") return byArch(ERGO_MODES);
  if (arch === "minicpm5_moe") return byArch(MINICPM5_MOE_MODES);
  if (arch === "raon1") return byArch(RAON1_MINI_MODES);
  if (arch === "hy_v4_flash") return byArch(HY4_FLASH_MODES);
  const surveyed = SURVEY_ARCHITECTURE_PROFILES[arch];
  if (surveyed) return byArch(surveyed);
  if (/^qwen(?:35|3_5)/.test(arch)) return byArch(QWEN35_THINKING_MODES);
  if (/^qwen3(?:moe)?$/.test(arch)) return byArch(QWEN3_THINKING_MODES);
  // Spark X2.5 and X2.6 share spark2_5; architecture alone cannot select
  // their different controls (some published GGUF names are just "Dense F32").
  // `muse-glimmer` is shared by Glimmer 1.0 (reasoning_strength) and 1.5
  // (reasoning_effort); neither the tokenizer nor other metadata tells them
  // apart (third-party 1.5 GGUFs say `llama4` like 1.0), so only a name can.
  if (isGemma4Family(arch)) return byArch(GEMMA4_THINKING_MODES);
  return { via: "generic" };
}

/** A Radiance storage format, then a drafter tag, in one name. */
const RADIANCE_FORMAT_BEFORE_DRAFTER =
  /[-_.](?:radiance|native|iq[1-8]r|iqr\d?|iq[1-4](?:xxs|xs)|ktq|exl[23]|i8|u[2-8]e?|w[2-8]a(?:8|16))[-_.](?:\S*[-_.])?(?:dflash|dspark)\d*(?=$|[-_.])/;

/**
 * A Radiance `.rad` container packs the model with its drafter
 * (`qwen3.8-27b-iq8r-dflash.rad`, `ernie-5.5-flash-iq8r-dspark-radiance.rad`).
 * Its drafter tags name what is bundled, not a standalone draft model, so they
 * become `df` (DFlash2's container tag): no exclusion rule matches it, and it is
 * itself a {@link RADIANCE_SUFFIX_TOKEN}, so the rewritten name would still
 * classify as the checkpoint if it were ever fed to {@link checkpointIdentity}.
 * Radiance serves the container under the name it declares, without `.rad`
 * (`Muse-Glimmer-1.5-30B-IQ4R-V4-DFlash2`); there a Radiance format before the
 * tag tells it from a standalone drafter (`Muse-Glimmer-1.5-30B-DFlash2`).
 */
function withoutBundledRadianceDrafters(h: string): string {
  return h.split(/\s+/).map(word => word.endsWith(".rad") || (!word.endsWith(".gguf") && RADIANCE_FORMAT_BEFORE_DRAFTER.test(word))
    ? word.replace(/(^|[-_.])(?:dflash|dspark|mtp)\d*(?=$|[-_.])/g, "$1df")
    : word).join(" ");
}

/** Not chat models, though their names start like one (`Qwen3-Embedding-8B`). */
function namesNonChatModel(h: string): boolean {
  return /(?:^|[-_.\s])(?:embed(?:ding)?s?|rerank(?:er)?|retrieval|asr|forced-?aligner)(?:$|[-_.\s])/.test(h);
}

function profileVariantExcluded(hay: string): boolean {
  const h = withoutBundledRadianceDrafters(hay);
  // These published Swift and NemoChonk packages contain the full model plus an MTP head,
  // not a standalone prediction sidecar. Keep all other draft exclusions.
  const withoutBundledMtp = h.replace(/\bswift-1\.5-qwen3\.8-27b-gsq-rco-(?:iq2[-_]xs|iq2[-_]s|iq3[-_]xxs|iq3[-_]s)-mtp\.gguf(?=$|\s)/g, "")
    // llama.cpp's NemoChonk converter writes the MTP head into the main GGUF
    // (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf`, 60 GB); its standalone
    // drafter is published as `mtp-NemoChonk-…`, which the prefix rule excludes.
    .replace(/\bnemo-?chonk-(?:nano|flash)[\w.-]*-mtp\.gguf(?=$|\s)/g, "");
  return /(?:^|[\s])(?:mmproj|mtp)[-_.]/.test(h)
    || /(?:^|[-_.\s])mmproj(?:$|[-_.\s])/.test(h)
    || /-mtp\.gguf(?:$|\s)/.test(withoutBundledMtp)
    || /(?:^|[-_.\s])dflash\d*(?:$|[-_.\s])/.test(h)
    || /(?:^|[-_.\s])dspark\d*(?:$|[-_.\s])/.test(h)
    || /(?:^|[-_.\s])draft(?:$|[-_.\s])/.test(h)
    // Meta's standalone DFlash drafters for Glimmer 1.0 and 1.5
    // (`Muse-Glimmer-1.5-30B-INT4-assistant`, `Muse-Glimmer-30B-assistant`).
    || /\bmuse[-_ ]?glimmer[^\s]*?[-_]assistant(?=$|[-_.\s])/.test(h)
    || /(?:^|[-_.\s])base(?:$|[-_.\s])/.test(h);
}

/** Pending local selections must not change the running server's request recipe. */
export function resolveLocalModelModes(
  caps: ModelCapabilities | undefined,
  modelId: string | undefined,
  loadedModelPath?: string
): ModelModeSet | undefined {
  return explainLocalModelModes(caps, modelId, loadedModelPath).profile;
}

export function explainLocalModelModes(
  caps: ModelCapabilities | undefined,
  modelId: string | undefined,
  loadedModelPath?: string
): ProfileMatch {
  if (loadedModelPath && loadedModelPath !== caps?.path) {
    return explainRemoteModelModes({ modelPath: loadedModelPath, modelId });
  }
  return explainModelModes(caps, modelId);
}

/** GGUF architecture names that the name matchers also accept as a family identity. */
/** The survey profile for an advertised bare architecture tag (`minimax-m3`, `zaya1`). */
function bareArchitectureProfile(identity?: string): ModelModeSet | undefined {
  if (!identity) return undefined;
  const tag = haystack(undefined, identity).trim();
  return Object.hasOwn(SURVEY_ARCHITECTURE_PROFILES, tag) ? SURVEY_ARCHITECTURE_PROFILES[tag] : undefined;
}

/**
 * A tag shared by several checkpoints. Some also spell a checkpoint name
 * (`minimax-m2` is both MiniMax M2 and the architecture M2.1–M2.7 use), so
 * they wait until every specific identity has been checked.
 */
function isBareArchitectureIdentity(identity?: string): boolean {
  return !!identity && (/^(?:qwen4-?exp|muse-?glimmer|gemma4(?:-unified)?)$/.test(haystack(undefined, identity).trim())
    || bareArchitectureProfile(identity) !== undefined);
}

/** Shared by remote chat and the sidebar; never consult local model settings. */
export function resolveRemoteModelModes(
  info: Pick<RemoteServerInfo, "modelAlias" | "modelPath" | "modelName" | "modelId" | "modelAliases" | "modelCheckpoint"> | undefined
): ModelModeSet | undefined {
  return explainRemoteModelModes(info).profile;
}

export function explainRemoteModelModes(
  info: Pick<RemoteServerInfo, "modelAlias" | "modelPath" | "modelName" | "modelId" | "modelAliases" | "modelCheckpoint"> | undefined
): ProfileMatch {
  if (!info) return { via: "generic" };
  const fields = [["alias", info.modelAlias], ["path", info.modelPath], ["checkpoint", info.modelCheckpoint],
    ["name", info.modelName], ["id", info.modelId]] as const;
  // Canonical Base/draft identities take precedence over generic chat aliases.
  // An embedding or ASR name counts at once only for the served file: an id
  // such as `retrieval` may be a deployment's purpose for a chat checkpoint.
  const excluded = fields.find(([field, identity]) => identity && (profileVariantExcluded(haystack(undefined, identity))
    || ((field === "path" || field === "checkpoint") && namesNonChatModel(haystack(undefined, identity)))));
  if (excluded) return { via: "excluded", identityField: excluded[0], identity: excluded[1] };
  // A bare architecture tag (e.g. `qwen4exp`) is shared by several checkpoints.
  // Order: specific fields, specific advertised aliases, then any bare tag.
  // A specific identity that names an unverified variant (e.g. a Qwen4
  // -Thinking path) blocks the bare-tag fallback instead of being ignored.
  let unverified: { identityField: ProfileMatch["identityField"]; identity: string } | undefined;
  let specific: ProfileMatch | undefined;
  const variants: Array<{ identityField: ProfileMatch["identityField"]; identity: string; variantOf: string }> = [];
  for (const [field, identity] of fields) {
    if (!identity || isBareArchitectureIdentity(identity)) continue;
    const match = explainModelModes(undefined, identity);
    if (match.profile) specific ??= { ...match, identityField: field, identity };
    else if (match.via === "unverified") {
      unverified ??= { identityField: field, identity };
      if (match.variantOf) variants.push({ identityField: field, identity, variantOf: match.variantOf });
    }
  }
  // Like a contradicting alias list: another identity naming a fine-tune of
  // the matched checkpoint (`modelName: Qwen4-35B-A3B-Uncensored` beside the
  // checkpoint `Qwen/Qwen4-35B-A3B`) vetoes its recipe, in whichever field.
  // A merely unrecognised name (`qwen3-coder-30b-iq1m`) does not.
  if (specific) {
    const veto = variants.find(v => lineage(v.variantOf) === lineage(specific!.profile!.familyLabel));
    return veto ? { via: "unverified", identityField: veto.identityField, identity: veto.identity, variantOf: veto.variantOf } : specific;
  }
  const nonChat = fields.find(([, identity]) => identity && namesNonChatModel(haystack(undefined, identity)));
  if (nonChat) return { via: "excluded", identityField: nonChat[0], identity: nonChat[1] };
  const aliasList = info.modelAliases ?? [];
  const aliases = aliasList.filter(alias => !isBareArchitectureIdentity(alias))
    .map(alias => ({ alias, match: explainModelModes(undefined, alias) }))
    .flatMap(({ alias, match }) => {
      if (match.via === "unverified") {
        unverified ??= { identityField: "aliases", identity: alias };
        if (match.variantOf) variants.push({ identityField: "aliases", identity: alias, variantOf: match.variantOf });
      }
      return match.profile ? [{ alias, profile: match.profile }] : [];
    });
  // An arbitrary alias list may name different families. Leave sampling free
  // if it contradicts itself instead of choosing whichever alias appeared first.
  if (aliases.length) {
    // `deepseek-v4.1-flash` beside `deepseek-v4.1-flash-1214` agrees: keep the more specific one.
    const derived = aliases.filter(hit => PROFILE_LINEAGE.has(hit.profile.familyLabel));
    if (derived.length && aliases.every(hit => lineage(hit.profile.familyLabel) === lineage(derived[0].profile.familyLabel))) {
      aliases.splice(0, aliases.length, ...derived);
    }
    if (aliases.every(hit => hit.profile.familyLabel === aliases[0].profile.familyLabel)) {
      // The same veto as for specific fields: `modelId: Bienenelfe-Mini-SFT`
      // (or another alias naming it) beside the alias `Bienenelfe-Mini`.
      const veto = variants.find(v => lineage(v.variantOf) === lineage(aliases[0].profile.familyLabel));
      if (veto) return { via: "unverified", identityField: veto.identityField, identity: veto.identity, variantOf: veto.variantOf };
      return { profile: aliases[0].profile, via: "name", identityField: "aliases", identity: aliases[0].alias };
    }
    return { via: "unverified", identity: info.modelId || info.modelAlias || info.modelName };
  }
  if (unverified) return { via: "unverified", ...unverified };
  const bare: Array<readonly [ProfileMatch["identityField"], string | undefined]> = [
    ...fields.filter(([, id]) => isBareArchitectureIdentity(id)),
    ...aliasList.filter(isBareArchitectureIdentity).map(alias => ["aliases", alias] as const),
  ];
  for (const [field, identity] of bare) {
    const match = explainModelModes(undefined, identity);
    if (match.profile) return { ...match, identityField: field, identity };
    const profile = bareArchitectureProfile(identity);
    if (profile) return { profile, via: "architecture", identityField: field, identity };
  }
  return { via: "generic", identity: info.modelId || info.modelAlias || info.modelName };
}

// Copilot CLI filters reasoningEffort against its standard effort values. Keep
// our preset names as labels only; using them as enum values hides the picker.
const MODE_EFFORT_VALUES: Record<string, string> = {
  Default: "high",
  "Think (Agent)": "high",
  "Think (Chat)": "medium",
  "Think (Max)": "max",
  "Think (XHigh)": "xhigh",
  "Think (High)": "high",
  "Think (Medium)": "medium",
  "Think (Low)": "low",
  "Think (Minimal)": "minimal",
  "Think (Adaptive)": "medium",
  "Think (General)": "high",
  "Think (Math / STEM)": "medium",
  "Think (Coding)": "medium",
  Think: "high",
  "No Think": "none",
};

/** VS Code configurationSchema shape (not always in @types yet). */
export function buildModeConfigurationSchema(modeSet: ModelModeSet): {
  properties: Record<string, unknown>;
} {
  const modes = Object.keys(modeSet.modes);
  const defaultMode = modes.includes(modeSet.defaultMode) ? modeSet.defaultMode : modes[0];
  return {
    properties: {
      reasoningEffort: {
        type: "string",
        title: "Model Mode",
        enum: modes.map(name => MODE_EFFORT_VALUES[name] ?? name),
        enumItemLabels: modes,
        default: MODE_EFFORT_VALUES[defaultMode] ?? defaultMode,
        description: `${modeSet.familyLabel} request preset`,
        group: "navigation",
      },
    },
  };
}

export function selectedModeName(
  modeSet: ModelModeSet,
  modelConfiguration: Record<string, unknown> | undefined
): string {
  const raw = modelConfiguration?.reasoningEffort;
  if (typeof raw === "string" && modeSet.modes[raw]) {
    // Accept names saved by earlier versions, including existing chat sessions.
    return raw;
  }
  const mapped = Object.keys(modeSet.modes).find(name => MODE_EFFORT_VALUES[name] === raw);
  if (mapped) {
    return mapped;
  }
  return modeSet.modes[modeSet.defaultMode]
    ? modeSet.defaultMode
    : Object.keys(modeSet.modes)[0];
}

export function resolveModeParams(
  modeSet: ModelModeSet,
  modelConfiguration: Record<string, unknown> | undefined
): { modeName: string; params: ModelModeParams } {
  const modeName = selectedModeName(modeSet, modelConfiguration);
  return { modeName, params: modeSet.modes[modeName] || {} };
}

// Template-specific "thinking off" values rank below every reasoning level.
const EFFORT_ORDER = ["no_think", "off", "none", ...SERVER_EFFORTS];

/** Each template's direct-answer switch, as the profiles in this file set it. */
function thinkingSwitchedOff(kwargs: Record<string, unknown> | undefined): boolean {
  if (!kwargs) return false;
  return kwargs.enable_thinking === false || kwargs.thinking === false || kwargs.reasoning === false
    || kwargs.thinking_mode === "disabled" || kwargs.thinking_budget === 0
    || kwargs.reasoning_effort === "none" || kwargs.reasoning_effort === "no_think" || kwargs.reasoning_effort === "off";
}

/**
 * The mode that answers soonest: one that turns thinking off, else the lowest
 * reasoning effort, else the default. Used for quick checks such as the
 * sidebar's test message, where a long thinking phase on CPU looks like a hang.
 */
export function quickestModeName(modeSet: ModelModeSet): string {
  const entries = Object.entries(modeSet.modes);
  const noThink = entries.find(([name]) => name === "No Think")
    ?? entries.find(([, p]) => thinkingSwitchedOff(p.chat_template_kwargs));
  if (noThink) return noThink[0];
  let best: { name: string; rank: number } | undefined;
  for (const [name, p] of entries) {
    const effort = p.chat_template_kwargs?.reasoning_effort;
    const rank = typeof effort === "string" ? EFFORT_ORDER.indexOf(effort) : -1;
    if (rank >= 0 && (!best || rank < best.rank)) best = { name, rank };
  }
  if (best) return best.name;
  return modeSet.modes[modeSet.defaultMode] ? modeSet.defaultMode : entries[0]?.[0] ?? modeSet.defaultMode;
}

/**
 * Spell a request the way the serving engine accepts it.
 *
 * Sampler: profiles write "no top-k filter" as -1 (llama.cpp treats any value <= 0 as off; vLLM and
 * SGLang take -1, and SGLang refuses 0). Radiance refuses -1 with HTTP 400
 * (core/server/oai.cpp, kSamplerRanges: "must be >= 0"); its 0 samples the
 * full candidate width, so 0 is the same setting there.
 *
 * Template kwargs: with a Mistral tokenizer, vLLM answers HTTP 400 to any
 * `chat_template_kwargs`, even an empty object (vllm/tokenizers/mistral.py,
 * validate_request_params), and reads the top-level `reasoning_effort`. If the
 * model is served through a Jinja template instead, vLLM merges that field into
 * the template kwargs, so the top-level spelling works either way.
 */
export function adaptRequestToServer(
  body: Record<string, unknown>,
  servedBy: string | undefined,
  modeSet?: ModelModeSet
): void {
  if (servedBy === "radiance" && typeof body.top_k === "number" && body.top_k < 0) body.top_k = 0;
  if (servedBy !== "vllm" || !body.chat_template_kwargs) return;
  const kwargs = { ...(body.chat_template_kwargs as Record<string, unknown>) };
  if (modeSet?.mistralTokenizer && typeof kwargs.reasoning_effort === "string") {
    body.reasoning_effort = kwargs.reasoning_effort;
    delete kwargs.reasoning_effort;
  }
  if (Object.keys(kwargs).length) body.chat_template_kwargs = kwargs;
  else delete body.chat_template_kwargs;
}

/** Merge mode sampling + chat_template_kwargs into an OpenAI chat body. */
export function applyModeToRequestBody(
  body: Record<string, unknown>,
  params: ModelModeParams
): void {
  if (typeof params.temperature === "number") {
    body.temperature = params.temperature;
  }
  if (typeof params.top_p === "number") {
    body.top_p = params.top_p;
  }
  if (typeof params.top_k === "number") {
    body.top_k = params.top_k;
  }
  if (typeof params.min_p === "number") {
    body.min_p = params.min_p;
  }
  if (typeof params.presence_penalty === "number") {
    body.presence_penalty = params.presence_penalty;
  }
  if (typeof params.frequency_penalty === "number") {
    body.frequency_penalty = params.frequency_penalty;
  }
  if (typeof params.repetition_penalty === "number") {
    // llama.cpp's OpenAI-compat endpoint reads `repeat_penalty`. Modes still
    // use the HuggingFace name internally; map it so they override request defaults.
    body.repeat_penalty = params.repetition_penalty;
  }
  if (params.chat_template_kwargs && typeof params.chat_template_kwargs === "object") {
    body.chat_template_kwargs = { ...params.chat_template_kwargs };
  }
}
