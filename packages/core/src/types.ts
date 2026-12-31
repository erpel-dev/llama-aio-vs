import * as os from "os";
import type { ModelCapabilities } from "./ggufMetadata";
import type { RemoteServerInfo } from "./remoteServer";
import {
  type GpuSplitMode,
  normalizeGpuSplitMode,
  normalizeTensorSplit,
} from "./gpuSplit";

export type { GpuSplitMode };
export {
  GPU_SPLIT_MODES,
  alignTensorSplitToMainGpu,
  gpuDisplayOrder,
  mainShareForUi,
  mainShareFromSplit,
  mainWeightShareFromSplit,
  needsWeightAwareTensorSplit,
  normalizeGpuSplitMode,
  normalizeTensorSplit,
  parseTensorSplit,
  tensorSplitForMainShare,
  tensorSplitForTargetWeightShare,
  tensorSplitShares,
  effectiveTensorSplitShares,
  tensorSplitSharesEqual,
  isLegacyGpu0FirstSplit,
  remapLegacyGpuOrder,
} from "./gpuSplit";

export type { ModelCapabilities };

/** llama.cpp --cache-type-k / --cache-type-v */
export type KvCacheType =
  | "f32"
  | "f16"
  | "bf16"
  | "f8_e4m3"
  | "q8_0"
  | "q5_1"
  | "q5_0"
  | "q4_1"
  | "q4_0"
  | "iq4_nl";

/**
 * All types llama.cpp accepts for --cache-type-k / --cache-type-v
 * (common/arg.cpp: kv_cache_types), ordered most → least precise.
 */
export const KV_CACHE_TYPES: readonly KvCacheType[] = [
  "f32",
  "f16",
  "bf16",
  "f8_e4m3",
  "q8_0",
  "q5_1",
  "q5_0",
  "q4_1",
  "q4_0",
  "iq4_nl",
];

export function normalizeKvCacheType(value: unknown, fallback: KvCacheType = "q8_0"): KvCacheType {
  return typeof value === "string" && (KV_CACHE_TYPES as readonly string[]).includes(value)
    ? (value as KvCacheType)
    : fallback;
}

/** llama.cpp --reasoning-format */
export type ReasoningFormat = "deepseek-legacy" | "deepseek" | "none" | "auto";
export const REASONING_FORMATS: readonly ReasoningFormat[] = [
  "deepseek-legacy",
  "deepseek",
  "none",
  "auto",
];

export function normalizeReasoningFormat(
  value: unknown,
  fallback: ReasoningFormat = "deepseek-legacy"
): ReasoningFormat {
  return typeof value === "string" && (REASONING_FORMATS as readonly string[]).includes(value)
    ? (value as ReasoningFormat)
    : fallback;
}

/**
 * Where llama-server's chat template comes from.
 * `model` = the Jinja string embedded in the GGUF (no extra flag).
 */
export type ChatTemplateSource = "model" | "builtin" | "file";

/** Reject a picked template above this size so a GGUF cannot be passed as Jinja. */
export const CHAT_TEMPLATE_FILE_MAX_BYTES = 256 * 1024;

/**
 * Built-in names `llama-server --chat-template` accepts.
 * Refresh when the bundled llama.cpp is bumped (tools/server README).
 */
export const BUILTIN_CHAT_TEMPLATES: readonly string[] = [
  "bailing",
  "bailing-think",
  "bailing2",
  "chatglm3",
  "chatglm4",
  "chatml",
  "command-r",
  "deepseek",
  "deepseek-ocr",
  "deepseek2",
  "deepseek3",
  "exaone-moe",
  "exaone3",
  "exaone4",
  "falcon3",
  "gemma",
  "gigachat",
  "glmedge",
  "gpt-oss",
  "granite",
  "granite-4.0",
  "granite-4.1",
  "grok-2",
  "hunyuan-dense",
  "hunyuan-moe",
  "hunyuan-vl",
  "kimi-k2",
  "llama2",
  "llama2-sys",
  "llama2-sys-bos",
  "llama2-sys-strip",
  "llama3",
  "llama4",
  "megrez",
  "minicpm",
  "mistral-v1",
  "mistral-v3",
  "mistral-v3-tekken",
  "mistral-v7",
  "mistral-v7-tekken",
  "monarch",
  "openchat",
  "orion",
  "pangu-embedded",
  "phi3",
  "phi4",
  "rwkv-world",
  "seed_oss",
  "smolvlm",
  "solar-open",
  "vicuna",
  "vicuna-orca",
  "yandex",
  "zephyr",
];

/** Names shown first in the sidebar. All of them are also in {@link BUILTIN_CHAT_TEMPLATES}. */
export const COMMON_CHAT_TEMPLATES: readonly string[] = [
  "chatml",
  "llama3",
  "gemma",
  "deepseek3",
  "mistral-v7",
  "phi4",
  "command-r",
  "gpt-oss",
];

export interface ChatTemplateChoice {
  source: ChatTemplateSource;
  /** Built-in name when `source` is `builtin`; otherwise empty. */
  name: string;
  /** Absolute path when `source` is `file`; otherwise empty. */
  file: string;
  /** False only for `source: "model"` with `--no-jinja`. */
  jinja: boolean;
}

export const DEFAULT_CHAT_TEMPLATE: ChatTemplateChoice = {
  source: "model",
  name: "",
  file: "",
  jinja: true,
};

export function isDefaultChatTemplate(choice: ChatTemplateChoice): boolean {
  return choice.source === "model" && choice.jinja && !choice.name && !choice.file;
}

export function normalizeBuiltinChatTemplateName(value: unknown): string {
  const name = typeof value === "string" ? value.trim() : "";
  return (BUILTIN_CHAT_TEMPLATES as readonly string[]).includes(name) ? name : "";
}

/**
 * Coerce a stored choice. Unknown names and an empty file path fall back to
 * the GGUF template. A name or a file always keeps the Jinja engine on.
 */
export function normalizeChatTemplate(raw: unknown): ChatTemplateChoice {
  const src = (raw && typeof raw === "object" ? raw : {}) as Partial<ChatTemplateChoice>;
  let source: ChatTemplateSource =
    src.source === "builtin" || src.source === "file" ? src.source : "model";
  let name = normalizeBuiltinChatTemplateName(src.name);
  let file = typeof src.file === "string" ? src.file.trim() : "";
  let jinja = src.jinja === false ? false : true;
  if (source === "builtin" && !name) {
    source = "model";
  }
  if (source === "file" && !file) {
    source = "model";
  }
  if (source !== "model") {
    jinja = true;
  }
  if (source !== "builtin") {
    name = "";
  }
  if (source !== "file") {
    file = "";
  }
  return { source, name, file, jinja };
}

/** llama.cpp -fa / --flash-attn */
export type FlashAttention = "auto" | "on" | "off";

export const FLASH_ATTENTION_MODES: readonly FlashAttention[] = ["auto", "on", "off"];

export function normalizeFlashAttention(
  value: unknown,
  fallback: FlashAttention = "auto"
): FlashAttention {
  return typeof value === "string" && (FLASH_ATTENTION_MODES as readonly string[]).includes(value)
    ? (value as FlashAttention)
    : fallback;
}

/**
 * llama.cpp `-lzm` / `--lazy-mode`: on-demand reads of large host tensors
 * (PLE / `per_layer_token_embd`). Requires mmap. `auto` = on for tensors > 4 GiB.
 */
export type LazyMode = "auto" | "on" | "off";

export const LAZY_MODES: readonly LazyMode[] = ["auto", "on", "off"];

/** llama.cpp `--lazy-mode auto` threshold. */
export const LAZY_MODE_AUTO_MIN_BYTES = 4 * 1024 ** 3;

export function normalizeLazyMode(value: unknown, fallback: LazyMode = "auto"): LazyMode {
  return typeof value === "string" && (LAZY_MODES as readonly string[]).includes(value)
    ? (value as LazyMode)
    : fallback;
}

/** True when `--lazy-mode` will fault this PLE table from disk instead of keeping it resident. */
export function lazyModeReadsFromDisk(lazyMode: LazyMode, pleBytes: number): boolean {
  if (lazyMode === "on") {
    return true;
  }
  if (lazyMode === "off") {
    return false;
  }
  return Number.isFinite(pleBytes) && pleBytes > LAZY_MODE_AUTO_MIN_BYTES;
}

/**
 * llama.cpp n-gram speculative decoding variants (--spec-type ngram-*).
 * Draft-model-free: drafts from n-grams seen in the prompt itself.
 */
export type NgramSpecVariant = "simple" | "map-k" | "map-k4v" | "mod";

export const NGRAM_SPEC_VARIANTS: readonly NgramSpecVariant[] = [
  "simple",
  "map-k",
  "map-k4v",
  "mod",
];

export function normalizeNgramSpecVariant(
  value: unknown,
  fallback: NgramSpecVariant = "simple"
): NgramSpecVariant {
  return typeof value === "string" && (NGRAM_SPEC_VARIANTS as readonly string[]).includes(value)
    ? (value as NgramSpecVariant)
    : fallback;
}

/**
 * llama.cpp `--spec-type` is a list: n-gram can stack with MTP or DFlash.
 * `ngram-mtp` / `ngram-dflash` emit both implementations.
 */
export type SpeculativeMode = "off" | "mtp" | "dflash" | "ngram" | "ngram-mtp" | "ngram-dflash";

export const SPECULATIVE_MODES: readonly SpeculativeMode[] = [
  "off",
  "mtp",
  "dflash",
  "ngram",
  "ngram-mtp",
  "ngram-dflash",
];

export function normalizeSpeculativeMode(
  value: unknown,
  fallback: SpeculativeMode = "off"
): SpeculativeMode {
  return typeof value === "string" && (SPECULATIVE_MODES as readonly string[]).includes(value)
    ? (value as SpeculativeMode)
    : fallback;
}

export function speculativeUsesNgram(mode: string | undefined): boolean {
  return mode === "ngram" || mode === "ngram-mtp" || mode === "ngram-dflash";
}

export function speculativeUsesMtp(mode: string | undefined): boolean {
  return mode === "mtp" || mode === "ngram-mtp";
}

export function speculativeUsesDflash(mode: string | undefined): boolean {
  return mode === "dflash" || mode === "ngram-dflash";
}

/**
 * MTP drafts a few extra tokens: 2 for a next-n head, built in or in its own file,
 * and 4 for a Gemma assistant ({@link isAssistantMtpDraft}).
 * DFlash drafts a diffusion block (llama.cpp examples use 15).
 * Switching modes should not keep the other family's leftover.
 */
export function recommendedMaxDraftTokens(
  mode: SpeculativeMode,
  current: number,
  assistantMtp = false
): number {
  const mtpDefault = assistantMtp ? 4 : 2;
  const n = Number.isFinite(current) ? current : 0;
  if (speculativeUsesDflash(mode)) {
    if (n <= 4) return 15;
    return n;
  }
  if (speculativeUsesMtp(mode)) {
    if (n <= 0 || n >= 8) return mtpDefault;
    if (assistantMtp && n === 2) return 4;
    return n;
  }
  return n;
}

/** llama.cpp ngram-simple/map-* defaults vs ngram-mod (24 / 64). */
export function recommendedNgramSizes(
  variant: NgramSpecVariant,
  n: number,
  m: number
): { ngramSizeN: number; ngramSizeM: number } {
  const simpleDefault = n === 12 && m === 48;
  const modDefault = n === 24 && m === 64;
  if (variant === "mod") {
    return simpleDefault ? { ngramSizeN: 24, ngramSizeM: 64 } : { ngramSizeN: n, ngramSizeM: m };
  }
  return modDefault ? { ngramSizeN: 12, ngramSizeM: 48 } : { ngramSizeN: n, ngramSizeM: m };
}

/** One LoRA adapter attached to the selected model. */
export interface LoraAdapterSetting {
  path: string;
  /** Strength (llama.cpp scale). 1 applies the adapter as trained. */
  scale: number;
  /** Off keeps the adapter loaded with scale 0, so it can be switched on without a reload. */
  enabled: boolean;
}

export const LORA_SCALE_MAX = 2;
export const LORA_ADAPTERS_MAX = 8;

export function normalizeLoraAdapters(raw: unknown): LoraAdapterSetting[] {
  if (!Array.isArray(raw)) return [];
  const out: LoraAdapterSetting[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    const p = typeof item?.path === "string" ? item.path.trim() : "";
    if (!p || seen.has(p) || out.length >= LORA_ADAPTERS_MAX) continue;
    seen.add(p);
    const scale = Number(item.scale);
    out.push({
      path: p,
      scale: Number.isFinite(scale) ? Math.min(LORA_SCALE_MAX, Math.max(0, Math.round(scale * 100) / 100)) : 1,
      enabled: item.enabled !== false,
    });
  }
  return out;
}

/** The scale llama-server should use for an adapter: 0 when switched off. */
export function effectiveLoraScale(adapter: LoraAdapterSetting): number {
  return adapter.enabled ? adapter.scale : 0;
}

export interface LlamaLoadSettings {
  /** Context length (--ctx-size) */
  contextLength: number;
  /** GPU layers (-ngl) */
  gpuOffload: number;
  /** CPU threads (-t) */
  cpuThreads: number;
  /** Evaluation batch size (-b) */
  evalBatchSize: number;
  /** Physical batch size (-ub) */
  physicalBatchSize: number;
  /** Max concurrent predictions (-np) */
  maxConcurrentPredictions: number;
  /** MoE: force expert tensors of first N layers onto CPU (--n-cpu-moe) */
  nCpuMoe: number;
  /** GPU expert-cache budget in MiB (--moe-cache-mib); 0 = off. Requires host MoE experts. */
  moeCacheMiB: number;
  /** Percentage of full GPU expert cache misses computed on CPU. */
  moeCacheCpuPercent: number;
  /** Dense: force FFN tensors of first N layers onto CPU (--n-cpu-ffn); MoE models ignore this */
  nCpuFfn: number;
  /** Offload KV cache to GPU (default true; false => --no-kv-offload) */
  offloadKvCacheToGpu: boolean;
  /** Key cache dtype (--cache-type-k / -ctk); default q8_0 */
  cacheTypeK: KvCacheType;
  /** Value cache dtype (--cache-type-v / -ctv); default q8_0 */
  cacheTypeV: KvCacheType;
  /** Keep model in memory (--mlock) */
  keepModelInMemory: boolean;
  /** Use mmap (--mmap / --no-mmap) */
  tryMmap: boolean;
  /**
   * On-demand reads of large host tensors (`-lzm` / `--lazy-mode`).
   * `auto` is the llama.cpp default (on for tensors > 4 GiB). Requires mmap.
   */
  lazyMode: LazyMode;
  /** Unified KV cache (-kvu / --kv-unified; false => --no-kv-unified) */
  unifiedKvCache: boolean;
  /** Flash Attention (-fa); "auto" leaves the llama.cpp default alone */
  flashAttention: FlashAttention;
  /** Max context checkpoints per slot (-ctxcp / --ctx-checkpoints); llama.cpp default 32 */
  contextCheckpoints: number;
  /** Min chunk size reused from cache via KV shifting (--cache-reuse); 0 = off */
  cacheReuse: number;
  /** How thoughts are returned (--reasoning-format) */
  reasoningFormat: ReasoningFormat;
  /** Thinking token budget (--reasoning-budget); -1 = unrestricted */
  reasoningBudget: number;
  /** RoPE frequency base; null = auto */
  ropeFreqBase: number | null;
  /** RoPE frequency scale; null = auto */
  ropeFreqScale: number | null;
  /** Seed; null = random */
  seed: number | null;
  /** Speculative decoding mode */
  speculativeMode: SpeculativeMode;
  /**
   * N-gram speculative decoding variant (--spec-type ngram-simple|map-k|map-k4v|mod).
   * Used when n-gram is on, including stacked `ngram-mtp` / `ngram-dflash`.
   */
  ngramVariant: NgramSpecVariant;
  /**
   * Lookup n-gram length (--spec-ngram-*-size-n; mod variant: --spec-ngram-mod-n-match).
   * llama.cpp defaults: 12 (simple/map-k/map-k4v), 24 (mod match).
   */
  ngramSizeN: number;
  /**
   * Draft m-gram length (--spec-ngram-*-size-m; mod variant: --spec-ngram-mod-n-max).
   * llama.cpp default: 48 (mod max: 64).
   */
  ngramSizeM: number;
  /** Minimum hits before drafting (--spec-ngram-*-min-hits; llama.cpp default 1) */
  ngramMinHits: number;
  /** Max draft tokens (--spec-draft-n-max). MTP ≈ 2 (Gemma assistant ≈ 4); DFlash ≈ 15. */
  maxDraftTokens: number;
  /** Min draft tokens (--spec-draft-n-min). llama.cpp default 0; MTP only. */
  minDraftTokens: number;
  /**
   * MTP draft probability (--spec-draft-p-min). 0 is llama.cpp's default and the
   * fastest with short drafts; a threshold mostly pays off with long ones.
   */
  draftProbability: number;
  /**
   * DFlash draft probability (same flag). The block is already computed when the
   * threshold applies, so 0 (llama.cpp's default) decodes faster than an early stop.
   */
  dflashProbability: number;
  /** Auto enables probabilistic drafting for MTP and DFlash on supporting binaries. */
  draftSampling: "auto" | "greedy" | "probabilistic";
  /** Draft physical batch (--spec-draft-n-ubatch); 0 inherits the main physical batch. */
  draftBatchSize: number;
  /**
   * Separate draft GGUF for DFlash or sidecar MTP (`-md` / `--model-draft`).
   * Required when speculativeMode is `dflash` or `ngram-dflash`. For MTP, set when
   * the next-n heads live in a sibling `mtp-*.gguf` (Gemma 4) rather than the language GGUF.
   */
  draftModelPath: string;
  /** External PLE-only GGUF (--ple). Empty uses the model's built-in table. */
  plePath: string;
  /**
   * LoRA adapter GGUFs loaded with the model (`--lora`). The file list needs a
   * reload; `scale` and `enabled` are applied live through POST /lora-adapters.
   */
  loraAdapters: LoraAdapterSetting[];
  /** Draft model GPU layers (`--spec-draft-ngl`); 99 ≈ all */
  draftGpuOffload: number;
  /** Empty follows the target; otherwise a llama.cpp device ID or none (CPU). */
  draftDevice: string;
  /** Prompt-cache RAM in MiB: undefined inherits server default, 0 disables, -1 unlimited. */
  cacheRamMiB?: number;
  /**
   * Vision projector GGUF (`-mm` / `--mmproj`). Empty = text-only.
   * Auto-filled from a sibling `mmproj*.gguf` when a model is selected.
   */
  mmprojPath: string;
  /**
   * GPU-offload the vision projector (llama.cpp `--mmproj-offload`, default on).
   * False passes `--no-mmproj-offload` so CLIP stays in system RAM.
   */
  mmprojOffloadToGpu: boolean;
  /** Empty follows the target; otherwise a llama.cpp device ID. */
  mmprojDevice: string;
  /**
   * How to split tensors across GPUs (`--tensor-split`). Empty = omit
   * (llama.cpp splits by VRAM, often 1:1). Stored in **device-index order**
   * (`75,25` = 75% of *layers* on GPU 0). The UI slider is “% of GPU-resident
   * weights on Main GPU” after `--n-cpu-moe` / `--n-cpu-ffn`, mapped with
   * {@link tensorSplitForTargetWeightShare}.
   */
  tensorSplit: string;
  /** How layers/rows are split (`--split-mode`). Default layer. */
  splitMode: GpuSplitMode;
  /**
   * Device that holds the compute graph / scratch (`--main-gpu`).
   * The settings UI also puts this card’s share of weights + KV first.
   */
  mainGpu: number;
  /** `model` uses the GGUF template. `builtin` / `file` override it at launch. */
  chatTemplateSource: ChatTemplateSource;
  /** Built-in llama.cpp template name when {@link chatTemplateSource} is `builtin`. */
  chatTemplateName: string;
  /** Jinja file path when {@link chatTemplateSource} is `file`. */
  chatTemplateFile: string;
  /**
   * Jinja engine. False sends `--no-jinja` and is only valid for the GGUF template.
   * A built-in name or a file forces this on.
   */
  chatTemplateJinja: boolean;
}

export interface RequestSettings {
  temperature: number;
  topP: number;
  topK: number;
  maxTokens: number;
  /** Min-p sampling (0 = disabled). llama.cpp's built-in default 0.05 is wrong
   *  for most current instruct/coder families, so we default it off. */
  minP: number;
  /** Presence penalty (OpenAI-style; 0 = disabled) */
  presencePenalty: number;
  /** Frequency penalty (OpenAI-style; 0 = disabled) */
  frequencyPenalty: number;
  /** Repetition penalty (llama.cpp style; 1.0 = disabled) */
  repeatPenalty: number;
  /**
   * Subtract {@link overthinkingPenaltyStrength} from hesitation-word logits
   * (Wait, maybe, But, …) on each chat request. Off by default: those words
   * are normal in code and tool calls.
   */
  overthinkingPenalty: boolean;
  /** Logit penalty applied when {@link overthinkingPenalty} is on. Paper sweep: 0.5–4. */
  overthinkingPenaltyStrength: number;
}

export interface ExtensionState {
  selectedModelPath: string;
  loadSettings: LlamaLoadSettings;
  requestSettings: RequestSettings;
  /** @deprecated prefer modelCapabilities.maxContextLength */
  modelMaxContext?: number;
  modelCapabilities?: ModelCapabilities;
}

export const DEFAULT_LOAD_SETTINGS: LlamaLoadSettings = {
  // Copilot Chat / agent prompts are large (tools + workspace). Keep one slot
  // so the full contextLength is available (llama.cpp splits ctx across -np).
  contextLength: 65536,
  gpuOffload: 99,
  cpuThreads: Math.max(1, Math.min(8, os.cpus().length || 4)),
  evalBatchSize: 2048,
  physicalBatchSize: 512,
  maxConcurrentPredictions: 1,
  nCpuMoe: 0,
  moeCacheMiB: 0,
  moeCacheCpuPercent: 0,
  nCpuFfn: 0,
  offloadKvCacheToGpu: true,
  cacheTypeK: "q8_0",
  cacheTypeV: "q8_0",
  keepModelInMemory: false,
  tryMmap: true,
  lazyMode: "auto",
  unifiedKvCache: true,
  flashAttention: "auto",
  contextCheckpoints: 32,
  // Reuse cached prefix chunks after a divergence (helps long agent threads).
  cacheReuse: 256,
  // Keep <think> in content *and* reasoning_content so Copilot Chat sees output.
  reasoningFormat: "deepseek-legacy",
  reasoningBudget: -1,
  ropeFreqBase: null,
  ropeFreqScale: null,
  seed: null,
  speculativeMode: "off",
  ngramVariant: "simple",
  ngramSizeN: 12,
  ngramSizeM: 48,
  ngramMinHits: 1,
  // MTP default. DFlash is bumped to 15 on mode switch / recommend.
  maxDraftTokens: 2,
  minDraftTokens: 0,
  // General confidence gate. Glimmer DFlash was fastest with the gate disabled.
  draftProbability: 0,
  dflashProbability: 0,
  draftSampling: "auto",
  draftBatchSize: 0,
  draftModelPath: "",
  plePath: "",
  loraAdapters: [],
  draftGpuOffload: 99,
  draftDevice: "",
  cacheRamMiB: undefined,
  mmprojPath: "",
  mmprojOffloadToGpu: true,
  mmprojDevice: "",
  tensorSplit: "",
  splitMode: "layer",
  mainGpu: 0,
  chatTemplateSource: "model",
  chatTemplateName: "",
  chatTemplateFile: "",
  chatTemplateJinja: true,
};

/**
 * Fallback sampling for models without a curated mode set (see modelModes.ts).
 * Near-greedy decoding makes reasoning models repeat themselves, so stay off the
 * floor; top_k 20 matches what most current instruct/coder families recommend.
 */
/**
 * A missing value falls back to the default; a present but out-of-range value
 * is clamped. `Number(null)` is 0, so absence is checked before coercion.
 */
function toNumber(value: unknown, fallback: number): number {
  if (value === null || value === undefined || value === "") {
    return fallback;
  }
  const n = typeof value === "number" ? value : Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function int(value: unknown, min: number, max: number, fallback: number): number {
  return Math.min(Math.max(Math.round(toNumber(value, fallback)), min), max);
}

function float(value: unknown, min: number, max: number, fallback: number): number {
  return Math.min(Math.max(toNumber(value, fallback), min), max);
}

/** Nullable numeric field: anything non-finite collapses to null ("auto"). */
function nullableFloat(value: unknown, min: number, max: number): number | null {
  if (value === null || value === undefined || value === "") {
    return null;
  }
  const n = typeof value === "number" ? value : Number(value);
  return Number.isFinite(n) ? Math.min(Math.max(n, min), max) : null;
}

function toBoolean(value: unknown, fallback: boolean): boolean {
  if (value === true || value === false) {
    return value;
  }
  if (typeof value === "string") {
    const s = value.trim().toLowerCase();
    if (s === "true" || s === "1" || s === "yes") {
      return true;
    }
    if (s === "false" || s === "0" || s === "no") {
      return false;
    }
  }
  if (value === null || value === undefined || value === "") {
    return fallback;
  }
  return Boolean(value);
}

const MAX_TOKENS_HARD_CAP = 8_388_608;

/**
 * Coerce anything (stale persisted state, a cleared number input, a hand-edited
 * globalState blob) into settings that llama-server can actually parse. Without
 * this an emptied field in the webview becomes `Number("")` = 0 and ships as
 * `-ub 0`, and corrupted state ships as `--ctx-size NaN`.
 */
export function normalizeLoadSettings(raw: Partial<LlamaLoadSettings> | undefined): LlamaLoadSettings {
  const d = DEFAULT_LOAD_SETTINGS;
  const s = raw || {};
  const evalBatchSize = int(s.evalBatchSize, 32, 1_048_576, d.evalBatchSize);
  // Settings saved before DFlash had its own threshold shared one value with an
  // old default of 0.75. Replace that default; keep anything else for the active method.
  const legacyProbability = s.dflashProbability === undefined;
  const savedProbability = float(s.draftProbability, 0, 1, d.draftProbability);
  const draftProbability = legacyProbability && savedProbability === 0.75 ? d.draftProbability : savedProbability;
  const forDflash = legacyProbability && speculativeUsesDflash(normalizeSpeculativeMode(s.speculativeMode));
  return {
    contextLength: int(s.contextLength, 512, MAX_TOKENS_HARD_CAP, d.contextLength),
    gpuOffload: int(s.gpuOffload, 0, 999, d.gpuOffload),
    cpuThreads: int(s.cpuThreads, 1, 256, d.cpuThreads),
    evalBatchSize,
    // llama-server rejects a physical batch larger than the logical batch.
    physicalBatchSize: Math.min(
      int(s.physicalBatchSize, 32, 1_048_576, d.physicalBatchSize),
      evalBatchSize
    ),
    maxConcurrentPredictions: int(s.maxConcurrentPredictions, 1, 64, d.maxConcurrentPredictions),
    nCpuMoe: int(s.nCpuMoe, 0, 999, d.nCpuMoe),
    moeCacheMiB: int(s.moeCacheMiB, 0, 1_048_576, d.moeCacheMiB),
    moeCacheCpuPercent: int(s.moeCacheCpuPercent, 0, 100, d.moeCacheCpuPercent),
    nCpuFfn: int(s.nCpuFfn, 0, 999, d.nCpuFfn),
    offloadKvCacheToGpu: toBoolean(s.offloadKvCacheToGpu, d.offloadKvCacheToGpu),
    cacheTypeK: normalizeKvCacheType(s.cacheTypeK),
    cacheTypeV: normalizeKvCacheType(s.cacheTypeV),
    keepModelInMemory: toBoolean(s.keepModelInMemory, d.keepModelInMemory),
    tryMmap: toBoolean(s.tryMmap, d.tryMmap),
    lazyMode: normalizeLazyMode(s.lazyMode),
    unifiedKvCache: toBoolean(s.unifiedKvCache, d.unifiedKvCache),
    flashAttention: normalizeFlashAttention(s.flashAttention),
    contextCheckpoints: int(s.contextCheckpoints, 0, 4096, d.contextCheckpoints),
    cacheReuse: int(s.cacheReuse, 0, 1_048_576, d.cacheReuse),
    reasoningFormat: normalizeReasoningFormat(s.reasoningFormat),
    reasoningBudget: int(s.reasoningBudget, -1, MAX_TOKENS_HARD_CAP, d.reasoningBudget),
    ropeFreqBase: nullableFloat(s.ropeFreqBase, 1, 1e9),
    ropeFreqScale: nullableFloat(s.ropeFreqScale, 0.001, 1000),
    seed: s.seed === null || s.seed === undefined ? null : int(s.seed, -1, 2 ** 31 - 1, -1),
    speculativeMode: normalizeSpeculativeMode(s.speculativeMode),
    ngramVariant: normalizeNgramSpecVariant(s.ngramVariant),
    ngramSizeN: int(s.ngramSizeN, 2, 512, d.ngramSizeN),
    ngramSizeM: int(s.ngramSizeM, 2, 2048, d.ngramSizeM),
    ngramMinHits: int(s.ngramMinHits, 1, 64, d.ngramMinHits),
    maxDraftTokens: int(s.maxDraftTokens, 0, 64, d.maxDraftTokens),
    minDraftTokens: int(s.minDraftTokens, 0, 64, d.minDraftTokens),
    draftProbability: forDflash ? d.draftProbability : draftProbability,
    dflashProbability: forDflash ? draftProbability : float(s.dflashProbability, 0, 1, d.dflashProbability),
    draftSampling: s.draftSampling === "greedy" || s.draftSampling === "probabilistic"
      ? s.draftSampling : "auto",
    draftBatchSize: int(s.draftBatchSize, 0, 1_048_576, d.draftBatchSize),
    draftModelPath: typeof s.draftModelPath === "string" ? s.draftModelPath.trim() : "",
    plePath: typeof s.plePath === "string" ? s.plePath.trim() : "",
    loraAdapters: normalizeLoraAdapters(s.loraAdapters),
    draftGpuOffload: int(s.draftGpuOffload, 0, 999, d.draftGpuOffload),
    draftDevice: normalizeDeviceId(s.draftDevice),
    cacheRamMiB: s.cacheRamMiB == null || String(s.cacheRamMiB).trim() === ""
      ? undefined : int(s.cacheRamMiB, -1, 1_048_576, 8192),
    mmprojPath: typeof s.mmprojPath === "string" ? s.mmprojPath.trim() : "",
    mmprojOffloadToGpu: toBoolean(s.mmprojOffloadToGpu, d.mmprojOffloadToGpu),
    mmprojDevice: normalizeDeviceId(s.mmprojDevice),
    tensorSplit: normalizeTensorSplit(s.tensorSplit),
    splitMode: normalizeGpuSplitMode(s.splitMode),
    mainGpu: int(s.mainGpu, 0, 7, d.mainGpu),
    ...chatTemplateLoadFields(s),
  };
}

/** Single backend device ID; never a device list or shell/flag fragment. */
export function normalizeDeviceId(value: unknown): string {
  const id = typeof value === "string" ? value.trim() : "";
  return /^[a-zA-Z][\w./:-]{0,127}$/.test(id) ? id : "";
}

function chatTemplateLoadFields(
  raw: Partial<LlamaLoadSettings>
): Pick<
  LlamaLoadSettings,
  "chatTemplateSource" | "chatTemplateName" | "chatTemplateFile" | "chatTemplateJinja"
> {
  const choice = normalizeChatTemplate({
    source: raw.chatTemplateSource,
    name: raw.chatTemplateName,
    file: raw.chatTemplateFile,
    jinja: raw.chatTemplateJinja,
  });
  return {
    chatTemplateSource: choice.source,
    chatTemplateName: choice.name,
    chatTemplateFile: choice.file,
    chatTemplateJinja: choice.jinja,
  };
}

export function normalizeRequestSettings(raw: Partial<RequestSettings> | undefined): RequestSettings {
  const d = DEFAULT_REQUEST_SETTINGS;
  const s = raw || {};
  return {
    temperature: float(s.temperature, 0, 2, d.temperature),
    topP: float(s.topP, 0, 1, d.topP),
    topK: int(s.topK, 0, 1000, d.topK),
    maxTokens: int(s.maxTokens, 16, MAX_TOKENS_HARD_CAP, d.maxTokens),
    minP: float(s.minP, 0, 1, d.minP),
    presencePenalty: float(s.presencePenalty, -2, 2, d.presencePenalty),
    frequencyPenalty: float(s.frequencyPenalty, -2, 2, d.frequencyPenalty),
    repeatPenalty: float(s.repeatPenalty, 0.5, 2, d.repeatPenalty),
    overthinkingPenalty: toBoolean(s.overthinkingPenalty, d.overthinkingPenalty),
    overthinkingPenaltyStrength: float(
      s.overthinkingPenaltyStrength,
      0.5,
      4,
      d.overthinkingPenaltyStrength
    ),
  };
}

export const DEFAULT_REQUEST_SETTINGS: RequestSettings = {
  temperature: 0.5,
  topP: 0.95,
  topK: 20,
  maxTokens: 16384,
  // Off by default: llama.cpp's built-in server defaults (min_p 0.05,
  // repeat-last-n 64) are tuned for generic prose, not current instruct/coder
  // families — official guidance for those is min_p 0 and no penalties.
  minP: 0,
  presencePenalty: 0,
  frequencyPenalty: 0,
  repeatPenalty: 1,
  overthinkingPenalty: false,
  overthinkingPenaltyStrength: 2,
};

export interface ServerStatus {
  running: boolean;
  pid?: number;
  port: number;
  host: string;
  modelPath?: string;
  endpoint: string;
  ownedByThisExtension: boolean;
  message: string;
  /** True when running and model/load/launch settings differ from the live server. */
  configDirty?: boolean;
  /** True while start/reload is in progress (model may be loading; HTTP not ready yet). */
  starting?: boolean;
  /** Latest boot progress line for the sidebar (e.g. "Loading model into memory… 12s"). */
  startMessage?: string;
  /** Why the last start of the selected model failed, while nothing runs since. */
  failure?: string;
  /** "remote": a server Llama AIO did not start; no lock, pid, or local probes. */
  mode?: "local" | "remote";
  /** Last probe of the remote server (remote mode only). */
  remote?: RemoteServerInfo;
}

/**
 * What the server card shows. A launch in progress wins over a server that
 * answers: during a reload that is still the old one, about to be stopped.
 * The launch ends before any follow-up notification is shown.
 */
export function effectiveServerUiState(opts: {
  starting?: boolean;
  running?: boolean;
  httpReady?: boolean;
}): { starting: boolean; ready: boolean } {
  const starting = !!opts.starting;
  return { starting, ready: !starting && !!(opts.httpReady || opts.running) };
}

export interface HfModelHit {
  id: string;
  downloads: number;
  likes: number;
  pipeline_tag?: string;
  tags?: string[];
  /** ISO date of the last commit. */
  lastModified?: string;
}

/** Orders the Hub search API and the website both offer. */
export type HfModelSort = "downloads" | "likes" | "lastModified";

export interface HfFileHit {
  path: string;
  size: number;
  url: string;
  /** Set when this row stands for a split GGUF (`-00001-of-00004`, …). */
  shardCount?: number;
  /** Hex sha256 from the HF tree `lfs.oid` field when present. */
  sha256?: string;
}
