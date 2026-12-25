/**
 * Load-pane field catalog: labels, help, steps, and enum choices.
 * Navigation is owned by app.ts (↑↓ list · Enter edit · ←→ adjust).
 */
import os from "node:os";
import {
  FLASH_ATTENTION_MODES,
  GPU_SPLIT_MODES,
  KV_CACHE_TYPES,
  LAZY_MODES,
  type FlashAttention,
  type KvCacheType,
  type LazyMode,
} from "@llama-aio/core";

export const CPU_THREAD_MAX = Math.max(1, os.cpus().length || 8);

export const KV_TYPE_HELP: Record<KvCacheType, string> = {
  f32: "Full precision — largest KV by far",
  f16: "Half precision — uses the most VRAM of the usual picks",
  bf16: "Brain-float — similar footprint to f16",
  f8_e4m3: "FP8 — requires runtime support; otherwise uses q8_0",
  q8_0: "Halves KV size with little quality loss (default)",
  q5_1: "5-bit with min offset — between q8_0 and q4",
  q5_0: "5-bit — between q8_0 and q4",
  q4_1: "4-bit with min offset — slightly better than q4_0",
  q4_0: "Smallest classic KV — can hurt long-context prompt speed",
  iq4_nl: "4-bit non-linear codebook — q4 size, better quality",
};

export const FLASH_HELP: Record<FlashAttention, string> = {
  auto: "Let llama.cpp decide (recommended)",
  on: "Force on — often needed for quantized V cache",
  off: "Force off — quantized V will fail to start",
};

export const LAZY_HELP: Record<LazyMode, string> = {
  auto: "On for tensors > 4 GiB (PLE / n-gram tables)",
  on: "Always read large host tensors from disk (needs mmap)",
  off: "Keep the PLE table resident in RAM",
};

export type LoadFieldKind = "preset" | "number" | "enum" | "action";

export type LoadFieldDef =
  | {
      id: string;
      kind: "preset";
      presetId: string;
      label: string;
      help: string;
    }
  | {
      id: string;
      kind: "number";
      label: string;
      help: string;
      step: number;
      /** Which store bucket to patch. */
      store: "load" | "request";
      key: string;
      min: number | "ctxMin";
      max: number | "ctxMax" | "gpuMax" | "cpuMax";
    }
  | {
      id: string;
      kind: "enum";
      label: string;
      help: string;
      store: "load" | "request";
      key: string;
      options: Array<{ value: string; name: string }>;
    }
  | {
      id: string;
      kind: "action";
      action: "reload" | "updateProfile" | "revertProfile";
      label: string;
      help: string;
    };

export const LOAD_FIELD_DEFS: LoadFieldDef[] = [
  {
    id: "profile",
    kind: "enum",
    label: "Profile",
    help: "Saved settings for this model. Auto is the recommendation for this machine. New profiles are saved in the VS Code sidebar.",
    store: "load",
    key: "profile",
    // Filled from the store for the selected model.
    options: [],
  },
  {
    id: "action:updateProfile",
    kind: "action",
    action: "updateProfile",
    label: "Save edits to profile",
    help: "Enter stores the edited settings in the active profile.",
  },
  {
    id: "action:revertProfile",
    kind: "action",
    action: "revertProfile",
    label: "Discard profile edits",
    help: "Enter goes back to the settings the profile was saved with.",
  },
  {
    id: "preset:agent",
    kind: "preset",
    presetId: "agent",
    label: "Preset · Coding agent",
    help: "Enter applies: 64K ctx · KV q8_0/q8_0 · 1 slot — good for tools + history.",
  },
  {
    id: "preset:context",
    kind: "preset",
    presetId: "context",
    label: "Preset · Max context",
    help: "Enter applies: largest context that fits VRAM · KV q8_0/q4_0.",
  },
  {
    id: "preset:quality",
    kind: "preset",
    presetId: "quality",
    label: "Preset · Max quality",
    help: "Enter applies: 64K ctx · KV f16/q8_0 — spends VRAM on key precision.",
  },
  {
    id: "contextLength",
    kind: "number",
    label: "Context Length",
    help: "Tokens for prompt + generation (--ctx-size). Larger uses more KV VRAM.",
    step: 512,
    store: "load",
    key: "contextLength",
    min: 512,
    max: "ctxMax",
  },
  {
    id: "gpuOffload",
    kind: "number",
    label: "GPU Offload",
    help: "Max layers in VRAM (-ngl). Model layer count = full offload; 99 usually means all.",
    step: 1,
    store: "load",
    key: "gpuOffload",
    min: 0,
    max: "gpuMax",
  },
  {
    id: "tensorSplit",
    kind: "number",
    label: "Weights on main GPU",
    help: "Percent of GPU-resident weights on the Main GPU after CPU MoE/FFN (--tensor-split). llama.cpp still fills by layer count, so cheap first layers can get more of Main. The rest is split evenly across the other cards.",
    step: 1,
    store: "load",
    key: "tensorSplit",
    min: 10,
    max: 90,
  },
  {
    id: "splitMode",
    kind: "enum",
    label: "Split Mode",
    help: "How tensors are split (--split-mode). Layer shares the model across cards. Row needs a fast interconnect. Tensor splits every weight matrix (experimental). None keeps every GPU layer on the Main GPU.",
    store: "load",
    key: "splitMode",
    options: GPU_SPLIT_MODES.map((m) => ({
      value: m,
      name:
        m === "layer"
          ? "layer — default, sequential layers"
          : m === "row"
            ? "row — needs a fast GPU interconnect"
            : m === "tensor"
              ? "tensor — splits weight matrices (experimental)"
              : "none — Main GPU only (other cards stay free)",
    })),
  },
  {
    id: "mainGpu",
    kind: "enum",
    label: "Main GPU",
    help: "Device for the compute graph, scratch, and the weight-share above (--main-gpu). Pick the faster card by name.",
    store: "load",
    key: "mainGpu",
    options: Array.from({ length: 8 }, (_, i) => ({ value: String(i), name: `GPU ${i}` })),
  },
  {
    id: "cpuThreads",
    kind: "number",
    label: "CPU Threads",
    help: `CPU thread pool during generation (-t). Max is ${CPU_THREAD_MAX} logical cores.`,
    step: 1,
    store: "load",
    key: "cpuThreads",
    min: 1,
    max: "cpuMax",
  },
  {
    id: "maxConcurrentPredictions",
    kind: "number",
    label: "Concurrent Slots",
    help: "Server slots (-np). Use 1 for chat/agents — values > 1 split context across slots.",
    step: 1,
    store: "load",
    key: "maxConcurrentPredictions",
    min: 1,
    max: 16,
  },
  {
    id: "nCpuMoe",
    kind: "number",
    label: "CPU MoE Layers",
    help: "Keep MoE experts of the first N layers on CPU (--n-cpu-moe). Dense models ignore this.",
    step: 1,
    store: "load",
    key: "nCpuMoe",
    min: 0,
    max: 64,
  },
  {
    id: "moeCacheMiB",
    kind: "number",
    label: "GPU Expert Cache (MiB)",
    help: "--moe-cache-mib: 0 = off. Adds VRAM for caching CPU MoE experts in GPU-assigned layers; Tensor split unsupported. Only applied when the active binary advertises support.",
    step: 256,
    store: "load",
    key: "moeCacheMiB",
    min: 0,
    max: 1048576,
  },
  {
    id: "moeCacheCpuPercent",
    kind: "number",
    label: "Expert Cache CPU Share (%)",
    help: "Share of full GPU expert cache misses computed on CPU. Requires --moe-cache-cpu-share.",
    step: 5,
    store: "load",
    key: "moeCacheCpuPercent",
    min: 0,
    max: 100,
  },
  {
    id: "nCpuFfn",
    kind: "number",
    label: "CPU FFN Layers",
    help: "Keep dense FFN weights of the first N layers on CPU (--n-cpu-ffn). MoE models ignore this.",
    step: 1,
    store: "load",
    key: "nCpuFfn",
    min: 0,
    max: 64,
  },
  {
    id: "cacheTypeK",
    kind: "enum",
    label: "KV Cache Type (K)",
    help: "Key-cache dtype (--cache-type-k). q8_0 is the usual sweet spot.",
    store: "load",
    key: "cacheTypeK",
    options: KV_CACHE_TYPES.map((t) => ({ value: t, name: `${t} — ${KV_TYPE_HELP[t]}` })),
  },
  {
    id: "cacheTypeV",
    kind: "enum",
    label: "KV Cache Type (V)",
    help: "Value-cache dtype (--cache-type-v). Prefer matching K, or q4_0 V with q8_0 K.",
    store: "load",
    key: "cacheTypeV",
    options: KV_CACHE_TYPES.map((t) => ({ value: t, name: `${t} — ${KV_TYPE_HELP[t]}` })),
  },
  {
    id: "flashAttention",
    kind: "enum",
    label: "Flash Attention",
    help: "Flash Attention (-fa). Quantized V cache typically needs Auto or On.",
    store: "load",
    key: "flashAttention",
    options: FLASH_ATTENTION_MODES.map((m) => ({ value: m, name: `${m} — ${FLASH_HELP[m]}` })),
  },
  {
    id: "lazyMode",
    kind: "enum",
    label: "Lazy tensor reads",
    help: "On-demand disk reads of large host tensors (--lazy-mode). Needs mmap. Auto = on above 4 GiB (Flash-Next PLE).",
    store: "load",
    key: "lazyMode",
    options: LAZY_MODES.map((m) => ({ value: m, name: `${m} — ${LAZY_HELP[m]}` })),
  },
  {
    id: "offloadKvCacheToGpu",
    kind: "enum",
    label: "Offload KV to GPU",
    help: "Keep KV in VRAM (default). Off passes --no-kv-offload (system RAM).",
    store: "load",
    key: "offloadKvCacheToGpu",
    options: [
      { value: "true", name: "On — KV on GPU" },
      { value: "false", name: "Off — KV in system RAM" },
    ],
  },
  {
    id: "mmprojOffloadToGpu",
    kind: "enum",
    label: "Offload vision to GPU",
    help: "CLIP / mmproj GPU offload (default on). Off passes --no-mmproj-offload (system RAM).",
    store: "load",
    key: "mmprojOffloadToGpu",
    options: [
      { value: "true", name: "On — CLIP on GPU" },
      { value: "false", name: "Off — CLIP in system RAM" },
    ],
  },
  {
    id: "evalBatchSize",
    kind: "number",
    label: "Eval Batch Size",
    help: "Logical eval batch (-b). Higher can speed prompt ingest; needs more scratch VRAM.",
    step: 32,
    store: "load",
    key: "evalBatchSize",
    min: 32,
    max: 8192,
  },
  {
    id: "physicalBatchSize",
    kind: "number",
    label: "Physical Batch Size",
    help: "Physical ubatch (-ub). Caps activation scratch; often ≤ eval batch.",
    step: 32,
    store: "load",
    key: "physicalBatchSize",
    min: 32,
    max: 4096,
  },
  {
    id: "speculativeMode",
    kind: "enum",
    label: "Speculative Mode",
    help: "MTP uses next-n layers in the main GGUF, or a sibling mtp-*.gguf (Gemma 4). DFlash needs a separate draft GGUF. N-gram drafts from the prompt itself and can stack with MTP or DFlash.",
    store: "load",
    key: "speculativeMode",
    options: [
      { value: "off", name: "Off" },
      { value: "mtp", name: "MTP (draft-mtp)" },
      { value: "dflash", name: "DFlash (draft-dflash)" },
      { value: "ngram", name: "N-gram (no draft model)" },
      { value: "ngram-mtp", name: "N-gram + MTP" },
      { value: "ngram-dflash", name: "N-gram + DFlash" },
    ],
  },
  {
    id: "ngramVariant",
    kind: "enum",
    label: "N-gram Variant",
    help: "N-gram lookup strategy (--spec-type ngram-*). Simple = rolling prompt window; map-k = indexed lookup for long prompts; mod = classic prompt-lookup.",
    store: "load",
    key: "ngramVariant",
    options: [
      { value: "simple", name: "simple — rolling prompt window" },
      { value: "map-k", name: "map-k — indexed lookup (long prompts)" },
      { value: "map-k4v", name: "map-k4v — indexed + KV cache" },
      { value: "mod", name: "mod — classic prompt-lookup" },
    ],
  },
  {
    id: "ngramSizeN",
    kind: "number",
    label: "N-gram Lookup Size",
    help: "Lookup n-gram length in tokens (--spec-ngram-*-size-n; default 12). Longer = fewer false matches.",
    step: 1,
    store: "load",
    key: "ngramSizeN",
    min: 2,
    max: 512,
  },
  {
    id: "ngramSizeM",
    kind: "number",
    label: "N-gram Draft Length",
    help: "Drafted continuation length in tokens (--spec-ngram-*-size-m; default 48). Caps acceptance per step.",
    step: 1,
    store: "load",
    key: "ngramSizeM",
    min: 2,
    max: 2048,
  },
  {
    id: "ngramMinHits",
    kind: "number",
    label: "N-gram Min Hits",
    help: "Minimum occurrences before drafting (--spec-ngram-*-min-hits; default 1). Raise to 2–3 to skip coincidental matches.",
    step: 1,
    store: "load",
    key: "ngramMinHits",
    min: 1,
    max: 64,
  },
  {
    id: "maxDraftTokens",
    kind: "number",
    label: "Max Draft Tokens",
    help: "MTP/DFlash tokens to draft per step (--spec-draft-n-max). Separate from n-gram draft length. DFlash often uses 8–15.",
    step: 1,
    store: "load",
    key: "maxDraftTokens",
    min: 0,
    max: 64,
  },
  {
    id: "draftSampling",
    kind: "enum",
    label: "Draft Sampling",
    help: "--spec-draft-sampling: Auto enables probabilistic drafting for MTP and DFlash2 on supporting binaries. Plain DFlash drafts and older builds stay greedy.",
    store: "load",
    key: "draftSampling",
    options: [{ value: "auto", name: "Auto (recommended)" }, { value: "greedy", name: "Greedy" },
      { value: "probabilistic", name: "Probabilistic" }],
  },
  {
    id: "draftBatchSize",
    kind: "number",
    label: "Draft Physical Batch",
    help: "--spec-draft-n-ubatch: 0 inherits the main physical batch. Smaller can save draft VRAM. Only applied when the active binary advertises support.",
    step: 32,
    store: "load",
    key: "draftBatchSize",
    min: 0,
    max: 1048576,
  },
  {
    id: "draftGpuOffload",
    kind: "number",
    label: "Draft GPU Offload",
    help: "DFlash/sidecar-MTP draft layers in VRAM (--spec-draft-ngl). 99 ≈ all.",
    step: 1,
    store: "load",
    key: "draftGpuOffload",
    min: 0,
    max: 999,
  },
  {
    id: "temperature",
    kind: "number",
    label: "Temperature",
    help: "Sampling temperature for chat/completions (request body, not a load flag).",
    step: 0.05,
    store: "request",
    key: "temperature",
    min: 0,
    max: 2,
  },
  {
    id: "topP",
    kind: "number",
    label: "Top P",
    help: "Nucleus sampling top-p (request default).",
    step: 0.01,
    store: "request",
    key: "topP",
    min: 0,
    max: 1,
  },
  {
    id: "topK",
    kind: "number",
    label: "Top K",
    help: "Top-k sampling (request default).",
    step: 1,
    store: "request",
    key: "topK",
    min: 0,
    max: 200,
  },
  {
    id: "minP",
    kind: "number",
    label: "Min P",
    help: "Min-p sampling (request + server CLI default; 0 = disabled). llama-server's built-in 0.05 is wrong for most coder models.",
    step: 0.01,
    store: "request",
    key: "minP",
    min: 0,
    max: 1,
  },
  {
    id: "repeatPenalty",
    kind: "number",
    label: "Repeat Penalty",
    help: "Repetition penalty (1.0 = disabled). Above 1 helps prose, harms code.",
    step: 0.01,
    store: "request",
    key: "repeatPenalty",
    min: 0.5,
    max: 2,
  },
  {
    id: "presencePenalty",
    kind: "number",
    label: "Presence Penalty",
    help: "OpenAI-style presence penalty (0 = disabled). Qwen3 No-Think recommends 1.5.",
    step: 0.05,
    store: "request",
    key: "presencePenalty",
    min: -2,
    max: 2,
  },
  {
    id: "frequencyPenalty",
    kind: "number",
    label: "Frequency Penalty",
    help: "OpenAI-style frequency penalty (0 = disabled). Scales with token count.",
    step: 0.05,
    store: "request",
    key: "frequencyPenalty",
    min: -2,
    max: 2,
  },
  {
    id: "overthinkingPenalty",
    kind: "enum",
    label: "Overthinking Penalty",
    help: "Subtract Penalty Strength from Wait, maybe, But, and the other branch words on each chat request. Ids come from the running server and are cached per model. Off by default.",
    store: "request",
    key: "overthinkingPenalty",
    options: [
      { value: "off", name: "Off" },
      { value: "on", name: "On" },
    ],
  },
  {
    id: "overthinkingPenaltyStrength",
    kind: "number",
    label: "Penalty Strength",
    help: "Logit penalty when Overthinking Penalty is on. 2 shortened a lily-pad trace from 828 to 233 tokens. Range 0.5–4.",
    step: 0.5,
    store: "request",
    key: "overthinkingPenaltyStrength",
    min: 0.5,
    max: 4,
  },
  {
    id: "maxTokens",
    kind: "number",
    label: "Max Tokens",
    help: "Max new tokens per chat response (request default).",
    step: 256,
    store: "request",
    key: "maxTokens",
    min: 256,
    max: 32768,
  },
  {
    id: "action:reload",
    kind: "action",
    action: "reload",
    label: "Reload server",
    help: "Enter (or F12) applies dirty settings and restarts llama-server.",
  },
];

export function roundToStep(value: number, step: number, min: number, max: number): number {
  const clamped = Math.max(min, Math.min(max, value));
  if (step <= 0) {
    return clamped;
  }
  const rounded = Math.round(clamped / step) * step;
  // Avoid float noise on fractional steps (temperature / topP).
  const decimals = step < 1 ? Math.min(6, String(step).split(".")[1]?.length ?? 2) : 0;
  const cleaned = decimals ? Number(rounded.toFixed(decimals)) : rounded;
  return Math.max(min, Math.min(max, cleaned));
}

export function formatFieldValue(value: number | string, step?: number): string {
  if (typeof value === "string") {
    return value;
  }
  if (step !== undefined && step < 1) {
    const decimals = Math.min(6, String(step).split(".")[1]?.length ?? 2);
    return value.toFixed(decimals);
  }
  return String(value);
}
