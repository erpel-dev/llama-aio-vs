import * as fs from "fs";
import * as path from "path";
import { effectiveGpuSplitMode, effectiveOffloadDeviceOrder, parseTensorSplit } from "./gpuSplit";
import type { GpuMemoryInfo } from "./gpuInfo";
import {
  heuristicPleShare,
  pleFileStamp,
  isQwen4expArchitecture,
  shouldPinPleToCpu,
  type ModelCapabilities,
} from "./ggufMetadata";
import { usesSidecarMtp } from "./modelLibrary";
import type { LlamaServerFeatures } from "./llamaFeatures";
import {
  CHAT_TEMPLATE_FILE_MAX_BYTES,
  LlamaLoadSettings,
  lazyModeReadsFromDisk,
  normalizeLoadSettings,
  RequestSettings,
  speculativeUsesDflash,
  speculativeUsesMtp,
  speculativeUsesNgram,
} from "./types";

export type LlamaLoadMode = "mmap" | "mlock" | "none";

/**
 * llama.cpp `--load-mode`. Lazy PLE reads need mmap, so `--n-cpu-moe` /
 * `--n-cpu-ffn` no longer force `none` when `--lazy-mode` will actually
 * fault a large table.
 */
export function resolveLoadMode(
  settings: LlamaLoadSettings,
  options?: { caps?: ModelCapabilities; platform?: string }
): LlamaLoadMode {
  const platform = options?.platform ?? process.platform;
  if (settings.keepModelInMemory && platform !== "win32") {
    return "mlock";
  }
  const mmapRequested = settings.tryMmap || settings.keepModelInMemory;
  if (!mmapRequested) {
    return "none";
  }
  const cpuOverride = settings.nCpuMoe > 0 || (settings.nCpuFfn ?? 0) > 0;
  if (cpuOverride && !keepMmapForLazy(settings, options?.caps)) {
    return "none";
  }
  return "mmap";
}

/** Keep mmap so `--lazy-mode` can fault PLE / engram rows from disk. */
export function keepMmapForLazy(
  settings: LlamaLoadSettings,
  caps?: Pick<ModelCapabilities, "architecture" | "pleShare" | "fileSizeBytes">
): boolean {
  const lazy = settings.lazyMode || "auto";
  if (lazy === "off" || !settings.tryMmap) {
    return false;
  }
  if (lazy === "on") {
    return true;
  }
  if (!caps) {
    return false;
  }
  const file = caps.fileSizeBytes || 0;
  const share =
    typeof caps.pleShare === "number" && Number.isFinite(caps.pleShare) && caps.pleShare > 0
      ? caps.pleShare
      : heuristicPleShare(caps.architecture);
  const pleBytes = file * share;
  if (lazyModeReadsFromDisk("auto", pleBytes)) {
    return true;
  }
  // qwen4exp tables are always huge; file size may be unknown before the scan.
  return isQwen4expArchitecture(caps.architecture) && file <= 0;
}

/**
 * CPU builds ignore -ngl / GPU KV offload / --n-cpu-moe / --n-cpu-ffn. Apply the
 * same zeros for launch args and dirty-fingerprint so the sidebar matches what
 * start ships.
 */
const CPU_IGNORED_FIELDS = {
  gpuOffload: 0,
  offloadKvCacheToGpu: false,
  mmprojOffloadToGpu: false,
  mmprojDevice: "",
  draftDevice: "",
  nCpuMoe: 0,
  moeCacheMiB: 0,
  moeCacheCpuPercent: 0,
  nCpuFfn: 0,
} satisfies Partial<LlamaLoadSettings>;

type CpuIgnoredField = keyof typeof CPU_IGNORED_FIELDS;

export function normalizeLoadSettingsForCpuBackend(
  settings: LlamaLoadSettings
): LlamaLoadSettings {
  return { ...settings, ...CPU_IGNORED_FIELDS };
}

/** The fields a CPU build ignores, copied from `settings` (to preserve GPU preferences). */
export function pickCpuIgnoredFields(settings: LlamaLoadSettings): Pick<LlamaLoadSettings, CpuIgnoredField> {
  const out: Partial<LlamaLoadSettings> = {};
  for (const key of Object.keys(CPU_IGNORED_FIELDS) as CpuIgnoredField[]) {
    (out as Record<string, unknown>)[key] = settings[key];
  }
  return out as Pick<LlamaLoadSettings, CpuIgnoredField>;
}

/** Shell-ish display form of an argv list (clipboard / log), not a spawn argv. */
export function formatCommandDisplay(argv: readonly string[]): string {
  return argv.map(quoteCommandArg).join(" ");
}

function quoteCommandArg(value: string): string {
  if (value.length === 0) {
    return '""';
  }
  if (!/[\s"]/.test(value)) {
    return value;
  }
  return `"${value.replace(/\\/g, "\\\\").replace(/"/g, '\\"')}"`;
}

/**
 * llama.cpp counts the output layer in `-ngl`, so `-ngl <blockCount>` leaves
 * block 0 on the CPU. The UI treats a value at or above the block count as
 * "All"; pass one more so every block and the output layer are offloaded.
 */
export function gpuLayersArg(gpuOffload: number, blockCount?: number): number {
  return blockCount && blockCount > 0 && gpuOffload >= blockCount
    ? Math.max(gpuOffload, blockCount + 1)
    : gpuOffload;
}

/**
 * Build llama-server CLI args from load settings + model path.
 * Settings are normalized here as well as in the store, so no caller can put a
 * NaN/undefined/out-of-range value on the command line.
 *
 * `options.requestSampling` ships the current request defaults as server-side
 * sampling flags, so raw clients that omit sampling fields inherit them instead
 * of llama.cpp's generic built-ins (top_k 40, min_p 0.05, …). Per-request
 * values still win for our own frontends.
 */
export function buildServerArgs(
  modelPath: string,
  host: string,
  port: number,
  rawSettings: LlamaLoadSettings,
  options?: { gpus?: GpuMemoryInfo[]; requestSampling?: RequestSettings; caps?: ModelCapabilities;
    features?: LlamaServerFeatures }
): string[] {
  const settings = normalizeLoadSettings(rawSettings);
  if (!settings.plePath && options?.caps?.pleMissing) {
    throw new Error("This backbone has no PLE table. Attach a compatible PLE-only GGUF before starting.");
  }
  const checkDevice = (device: string): string => {
    if (device && device !== "none" && options?.gpus && !options.gpus.some(gpu => gpu.llamaDeviceId === device)) {
      throw new Error(`Selected llama.cpp device ${device} is unavailable. Choose an available device or Auto.`);
    }
    return device;
  };
  const args: string[] = [
    "-m",
    modelPath,
    "--host",
    host,
    "--port",
    String(port),
    "--ctx-size",
    String(settings.contextLength),
    "-ngl",
    String(gpuLayersArg(settings.gpuOffload, options?.caps?.blockCount)),
    "-t",
    String(settings.cpuThreads),
    "-b",
    String(settings.evalBatchSize),
    "-ub",
    String(settings.physicalBatchSize),
    "-np",
    String(settings.maxConcurrentPredictions),
  ];

  if (settings.plePath) {
    if (!options?.features?.externalPle) {
      throw new Error("External PLE tables require a llama.cpp build advertising --ple/--shard (upstream b12233 or newer). Update llama.cpp or clear the PLE attachment.");
    }
    if (settings.plePath.includes(",")) {
      throw new Error("The PLE path cannot contain a comma: llama.cpp interprets commas as shard separators.");
    }
    args.push(options.features.externalPle, settings.plePath);
  }

  if (settings.loraAdapters.length) {
    if (!options?.features?.lora) {
      throw new Error("LoRA adapters need a llama.cpp build with --lora. Update llama.cpp or remove the adapters.");
    }
    for (const adapter of settings.loraAdapters) {
      if (adapter.path.includes(",")) {
        throw new Error(`The LoRA path cannot contain a comma: llama.cpp reads commas as separators (${adapter.path}).`);
      }
    }
    // One comma-separated value: repeating --lora is deprecated. Not --lora-scaled FNAME:SCALE,
    // which splits on ':' and so breaks Windows drive paths. Adapters load at scale 1; the
    // strengths are set through POST /lora-adapters as soon as the server is ready.
    args.push("--lora", settings.loraAdapters.map(a => a.path).join(","));
  }

  // --cache-reuse: min chunk size reused via KV shifting (0 = off).
  const cacheReuse = Math.max(0, settings.cacheReuse ?? 0);
  if (options?.features?.cacheRam && settings.cacheRamMiB !== undefined) {
    args.push("--cache-ram", String(settings.cacheRamMiB));
  }
  if (cacheReuse > 0) {
    args.push("--cache-reuse", String(cacheReuse));
  }

  // --ctx-checkpoints: only when it differs from the llama.cpp default, so older
  // builds without the flag keep working out of the box.
  const checkpoints = Math.max(0, settings.contextCheckpoints ?? 32);
  if (checkpoints !== 32) {
    args.push("--ctx-checkpoints", String(checkpoints));
  }

  if (settings.nCpuMoe > 0) {
    args.push("--n-cpu-moe", String(settings.nCpuMoe));
  }
  const cache = effectiveServerCacheSettings(settings, options?.features, options?.caps);
  const moeCache = options?.features?.moeCache ? effectiveMoeCacheMiB(settings, options.caps) : 0;
  if (moeCache > 0) {
    args.push("--moe-cache-mib", String(moeCache));
    if (cache.moeCacheCpuPercent > 0) {
      args.push("--moe-cache-cpu-share", String(cache.moeCacheCpuPercent / 100));
    }
  }

  // Dense counterpart to --n-cpu-moe: first N layers' dense FFN tensors stay
  // in system RAM. MoE models reset this to 0 at normalize time. Only sent
  // when non-zero, so older builds without the flag keep booting.
  if ((settings.nCpuFfn ?? 0) > 0) {
    args.push("--n-cpu-ffn", String(settings.nCpuFfn));
  }

  if (!settings.offloadKvCacheToGpu) {
    args.push("--no-kv-offload");
  }

  // KV cache quantization (default q8_0 — ~½ KV size vs f16, good for long agent ctx).
  args.push("--cache-type-k", cache.cacheTypeK || "q8_0");
  args.push("--cache-type-v", cache.cacheTypeV || "q8_0");

  // Unified KV buffer across sequences (-kvu / -no-kvu).
  args.push(settings.unifiedKvCache ? "--kv-unified" : "--no-kv-unified");

  // Only pass -fa when overriding; "auto" is the llama.cpp default and the
  // value form is not accepted by older builds.
  const flashAttention = settings.flashAttention || "auto";
  if (flashAttention !== "auto") {
    args.push("--flash-attn", flashAttention);
  }

  // deepseek-legacy keeps thoughts in message.content (with <think> tags) *and*
  // reasoning_content, so Copilot Chat providers that only read `content` still
  // see the stream.
  args.push("--reasoning-format", settings.reasoningFormat || "deepseek-legacy");

  // Cap thinking tokens so think models can't spend the whole reply on reasoning.
  const reasoningBudget = settings.reasoningBudget ?? -1;
  if (reasoningBudget >= 0) {
    args.push("--reasoning-budget", String(reasoningBudget));
  }

  // `--jinja` must come immediately before a custom template. The default
  // (GGUF template, engine on) adds nothing, so untouched launches stay stable.
  appendChatTemplateArgs(args, settings);

  // Server-side sampling defaults (see doc comment above). Only shipped when a
  // caller provides request sampling, so older call sites keep working.
  const rs = options?.requestSampling;
  if (rs) {
    args.push("--temp", String(rs.temperature));
    args.push("--top-p", String(rs.topP));
    args.push("--top-k", String(rs.topK));
    args.push("--min-p", String(rs.minP));
    args.push("--presence-penalty", String(rs.presencePenalty));
    args.push("--frequency-penalty", String(rs.frequencyPenalty));
    args.push("--repeat-penalty", String(rs.repeatPenalty));
  }

  // Prefer current --load-mode over deprecated --mmap / --mlock / --no-mmap.
  // mlock is poorly supported on Windows — fall back to mmap when pinning is requested.
  // --n-cpu-moe / --n-cpu-ffn normally force none (mmap + overrides is slower),
  // except when --lazy-mode needs mmap to fault a large PLE table.
  args.push("--load-mode", resolveLoadMode(settings, { caps: options?.caps }));

  // Only pass -lzm when overriding; "auto" is the llama.cpp default and older
  // builds without the flag keep working.
  const lazyMode = settings.lazyMode || "auto";
  if (lazyMode !== "auto") {
    args.push("--lazy-mode", lazyMode);
  }

  if (settings.ropeFreqBase != null) {
    args.push("--rope-freq-base", String(settings.ropeFreqBase));
  }

  if (settings.ropeFreqScale != null) {
    args.push("--rope-freq-scale", String(settings.ropeFreqScale));
  }

  if (settings.seed != null) {
    args.push("--seed", String(settings.seed));
  }

  // Vision projector (CLIP / mmproj). llama.cpp defaults GPU-offload on.
  const mmproj = (settings.mmprojPath || "").trim();
  if (mmproj) {
    args.push("--mmproj", mmproj);
    if (!settings.mmprojOffloadToGpu) {
      args.push("--no-mmproj-offload");
    } else if (options?.features?.mmprojDevice && settings.mmprojDevice) {
      args.push("--mmproj-device", checkDevice(settings.mmprojDevice));
    }
  }

  // Multi-GPU: omit defaults so a single-GPU / older llama.cpp still starts.
  // --tensor-split is GPU0,GPU1,… (Vulkan/CUDA device order).
  // --split-mode none keeps the model on one card: drop the split and, when
  // llama.cpp device ids are known, pass --device so the other GPUs stay free.
  if (settings.gpuOffload > 0) {
    const split = parseTensorSplit(settings.tensorSplit);
    const listed = options?.gpus || [];
    // llama.cpp SYCL does not implement --split-mode row.
    const sycl = listed.some((g) => /^sycl/i.test((g.llamaDeviceId || "").trim()));
    const splitMode = effectiveGpuSplitMode(listed, settings.splitMode);
    if (splitMode === "none") {
      const gpus = listed.filter((g) => g.totalBytes > 0);
      const main = gpus.length
        ? Math.min(Math.max(0, settings.mainGpu || 0), gpus.length - 1)
        : Math.max(0, settings.mainGpu || 0);
      const deviceId = (gpus[main]?.llamaDeviceId || "").trim();
      args.push("--split-mode", "none");
      if (deviceId) {
        args.push("--device", deviceId);
      } else if (main !== 0) {
        args.push("--main-gpu", String(main));
      }
    } else if (split.length >= 2) {
      // CPU-held weights are copied to llama.cpp's first device for every
      // prompt batch: put the card with the fastest PCIe link first and
      // reorder the split and main GPU to match (offloadDeviceOrder).
      const order = effectiveOffloadDeviceOrder(listed, { ...settings, splitMode });
      const ids = order?.map((i) => (listed[i]?.llamaDeviceId || "").trim());
      if (order && ids && ids.every(Boolean) && split.length === order.length) {
        ids.forEach(checkDevice);
        args.push("--device", ids.join(","));
        args.push("--tensor-split", order.map((i) => String(split[i])).join(","));
        args.push("--split-mode", "layer");
        args.push("--main-gpu", String(Math.max(0, order.indexOf(settings.mainGpu || 0))));
      } else {
        args.push("--tensor-split", settings.tensorSplit);
        args.push("--split-mode", splitMode || "layer");
        args.push("--main-gpu", String(settings.mainGpu || 0));
      }
    } else if (sycl && settings.splitMode === "row") {
      args.push("--split-mode", "layer");
      if (settings.mainGpu !== 0) {
        args.push("--main-gpu", String(settings.mainGpu));
      }
    } else if (splitMode && splitMode !== "layer") {
      args.push("--split-mode", splitMode);
      if (settings.mainGpu !== 0) {
        args.push("--main-gpu", String(settings.mainGpu));
      }
    } else if (settings.mainGpu !== 0) {
      args.push("--main-gpu", String(settings.mainGpu));
    }
  }

  // Speculative decoding (llama.cpp ≥ ~b10xxx uses --spec-*). `--spec-type` is a
  // list: n-gram can stack with MTP or DFlash (cheap lookup first, neural draft
  // fills misses). llama.cpp then runs impls in a hardcoded priority order.
  if (speculativeUsesNgram(settings.speculativeMode)) {
    appendNgramSpecArgs(args, settings);
  }
  if (speculativeUsesMtp(settings.speculativeMode)) {
    args.push("--spec-type", "draft-mtp");
    args.push("--spec-draft-n-max", String(effectiveMaxDraftTokens(settings)));
    if (settings.minDraftTokens > 0) {
      args.push("--spec-draft-n-min", String(settings.minDraftTokens));
    }
    if (settings.draftProbability > 0) {
      args.push("--spec-draft-p-min", String(settings.draftProbability));
    }
    // Gemma 4 (and similar) load next-n heads from a sibling GGUF, not the
    // language file. Qwen-style baked-in MTP omits --model-draft.
    if (usesSidecarMtp(settings) && settings.draftModelPath) {
      args.push("--model-draft", settings.draftModelPath);
      args.push("--spec-draft-ngl", String(settings.draftGpuOffload));
    }
  } else if (speculativeUsesDflash(settings.speculativeMode) && settings.draftModelPath) {
    // DFlash needs a separate draft GGUF trained for the target model.
    args.push("--spec-type", "draft-dflash");
    args.push("--model-draft", settings.draftModelPath);
    args.push("--spec-draft-n-max", String(effectiveMaxDraftTokens(settings)));
    args.push("--spec-draft-ngl", String(settings.draftGpuOffload));
    if (settings.draftProbability > 0) {
      args.push("--spec-draft-p-min", String(settings.draftProbability));
    }
    // Quantized draft KV collapses acceptance (llama.cpp#25725); keep f16.
    args.push("--cache-type-k-draft", "f16");
    args.push("--cache-type-v-draft", "f16");
  }

  const neuralDraft = speculativeUsesMtp(settings.speculativeMode) ||
    (speculativeUsesDflash(settings.speculativeMode) && !!settings.draftModelPath);
  if (neuralDraft) {
    if (options?.features?.draftDevice && settings.draftDevice && settings.draftModelPath && settings.draftGpuOffload > 0) {
      args.push("--spec-draft-device", checkDevice(settings.draftDevice));
    }
    if (options?.features?.draftSampling) {
      const sampling = effectiveDraftSampling(settings);
      if (sampling) args.push("--spec-draft-sampling", sampling);
    }
    if (options?.features?.draftUbatch && settings.draftBatchSize > 0) {
      args.push("--spec-draft-n-ubatch", String(settings.draftBatchSize));
    }
  }

  // llama.cpp --fit defaults to on, but it cannot change user-set -ngl,
  // --tensor-split, or --n-cpu-moe (CPU tensor overrides). The probe then
  // logs "failed to fit params … n_gpu_layers already set … abort" and
  // mis-accounts multi-GPU + CPU MoE. We always set --ctx-size / -ngl, so
  // skip it (also required for sidecar MTP / DFlash draft probes).
  args.push("--fit", "off");

  // Qwen3.8-Flash-Next (and Gemma 3n-style PLE): keep the n-gram lookup table on
  // CPU. llama.cpp's LAYER_INPUT default usually does this anyway; the override
  // makes it explicit so -ngl 99 doesn't pull tens of GiB onto VRAM.
  if (shouldPinPleToCpu(options?.caps)) {
    args.push("--override-tensor", "per_layer_token_embd.=CPU");
  }

  return args;
}

/** Only experts forced to CPU in GPU-assigned layers can use the upstream cache.
 * Tensor parallelism currently throws in llama_moe_cache, so refuse it here.
 */
export function moeCacheEligibleLayers(settings: LlamaLoadSettings, caps?: ModelCapabilities): number {
  if (!caps?.isMoe || !caps.blockCount || settings.splitMode === "tensor" || settings.gpuOffload <= 0) return 0;
  const onGpu = settings.gpuOffload >= 99 ? caps.blockCount : Math.min(settings.gpuOffload, caps.blockCount);
  return Math.max(0, Math.min(settings.nCpuMoe, caps.blockCount) - (caps.blockCount - onGpu));
}

export function effectiveMoeCacheMiB(settings: LlamaLoadSettings, caps?: ModelCapabilities): number {
  return moeCacheEligibleLayers(settings, caps) > 0 ? settings.moeCacheMiB || 0 : 0;
}

export function effectiveDraftSampling(settings: LlamaLoadSettings): "greedy" | "probabilistic" | undefined {
  // Help advertises this flag on engines predating DFlash2 probabilistic
  // support. Do not infer technique support from the shared flag alone.
  if (!speculativeUsesMtp(settings.speculativeMode)) return undefined;
  if (settings.draftSampling === "greedy" || settings.draftSampling === "probabilistic") return settings.draftSampling;
  return "probabilistic";
}

export type ServerCacheSettings = Pick<LlamaLoadSettings, "cacheTypeK" | "cacheTypeV" | "moeCacheCpuPercent">;

function supportedCacheTypes(settings: LlamaLoadSettings, features?: LlamaServerFeatures) {
  return {
    cacheTypeK: settings.cacheTypeK === "f8_e4m3" && !features?.fp8CacheK ? "q8_0" as const : settings.cacheTypeK,
    cacheTypeV: settings.cacheTypeV === "f8_e4m3" && !features?.fp8CacheV ? "q8_0" as const : settings.cacheTypeV,
  };
}

/** The cache settings that can become launch arguments for this binary and model. */
export function effectiveServerCacheSettings(
  settings: LlamaLoadSettings, features?: LlamaServerFeatures, caps?: ModelCapabilities
): ServerCacheSettings {
  return {
    ...supportedCacheTypes(settings, features),
    moeCacheCpuPercent: features?.moeCache && features.moeCacheCpuShare && effectiveMoeCacheMiB(settings, caps) > 0
      ? settings.moeCacheCpuPercent : 0,
  };
}

/** Use for estimates. Keep saved choices intact when an older binary cannot apply them. */
export function supportedPerformanceSettings(settings: LlamaLoadSettings, features?: LlamaServerFeatures): LlamaLoadSettings {
  return { ...settings,
    moeCacheMiB: features?.moeCache ? settings.moeCacheMiB : 0,
    moeCacheCpuPercent: features?.moeCache && features.moeCacheCpuShare ? settings.moeCacheCpuPercent : 0,
    ...supportedCacheTypes(settings, features),
    draftSampling: features?.draftSampling ? settings.draftSampling : "greedy",
    draftBatchSize: features?.draftUbatch ? settings.draftBatchSize : 0,
    cacheRamMiB: features?.cacheRam ? settings.cacheRamMiB : undefined,
    mmprojDevice: features?.mmprojDevice ? settings.mmprojDevice : "",
    draftDevice: features?.draftDevice ? settings.draftDevice : "",
  };
}

export function performanceFeatureNotes(settings: LlamaLoadSettings, features: LlamaServerFeatures, caps?: ModelCapabilities): string[] {
  const notes: string[] = [];
  if ((settings.cacheTypeK === "f8_e4m3" && !features.fp8CacheK) ||
      (settings.cacheTypeV === "f8_e4m3" && !features.fp8CacheV)) {
    notes.push("This binary does not advertise FP8 for the selected KV cache. The unsupported selection uses q8_0.");
  }
  if (settings.moeCacheCpuPercent > 0 &&
      (!features.moeCache || !features.moeCacheCpuShare || !effectiveMoeCacheMiB(settings, caps))) {
    notes.push("Expert cache CPU share requires an active GPU expert cache and --moe-cache-cpu-share support.");
  }
  if (settings.cacheRamMiB !== undefined && !features.cacheRam) notes.push("Prompt-cache RAM override is inactive: this binary does not advertise --cache-ram.");
  if (settings.mmprojDevice && !features.mmprojDevice) notes.push("Projector device override is inactive: this binary does not advertise --mmproj-device.");
  if (settings.draftDevice && !features.draftDevice) notes.push("Draft device override is inactive: this binary does not advertise --spec-draft-device.");
  if (settings.moeCacheMiB > 0) {
    if (!features.moeCache) notes.push("GPU expert cache is inactive: the binary must advertise --moe-cache-mib and expose a usable GPU backend.");
    else if (!moeCacheEligibleLayers(settings, caps)) notes.push("GPU expert cache is inactive: it requires CPU MoE experts in GPU-assigned layers and a split mode other than Tensor.");
    // Measured on Vulkan (RX 9070 XT / 9060 XT, b12130): flint 24 GB with
    // --n-cpu-moe 28 went 34.6 → 18.6 tok/s with a 2 GiB cache, while the
    // same VRAM as 4 fewer CPU MoE layers gave 37.2 tok/s.
    else if (features.gpuBackend === "vulkan") notes.push("GPU expert cache measured slower on Vulkan than spending the same VRAM on fewer CPU MoE layers (flint 24 GB: 34.6 → 18.6 tok/s with 2 GiB). Consider --moe-cache-mib 0 and a lower --n-cpu-moe.");
  }
  const neuralDraft = speculativeUsesMtp(settings.speculativeMode) ||
    (speculativeUsesDflash(settings.speculativeMode) && !!settings.draftModelPath);
  if (neuralDraft && !features.draftSampling && effectiveDraftSampling(settings) === "probabilistic") {
    notes.push("Probabilistic drafting is inactive: this llama.cpp binary does not advertise --spec-draft-sampling with probabilistic support.");
  }
  if (neuralDraft && settings.draftBatchSize > 0 && !features.draftUbatch) {
    notes.push("Draft batch override is inactive: this llama.cpp binary does not advertise --spec-draft-n-ubatch.");
  }
  if (speculativeUsesDflash(settings.speculativeMode) && settings.draftSampling === "probabilistic") {
    notes.push("Draft sampling selection is inactive for DFlash: Llama AIO applies it to MTP only, because flag support alone cannot verify DFlash2 probabilistic support.");
  }
  return notes;
}

/** N-gram `--spec-type` + per-variant size flags. Safe to call in stacked modes. */
function appendNgramSpecArgs(args: string[], settings: LlamaLoadSettings): void {
  const variant = settings.ngramVariant || "simple";
  if (variant === "mod") {
    args.push("--spec-type", "ngram-mod");
    args.push("--spec-ngram-mod-n-match", String(settings.ngramSizeN));
    args.push("--spec-ngram-mod-n-max", String(Math.max(settings.ngramSizeM, settings.ngramSizeN)));
  } else {
    args.push("--spec-type", `ngram-${variant}`);
    args.push(`--spec-ngram-${variant}-size-n`, String(settings.ngramSizeN));
    args.push(`--spec-ngram-${variant}-size-m`, String(Math.max(settings.ngramSizeM, settings.ngramSizeN)));
    args.push(`--spec-ngram-${variant}-min-hits`, String(settings.ngramMinHits));
  }
}

/** Draft length actually passed as `--spec-draft-n-max` (DFlash defaults to 15). */
export function effectiveMaxDraftTokens(settings: LlamaLoadSettings): number {
  if (speculativeUsesDflash(settings.speculativeMode)) {
    return Math.max(1, settings.maxDraftTokens || 15);
  }
  if (speculativeUsesMtp(settings.speculativeMode)) {
    return Math.max(1, settings.maxDraftTokens);
  }
  return settings.maxDraftTokens;
}

/**
 * Stable fingerprint of everything that requires a server restart/reload
 * to take effect (model path + load settings + launch mode).
 */
export function serverConfigFingerprint(
  modelPath: string,
  rawSettings: LlamaLoadSettings,
  launchMode: string = "",
  cacheSupport?: { features: LlamaServerFeatures; caps?: ModelCapabilities }
): string {
  // Normalize first so the fingerprint describes the args we would actually run.
  const settings = normalizeLoadSettings(rawSettings);
  const spec = settings.speculativeMode;
  const cache = cacheSupport ? effectiveServerCacheSettings(settings, cacheSupport.features, cacheSupport.caps) : settings;
  return JSON.stringify({
    modelPath: (modelPath || "").trim(),
    plePath: settings.plePath,
    pleStamp: settings.plePath ? pleFileStamp(settings.plePath) : undefined,
    // Paths only: strength and on/off are applied to the running server.
    loraPaths: settings.loraAdapters.length ? settings.loraAdapters.map(a => a.path) : undefined,
    launchMode: launchMode || "",
    contextLength: settings.contextLength,
    gpuOffload: settings.gpuOffload,
    cpuThreads: settings.cpuThreads,
    evalBatchSize: settings.evalBatchSize,
    physicalBatchSize: settings.physicalBatchSize,
    maxConcurrentPredictions: settings.maxConcurrentPredictions,
    nCpuMoe: settings.nCpuMoe,
    moeCacheMiB: settings.moeCacheMiB,
    moeCacheCpuPercent: cache.moeCacheCpuPercent || undefined,
    nCpuFfn: settings.nCpuFfn ?? 0,
    offloadKvCacheToGpu: !!settings.offloadKvCacheToGpu,
    cacheTypeK: cache.cacheTypeK || "q8_0",
    cacheTypeV: cache.cacheTypeV || "q8_0",
    keepModelInMemory: !!settings.keepModelInMemory,
    tryMmap: !!settings.tryMmap,
    lazyMode: settings.lazyMode || "auto",
    unifiedKvCache: !!settings.unifiedKvCache,
    flashAttention: settings.flashAttention || "auto",
    reasoningFormat: settings.reasoningFormat || "deepseek-legacy",
    reasoningBudget: settings.reasoningBudget ?? -1,
    contextCheckpoints: settings.contextCheckpoints,
    cacheReuse: settings.cacheReuse ?? 0,
    cacheRamMiB: settings.cacheRamMiB,
    ropeFreqBase: settings.ropeFreqBase,
    ropeFreqScale: settings.ropeFreqScale,
    seed: settings.seed,
    speculativeMode: spec,
    maxDraftTokens: spec === "off" ? 0 : effectiveMaxDraftTokens(settings),
    minDraftTokens: speculativeUsesMtp(spec) ? settings.minDraftTokens : 0,
    draftProbability:
      speculativeUsesMtp(spec) || speculativeUsesDflash(spec) ? settings.draftProbability : 0,
    draftSampling: speculativeUsesMtp(spec) || speculativeUsesDflash(spec) ? settings.draftSampling : "auto",
    draftBatchSize: speculativeUsesMtp(spec) || speculativeUsesDflash(spec) ? settings.draftBatchSize : 0,
    draftModelPath:
      speculativeUsesDflash(spec) || usesSidecarMtp(settings) ? settings.draftModelPath || "" : "",
    draftGpuOffload:
      speculativeUsesDflash(spec) || usesSidecarMtp(settings) ? settings.draftGpuOffload : 0,
    draftDevice: (speculativeUsesDflash(spec) || usesSidecarMtp(settings)) && settings.draftGpuOffload > 0 ? settings.draftDevice : "",
    // N-gram knobs are CLI flags → restart-relevant. Omitted entirely when
    // n-gram speculation is off so old fingerprints stay stable.
    ...(speculativeUsesNgram(spec)
      ? {
          ngramVariant: settings.ngramVariant || "simple",
          ngramSizeN: settings.ngramSizeN,
          ngramSizeM: settings.ngramSizeM,
          ngramMinHits: settings.ngramMinHits,
        }
      : {}),
    mmprojPath: settings.mmprojPath || "",
    mmprojOffloadToGpu: !!settings.mmprojOffloadToGpu,
    mmprojDevice: settings.mmprojPath && settings.mmprojOffloadToGpu ? settings.mmprojDevice : "",
    tensorSplit: settings.tensorSplit || "",
    splitMode: settings.splitMode || "layer",
    mainGpu: settings.mainGpu || 0,
    chatTemplateSource: settings.chatTemplateSource || "model",
    chatTemplateName: settings.chatTemplateSource === "builtin" ? settings.chatTemplateName || "" : "",
    chatTemplateFile: settings.chatTemplateSource === "file" ? settings.chatTemplateFile || "" : "",
    chatTemplateJinja: settings.chatTemplateSource === "model" ? settings.chatTemplateJinja !== false : true,
  });
}

/**
 * Why this template choice cannot be launched, or undefined when it can.
 * A missing or oversized file is refused so the server does not silently
 * fall back to the GGUF template.
 */
export function chatTemplateFileProblem(rawSettings: LlamaLoadSettings): string | undefined {
  const settings = normalizeLoadSettings(rawSettings);
  if (settings.chatTemplateSource !== "file") {
    return undefined;
  }
  const file = settings.chatTemplateFile;
  if (!file) {
    return "Chat template file is not set. Pick a file or switch back to From model.";
  }
  const ext = path.extname(file).toLowerCase();
  if (ext !== ".jinja" && ext !== ".txt") {
    return `Chat template file must be .jinja or .txt: ${file}`;
  }
  let stat: fs.Stats;
  try {
    stat = fs.statSync(file);
  } catch {
    return `Chat template file is missing: ${file}. Pick another file or switch back to From model.`;
  }
  if (!stat.isFile()) {
    return `Chat template path is not a file: ${file}`;
  }
  if (stat.size > CHAT_TEMPLATE_FILE_MAX_BYTES) {
    return `Chat template file is too large (${stat.size} bytes, limit ${CHAT_TEMPLATE_FILE_MAX_BYTES}): ${file}`;
  }
  return undefined;
}

function appendChatTemplateArgs(args: string[], settings: LlamaLoadSettings): void {
  if (settings.chatTemplateSource === "builtin" && settings.chatTemplateName) {
    args.push("--jinja", "--chat-template", settings.chatTemplateName);
    return;
  }
  if (settings.chatTemplateSource === "file" && settings.chatTemplateFile) {
    args.push("--jinja", "--chat-template-file", settings.chatTemplateFile);
    return;
  }
  if (settings.chatTemplateJinja === false) {
    args.push("--no-jinja");
  }
}
