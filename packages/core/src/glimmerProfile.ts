import * as fs from "fs";
import * as path from "path";
import { dflashTarget, validateDflashDraft } from "./dflash";
import { ModelCapabilities, readModelCapabilities } from "./ggufMetadata";
import { GpuMemoryInfo, gpuModelTokens } from "./gpuInfo";
import { estimateMemory } from "./memoryEstimate";
import { LlamaLoadSettings } from "./types";

export function isGlimmerInt4(model?: ModelCapabilities): model is ModelCapabilities {
  return model?.architecture === "muse-glimmer" && model.fileType === 14 &&
    model.blockCount === 52 && model.embeddingLength === 6656 && model.maxContextLength >= 131072 &&
    dflashTarget(model).toLowerCase() === "muse-glimmer-1.5-30b" &&
    /-INT4-Q4_K\.gguf$/i.test(model.path);
}

// A stock b13468 rejects Glimmer 1.5 even with --no-mmproj-offload.
// Check the actual installed library so a backport works too.
export function supportsGlimmerVision(binary: string): boolean {
  try {
    const lib = path.join(path.dirname(binary), "libmtmd.so.1");
    return fs.statSync(lib).size < 64 * 1024 ** 2 &&
      fs.readFileSync(lib).includes("muse-glimmer-1.5");
  } catch {
    return false;
  }
}

export function glimmerDraft(model: ModelCapabilities, selected: string): ModelCapabilities | undefined {
  const file = path.join(path.dirname(model.path), "dflash-" + path.basename(model.path));
  if (selected && selected !== file) return;
  try {
    const draft = readModelCapabilities(file);
    validateDflashDraft(model, draft);
    if (draft.fileType === 15 && draft.blockCount === 5 && draft.embeddingLength === model.embeddingLength &&
        draft.dflashTargetLayers?.join(",") === "2,14,26,38,50") return draft;
  } catch {
    // An absent, partial or incompatible companion must not prevent model selection.
  }
}

/**
 * Profile values that differ from the general defaults and suit only this
 * benchmarked setup. Leaving Glimmer restores the defaults for any still unchanged.
 */
export const GLIMMER_PROFILE_ONLY = {
  draftProbability: 0, cacheRamMiB: 0, cacheReuse: 0, contextCheckpoints: 0,
  unifiedKvCache: false, mmprojOffloadToGpu: false,
} as const satisfies Partial<LlamaLoadSettings>;

/**
 * Single-stream winner in benchmarks/glimmer-1.5, in llama.cpp device order.
 * Benchmarked with ROCm0 = 9060 XT, ROCm1 = 9070 XT. In the reverse order the
 * split is mirrored, but llama.cpp then puts the output layer and its logits
 * buffer on the 9060 XT: the memory estimate still gates it, the speed is untested.
 */
export function glimmerProfile(
  model: ModelCapabilities, draft: ModelCapabilities, current: LlamaLoadSettings, gpus: GpuMemoryInfo[]
): LlamaLoadSettings | undefined {
  if (!isGlimmerInt4(model) || gpus.length !== 2 ||
      !gpus.every((g, i) => g.totalBytes >= 15.5 * 1024 ** 3 && g.llamaDeviceId === "ROCm" + i)) return;
  const mainGpu = gpus.findIndex(g => gpuModelTokens(g.name || "").includes("rx9070"));
  if (mainGpu < 0 || !gpuModelTokens(gpus[1 - mainGpu].name || "").includes("rx9060")) return;
  const candidate: LlamaLoadSettings = {
    ...current,
    contextLength: 131072, mainGpu, splitMode: "layer", tensorSplit: mainGpu ? "30,70" : "70,30",
    gpuOffload: 99, nCpuMoe: 0, nCpuFfn: 0, tryMmap: true, offloadKvCacheToGpu: true,
    cacheTypeK: "q8_0", cacheTypeV: "q8_0", cpuThreads: 8, maxConcurrentPredictions: 1,
    evalBatchSize: 4096, physicalBatchSize: 512, flashAttention: "on",
    ...GLIMMER_PROFILE_ONLY,
    speculativeMode: "dflash", draftModelPath: draft.path, maxDraftTokens: 15,
    minDraftTokens: 0, draftDevice: gpus[mainGpu].llamaDeviceId!,
    draftGpuOffload: 99, draftBatchSize: 0, draftSampling: "auto",
    mmprojDevice: "", keepModelInMemory: false,
  };
  const estimate = estimateMemory(model, candidate, gpus[0], { gpus, draftCaps: draft });
  return estimate && !estimate.willSpill ? candidate : undefined;
}
