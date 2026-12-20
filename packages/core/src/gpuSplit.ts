/** llama.cpp --split-mode */
export type GpuSplitMode = "layer" | "row" | "tensor" | "none";

export const GPU_SPLIT_MODES: readonly GpuSplitMode[] = ["layer", "row", "tensor", "none"];

export function normalizeGpuSplitMode(
  value: unknown,
  fallback: GpuSplitMode = "layer"
): GpuSplitMode {
  return typeof value === "string" && (GPU_SPLIT_MODES as readonly string[]).includes(value)
    ? (value as GpuSplitMode)
    : fallback;
}

/**
 * Parse llama.cpp `--tensor-split` ("3,1" / "0.75,0.25" / "70,0,30").
 * Zeros are allowed (no layers on that device). Invalid or a single value → [].
 */
export function parseTensorSplit(raw: unknown): number[] {
  if (typeof raw !== "string") {
    return [];
  }
  const s = raw.trim();
  if (!s) {
    return [];
  }
  const parts = s
    .split(/[,/;:\s]+/)
    .map((p) => Number(p))
    .filter((n) => Number.isFinite(n) && n >= 0)
    .slice(0, 8);
  return parts.length >= 2 && parts.some((n) => n > 0) ? parts : [];
}

/** Canonical "3,1" / "0.75,0.25", or "" if empty/invalid. */
export function normalizeTensorSplit(raw: unknown): string {
  const parts = parseTensorSplit(raw);
  if (parts.length < 2) {
    return "";
  }
  return parts.map((n) => (Number.isInteger(n) ? String(n) : String(n))).join(",");
}

/**
 * Per-GPU fractions for weights + KV. Explicit `--tensor-split` wins;
 * otherwise llama.cpp's default of VRAM-proportional shares.
 *
 * Shares are always in **device-index order** (GPU0, GPU1, …), matching
 * llama.cpp `--tensor-split`. `--main-gpu` does not reorder this string.
 */
export function tensorSplitShares(
  tensorSplit: string | undefined,
  gpuCount: number,
  vramBytes: number[]
): number[] {
  const n = Math.max(1, Math.round(gpuCount) || 1);
  if (n === 1) {
    return [1];
  }
  const parsed = parseTensorSplit(tensorSplit || "");
  if (parsed.length >= 2) {
    const parts = parsed.slice(0, n);
    while (parts.length < n) {
      parts.push(0);
    }
    const sum = parts.reduce((a, b) => a + b, 0) || 1;
    return parts.map((p) => p / sum);
  }
  const totals = vramBytes.slice(0, n);
  while (totals.length < n) {
    totals.push(0);
  }
  const sum = totals.reduce((a, b) => a + b, 0);
  // A 0-byte probe (common while llama-server holds Vulkan) must not dump 100%
  // of weights onto the other card — that is the false "138% on GPU 0" warning.
  if (sum <= 0 || totals.some((b) => b <= 0)) {
    return Array.from({ length: n }, () => 1 / n);
  }
  return totals.map((b) => b / sum);
}

/**
 * Weight/KV shares for the memory bars and fit check.
 * `--split-mode none` parks everything on `--main-gpu` (the other cards stay empty).
 */
export function effectiveTensorSplitShares(
  tensorSplit: string | undefined,
  splitMode: GpuSplitMode | undefined,
  mainGpu: number,
  gpuCount: number,
  vramBytes: number[]
): number[] {
  const n = clampGpuCount(gpuCount);
  if (n === 1) {
    return [1];
  }
  if (splitMode === "none") {
    const main = clampMainGpuIndex(mainGpu, n);
    return Array.from({ length: n }, (_, i) => (i === main ? 1 : 0));
  }
  return tensorSplitShares(tensorSplit, n, vramBytes);
}

export const MAIN_GPU_SHARE_MIN = 0.1;
export const MAIN_GPU_SHARE_MAX = 0.9;
export const DEFAULT_MAIN_GPU_SHARE = 0.75;

function clampGpuCount(gpuCount: number): number {
  return Math.max(1, Math.round(gpuCount) || 1);
}

function clampMainGpuIndex(mainGpu: number, gpuCount: number): number {
  const n = clampGpuCount(gpuCount);
  const m = Math.round(Number(mainGpu) || 0);
  return Math.min(Math.max(0, m), n - 1);
}

function clampMainShare(mainShare: number): number {
  const n = Number(mainShare);
  if (!Number.isFinite(n)) {
    return DEFAULT_MAIN_GPU_SHARE;
  }
  return Math.min(MAIN_GPU_SHARE_MAX, Math.max(MAIN_GPU_SHARE_MIN, n));
}

/** Chart / summary order: main GPU first, then the others in device-index order. */
export function gpuDisplayOrder(gpuCount: number, mainGpu: number): number[] {
  const n = Math.max(0, Math.round(gpuCount) || 0);
  const order = Array.from({ length: n }, (_, i) => i);
  if (n < 2) {
    return order;
  }
  const main = clampMainGpuIndex(mainGpu, n);
  if (main > 0) {
    order.splice(main, 1);
    order.unshift(main);
  }
  return order;
}

/** Fraction of weights+KV currently on `--main-gpu` (device-order split). */
export function mainShareFromSplit(
  tensorSplit: string | undefined,
  mainGpu: number,
  gpuCount: number,
  vramBytes: number[]
): number {
  const n = clampGpuCount(gpuCount);
  const shares = tensorSplitShares(tensorSplit, n, vramBytes);
  return shares[clampMainGpuIndex(mainGpu, n)] ?? 1;
}

/**
 * UI share for the Main GPU: existing `--tensor-split` share, but never less
 * than the largest device share. Picking GPU 1 as Main with a leftover `3,1`
 * (75% on GPU 0) becomes 75% on GPU 1.
 */
export function mainShareForUi(
  tensorSplit: string | undefined,
  mainGpu: number,
  gpuCount: number,
  vramBytes: number[]
): number {
  const n = clampGpuCount(gpuCount);
  const shares = tensorSplitShares(tensorSplit, n, vramBytes);
  const current = shares[clampMainGpuIndex(mainGpu, n)] ?? 1;
  if (n < 2 || parseTensorSplit(tensorSplit || "").length < 2) {
    return current;
  }
  return Math.max(current, ...shares);
}

/**
 * llama.cpp `--tensor-split` in device-index order so `mainGpu` gets
 * `mainShare` of weights+KV. Remainder is split evenly across the others.
 * Empty for a single GPU.
 */
export function tensorSplitForMainShare(
  mainShare: number,
  mainGpu: number,
  gpuCount: number
): string {
  const n = clampGpuCount(gpuCount);
  if (n < 2) {
    return "";
  }
  const share = clampMainShare(mainShare);
  const main = clampMainGpuIndex(mainGpu, n);
  const mainPct = Math.round(share * 100);
  const restPct = 100 - mainPct;
  const others = n - 1;
  const base = Math.floor(restPct / others);
  let rem = restPct - base * others;
  const percents = Array.from({ length: n }, (_, i) => {
    if (i === main) {
      return mainPct;
    }
    const extra = rem > 0 ? 1 : 0;
    if (rem > 0) {
      rem -= 1;
    }
    return base + extra;
  });
  return percents.join(",");
}

/**
 * True when `--n-cpu-moe` / `--n-cpu-ffn` makes later GPU layers heavier than
 * the first ones, so a layer-count `--tensor-split` is not a weight split.
 * Row / tensor / none keep uniform (or Main-only) mass — no inverse needed.
 */
export function needsWeightAwareTensorSplit(
  splitMode: GpuSplitMode | undefined,
  options: LayerWeightMassOptions = {}
): boolean {
  if (splitMode === "row" || splitMode === "tensor" || splitMode === "none") {
    return false;
  }
  if (options.isMoe) {
    return (options.nCpuMoe || 0) > 0 && (options.moeExpertShare || 0) > 0;
  }
  return (options.nCpuFfn || 0) > 0 && (options.denseFfnShare || 0) > 0;
}

/**
 * Fraction of GPU-resident weights on `--main-gpu` after layer assignment and
 * CPU MoE / FFN. Falls back to the raw `--tensor-split` share when mass is uniform.
 */
export function mainWeightShareFromSplit(
  tensorSplit: string | undefined,
  mainGpu: number,
  gpuCount: number,
  vramBytes: number[],
  nLayers: number,
  layersOnGpu: number,
  splitMode: GpuSplitMode | undefined,
  options: LayerWeightMassOptions = {}
): number {
  const n = clampGpuCount(gpuCount);
  const shares = effectiveTensorSplitShares(tensorSplit, splitMode, mainGpu, n, vramBytes);
  const main = clampMainGpuIndex(mainGpu, n);
  if (n < 2 || nLayers < 1 || !needsWeightAwareTensorSplit(splitMode, options)) {
    return shares[main] ?? 1;
  }
  const weight = layerAwareWeightShares(nLayers, layersOnGpu, shares, splitMode, mainGpu, options);
  return weight[main] ?? shares[main] ?? 1;
}

/**
 * `--tensor-split` (device-index order) whose GPU-resident weight share on
 * `--main-gpu` is as close as possible to `targetMainWeightShare`.
 *
 * llama.cpp still fills by layer count, so this inverts
 * {@link layerAwareWeightShares}: 50% with `--n-cpu-moe` on the cheap first
 * layers typically emits more than 50% of layers onto Main. Falls back to
 * {@link tensorSplitForMainShare} when every GPU layer has the same mass.
 */
export function tensorSplitForTargetWeightShare(
  targetMainWeightShare: number,
  mainGpu: number,
  gpuCount: number,
  nLayers: number,
  layersOnGpu: number,
  splitMode: GpuSplitMode | undefined,
  options: LayerWeightMassOptions = {}
): string {
  const n = clampGpuCount(gpuCount);
  const target = clampMainShare(targetMainWeightShare);
  if (n < 2) {
    return "";
  }
  if (nLayers < 1 || !needsWeightAwareTensorSplit(splitMode, options)) {
    return tensorSplitForMainShare(target, mainGpu, n);
  }
  const main = clampMainGpuIndex(mainGpu, n);
  const targetPct = Math.round(target * 100);
  let best = tensorSplitForMainShare(target, mainGpu, n);
  let bestErr = Infinity;
  let bestPct = targetPct;
  for (let pct = 10; pct <= 90; pct++) {
    const candidate = tensorSplitForMainShare(pct / 100, mainGpu, n);
    const shares = tensorSplitShares(candidate, n, []);
    const weight = layerAwareWeightShares(
      nLayers,
      layersOnGpu,
      shares,
      splitMode || "layer",
      mainGpu,
      options
    );
    const err = Math.abs((weight[main] ?? 0) - target);
    if (err < bestErr - 1e-12) {
      best = candidate;
      bestErr = err;
      bestPct = pct;
      continue;
    }
    if (err > bestErr + 1e-12) {
      continue;
    }
    const closerToTarget = Math.abs(pct - targetPct) < Math.abs(bestPct - targetPct);
    if (closerToTarget || (pct < bestPct && Math.abs(pct - targetPct) === Math.abs(bestPct - targetPct))) {
      best = candidate;
      bestErr = err;
      bestPct = pct;
    }
  }
  return best;
}

/**
 * Canonical `--tensor-split` from per-device fractions (device order).
 * Zeros are kept so a 3-GPU "70,0,30" does not collapse to two parts.
 */
export function tensorSplitFromFractions(fractions: number[]): string {
  const n = fractions.length;
  if (n < 2) {
    return "";
  }
  const safe = fractions.map((f) => (Number.isFinite(f) && f > 0 ? f : 0));
  const sum = safe.reduce((a, b) => a + b, 0);
  if (sum <= 0) {
    return "";
  }
  const raw = safe.map((f) => (f / sum) * 100);
  const percents = raw.map((p) => Math.floor(p));
  let rem = 100 - percents.reduce((a, b) => a + b, 0);
  // Remainder goes only to devices that already have a share so zeros stay zero.
  const order = percents
    .map((p, i) => ({ i, frac: raw[i]! - p, raw: raw[i]! }))
    .filter((x) => x.raw > 0)
    .sort((a, b) => b.frac - a.frac);
  for (let k = 0; k < rem && order.length; k++) {
    const idx = order[k % order.length]?.i;
    if (idx !== undefined) {
      percents[idx] = (percents[idx] || 0) + 1;
    }
  }
  return percents.join(",");
}

/**
 * Keep relative shares among non-Main devices (including zeros) while moving
 * Main’s fraction. Used to walk a neighborhood around a capacity-aware seed.
 */
export function retargetTensorSplitMainShare(
  tensorSplit: string,
  mainGpu: number,
  newMainShare: number
): string {
  const parts = parseTensorSplit(tensorSplit);
  if (parts.length < 2) {
    return "";
  }
  const n = parts.length;
  const main = clampMainGpuIndex(mainGpu, n);
  const sum = parts.reduce((a, b) => a + b, 0);
  if (sum <= 0) {
    return "";
  }
  const shares = parts.map((p) => p / sum);
  const oldMain = shares[main] || 0;
  const othersTotal = Math.max(0, 1 - oldMain);
  const target = Math.min(0.95, Math.max(0.05, newMainShare));
  const newOthers = Math.max(0, 1 - target);
  const next = shares.map((s, i) => {
    if (i === main) {
      return target;
    }
    return othersTotal > 0 ? (s / othersTotal) * newOthers : 0;
  });
  return tensorSplitFromFractions(next);
}

/**
 * Fill Main first up to (VRAM − headroom − extras), then remaining cards
 * back-to-front (llama.cpp layer assignment). Returns "" when a split cannot
 * be expressed (one GPU). Caller still has to check willSpill.
 */
export function capacityAwareTensorSplit(
  vramBytes: number[],
  mainGpu: number,
  extrasOnMain: number,
  weightsPlusKv: number,
  headroomBytes: number
): string {
  const n = clampGpuCount(vramBytes.length);
  if (n < 2) {
    return "";
  }
  const main = clampMainGpuIndex(mainGpu, n);
  const usable = vramBytes.slice(0, n).map((cap) => Math.max(0, cap - Math.max(0, headroomBytes)));
  while (usable.length < n) {
    usable.push(0);
  }
  usable[main] = Math.max(0, (usable[main] || 0) - Math.max(0, extrasOnMain));
  const need = Math.max(0, weightsPlusKv);
  if (need <= 0) {
    return tensorSplitFromFractions(usable.map((u) => u || 0));
  }
  const alloc = Array.from({ length: n }, () => 0);
  const takeMain = Math.min(usable[main] || 0, need);
  alloc[main] = takeMain;
  let remain = need - takeMain;
  for (let i = n - 1; i >= 0 && remain > 0; i--) {
    if (i === main) {
      continue;
    }
    const take = Math.min(usable[i] || 0, remain);
    alloc[i] = take;
    remain -= take;
  }
  return tensorSplitFromFractions(alloc);
}

/**
 * Rewrite an explicit device-order split so the Main GPU receives the UI
 * share (at least the largest existing slice). Empty / auto is left empty.
 */
export function alignTensorSplitToMainGpu(
  tensorSplit: string | undefined,
  mainGpu: number,
  gpuCount: number,
  vramBytes: number[]
): string {
  const n = clampGpuCount(gpuCount);
  if (n < 2 || parseTensorSplit(tensorSplit || "").length < 2) {
    return "";
  }
  return tensorSplitForMainShare(
    mainShareForUi(tensorSplit, mainGpu, n, vramBytes),
    mainGpu,
    n
  );
}

export function tensorSplitSharesEqual(
  a: string | undefined,
  b: string | undefined,
  gpuCount: number,
  vramBytes: number[]
): boolean {
  const n = clampGpuCount(gpuCount);
  const sa = tensorSplitShares(a, n, vramBytes);
  const sb = tensorSplitShares(b, n, vramBytes);
  if (sa.length !== sb.length) {
    return false;
  }
  return sa.every((v, i) => Math.abs(v - (sb[i] || 0)) < 0.005);
}

/**
 * Old UI presets that always put the larger slice on GPU 0 (`3,1` = 75% GPU0).
 * Combined with Main GPU ≠ 0 this is the dual-GPU bug: the faster card was
 * selected as Main but still received the smaller share.
 */
const LEGACY_GPU0_FIRST = new Set(["3,1", "2,1", "4,1", "3,2"]);

export function isLegacyGpu0FirstSplit(tensorSplit: string | undefined): boolean {
  return LEGACY_GPU0_FIRST.has(normalizeTensorSplit(tensorSplit));
}

/**
 * Device index for each layer (`-1` = CPU).
 *
 * Layer split walks offloaded layers from the start of that range and fills
 * GPU0, GPU1, … by cumulative `--tensor-split` — the same `(k+1)/n_offload`
 * vs cumsum test llama.cpp uses. `--n-cpu-moe` / `--n-cpu-ffn` still apply
 * to model layer index 0..N-1, so the first GPUs get the cheap residual
 * layers and the last GPU gets the remaining full experts.
 *
 * Row / tensor split keeps every offloaded layer on every device; callers
 * should fall back to the raw tensor-split fractions for those modes.
 */
export function assignLayerDevices(
  nLayers: number,
  layersOnGpu: number,
  shares: number[],
  splitMode: GpuSplitMode | undefined,
  mainGpu: number,
  order?: readonly number[]
): number[] {
  if (order && order.length === shares.length && order.some((d, i) => d !== i)) {
    // llama.cpp sees the devices in `order` (--device): split and layers follow it.
    const inner = assignLayerDevices(nLayers, layersOnGpu, order.map((d) => shares[d] || 0), splitMode, Math.max(0, order.indexOf(mainGpu)));
    return inner.map((d) => (d < 0 ? d : order[d]!));
  }
  const n = Math.max(0, Math.round(nLayers) || 0);
  const onGpu = Math.min(n, Math.max(0, Math.round(layersOnGpu) || 0));
  const start = n - onGpu;
  const out = Array.from({ length: n }, () => -1);
  if (onGpu <= 0) {
    return out;
  }
  const nDev = Math.max(1, shares.length);
  const main = Math.min(Math.max(0, Math.round(mainGpu) || 0), nDev - 1);
  if (splitMode === "none" || nDev === 1) {
    for (let i = start; i < n; i++) {
      out[i] = main;
    }
    return out;
  }
  if (splitMode === "row" || splitMode === "tensor") {
    return out;
  }
  // llama.cpp (llama_model::load_tensors): layer il goes to the first device
  // whose cumulative split exceeds (il − i_gpu_start) / act_gpu_layers, where
  // a full offload counts the output layer too (act = n_layer + 1). The old
  // (k + 1) / n test put two layers fewer on the first card at 68/32 on 48
  // layers — ~1.6 GB of Groot 65B experts billed to the wrong GPU.
  const act = onGpu >= n ? n + 1 : onGpu;
  const total = shares.reduce((a, v) => a + (v || 0), 0) || 1;
  for (let k = 0; k < onGpu; k++) {
    const pos = k / act;
    let cum = 0;
    let dev = nDev - 1;
    for (let d = 0; d < nDev; d++) {
      cum += (shares[d] || 0) / total;
      if (cum > pos + 1e-9) {
        dev = d;
        break;
      }
    }
    out[start + k] = dev;
  }
  return out;
}

export interface LayerWeightMassOptions {
  isMoe?: boolean;
  nCpuMoe?: number;
  moeExpertShare?: number;
  nCpuFfn?: number;
  denseFfnShare?: number;
  /** llama.cpp device order when it differs from the GPU list (offloadDeviceOrder). */
  deviceOrder?: readonly number[];
  /** Measured per-block byte shares; blocks then weigh what they hold instead of 1 each. */
  layerWeights?: readonly number[];
}

/** Relative GPU-resident mass of one layer (0 if the layer is on CPU). */
export function layerGpuWeightMass(
  layerIndex: number,
  device: number,
  options: LayerWeightMassOptions = {}
): number {
  if (device < 0) {
    return 0;
  }
  if (options.isMoe) {
    const nCpu = Math.max(0, Math.round(options.nCpuMoe || 0));
    const share = Math.min(0.98, Math.max(0, options.moeExpertShare || 0));
    if (layerIndex < nCpu && share > 0) {
      return Math.max(0.02, 1 - share);
    }
    return 1;
  }
  const nCpu = Math.max(0, Math.round(options.nCpuFfn || 0));
  const share = Math.min(0.95, Math.max(0, options.denseFfnShare || 0));
  if (layerIndex < nCpu && share > 0) {
    return Math.max(0.05, 1 - share);
  }
  return 1;
}

/**
 * Per-device fractions of GPU-resident weights after layer assignment and
 * `--n-cpu-moe` / `--n-cpu-ffn`. Falls back to `shares` for row/tensor split
 * or when nothing was assigned.
 */
export function layerAwareWeightShares(
  nLayers: number,
  layersOnGpu: number,
  shares: number[],
  splitMode: GpuSplitMode | undefined,
  mainGpu: number,
  options: LayerWeightMassOptions = {},
  order?: readonly number[]
): number[] {
  const nDev = Math.max(1, shares.length);
  const fallback = shares.length === nDev ? shares : Array.from({ length: nDev }, () => 1 / nDev);
  if (splitMode === "row" || splitMode === "tensor") {
    return fallback;
  }
  const assign = assignLayerDevices(nLayers, layersOnGpu, shares, splitMode, mainGpu, order ?? options.deviceOrder);
  const mass = Array.from({ length: nDev }, () => 0);
  let tot = 0;
  for (let i = 0; i < assign.length; i++) {
    const d = assign[i]!;
    const m = layerGpuWeightMass(i, d, options) * (options.layerWeights?.[i] ?? 1);
    if (d >= 0 && d < nDev && m > 0) {
      mass[d] = (mass[d] || 0) + m;
      tot += m;
    }
  }
  if (tot <= 0) {
    return fallback;
  }
  return mass.map((m) => m / tot);
}

/**
 * Re-point a saved `mainGpu` / `tensorSplit` from the pre-fix GPU order to
 * the current one, so they still name the same physical cards. Uses
 * `legacyIndex` from detection; undefined when nothing needs to change.
 */
export function remapLegacyGpuOrder(
  settings: { mainGpu: number; tensorSplit: string },
  gpus: ReadonlyArray<{ legacyIndex?: number }>
): { mainGpu: number; tensorSplit: string } | undefined {
  const n = gpus.length;
  const legacy = gpus.map((g) => g.legacyIndex);
  if (n < 2 || legacy.some((p) => p === undefined || p < 0 || p >= n) || new Set(legacy).size !== n) {
    return undefined;
  }
  const newIndexOfLegacy = new Map(legacy.map((p, i) => [p as number, i]));
  const mainGpu = newIndexOfLegacy.get(settings.mainGpu) ?? settings.mainGpu;
  const parts = parseTensorSplit(settings.tensorSplit);
  let tensorSplit = settings.tensorSplit;
  if (parts.length === n) {
    tensorSplit = gpus.map((_, i) => parts[legacy[i] as number]).join(",");
  }
  if (mainGpu === settings.mainGpu && tensorSplit === settings.tensorSplit) {
    return undefined;
  }
  return { mainGpu, tensorSplit };
}

/** A link at least this much faster than llama.cpp's first device takes its place. */
export const OFFLOAD_LINK_MIN_RATIO = 1.5;

/** SYCL launches row requests as layer splits; estimates must use that mode too. */
export function effectiveGpuSplitMode(
  gpus: ReadonlyArray<{ llamaDeviceId?: string }>, mode: GpuSplitMode | undefined
): GpuSplitMode {
  return mode === "row" && gpus.some((g) => /^sycl/i.test(g.llamaDeviceId?.trim() || "")) ? "layer" : mode || "layer";
}

/** Device reorder that buildServerArgs can actually emit for this split. */
export function effectiveOffloadDeviceOrder(
  gpus: ReadonlyArray<{ pcieGBps?: number; llamaDeviceId?: string }>,
  settings: { tensorSplit?: string; splitMode?: GpuSplitMode; nCpuMoe?: number; nCpuFfn?: number }
): number[] | undefined {
  if (parseTensorSplit(settings.tensorSplit).length !== gpus.length ||
      !gpus.every((g) => !!g.llamaDeviceId?.trim())) {
    return undefined;
  }
  // SYCL's row split is launched as layer mode.
  const splitMode = effectiveGpuSplitMode(gpus, settings.splitMode);
  return offloadDeviceOrder(gpus, { ...settings, splitMode });
}

/**
 * Device order (indices into `gpus`) for a layer split whose CPU-held weights
 * are copied to the first GPU for every prompt batch (llama.cpp op offload):
 * the card with the fastest PCIe link first, the rest in their usual order.
 * Undefined when nothing stays in RAM, a link is unknown, or the first device
 * already has the fastest link.
 *
 * RX 9070 XT (PCIe 3.0 x16, 15.8 GB/s) + RX 9060 XT (chipset PCIe 2.0 x4,
 * 2 GB/s) with Groot 65B and 23 CPU-MoE layers: prompts 80 → 353 tok/s at
 * -ub 1024, and a 64k agent session 741 → 171 s at -ub 2048 with the 9070 XT
 * first. With the slow card first its long copy jobs also tripped the amdgpu
 * 2 s compute timeout (ErrorDeviceLost).
 */
export function offloadDeviceOrder(
  gpus: ReadonlyArray<{ pcieGBps?: number }>,
  settings: { splitMode?: GpuSplitMode; nCpuMoe?: number; nCpuFfn?: number }
): number[] | undefined {
  if (gpus.length < 2 || (settings.splitMode && settings.splitMode !== "layer")) {
    return undefined;
  }
  if (!((settings.nCpuMoe || 0) > 0 || (settings.nCpuFfn || 0) > 0)) {
    return undefined;
  }
  const bw = gpus.map((g) => g.pcieGBps || 0);
  if (bw.some((b) => !(b > 0))) {
    return undefined;
  }
  let fastest = 0;
  for (let i = 1; i < bw.length; i++) {
    if (bw[i]! > bw[fastest]!) {
      fastest = i;
    }
  }
  if (fastest === 0 || bw[fastest]! < bw[0]! * OFFLOAD_LINK_MIN_RATIO) {
    return undefined;
  }
  return [fastest, ...gpus.map((_, i) => i).filter((i) => i !== fastest)];
}
