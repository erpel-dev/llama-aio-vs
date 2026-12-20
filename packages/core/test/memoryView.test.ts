import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { estimateMemory, VRAM_HEADROOM_BYTES } from "../src/memoryEstimate";
import { buildMemoryView, computeMemoryView, shortGpuName, suggestMemoryFixes } from "../src/memoryView";
import { diffLoadSettings } from "../src/settingsDiff";
import { friendlyModelTitle } from "../src/modelLibrary";
import { denseCaps, GiB, loadSettings, moeCaps } from "./helpers";

const gpu = (totalGiB: number, name = "AMD Radeon RX 9070/9070 XT/9070 GRE", index = 0) => ({
  totalBytes: totalGiB * GiB,
  usedBytes: 1 * GiB,
  name,
  index,
  llamaDeviceId: `Vulkan${index}`,
  source: "test",
});

describe("shortGpuName", () => {
  it("drops the vendor and the SKU list", () => {
    assert.equal(shortGpuName({ name: "AMD Radeon RX 9070/9070 XT/9070 GRE" }, 0), "RX 9070");
    assert.equal(shortGpuName({ name: "NVIDIA GeForce RTX 4070" }, 0), "RTX 4070");
    assert.equal(shortGpuName({ name: "Radeon RX 9050 / 9060 XT" }, 1), "RX 9050/9060 XT");
  });

  it("falls back to the llama.cpp id for driver-only names", () => {
    assert.equal(shortGpuName({ name: "amdgpu", llamaDeviceId: "Vulkan1" }, 1), "Vulkan1");
    assert.equal(shortGpuName(undefined, 2), "GPU 2");
  });
});

describe("Muse Glimmer 1.5 30B UD-IQ3_XXS", () => {
  const caps = denseCaps({
    architecture: "muse-glimmer", fileSizeBytes: 13_124_419_872, blockCount: 52,
    embeddingLength: 6656, ffnLength: 19968, embeddingShares: { input: 0.0577, output: 0.0577 },
    attentionHeadCount: 32, attentionHeadCountKv: 2, slidingWindow: 2048,
    slidingWindowPattern: [true, true, true, false], maxContextLength: 1048576,
  });
  const settings = loadSettings({
    contextLength: 131072, physicalBatchSize: 2048, evalBatchSize: 4096,
    gpuOffload: 52, splitMode: "none", mainGpu: 1, flashAttention: "auto",
    cacheTypeK: "q8_0", cacheTypeV: "q8_0",
  });
  const gpus = [gpu(15.9, "RX 9060 XT"), gpu(15.9, "RX 9070 XT", 1)];

  // One transformer block: the file minus both embedding matrices, over 52 blocks.
  const blockBytes = caps.fileSizeBytes! * (1 - 0.0577 * 2) / 52;

  it("fits on the 9070 XT alone with the safety margin intact", () => {
    // Measured 13.5–13.7 GiB during generation at -ngl 52. The old estimate was 17.4 GiB.
    const { estimate, view } = computeMemoryView(caps, settings, gpus, { withFixes: true });
    assert.ok(estimate && view);
    assert.ok(estimate.totalGpuBytes >= 13.5 * GiB && estimate.totalGpuBytes < 14.2 * GiB);
    assert.equal(view.level, "good");
    assert.deepEqual(view.fixes, []);
    assert.deepEqual(view.idle, ["RX 9060 XT"]);
    assert.equal(view.devices[0].usedBytes, estimate.totalGpuBytes);
    assert.ok(view.devices[0].freeBytes! >= VRAM_HEADROOM_BYTES);
    assert.equal(estimate.gpuWeightsBytes + estimate.cpuWeightsBytes, caps.fileSizeBytes);
    // "All (52)" now offloads block 0 too. llama-fit-params b13517 at -ngl 52
    // (output and 51 blocks): 11609 MiB on the GPU, 894 MiB on the host.
    assert.ok(Math.abs((estimate.gpuWeightsBytes - blockBytes) / 2 ** 20 - 11609) < 50);
    assert.equal(estimate.layersOnGpu, 53);
    assert.equal(estimate.cpuKvBytes, 0);
    assert.ok(view.notes.some(note => note.includes("input embedding (")));
  });

  it("keeps the input on the host and counts output before repeating blocks", () => {
    const estimate = (gpuOffload: number, patch: Partial<typeof settings> = {}) =>
      estimateMemory(caps, { ...settings, ...patch, gpuOffload }, gpus[1])!;
    const all = estimate(99);
    assert.equal(all.cpuKvBytes, 0);
    assert.ok(Math.abs(all.cpuWeightsBytes / 2 ** 20 - 721) < 5);
    assert.equal(estimate(52).gpuWeightsBytes, all.gpuWeightsBytes, "All (blockCount) is full offload");
    const partial = estimate(51);
    assert.ok(partial.cpuKvBytes > 0);
    assert.ok(Math.abs(all.gpuWeightsBytes - partial.gpuWeightsBytes - 2 * blockBytes) < 1e6, "output and 50 blocks");
    assert.ok(partial.warnings.some(w => w.includes("input embedding and 2 of 52")));
    assert.equal(estimate(51, { nCpuFfn: 2 }).gpuWeightsBytes, partial.gpuWeightsBytes, "blocks 0–1 are already on the host");
    assert.ok(estimate(51, { nCpuFfn: 3 }).gpuWeightsBytes < partial.gpuWeightsBytes);
    const output = estimate(1);
    assert.equal(output.gpuKvBytes, 0);
    assert.equal(output.gpuWeightsBytes, caps.fileSizeBytes! * caps.embeddingShares!.output);
    assert.equal(estimate(0).totalGpuBytes, 0);
  });

  it("still budgets for long contexts, larger batches and disabled Flash Attention", () => {
    const estimate = (patch: Partial<typeof settings>) =>
      estimateMemory(caps, { ...settings, ...patch }, gpus[1], { gpus })!;
    assert.ok(estimate({ contextLength: 262144 }).willSpill);
    assert.ok(estimate({ physicalBatchSize: 4096 }).willSpill);
    assert.ok(estimate({ flashAttention: "off" }).willSpill);
    assert.ok(estimate({ physicalBatchSize: 512 }).gpuOverheadBytes < estimate({}).gpuOverheadBytes);
  });

  it("keeps the existing compute estimates for other architectures, backends and splits", () => {
    const generic = { ...caps, architecture: "other", embeddingShares: undefined };
    const cuda = [{ ...gpus[0], llamaDeviceId: "CUDA0" }];
    for (const [devices, load] of [
      [cuda, settings],
      [gpus, { ...settings, splitMode: "layer" }],
    ] as const) {
      const overhead = (model: typeof caps) =>
        estimateMemory(model, load, devices[0], { gpus: devices })!.gpuOverheadBytes;
      assert.equal(overhead(caps), overhead(generic));
    }
  });
});

describe("Muse Glimmer 1.5 30B on ROCm with a DFlash draft", () => {
  const MiB = 2 ** 20;
  const file = 13_124_419_872;
  const emb = 0.05769593937387935;
  // ROCm b13468, --tensor-split 40,60 -ngl 53: llama-fit-params put blocks
  // 0–21 (4201 MiB) on the RX 9060 XT and blocks 22–51 plus the output layer
  // (7580 MiB) on the RX 9070 XT. The dynamic quant makes later blocks larger.
  const early = 4201 * MiB / 22 / file;
  const late = (7580 * MiB - emb * file) / 30 / file;
  const caps = denseCaps({
    architecture: "muse-glimmer", fileSizeBytes: file, blockCount: 52, embeddingLength: 6656, ffnLength: 19968,
    embeddingShares: { input: emb, output: emb }, vocabSize: 201856,
    layerWeightShares: Array.from({ length: 52 }, (_, i) => (i < 22 ? early : late)),
    attentionHeadCount: 32, attentionHeadCountKv: 2, slidingWindow: 2048,
    slidingWindowPattern: [true, true, true, false], maxContextLength: 1048576,
  });
  const draftCaps = denseCaps({
    architecture: "dflash", fileSizeBytes: 1_883_987_232, blockCount: 5, embeddingLength: 6656, ffnLength: 19968,
    attentionHeadCount: 32, attentionHeadCountKv: 8, keyLength: 128, valueLength: 128, slidingWindow: 2048,
    slidingWindowPattern: [true, true, true, true, true], dflashTargetLayers: [2, 14, 26, 38, 50],
  });
  const gpus = [
    { ...gpu(15.92, "AMD Radeon RX 9060 XT"), llamaDeviceId: "ROCm0" },
    { ...gpu(15.92, "AMD Radeon RX 9070 XT", 1), llamaDeviceId: "ROCm1" },
  ];
  const settings = loadSettings({
    contextLength: 131072, gpuOffload: 52, evalBatchSize: 4096, physicalBatchSize: 2048,
    cacheTypeK: "q8_0", cacheTypeV: "q8_0", tensorSplit: "40,60", splitMode: "layer", mainGpu: 1,
    speculativeMode: "dflash", draftModelPath: "/m/dflash.gguf", draftGpuOffload: 99, draftDevice: "ROCm1",
  });
  const used = (s = settings) => {
    const { view } = computeMemoryView(caps, s, gpus, { draftCaps });
    return Object.fromEntries(view!.devices.map(d => [d.label, d.usedBytes / MiB]));
  };

  it("matches the server's measured VRAM on each card", () => {
    // /proc/<pid>/fdinfo for the running llama-server: 14192 MiB and 6085 MiB.
    // The old estimate said 12503 and 5999: it left out the draft's compute
    // buffer, spread the output layer across both cards and billed the main
    // card the generic compute formula.
    const now = used();
    assert.ok(Math.abs(now["RX 9070 XT"] - 14192) < 14192 * 0.03, String(now["RX 9070 XT"]));
    assert.ok(Math.abs(now["RX 9060 XT"] - 6085) < 6085 * 0.03, String(now["RX 9060 XT"]));
  });

  it("puts the output layer and logits on the last card of the split", () => {
    const { view } = computeMemoryView(caps, settings, gpus, { draftCaps });
    const seg = (label: string, key: string) =>
      view!.devices.find(d => d.label === label)!.segments.find(s => s.key === key)!.bytes / MiB;
    assert.ok(Math.abs(seg("RX 9060 XT", "weights") - 4201) < 30);
    assert.ok(Math.abs(seg("RX 9070 XT", "weights") - 7580) < 30);
    // Logits over ~202k tokens at -ub 2048 are ~1.5 GiB of the 9070 XT's buffer.
    assert.ok(seg("RX 9070 XT", "overhead") > seg("RX 9060 XT", "overhead"));
    const flipped = used({ ...settings, tensorSplit: "60,40", mainGpu: 0, draftDevice: "ROCm0" });
    assert.ok(flipped["RX 9070 XT"] > 7000, "the second card still holds output and logits");
  });

  it("scales the compute buffers with the batch", () => {
    const small = used({ ...settings, physicalBatchSize: 512 });
    assert.ok(used()["RX 9070 XT"] - small["RX 9070 XT"] > 2.5 * 1024, "target and draft logits both shrink");
  });
});

describe("buildMemoryView", () => {
  it("includes the desktop in the displayed overflow when the model alone fits", () => {
    const card = { ...gpu(16), llamaDeviceId: "CUDA0", drivesDisplay: true, usedBytes: 1.3 * GiB, idleUsedBytes: 1.3 * GiB };
    const caps = denseCaps({ fileSizeBytes: 13.25 * GiB });
    const { view, estimate } = computeMemoryView(caps, loadSettings({ contextLength: 8192, gpuOffload: 99 }), [card]);
    assert.ok(estimate!.totalGpuBytes < card.totalBytes);
    assert.equal(view!.level, "spill");
    assert.match(view!.headline, /^243 MiB over VRAM/);
  });
  it("reports a comfortable fit on one GPU as good with free space in the headline", () => {
    const caps = denseCaps({ fileSizeBytes: 8 * GiB });
    const s = loadSettings({ contextLength: 16384 });
    const g = [gpu(24)];
    const { view } = computeMemoryView(caps, s, g);
    assert.equal(view!.level, "good");
    assert.match(view!.headline, /^Fits on RX 9070 with .* to spare\.$/);
    assert.equal(view!.devices.length, 1);
    assert.equal(view!.devices[0]!.label, "RX 9070");
    assert.equal(view!.fixes.length, 0);
  });

  it("calls it tight (not spill) when it fits but leaves less than the headroom target", () => {
    const caps = denseCaps();
    const g = [gpu(16)];
    // Search a context whose estimate lands just under capacity − headroom.
    let s = loadSettings({ contextLength: 8192 });
    for (let ctx = 8192; ctx <= 262144; ctx += 1024) {
      const est = estimateMemory(caps, loadSettings({ contextLength: ctx, gpuOffload: 30 }), g[0], { gpus: g });
      const free = g[0]!.totalBytes - est!.totalGpuBytes;
      if (free > 0 && free < VRAM_HEADROOM_BYTES) {
        s = loadSettings({ contextLength: ctx, gpuOffload: 30 });
        break;
      }
    }
    const { view, estimate } = computeMemoryView(caps, s, g, { withFixes: true });
    assert.ok(estimate!.willSpill, "core should flag the missing headroom");
    assert.equal(view!.level, "tight");
    assert.match(view!.headline, /^Fits, but only .* free on RX 9070 \(target 1\.5 GiB\)\.$/);
    assert.ok(!view!.notes.some((n) => /^Tight on /.test(n)), "headline replaces the device warning");
  });

  it("calls real overflow spill and names the overage", () => {
    const caps = denseCaps({ fileSizeBytes: 30 * GiB });
    const g = [gpu(16)];
    const { view } = computeMemoryView(caps, loadSettings({ contextLength: 32768 }), g);
    assert.equal(view!.level, "spill");
    assert.match(view!.headline, /over VRAM on RX 9070/);
  });

  it("lists a GPU that gets no layers as idle instead of drawing an empty bar", () => {
    const caps = denseCaps({ fileSizeBytes: 8 * GiB });
    const g = [gpu(16, "AMD Radeon RX 9070/9070 XT/9070 GRE", 0), gpu(16, "AMD Radeon RX 9050 / 9060 XT", 1)];
    const { view } = computeMemoryView(caps, loadSettings({ contextLength: 16384, splitMode: "none" }), g);
    assert.deepEqual(view!.devices.map((d) => d.label), ["RX 9070"]);
    assert.deepEqual(view!.idle, ["RX 9050/9060 XT"]);
    assert.match(view!.footnote, /RX 9050\/9060 XT idle/);
  });

  it("shows RAM as a bar only when it holds real weight", () => {
    const caps = denseCaps();
    const g = [gpu(16)];
    const full = computeMemoryView(caps, loadSettings({ contextLength: 8192, gpuOffload: 99 }), [gpu(48)]).view!;
    assert.ok(!full.devices.some((d) => d.kind === "ram"));
    const partial = computeMemoryView(caps, loadSettings({ contextLength: 8192, gpuOffload: 10 }), g).view!;
    assert.ok(partial.devices.some((d) => d.kind === "ram"));
  });

  it("uses one RAM bar on the CPU backend", () => {
    const { view } = computeMemoryView(denseCaps({ fileSizeBytes: 4 * GiB }), loadSettings({ contextLength: 8192 }), [], {
      cpuOnly: true,
    });
    assert.deepEqual(view!.devices.map((d) => d.kind), ["ram"]);
    assert.match(view!.headline, /system RAM/);
  });

  it("returns undefined without an estimate", () => {
    assert.equal(buildMemoryView(undefined, loadSettings(), undefined, []), undefined);
  });
});

describe("suggestMemoryFixes", () => {
  it("offers a shorter context that actually restores headroom", () => {
    const caps = denseCaps({ fileSizeBytes: 11 * GiB });
    const g = [gpu(16)];
    const s = loadSettings({ contextLength: 262144, cacheTypeK: "q8_0", cacheTypeV: "q8_0" });
    const { view } = computeMemoryView(caps, s, g, { withFixes: true });
    assert.notEqual(view!.level, "good");
    const ctx = view!.fixes.find((f) => f.id === "context");
    assert.ok(ctx, `expected a context fix, got ${JSON.stringify(view!.fixes)}`);
    assert.ok((ctx!.patch.contextLength || 0) < s.contextLength);
    const after = computeMemoryView(caps, { ...s, ...ctx!.patch }, g).view!;
    assert.equal(after.level, "good");
  });

  it("suggests the idle second GPU when split mode is none", () => {
    const caps = denseCaps({ fileSizeBytes: 13 * GiB });
    const g = [gpu(16, "AMD Radeon RX 9070", 0), gpu(16, "AMD Radeon RX 9060 XT", 1)];
    const s = loadSettings({ contextLength: 65536, splitMode: "none" });
    const fixes = suggestMemoryFixes(caps, s, g);
    const both = fixes.find((f) => f.id === "gpus");
    assert.ok(both, `expected a multi-GPU fix, got ${JSON.stringify(fixes)}`);
    assert.equal(both!.label, "Use both GPUs");
    assert.deepEqual(both!.patch, { splitMode: "layer", tensorSplit: "" });
  });

  it("says how far a partial fix is still over instead of '0 B free'", () => {
    const caps = denseCaps({ fileSizeBytes: 20 * GiB });
    const g = [gpu(16, "AMD Radeon RX 9070", 0), gpu(16, "AMD Radeon RX 9060 XT", 1)];
    const s = loadSettings({ contextLength: 262144, cacheTypeK: "f16", cacheTypeV: "f16", splitMode: "none" });
    const fixes = suggestMemoryFixes(caps, s, g);
    assert.ok(fixes.length > 0);
    for (const f of fixes) {
      assert.ok(!/^0 B free$/.test(f.detail), `${f.id}: ${f.detail}`);
      if (f.level === "spill") {
        assert.match(f.detail, /^still .* over$/);
      }
    }
    const ranks = fixes.map((f) => ({ good: 0, unknown: 1, tight: 2, spill: 3 })[f.level]);
    assert.deepEqual(ranks, [...ranks].sort((a, b) => a - b), "better outcomes first");
  });

  it("never offers a fix that makes things worse and caps the list at three", () => {
    const caps = moeCaps({ fileSizeBytes: 60 * GiB });
    const g = [gpu(16)];
    const s = loadSettings({ contextLength: 131072, cacheTypeK: "f16", cacheTypeV: "f16" });
    const fixes = suggestMemoryFixes(caps, s, g);
    assert.ok(fixes.length <= 3);
    const base = computeMemoryView(caps, s, g).view!;
    const rank = { good: 0, unknown: 1, tight: 2, spill: 3 } as const;
    for (const f of fixes) {
      assert.ok(rank[f.level] <= rank[base.level], `${f.id} made it worse`);
    }
  });
});

describe("diffLoadSettings", () => {
  it("lists only changed, labelled keys with readable values", () => {
    const a = loadSettings({ contextLength: 81920, cacheTypeV: "q8_0", gpuOffload: 99 });
    const b = { ...a, contextLength: 65536, cacheTypeV: "q4_0" as const };
    assert.deepEqual(diffLoadSettings(a, b), [
      { key: "contextLength", label: "context window", from: "80k", to: "64k" },
      { key: "cacheTypeV", label: "KV cache V", from: "q8_0", to: "q4_0" },
    ]);
  });

  it("is empty without a launched snapshot (older lock files)", () => {
    assert.deepEqual(diffLoadSettings(undefined, loadSettings()), []);
  });
});

describe("friendlyModelTitle", () => {
  it("prefers the file name when general.name lacks the parameter count", () => {
    assert.equal(
      friendlyModelTitle(
        "Swift15-GSQfix-V1MIX-ISTAalloc-IQ3_XXS MTP",
        "/m/ukisai_Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"
      ),
      "Swift 1.5 Qwen3.8 27B · IQ3_XXS"
    );
  });

  it("keeps a good general.name and appends the quant", () => {
    assert.equal(
      friendlyModelTitle("Qwen3 Coder 30B A3B Instruct", "/m/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"),
      "Qwen3 Coder 30B A3B Instruct · Q4_K_M"
    );
  });

  it("handles MoE sizes and falls back when no size is in the file name", () => {
    assert.equal(friendlyModelTitle("", "/m/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"), "Qwen3 Coder 30B-A3B · Q4_K_M");
    assert.equal(friendlyModelTitle("my-model", "/m/my-model-q8.gguf"), "my-model");
  });
});

describe("display card headroom in the fit verdict", () => {
  // Two cards on a split. The RX 9060 XT drives the monitors and holds ~1.3 GiB of desktop.
  const settings = loadSettings({ contextLength: 8192, gpuOffload: 99, splitMode: "layer", tensorSplit: "50,50", mainGpu: 0 });
  const caps = denseCaps();
  const sizes = () => {
    const big = (id: string) => ({ totalBytes: 200 * GiB, usedBytes: 0, name: "RX 9070 XT", source: "t", llamaDeviceId: id });
    const est = estimateMemory(caps, settings, big("Vulkan0"), { gpus: [big("Vulkan0"), big("Vulkan1")] })!;
    return est.charts.gpus!.map((c) => c.totalBytes);
  };
  const cards = (display: boolean, freeA: number, freeB: number) => {
    const [a, b] = sizes();
    return [
      { totalBytes: a! + freeA * GiB, usedBytes: 1.3 * GiB, idleUsedBytes: 1.3 * GiB, name: "AMD Radeon RX 9060 XT", source: "t", llamaDeviceId: "Vulkan0", drivesDisplay: display },
      { totalBytes: b! + freeB * GiB, usedBytes: 0.1 * GiB, idleUsedBytes: 0.1 * GiB, name: "AMD Radeon RX 9070 XT", source: "t", llamaDeviceId: "Vulkan1" },
    ];
  };

  it("names the display card, and its free memory includes the desktop", () => {
    // By the estimate alone the 9070 XT has less free (1.9 vs 2.0 GiB); the desktop leaves the 9060 XT 0.7 GiB.
    const { view } = computeMemoryView(caps, settings, cards(true, 2.0, 1.9));
    assert.equal(view!.level, "tight");
    assert.match(view!.headline, /RX 9060 XT/);
    assert.match(view!.headline, /after the desktop's ~1\.3 GiB/);
    const a = view!.devices.find((d) => d.label.includes("9060"))!;
    assert.ok(Math.abs(a.freeBytes! - 0.7 * GiB) < 4096, `free ${a.freeBytes! / GiB}`);
    assert.equal(a.level, "tight");
    assert.equal(a.desktopBytes, 1.3 * GiB);
    // The warning never quotes a free figure at or above its own target.
    assert.ok(a.freeBytes! < VRAM_HEADROOM_BYTES);
  });

  it("stays green when no card drives a display", () => {
    const { view } = computeMemoryView(caps, settings, cards(false, 2.0, 1.9));
    assert.equal(view!.level, "good");
    assert.match(view!.headline, /at least 1\.9 GiB free on each/);
  });

  it("shows a shortfall in MiB when it would round to the target", () => {
    const { view } = computeMemoryView(caps, settings, cards(true, 2.78, 5));
    assert.equal(view!.level, "tight");
    assert.match(view!.headline, /only \d+ MiB free on RX 9060 XT/);
  });
});
