import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  alignTensorSplitToMainGpu,
  gpuDisplayOrder,
  isLegacyGpu0FirstSplit,
  mainShareForUi,
  mainShareFromSplit,
  normalizeGpuSplitMode,
  normalizeTensorSplit,
  parseTensorSplit,
  remapLegacyGpuOrder,
  offloadDeviceOrder,
  capacityAwareTensorSplit,
  retargetTensorSplitMainShare,
  tensorSplitFromFractions,
  tensorSplitForMainShare,
  tensorSplitForTargetWeightShare,
  tensorSplitShares,
  tensorSplitSharesEqual,
  effectiveTensorSplitShares,
  assignLayerDevices,
  layerAwareWeightShares,
  mainWeightShareFromSplit,
} from "../src/gpuSplit";

describe("parseTensorSplit", () => {
  it("accepts comma-separated positive numbers", () => {
    assert.deepEqual(parseTensorSplit("3,1"), [3, 1]);
    assert.deepEqual(parseTensorSplit("0.75, 0.25"), [0.75, 0.25]);
    assert.deepEqual(parseTensorSplit("3;1"), [3, 1]);
    assert.deepEqual(parseTensorSplit("0,1"), [0, 1]);
    assert.deepEqual(parseTensorSplit("70,0,30"), [70, 0, 30]);
  });

  it("rejects empty, junk, and a single value", () => {
    assert.deepEqual(parseTensorSplit(""), []);
    assert.deepEqual(parseTensorSplit("  "), []);
    assert.deepEqual(parseTensorSplit("nope"), []);
    assert.deepEqual(parseTensorSplit("3"), []);
    assert.deepEqual(parseTensorSplit(undefined), []);
  });
});

describe("normalizeTensorSplit", () => {
  it("canonicalizes or clears", () => {
    assert.equal(normalizeTensorSplit("3, 1"), "3,1");
    assert.equal(normalizeTensorSplit("0.75,0.25"), "0.75,0.25");
    assert.equal(normalizeTensorSplit("1"), "");
    assert.equal(normalizeTensorSplit("abc"), "");
  });
});

describe("normalizeGpuSplitMode", () => {
  it("keeps layer/row/tensor/none and falls back otherwise", () => {
    assert.equal(normalizeGpuSplitMode("row"), "row");
    assert.equal(normalizeGpuSplitMode("none"), "none");
    assert.equal(normalizeGpuSplitMode("layer"), "layer");
    assert.equal(normalizeGpuSplitMode("tensor"), "tensor");
    assert.equal(normalizeGpuSplitMode("nope"), "layer");
  });
});

describe("tensorSplitShares", () => {
  it("uses explicit split when set", () => {
    assert.deepEqual(tensorSplitShares("3,1", 2, [16, 16]), [0.75, 0.25]);
  });

  it("falls back to VRAM-proportional shares", () => {
    assert.deepEqual(tensorSplitShares("", 2, [16, 8]), [2 / 3, 1 / 3]);
  });

  it("is a single 1 for one GPU", () => {
    assert.deepEqual(tensorSplitShares("3,1", 1, [16]), [1]);
  });

  it("does not dump 100% onto one card when the other reports 0 VRAM", () => {
    assert.deepEqual(tensorSplitShares("", 2, [16, 0]), [0.5, 0.5]);
  });
});

describe("effectiveTensorSplitShares", () => {
  it("ignores tensor-split when split-mode is none", () => {
    assert.deepEqual(effectiveTensorSplitShares("90,10", "none", 0, 2, [16, 16]), [1, 0]);
    assert.deepEqual(effectiveTensorSplitShares("90,10", "none", 1, 2, [16, 16]), [0, 1]);
  });

  it("keeps a layer split when mode is layer", () => {
    assert.deepEqual(effectiveTensorSplitShares("3,1", "layer", 0, 2, [16, 16]), [0.75, 0.25]);
  });
});

describe("tensorSplitForMainShare", () => {
  it("puts the slider share on GPU 0", () => {
    assert.equal(tensorSplitForMainShare(0.75, 0, 2), "75,25");
  });

  it("puts the slider share on GPU 1 (device-order string, not main-first)", () => {
    assert.equal(tensorSplitForMainShare(0.75, 1, 2), "25,75");
  });

  it("splits the remainder evenly across extra GPUs", () => {
    assert.equal(tensorSplitForMainShare(0.75, 1, 3), "13,75,12");
  });

  it("is empty for a single GPU", () => {
    assert.equal(tensorSplitForMainShare(0.75, 0, 1), "");
  });
});

describe("mainShareFromSplit / mainShareForUi", () => {
  it("reads the main GPU slice in device order", () => {
    assert.equal(mainShareFromSplit("3,1", 0, 2, [16, 16]), 0.75);
    assert.equal(mainShareFromSplit("3,1", 1, 2, [16, 16]), 0.25);
    assert.equal(mainShareFromSplit("25,75", 1, 2, [16, 16]), 0.75);
  });

  it("gives Main the larger existing share so 3,1 + main GPU 1 becomes 75%", () => {
    assert.equal(mainShareForUi("3,1", 1, 2, [16, 16]), 0.75);
    assert.equal(mainShareForUi("3,1", 0, 2, [16, 16]), 0.75);
    assert.equal(mainShareForUi("", 1, 2, [16, 16]), 0.5);
  });
});

describe("alignTensorSplitToMainGpu", () => {
  it("rewrites 3,1 onto GPU 1 when that card is Main", () => {
    assert.equal(alignTensorSplitToMainGpu("3,1", 1, 2, [16, 16]), "25,75");
    assert.equal(alignTensorSplitToMainGpu("3,1", 0, 2, [16, 16]), "75,25");
  });

  it("leaves auto empty", () => {
    assert.equal(alignTensorSplitToMainGpu("", 1, 2, [16, 16]), "");
  });
});

describe("tensorSplitSharesEqual", () => {
  it("treats 3,1 and 75,25 as the same split", () => {
    assert.equal(tensorSplitSharesEqual("3,1", "75,25", 2, [16, 16]), true);
    assert.equal(tensorSplitSharesEqual("3,1", "25,75", 2, [16, 16]), false);
  });
});

describe("isLegacyGpu0FirstSplit", () => {
  it("recognizes the old GPU0-first presets", () => {
    assert.equal(isLegacyGpu0FirstSplit("3,1"), true);
    assert.equal(isLegacyGpu0FirstSplit("2,1"), true);
    assert.equal(isLegacyGpu0FirstSplit("75,25"), false);
    assert.equal(isLegacyGpu0FirstSplit("25,75"), false);
    assert.equal(isLegacyGpu0FirstSplit(""), false);
  });
});

describe("gpuDisplayOrder", () => {
  it("puts the main GPU first", () => {
    assert.deepEqual(gpuDisplayOrder(2, 0), [0, 1]);
    assert.deepEqual(gpuDisplayOrder(2, 1), [1, 0]);
    assert.deepEqual(gpuDisplayOrder(3, 2), [2, 0, 1]);
  });
});

describe("capacityAwareTensorSplit", () => {
  const GiB = 1024 ** 3;

  it("fills Main first, then remaining cards back-to-front", () => {
    const ts = capacityAwareTensorSplit(
      [16 * GiB, 16 * GiB, 16 * GiB],
      0,
      1 * GiB,
      20 * GiB,
      2 * GiB
    );
    const parts = parseTensorSplit(ts);
    assert.equal(parts.length, 3);
    assert.equal(parts[1], 0);
    assert.ok(parts[0]! > parts[2]!);
    assert.ok(parts[2]! > 0);
  });

  it("keeps zeros when retargeting Main’s share", () => {
    assert.equal(retargetTensorSplitMainShare("70,0,30", 0, 0.65), "65,0,35");
  });

  it("emits percents that sum to 100", () => {
    const ts = tensorSplitFromFractions([13, 0, 7]);
    const parts = parseTensorSplit(ts);
    assert.equal(parts.reduce((a, b) => a + b, 0), 100);
    assert.equal(parts[1], 0);
  });
});

describe("assignLayerDevices", () => {
  it("gives GPU0 the first layers of a 45/55 split, as llama.cpp does", () => {
    // llama.cpp: layer il → first device with cumulative split > il / (n_layer + 1).
    const assign = assignLayerDevices(48, 48, [0.45, 0.55], "layer", 0);
    assert.equal(assign[0], 0);
    assert.equal(assign[22], 0);
    assert.equal(assign[23], 1);
    assert.equal(assign[47], 1);
    assert.equal(assign.filter((d) => d === 0).length, 23);
    assert.equal(assign.filter((d) => d === 1).length, 25);
  });

  it("puts 34 of 48 layers on GPU0 at 68/32 (Groot 65B, measured per card)", () => {
    const assign = assignLayerDevices(48, 48, [68, 32], "layer", 1);
    assert.equal(assign.filter((d) => d === 0).length, 34);
    assert.equal(assign[33], 0);
    assert.equal(assign[34], 1);
  });

  it("offloads the last ngl layers when the model is only partly on GPU", () => {
    const assign = assignLayerDevices(48, 24, [0.5, 0.5], "layer", 0);
    assert.ok(assign.slice(0, 24).every((d) => d === -1));
    assert.ok(assign.slice(24).every((d) => d >= 0));
  });

  it("parks every GPU layer on Main when split-mode is none", () => {
    const assign = assignLayerDevices(48, 48, [0.45, 0.55], "none", 1);
    assert.ok(assign.every((d) => d === 1));
  });
});

describe("layerAwareWeightShares", () => {
  it("matches tensor-split when every layer has the same mass", () => {
    const shares = layerAwareWeightShares(48, 48, [0.75, 0.25], "layer", 0, {});
    // 37 of 48 layers (il / 49 < 0.75); the output layer, slot 49, is on GPU1.
    assert.ok(Math.abs(shares[0]! - 37 / 48) < 0.001);
    assert.ok(Math.abs(shares[1]! - 11 / 48) < 0.001);
  });

  it("weighs blocks by their measured bytes", () => {
    // Blocks 1–4 offloaded: 1–3 on the first card, 4 on the second. Block 4
    // is twice as large; block 0 stays on the CPU and does not count.
    const even = layerAwareWeightShares(5, 4, [0.75, 0.25], "layer", 0, {});
    const sized = layerAwareWeightShares(5, 4, [0.75, 0.25], "layer", 0, { layerWeights: [9, 1, 1, 1, 2] });
    assert.deepEqual(even, [0.75, 0.25]);
    assert.deepEqual(sized, [0.6, 0.4]);
  });

  it("loads the later GPU with full experts after --n-cpu-moe on the first layers", () => {
    const shares = layerAwareWeightShares(48, 48, [0.45, 0.55], "layer", 0, {
      isMoe: true,
      nCpuMoe: 16,
      moeExpertShare: 0.9,
    });
    assert.ok(shares[1]! > 0.7, `expected GPU1 to hold most remaining experts, got ${shares[1]}`);
    assert.ok(shares[0]! < 0.3, `expected GPU0 to be cheap after CPU-MoE, got ${shares[0]}`);
  });
});

describe("tensorSplitForTargetWeightShare", () => {
  const flashNextMass = {
    isMoe: true,
    nCpuMoe: 23,
    moeExpertShare: 0.5116,
  };

  it("matches layer percent when every GPU layer has the same mass", () => {
    assert.equal(tensorSplitForTargetWeightShare(0.5, 0, 2, 48, 48, "layer", {}), "50,50");
    assert.equal(tensorSplitForTargetWeightShare(0.75, 1, 2, 48, 48, "layer", {}), "25,75");
  });

  it("leaves row/tensor splits as layer percents", () => {
    assert.equal(
      tensorSplitForTargetWeightShare(0.5, 0, 2, 48, 48, "row", flashNextMass),
      "50,50"
    );
  });

  it("puts extra cheap layers on Main so 50% is GPU-resident weights after --n-cpu-moe", () => {
    const split = tensorSplitForTargetWeightShare(0.5, 0, 2, 48, 48, "layer", flashNextMass);
    assert.equal(split, "60,40"); // was 63,37 under the old (k+1)/n layer rule
    const shares = tensorSplitShares(split, 2, [16, 16]);
    const weight = layerAwareWeightShares(48, 48, shares, "layer", 0, flashNextMass);
    assert.ok(Math.abs(weight[0]! - 0.5) < 0.03, `expected ~50% weights on GPU0, got ${weight[0]} (${split})`);
  });

  it("inverts the same way when Main is GPU 1", () => {
    const split = tensorSplitForTargetWeightShare(0.5, 1, 2, 48, 48, "layer", flashNextMass);
    assert.equal(split, "60,40"); // was 63,37 under the old (k+1)/n layer rule
    const shares = tensorSplitShares(split, 2, [16, 16]);
    const weight = layerAwareWeightShares(48, 48, shares, "layer", 1, flashNextMass);
    assert.ok(Math.abs(weight[1]! - 0.5) < 0.03, `expected ~50% weights on GPU1, got ${weight[1]} (${split})`);
  });
});

describe("mainWeightShareFromSplit", () => {
  it("reports GPU-resident weight share, not layer percent, after --n-cpu-moe", () => {
    const share = mainWeightShareFromSplit(
      "50,50",
      0,
      2,
      [16, 16],
      48,
      48,
      "layer",
      { isMoe: true, nCpuMoe: 23, moeExpertShare: 0.5116 }
    );
    assert.ok(share < 0.4, `50/50 layers should be well under 50% weights, got ${share}`);
  });
});

describe("remapLegacyGpuOrder", () => {
  // New order [9060, 9070]; before the fix it was [9070, 9060].
  const swapped = [{ legacyIndex: 1 }, { legacyIndex: 0 }];

  it("keeps the saved main GPU and split on the same physical cards", () => {
    assert.deepEqual(remapLegacyGpuOrder({ mainGpu: 0, tensorSplit: "90,10" }, swapped), {
      mainGpu: 1,
      tensorSplit: "10,90",
    });
  });

  it("leaves settings alone when the order did not change or is unknown", () => {
    assert.equal(remapLegacyGpuOrder({ mainGpu: 0, tensorSplit: "3,1" }, [{}, {}]), undefined);
    assert.equal(
      remapLegacyGpuOrder({ mainGpu: 0, tensorSplit: "" }, [{ legacyIndex: 0 }, { legacyIndex: 1 }]),
      undefined
    );
  });

  it("remaps the main GPU even without a split", () => {
    assert.deepEqual(remapLegacyGpuOrder({ mainGpu: 1, tensorSplit: "" }, swapped), { mainGpu: 0, tensorSplit: "" });
  });
});

describe("offloadDeviceOrder", () => {
  // RX 9060 XT behind a B450 chipset (PCIe 2.0 x4) is llama.cpp's Vulkan0; the
  // RX 9070 XT sits on CPU lanes (PCIe 3.0 x16).
  const pair = [{ pcieGBps: 2.0 }, { pcieGBps: 15.75 }];

  it("puts the fastest link first when weights stay in RAM on a layer split", () => {
    assert.deepEqual(offloadDeviceOrder(pair, { splitMode: "layer", nCpuMoe: 23 }), [1, 0]);
    assert.deepEqual(offloadDeviceOrder(pair, { splitMode: "layer", nCpuFfn: 10 }), [1, 0]);
  });

  it("keeps llama.cpp's order otherwise", () => {
    assert.equal(offloadDeviceOrder(pair, { splitMode: "layer", nCpuMoe: 0 }), undefined, "nothing copied");
    assert.equal(offloadDeviceOrder(pair, { splitMode: "none", nCpuMoe: 23 }), undefined);
    assert.equal(offloadDeviceOrder([{ pcieGBps: 15.75 }, { pcieGBps: 2.0 }], { nCpuMoe: 23 }), undefined, "already first");
    assert.equal(offloadDeviceOrder([{ pcieGBps: 7.9 }, { pcieGBps: 9.0 }], { nCpuMoe: 23 }), undefined, "too close");
    assert.equal(offloadDeviceOrder([{}, { pcieGBps: 15.75 }], { nCpuMoe: 23 }), undefined, "unknown link");
  });

  it("assigns the first layers to the reordered lead card", () => {
    // App order [9060, 9070], split 32/68, llama.cpp order [9070, 9060] → 68/32.
    const assign = assignLayerDevices(48, 48, [32, 68], "layer", 1, [1, 0]);
    assert.equal(assign[0], 1);
    assert.equal(assign.filter((d) => d === 1).length, 34, "il / 49 < 0.68 on the 9070 XT");
    assert.equal(assign[47], 0);
  });
});
