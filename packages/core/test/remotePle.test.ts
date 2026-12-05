import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { pleBytesFromGgufPrefix } from "../src/ggufMetadata";
import { combineHostPleProbe, hasHostPleTable } from "../src/huggingFace";
import { estimateRemoteFit } from "../src/modelPickerInfo";
import { miniGgufWithTensors } from "./helpers";

const GiB = 1024 ** 3;
const splitKv = {
  "split.no": { type: "u32", value: 1 },
  "split.count": { type: "u32", value: 2 },
} as const;

describe("pleBytesFromGgufPrefix", () => {
  it("measures a PLE-only split shard (Unsloth layout) from its header alone", () => {
    const shard = miniGgufWithTensors({ ...splitKv }, [{ name: "per_layer_token_embd.weight", bytes: 4096 }]);
    const headerOnly = shard.subarray(0, shard.length - 4096 + 32);
    assert.equal(pleBytesFromGgufPrefix(headerOnly, shard.length), 4096);
  });

  it("measures the table inside a mixed shard (ggml-org layout) from tensor offsets", () => {
    const shard = miniGgufWithTensors({ ...splitKv }, [
      { name: "blk.0.ffn_gate_exps.weight", bytes: 1000 },
      { name: "per_layer_token_embd.weight", bytes: 3000 },
      { name: "blk.1.ffn_up_exps.weight", bytes: 500 },
    ]);
    assert.equal(pleBytesFromGgufPrefix(shard.subarray(0, 512), shard.length), 3000);
  });

  it("reports zero for shards without the table, including tensor-less first shards", () => {
    const experts = miniGgufWithTensors({ ...splitKv }, [{ name: "blk.0.ffn_down_exps.weight", bytes: 2048 }]);
    assert.equal(pleBytesFromGgufPrefix(experts, experts.length), 0);
    const metadataOnly = miniGgufWithTensors({ "general.architecture": { type: "string", value: "qwen4exp" } }, []);
    assert.equal(pleBytesFromGgufPrefix(metadataOnly, 10 * GiB), 0);
  });

  it("asks for a longer prefix when the header runs past it", () => {
    const tensors = Array.from({ length: 200 }, (_, i) => ({ name: `blk.${i}.ffn_gate_exps.weight`, bytes: 64 }));
    const shard = miniGgufWithTensors({ ...splitKv }, [...tensors, { name: "per_layer_token_embd.weight", bytes: 64 }]);
    assert.equal(pleBytesFromGgufPrefix(shard.subarray(0, 300), shard.length), "truncated");
    assert.equal(pleBytesFromGgufPrefix(shard, shard.length), 64);
  });

  it("rejects bytes that are not a GGUF", () => {
    assert.equal(pleBytesFromGgufPrefix(Buffer.from("<html>rate limited</html>"), 10 * GiB), undefined);
    assert.equal(pleBytesFromGgufPrefix(Buffer.alloc(0), 10 * GiB), undefined);
    assert.equal(pleBytesFromGgufPrefix(miniGgufWithTensors({}, []), 0), undefined);
  });
});

describe("combineHostPleProbe", () => {
  const row = 33.75 * GiB; // Unsloth UD-Q4_K_XL: 23.02 + 10.73 GiB

  it("uses the measured table when every later shard was read", () => {
    assert.deepEqual(combineHostPleProbe(row, [10.73 * GiB], "qwen4exp"), { bytes: 10.73 * GiB, measured: true });
    assert.deepEqual(combineHostPleProbe(row, [9 * GiB, 0], "qwen4exp"), { bytes: 9 * GiB, measured: true });
  });

  it("falls back to the qwen4exp typical share when a probe failed or the table is in shard 1", () => {
    assert.deepEqual(combineHostPleProbe(row, [undefined], "qwen4exp"), { bytes: row * 0.4, measured: false });
    assert.deepEqual(combineHostPleProbe(row, [0], "qwen4exp"), { bytes: row * 0.4, measured: false });
    assert.deepEqual(combineHostPleProbe(27 * GiB, [], "qwen4exp"), { bytes: 27 * GiB * 0.4, measured: false });
  });

  it("does not guess for architectures without a typical share", () => {
    assert.equal(combineHostPleProbe(8 * GiB, [], "gemma3n"), undefined);
    assert.deepEqual(combineHostPleProbe(8 * GiB, [2 * GiB], "gemma3n"), { bytes: 2 * GiB, measured: true });
  });

  it("ignores a measurement that is not smaller than the row", () => {
    assert.deepEqual(combineHostPleProbe(10 * GiB, [10 * GiB], "qwen4exp"), { bytes: 4 * GiB, measured: false });
  });
});

describe("remote fit with a host-side PLE table", () => {
  it("gates probing on architectures that keep the table on the host", () => {
    assert.equal(hasHostPleTable("qwen4exp"), true);
    assert.equal(hasHostPleTable("gemma3n"), true);
    assert.equal(hasHostPleTable("qwen3moe"), false);
    assert.equal(hasHostPleTable(undefined), false);
  });

  it("leaves the table out of the requirement (the reported UD-Q4_K_XL / UD-Q5_K_M rows)", () => {
    // Before: 33.75 GiB file → needs ≈ 37.1 GiB.
    assert.equal(Math.round(estimateRemoteFit(33.75 * GiB, 32 * GiB)!.needBytes / GiB * 10) / 10, 37.1);
    const q4 = estimateRemoteFit(33.75 * GiB, 32 * GiB, 10.73 * GiB)!;
    assert.equal(Math.round(q4.needBytes / GiB * 10) / 10, 25.3); // 23.02 GiB weights + 10%
    assert.equal(q4.fit, "fits");
    const q5 = estimateRemoteFit((25.16 + 14.31) * GiB, 24 * GiB, 14.31 * GiB)!;
    assert.equal(Math.round(q5.needBytes / GiB * 10) / 10, 27.7);
    assert.equal(q5.fit, "wont-fit");
  });

  it("ignores an excluded size that is not a strict part of the file", () => {
    assert.equal(estimateRemoteFit(10 * GiB, 32 * GiB, 10 * GiB)!.needBytes, 11 * GiB);
    assert.equal(estimateRemoteFit(10 * GiB, 32 * GiB, -1)!.needBytes, 11 * GiB);
    assert.equal(estimateRemoteFit(10 * GiB, 32 * GiB, NaN)!.needBytes, 11 * GiB);
  });
});
