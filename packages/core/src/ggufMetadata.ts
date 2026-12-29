import { createHash } from "crypto";
import * as fs from "fs";
import * as path from "path";
import { LLAMA_BUILD_GUARD_KEYS } from "./llamaBuildRequirements";
import { isMtpBakedInFile, isMtpSidecarFile } from "./modelLibrary";
import { LlamaLoadSettings, speculativeUsesMtp, speculativeUsesNgram } from "./types";

export interface ModelCapabilities {
  path: string;
  name?: string;
  architecture?: string;
  /** `tokenizer.ggml.pre`: some models need a newer llama.cpp only for their tokenizer. */
  tokenizerPre?: string;
  /** Metadata keys from LLAMA_BUILD_GUARD_KEYS present in the file (newer formats of an existing architecture). */
  guardKeys?: string[];
  /** Hard max context from GGUF ({arch}.context_length) */
  maxContextLength: number;
  /** Transformer block/layer count ({arch}.block_count) — caps GPU offload / n-cpu-moe */
  blockCount: number;
  /** Embedding / hidden size ({arch}.embedding_length) */
  embeddingLength?: number;
  /** Attention heads ({arch}.attention.head_count) */
  attentionHeadCount?: number;
  /** KV heads for GQA — scalar, or per-layer (e.g. Gemma 4) */
  attentionHeadCountKv?: number;
  /** Per-layer KV heads when GGUF stores an array */
  attentionHeadCountKvPerLayer?: number[];
  /** Key head dim ({arch}.attention.key_length); prefer over embedding/heads */
  keyLength?: number;
  /** Value head dim */
  valueLength?: number;
  /** Sliding-window attention length (tokens), if present */
  slidingWindow?: number;
  /** Per-layer: true = SWA layer. Expanded to `blockCount` (GGUF may store a scalar period or a short repeating array). */
  slidingWindowPattern?: boolean[];
  /** Key/value dims for SWA layers (Gemma 4) */
  keyLengthSwa?: number;
  valueLengthSwa?: number;
  /**
   * Hybrid models (e.g. Qwen3.5 / qwen4exp): every Nth layer is full attention;
   * others are recurrent/linear (fixed-size state, no growing KV). Matches llama.cpp.
   */
  fullAttentionInterval?: number;
  /** Per-layer: true = recurrent / linear-attention (no context-scaled KV) */
  recurrentLayers?: boolean[];
  /**
   * Recurrent (SSM / linear-attention) state geometry from `{arch}.ssm.*`.
   * Recurrent layers carry no context-scaled KV, but llama.cpp still allocates
   * a fixed f32 state buffer per layer **per sequence slot**. Undefined when the
   * GGUF has no `ssm.*` keys (dense or non-SSM hybrid).
   */
  ssmStateSize?: number;
  /** SSM inner (expanded) width — `ssm.inner_size`; falls back to `embedding_length` */
  ssmInnerSize?: number;
  /** SSM depthwise conv kernel width — `ssm.conv_kernel` (llama.cpp default 4) */
  ssmConvKernel?: number;
  /** SSM groups — `ssm.group_count` (llama.cpp default 1) */
  ssmGroupCount?: number;
  /** Total size on disk (bytes), summed over all shards — proxy for weight memory */
  fileSizeBytes?: number;
  /** Number of shards the split GGUF declares (1 for a single file) */
  shardCount?: number;
  /** Shards actually present next to the selected file */
  shardsFound?: number;
  /**
   * Fraction of tensor bytes that are MoE routed-expert weights (`*_exps`).
   * Used with `--n-cpu-moe` to move expert weight off the GPU estimate.
   * Undefined when not MoE or scan failed (caller should use a heuristic).
   */
  moeExpertShare?: number;
  /** Dense FFN intermediate size ({arch}.feed_forward_length); undefined for MoE models */
  ffnLength?: number;
  /**
   * Fraction of tensor bytes that are dense FFN weights (`ffn_(gate|up|down).weight`).
   * Used with `--n-cpu-ffn` to move dense FFN weight off the GPU estimate.
   * Undefined when the scan failed (caller should use a heuristic).
   */
  denseFfnShare?: number;
  /** Separate input and output matrices as fractions of tensor bytes, when measured. */
  embeddingShares?: { input: number; output: number };
  /** Transformer block indices tapped by a DFlash drafter. */
  dflashTargetLayers?: number[];
  /** Vocabulary size from the token embedding (or output) tensor shape. Sizes logits buffers. */
  vocabSize?: number;
  /**
   * Each transformer block's share of tensor bytes, when measured. Dynamic
   * quants give later blocks more bits, so a layer split by block count
   * misplaces weights (Glimmer UD-IQ3_XXS: ~0.8 GiB on a 40/60 split).
   */
  layerWeightShares?: number[];
  /**
   * Fraction of tensor bytes that are per-layer embedding / PLE n-gram tables
   * (`per_layer_token_embd`). llama.cpp keeps these as host lookups (not GPU
   * compute); Qwen3.8-Flash-Next's table is tens of GiB.
   */
  pleShare?: number;
  /**
   * LoRA adapters stored inside the model file (`{arch}.adapters.count`), switched by
   * control tokens. They are part of the model and cannot be detached or scaled.
   */
  builtInAdapters?: { count: number; rank?: number };
  /** `general.finetune`: the variant name the file gives itself. Lineage only. */
  finetune?: string;
  /** `general.base_model.0.name`. A merged LoRA cannot be detected; this is what the file claims. */
  baseModelName?: string;
  /** The backbone declares per-layer embeddings, including PLE-less exports. */
  pleSupported?: boolean;
  pleMissing?: boolean;
  /** Effective external PLE attachment (base capabilities stay unchanged on disk). */
  pleOverridePath?: string;
  pleOverrideBytes?: number;
  pleOverrideError?: string;
  /** Total MoE experts if present */
  expertCount?: number;
  /** Experts used per token if present */
  expertUsedCount?: number;
  /**
   * Routed expert FFN width (`expert_feed_forward_length`). 0 on a MoE GGUF
   * without the key, so stale-capability checks can tell "absent" from "not read".
   */
  expertFfnLength?: number;
  /** True when expert_count > 0 */
  isMoe: boolean;
  /** Default RoPE base from GGUF if present */
  ropeFreqBase?: number;
  /** Next-n / MTP layers if present (speculative-related) */
  nextnPredictLayers?: number;
  fileType?: number | string;
}

const GGUF_MAGIC = 0x46554747; // "GGUF" little-endian

/**
 * Sanity ceilings for counts read out of the file header. Without these a
 * corrupt or truncated download can claim billions of entries and freeze the
 * extension host in a synchronous read loop.
 */
const MAX_KV_ENTRIES = 100_000;
const MAX_TENSORS = 1_000_000;
const MAX_ARRAY_ITEMS = 4_000_000;
const MAX_TENSOR_DIMS = 8;

function checkedCount(value: bigint, limit: number, what: string): number {
  if (value < 0n || value > BigInt(limit)) {
    throw new Error(`Invalid GGUF ${what} count: ${value} (limit ${limit}) — file may be corrupt`);
  }
  return Number(value);
}

type GgufValue = number | boolean | string | GgufValue[];

/** Window size for header reads. One syscall covers many small fields. */
const GGUF_READ_CHUNK = 1024 * 1024;

/**
 * Sequential GGUF reader. Small fields are served from a 1 MiB window so a
 * model with hundreds of thousands of tensors is not one `readSync` per field.
 * The returned buffer view is only valid until the next read that refills.
 */
/** Bytes a GgufReader can pull from: a file descriptor or an in-memory prefix. */
interface GgufByteSource {
  /** Full file size; may exceed what `read` can serve for a prefix. */
  readonly size: number;
  read(buffer: Buffer, offset: number, length: number, position: number): number;
}

function fdSource(fd: number): GgufByteSource {
  return {
    size: fs.fstatSync(fd).size,
    read: (buffer, offset, length, position) => fs.readSync(fd, buffer, offset, length, position),
  };
}

/** The first `prefix.length` bytes of a remote file of `size` bytes. */
function prefixSource(prefix: Buffer, size: number): GgufByteSource {
  return {
    size,
    read: (buffer, offset, length, position) =>
      position >= prefix.length ? 0 : prefix.copy(buffer, offset, position, Math.min(prefix.length, position + length)),
  };
}

class GgufReader {
  private window: Buffer = Buffer.alloc(0);
  private windowPos = 0;
  private readonly fileSize: number;

  constructor(private readonly source: GgufByteSource) {
    this.fileSize = source.size;
  }

  skipBytes(pos: number, size: number): number {
    const next = pos + size;
    if (!Number.isSafeInteger(next) || size < 0 || next > this.fileSize) {
      throw new Error("Unexpected EOF skipping GGUF metadata");
    }
    return next;
  }

  private fill(position: number, size: number): void {
    if (size <= 0) {
      return;
    }
    if (position >= this.windowPos && position + size <= this.windowPos + this.window.length) {
      return;
    }
    const want = Math.max(size, GGUF_READ_CHUNK);
    const buf = Buffer.alloc(want);
    let got = 0;
    while (got < size) {
      const n = this.source.read(buf, got, want - got, position + got);
      if (n <= 0) {
        break;
      }
      got += n;
    }
    if (got < size) {
      throw new Error(`Unexpected EOF reading GGUF (wanted ${size}, got ${got})`);
    }
    this.window = got === buf.length ? buf : buf.subarray(0, got);
    this.windowPos = position;
  }

  readU8(pos: number): { value: number; next: number } {
    this.fill(pos, 1);
    return { value: this.window.readUInt8(pos - this.windowPos), next: pos + 1 };
  }

  readU32(pos: number): { value: number; next: number } {
    this.fill(pos, 4);
    return { value: this.window.readUInt32LE(pos - this.windowPos), next: pos + 4 };
  }

  readU64(pos: number): { value: bigint; next: number } {
    this.fill(pos, 8);
    return { value: this.window.readBigUInt64LE(pos - this.windowPos), next: pos + 8 };
  }

  readI8(pos: number): { value: number; next: number } {
    this.fill(pos, 1);
    return { value: this.window.readInt8(pos - this.windowPos), next: pos + 1 };
  }

  readU16(pos: number): { value: number; next: number } {
    this.fill(pos, 2);
    return { value: this.window.readUInt16LE(pos - this.windowPos), next: pos + 2 };
  }

  readI16(pos: number): { value: number; next: number } {
    this.fill(pos, 2);
    return { value: this.window.readInt16LE(pos - this.windowPos), next: pos + 2 };
  }

  readI32(pos: number): { value: number; next: number } {
    this.fill(pos, 4);
    return { value: this.window.readInt32LE(pos - this.windowPos), next: pos + 4 };
  }

  readF32(pos: number): { value: number; next: number } {
    this.fill(pos, 4);
    return { value: this.window.readFloatLE(pos - this.windowPos), next: pos + 4 };
  }

  readI64(pos: number): { value: bigint; next: number } {
    this.fill(pos, 8);
    return { value: this.window.readBigInt64LE(pos - this.windowPos), next: pos + 8 };
  }

  readF64(pos: number): { value: number; next: number } {
    this.fill(pos, 8);
    return { value: this.window.readDoubleLE(pos - this.windowPos), next: pos + 8 };
  }

  readBytes(pos: number, size: number): { buf: Buffer; next: number } {
    if (size === 0) {
      return { buf: Buffer.alloc(0), next: pos };
    }
    this.fill(pos, size);
    const start = pos - this.windowPos;
    return { buf: this.window.subarray(start, start + size), next: pos + size };
  }
}

function readString(r: GgufReader, pos: number): { value: string; next: number } {
  const len = r.readU64(pos);
  const n = Number(len.value);
  if (!Number.isFinite(n) || n < 0 || n > 16 * 1024 * 1024) {
    throw new Error(`Invalid GGUF string length: ${len.value}`);
  }
  const { buf, next } = r.readBytes(len.next, n);
  return { value: buf.toString("utf8"), next };
}

function readValue(r: GgufReader, pos: number, type: number): { value: GgufValue; next: number } {
  switch (type) {
    case 0: {
      const v = r.readU8(pos);
      return { value: v.value, next: v.next };
    }
    case 1: {
      const v = r.readI8(pos);
      return { value: v.value, next: v.next };
    }
    case 2: {
      const v = r.readU16(pos);
      return { value: v.value, next: v.next };
    }
    case 3: {
      const v = r.readI16(pos);
      return { value: v.value, next: v.next };
    }
    case 4: {
      const v = r.readU32(pos);
      return { value: v.value, next: v.next };
    }
    case 5: {
      const v = r.readI32(pos);
      return { value: v.value, next: v.next };
    }
    case 6: {
      const v = r.readF32(pos);
      return { value: v.value, next: v.next };
    }
    case 7: {
      const v = r.readU8(pos);
      return { value: v.value !== 0, next: v.next };
    }
    case 8:
      return readString(r, pos);
    case 9: {
      const at = r.readU32(pos);
      const n = r.readU64(at.next);
      let p = n.next;
      const arr: GgufValue[] = [];
      const count = checkedCount(n.value, MAX_ARRAY_ITEMS, "array length");
      for (let i = 0; i < count; i++) {
        const v = readValue(r, p, at.value);
        arr.push(v.value);
        p = v.next;
      }
      return { value: arr, next: p };
    }
    case 10: {
      const v = r.readU64(pos);
      return { value: Number(v.value), next: v.next };
    }
    case 11: {
      const v = r.readI64(pos);
      return { value: Number(v.value), next: v.next };
    }
    case 12: {
      const v = r.readF64(pos);
      return { value: v.value, next: v.next };
    }
    default:
      throw new Error(`Unsupported GGUF value type: ${type}`);
  }
}

/** Capabilities and tensor offsets do not use tokenizer metadata. In particular,
 * do not allocate/decode vocabulary strings just to locate the next field. */
const FIXED_VALUE_WIDTHS: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
function skipValue(r: GgufReader, pos: number, type: number, depth = 0): number {
  if (depth > 32) throw new Error("Invalid GGUF metadata nesting");
  const widths = FIXED_VALUE_WIDTHS;
  if (widths[type]) return r.skipBytes(pos, widths[type]);
  if (type === 8) {
    const len = r.readU64(pos);
    if (len.value > 16n * 1024n * 1024n) throw new Error(`Invalid GGUF string length: ${len.value}`);
    return r.skipBytes(len.next, Number(len.value));
  }
  if (type === 9) {
    const at = r.readU32(pos);
    const n = r.readU64(at.next);
    const count = checkedCount(n.value, MAX_ARRAY_ITEMS, "array length");
    // Validate the element type even for an empty array.
    if (!(at.value in widths) && at.value !== 8 && at.value !== 9) {
      throw new Error(`Unsupported GGUF value type: ${at.value}`);
    }
    if (widths[at.value]) return r.skipBytes(n.next, count * widths[at.value]);
    let next = n.next;
    for (let i = 0; i < count; i++) next = skipValue(r, next, at.value, depth + 1);
    return next;
  }
  throw new Error(`Unsupported GGUF value type: ${type}`);
}

function asNumber(v: GgufValue | undefined): number | undefined {
  if (typeof v === "number" && Number.isFinite(v)) {
    return v;
  }
  if (typeof v === "boolean") {
    return v ? 1 : 0;
  }
  if (typeof v === "string" && v.trim() !== "" && !Number.isNaN(Number(v))) {
    return Number(v);
  }
  return undefined;
}

/**
 * llama.cpp `attention.sliding_window_pattern`: a per-layer bool/0-1 array
 * (possibly shorter than n_layer — tile it) or a scalar period N, matching
 * `set_swa_pattern(N)`: SWA when `il % N < N-1` (N=0 all SWA, N=1 all dense).
 * Muse Glimmer official GGUFs use a 4-entry array; Unsloth uses UINT32 4.
 */
export function resolveSlidingWindowPattern(
  raw: unknown,
  blockCount: number
): boolean[] | undefined {
  const n = Math.max(1, blockCount);
  if (raw === undefined || raw === null || raw === "") {
    return undefined;
  }
  if (typeof raw === "number" && Number.isFinite(raw)) {
    const period = Math.max(0, Math.floor(raw));
    return Array.from({ length: n }, (_, il) => period === 0 || (il % period < period - 1));
  }
  if (typeof raw === "boolean") {
    return Array.from({ length: n }, () => raw);
  }
  if (!Array.isArray(raw) || raw.length === 0) {
    return undefined;
  }
  const flags = raw.map((v) => {
    if (typeof v === "boolean") {
      return v;
    }
    if (typeof v === "number") {
      return !!v;
    }
    return false;
  });
  if (flags.length >= n) {
    return flags.slice(0, n);
  }
  return Array.from({ length: n }, (_, i) => flags[i % flags.length]!);
}

/**
 * Architectures whose GGUFs usually omit `attention.sliding_window_pattern`
 * because llama.cpp hard-codes the layout in `llama_model::load_hparams`
 * (`set_swa_pattern(N)`: SWA when `il % N < N-1`). Without this table every
 * layer was billed as a full-context layer, overestimating KV 2–5× for
 * Gemma 2/3, gpt-oss and Llama 4.
 *
 * `window` is llama.cpp's fallback `n_swa` when the GGUF has no
 * `attention.sliding_window` key (Llama 4 never writes one).
 */
const ARCH_SWA_DEFAULTS: Record<string, { period: number; window?: number }> = {
  "muse-glimmer": { period: 4 },
  gemma2: { period: 2, window: 4096 },
  gemma3: { period: 6, window: 1024 },
  gemma3n: { period: 5, window: 512 },
  "gemma-embedding": { period: 6, window: 1024 },
  "gpt-oss": { period: 2, window: 128 },
  llama4: { period: 4, window: 8192 },
  cohere2: { period: 4, window: 4096 },
  exaone4: { period: 4 },
};

/** llama.cpp's built-in SWA layout for `arch`, when it has one. */
export function defaultSwaLayout(
  arch: string | undefined
): { period: number; window?: number } | undefined {
  return ARCH_SWA_DEFAULTS[(arch || "").toLowerCase()];
}

/** True when capabilities read before this table existed should be refreshed. */
export function capsMissDefaultSwaPattern(caps: {
  architecture?: string;
  slidingWindowPattern?: boolean[];
  blockCount?: number;
}): boolean {
  const layout = defaultSwaLayout(caps.architecture);
  if (!layout) {
    return false;
  }
  return (
    !caps.slidingWindowPattern ||
    caps.slidingWindowPattern.length < (caps.blockCount || 0)
  );
}

interface GgufHeaderScan {
  meta: Record<string, GgufValue>;
  /** Byte offset of tensor data section (aligned). */
  dataStart: number;
  tensors: Array<{ name: string; offset: number; dimensions: number[]; type: number }>;
}

function readGgufHeader(r: GgufReader, metadataOnly = false): GgufHeaderScan {
  let pos = 0;
  const magic = r.readU32(pos);
  if (magic.value !== GGUF_MAGIC) {
    throw new Error("Not a GGUF file");
  }
  pos = magic.next;
  const version = r.readU32(pos);
  pos = version.next;
  if (version.value < 2 || version.value > 3) {
    // Still attempt parse for forward compatibility within known layout.
  }
  const tensorCount = r.readU64(pos);
  pos = tensorCount.next;
  const kvCount = r.readU64(pos);
  pos = kvCount.next;

  const meta: Record<string, GgufValue> = {};
  const nKv = checkedCount(kvCount.value, MAX_KV_ENTRIES, "metadata");
  for (let i = 0; i < nKv; i++) {
    const key = readString(r, pos);
    pos = key.next;
    const type = r.readU32(pos);
    pos = type.next;
    if (metadataOnly && key.value.startsWith("tokenizer.")) break;
    // Tokenizer arrays are megabytes; only the short pre-tokenizer name is needed.
    if (key.value.startsWith("tokenizer.") && key.value !== "tokenizer.ggml.pre") {
      pos = skipValue(r, pos, type.value);
      continue;
    }
    const val = readValue(r, pos, type.value);
    pos = val.next;
    meta[key.value] = val.value;
  }

  if (metadataOnly) return { meta, dataStart: 0, tensors: [] };
  const nTensor = checkedCount(tensorCount.value, MAX_TENSORS, "tensor");
  const tensors: GgufHeaderScan["tensors"] = [];
  for (let i = 0; i < nTensor; i++) {
    const name = readString(r, pos);
    pos = name.next;
    const nDims = r.readU32(pos);
    pos = nDims.next;
    if (nDims.value > MAX_TENSOR_DIMS) {
      throw new Error(`Invalid GGUF tensor dimensions: ${nDims.value} — file may be corrupt`);
    }
    const dimensions: number[] = [];
    for (let d = 0; d < nDims.value; d++) {
      const dim = r.readU64(pos);
      dimensions.push(Number(dim.value));
      pos = dim.next;
    }
    const type = r.readU32(pos);
    pos = type.next;
    const offset = r.readU64(pos);
    pos = offset.next;
    tensors.push({ name: name.value, offset: Number(offset.value), dimensions, type: type.value });
  }

  const alignmentRaw = meta["general.alignment"];
  const alignment =
    typeof alignmentRaw === "number" && alignmentRaw > 0 ? Math.floor(alignmentRaw) : 32;
  const dataStart = Math.floor((pos + alignment - 1) / alignment) * alignment;
  return { meta, dataStart, tensors };
}

interface HeaderCacheEntry {
  mtimeMs: number;
  ctimeMs: number;
  ino: number;
  size: number;
  scan: GgufHeaderScan;
  bytes: number;
}

/** Parsed headers keyed by path + mtime + size. Callers must not mutate `scan`. */
const HEADER_CACHE_MAX = 32;
const HEADER_CACHE_BYTES = 8 * 1024 * 1024;
let headerCacheBytes = 0;
const headerCache = new Map<string, HeaderCacheEntry>();

function rememberHeader(key: string, entry: HeaderCacheEntry): void {
  headerCacheBytes -= headerCache.get(key)?.bytes || 0;
  headerCache.delete(key);
  if (entry.bytes > HEADER_CACHE_BYTES) return;
  headerCache.set(key, entry);
  headerCacheBytes += entry.bytes;
  while (headerCache.size > HEADER_CACHE_MAX || headerCacheBytes > HEADER_CACHE_BYTES) {
    const oldest = headerCache.keys().next().value;
    if (oldest === undefined) {
      break;
    }
    headerCacheBytes -= headerCache.get(oldest)!.bytes;
    headerCache.delete(oldest);
  }
}

/** Header scan memoised by path, mtime, and size. */
function readGgufHeaderFromFile(filePath: string): GgufHeaderScan {
  const key = path.resolve(filePath);
  const st = fs.statSync(filePath);
  const hit = headerCache.get(key);
  if (hit && hit.mtimeMs === st.mtimeMs && hit.ctimeMs === st.ctimeMs && hit.ino === st.ino && hit.size === st.size) {
    return hit.scan;
  }
  const fd = fs.openSync(filePath, "r");
  try {
    const scan = readGgufHeader(new GgufReader(fdSource(fd)));
    const bytes = JSON.stringify(scan.meta).length * 2 + scan.tensors.reduce((sum, t) => sum + 64 + t.name.length * 2 + t.dimensions.length * 8, 0);
    rememberHeader(key, { mtimeMs: st.mtimeMs, ctimeMs: st.ctimeMs, ino: st.ino, size: st.size, scan, bytes });
    return scan;
  } finally {
    fs.closeSync(fd);
  }
}

/** Heuristic when tensor scan is unavailable. */
export function heuristicMoeExpertShare(expertCount?: number): number {
  if (!expertCount || expertCount <= 0) {
    return 0.75;
  }
  if (expertCount >= 128) {
    return 0.9;
  }
  if (expertCount >= 64) {
    return 0.85;
  }
  if (expertCount >= 16) {
    return 0.8;
  }
  return 0.75;
}

/**
 * llama.cpp `general.architecture` for Qwen3.8-Flash-Next (HF `qwen4_exp`).
 * Underscores/hyphens are stripped so `qwen4_exp` and `qwen4-exp` match.
 */
export function isQwen4expArchitecture(architecture?: string): boolean {
  const a = (architecture || "").toLowerCase().replace(/[_-]/g, "");
  return a === "qwen4exp";
}

/**
 * True for linear-recurrent hybrids whose non-full layers carry a fixed SSM
 * state instead of context-scaled attention.
 *
 * qwen35 / qwen35moe (Qwen3.5 RCO) always qualify. qwen4exp is a full/SWA
 * interleave **unless** the GGUF actually stores SSM geometry — Flash-Next
 * GSQ-RCO reuses the `qwen4exp` tag with 36/48 recurrent layers and
 * `ssm.state_size`. Those must take the compact graph/heap, or dual-GPU
 * VRAM bars keep the 2.5 GiB Flash-Next reserve. A qwen4exp file with no
 * `ssm.*` keys stays dense.
 */
export function isLinearRecurrentHybrid(caps?: {
  architecture?: string;
  ssmStateSize?: number;
}): boolean {
  if (!caps) {
    return false;
  }
  const arch = (caps.architecture || "").toLowerCase().replace(/[._-]/g, "");
  if (arch.startsWith("qwen35")) {
    return true;
  }
  const ssm = caps.ssmStateSize;
  return typeof ssm === "number" && Number.isFinite(ssm) && ssm > 0 && ssm <= 4096;
}

/** llama.cpp `per_layer_token_embd` / `ple_ngram` — not the small `*.ple.*` projections. */
function isPleTensorName(name: string): boolean {
  return /per_layer_token_embd/i.test(name) || /ple_ngram/i.test(name);
}

/**
 * PLE / engram table bytes in one GGUF (or one split shard) of `fileSize`
 * bytes, from only the first bytes of the file: a not-yet-downloaded Hugging
 * Face shard. Returns `"truncated"` when the header runs past `prefix` (retry
 * with a longer prefix), `undefined` when the bytes are not a valid GGUF.
 */
export function pleBytesFromGgufPrefix(prefix: Buffer, fileSize: number): number | "truncated" | undefined {
  if (!(fileSize > 0) || prefix.length < 4 || prefix.readUInt32LE(0) !== GGUF_MAGIC) {
    return undefined;
  }
  let scan: GgufHeaderScan;
  try {
    scan = readGgufHeader(new GgufReader(prefixSource(prefix, fileSize)));
  } catch {
    // The reader only sees `prefix`; running out of it is not corruption.
    return prefix.length < fileSize ? "truncated" : undefined;
  }
  if (!scan.tensors.length) {
    return 0;
  }
  return tensorByteTotals(scan.tensors, scan.dataStart, fileSize, isPleTensorName)?.matched ?? 0;
}

function tensorByteTotals(
  tensors: Array<{ name: string; offset: number }>,
  dataStart: number,
  fileSize: number,
  match: (name: string) => boolean
): { total: number; matched: number } | undefined {
  if (!tensors.length || fileSize <= dataStart) {
    return undefined;
  }
  const sorted = [...tensors].sort((a, b) => a.offset - b.offset);
  let total = 0;
  let matched = 0;
  for (let i = 0; i < sorted.length; i++) {
    const off = sorted[i].offset;
    const next = i + 1 < sorted.length ? sorted[i + 1].offset : Math.max(off, fileSize - dataStart);
    const size = Math.max(0, next - off);
    total += size;
    if (match(sorted[i].name)) {
      matched += size;
    }
  }
  if (total <= 0) {
    return undefined;
  }
  return { total, matched };
}

/** Tensor byte size of every tensor in one GGUF part, from consecutive offsets. */
function tensorSizes(
  tensors: Array<{ name: string; offset: number }>,
  dataStart: number,
  fileSize: number
): Array<{ name: string; size: number }> {
  const sorted = [...tensors].sort((a, b) => a.offset - b.offset);
  return sorted.map((t, i) => {
    const next = i + 1 < sorted.length ? sorted[i + 1].offset : Math.max(t.offset, fileSize - dataStart);
    return { name: t.name, size: Math.max(0, next - t.offset) };
  });
}

/**
 * Per-block share of all tensor bytes across every shard, or undefined when a
 * shard cannot be read or a block has no tensors.
 */
function measureLayerWeightShares(
  filePath: string,
  blockCount: number,
  selected: { tensors: Array<{ name: string; offset: number }>; dataStart: number }
): number[] | undefined {
  if (!(blockCount > 0)) return undefined;
  const names = shardFileNames(path.basename(filePath));
  const dir = path.dirname(filePath);
  const blocks = Array.from({ length: blockCount }, () => 0);
  let total = 0;
  try {
    for (const name of names || [path.basename(filePath)]) {
      const p = names ? path.join(dir, name) : filePath;
      const scan = p === filePath ? selected : readGgufHeaderFromFile(p);
      for (const { name: tensor, size } of tensorSizes(scan.tensors, scan.dataStart, fs.statSync(p).size)) {
        total += size;
        const m = /^blk\.(\d+)\./.exec(tensor);
        if (m && Number(m[1]) < blockCount) blocks[Number(m[1])] += size;
      }
    }
  } catch {
    return undefined;
  }
  if (total <= 0 || blocks.some((b) => b <= 0)) return undefined;
  return blocks.map((b) => b / total);
}

/** Header-scan one GGUF and return tensor-byte totals, using that file's size. */
function measureTensorClassInFile(
  filePath: string,
  match: (name: string) => boolean
): { total: number; matched: number } | undefined {
  try {
    const { dataStart, tensors } = readGgufHeaderFromFile(filePath);
    const fileSize = fs.statSync(filePath).size;
    return tensorByteTotals(tensors, dataStart, fileSize, match);
  } catch {
    return undefined;
  }
}

function isMoeExpertTensor(name: string): boolean {
  return /_exps(?:\.|$)/i.test(name);
}

function isDenseFfnTensor(name: string): boolean {
  return /ffn_(?:gate|up|down)\.weight$/i.test(name);
}

/**
 * Share of tensor bytes matching `match`, summed across every shard.
 * Each shard is sized from its own file length — passing the split total into
 * one shard's tensor list made the last tensor absorb the other shards (B-37).
 */
function measureClassShareForModel(
  filePath: string,
  match: (name: string) => boolean,
  selected: { tensors: Array<{ name: string; offset: number }>; dataStart: number } | undefined,
  clamp: { min: number; max: number }
): number | undefined {
  const names = shardFileNames(path.basename(filePath));
  const dir = path.dirname(filePath);
  const selectedName = path.basename(filePath);
  const files = names || [selectedName];
  let total = 0;
  let matched = 0;
  for (const name of files) {
    const p = names ? path.join(dir, name) : filePath;
    const reuse = selected && name === selectedName ? selected : undefined;
    let part: { total: number; matched: number } | undefined;
    if (reuse) {
      let fileSize = 0;
      try {
        fileSize = fs.statSync(p).size;
      } catch {
        continue;
      }
      part = tensorByteTotals(reuse.tensors, reuse.dataStart, fileSize, match);
    } else {
      part = measureTensorClassInFile(p, match);
    }
    if (!part) {
      continue;
    }
    total += part.total;
    matched += part.matched;
  }
  if (total <= 0 || matched <= 0) {
    return undefined;
  }
  return Math.min(clamp.max, Math.max(clamp.min, matched / total));
}

/** When the GGUF scan misses PLE tensors on qwen4exp, assume ~40% of the file. */
export function heuristicPleShare(architecture?: string): number {
  return isQwen4expArchitecture(architecture) ? 0.4 : 0;
}

/** Pin the PLE n-gram table to CPU (`--override-tensor per_layer_token_embd.=CPU`). */
export function shouldPinPleToCpu(
  caps?: Pick<ModelCapabilities, "architecture" | "pleShare">
): boolean {
  if (!caps) {
    return false;
  }
  if (typeof caps.pleShare === "number" && Number.isFinite(caps.pleShare) && caps.pleShare > 0) {
    return true;
  }
  return isQwen4expArchitecture(caps.architecture);
}

/**
 * Heuristic dense FFN tensor share when the scan is unavailable: per layer,
 * FFN holds 3 × embed × ffn_len elements vs ~4 × embed² for attention.
 * Llama-style (ffn = 4×embed) → 75%; SwiGLU (~8/3×embed) → ~67%.
 */
export function heuristicDenseFfnShare(
  ffnLength?: number,
  embeddingLength?: number
): number {
  const ffn = Math.max(0, ffnLength || 0);
  const embed = Math.max(0, embeddingLength || 0);
  if (ffn <= 0 || embed <= 0) {
    return 0.7;
  }
  const ffnElems = 3 * ffn;
  const attnElems = 4 * embed;
  return Math.min(0.95, Math.max(0.05, ffnElems / (ffnElems + attnElems)));
}

interface CapsCacheEntry {
  /** mtime/size of the file and its sibling shards (see capsCacheStamp). */
  stamp: string;
  caps: ModelCapabilities;
  bytes: number;
}

/**
 * Parsed headers keyed by path and validated against the mtime/size of the
 * file *and* its sibling shards (some fields, like the PLE share, come from
 * later shards). No TTL: a hit is exact. Retain compact capabilities by byte
 * budget, rather than evicting an entire ordinary library above 512 entries.
 */
const CAPS_CACHE_MAX = 8192;
const CAPS_CACHE_BYTES = 16 * 1024 * 1024;
let capsCacheBytes = 0;
const capsCache = new Map<string, CapsCacheEntry>();

/**
 * File identity of `filePath` and, for `-00001-of-0000N.gguf` splits, of every
 * sibling shard that exists. Undefined when the file cannot be stat'ed.
 * Exported for tests.
 */
export function capsCacheStamp(filePath: string): string | undefined {
  const parts: string[] = [];
  const names = shardFileNames(path.basename(filePath));
  const files = names ? names.map(n => path.join(path.dirname(filePath), n)) : [filePath];
  for (const file of files) {
    try {
      const st = fs.statSync(file);
      parts.push(`${st.mtimeMs}:${st.ctimeMs}:${st.ino}:${st.size}`);
    } catch {
      if (file === filePath) {
        return undefined;
      }
      parts.push("-");
    }
  }
  return parts.join("|");
}

/** Forget parsed GGUF headers (tests, or after files were replaced in place). */
export function invalidateModelCapabilitiesCache(filePath?: string): void {
  pleCapsCache.clear();
  pleRoleCache.clear();
  if (!filePath) {
    capsCache.clear();
    headerCache.clear();
    capsCacheBytes = headerCacheBytes = 0;
    return;
  }
  const key = path.resolve(filePath);
  capsCacheBytes -= capsCache.get(key)?.bytes || 0;
  headerCacheBytes -= headerCache.get(key)?.bytes || 0;
  capsCache.delete(key);
  headerCache.delete(key);
}

/**
 * Header-only GGUF parse, memoised by path + mtime + size. The header itself
 * is read in 1 MiB chunks (see {@link GgufReader}).
 */
export function readModelCapabilities(filePath: string): ModelCapabilities {
  const key = path.resolve(filePath);
  const stamp = capsCacheStamp(filePath);
  const hit = stamp ? capsCache.get(key) : undefined;
  if (hit && hit.stamp === stamp) {
    // Refresh LRU position.
    capsCache.delete(key);
    capsCache.set(key, hit);
    return structuredClone(hit.caps);
  }
  const caps = readModelCapabilitiesUncached(filePath);
  if (stamp) {
    capsCacheBytes -= capsCache.get(key)?.bytes || 0;
    capsCache.delete(key);
    const bytes = (key.length + stamp.length + JSON.stringify(caps).length) * 2 + 128;
    if (bytes <= CAPS_CACHE_BYTES) {
      capsCache.set(key, { stamp, caps: structuredClone(caps), bytes });
      capsCacheBytes += bytes;
    }
    while (capsCache.size > CAPS_CACHE_MAX || capsCacheBytes > CAPS_CACHE_BYTES) {
      const oldest = capsCache.keys().next().value;
      if (oldest === undefined) {
        break;
      }
      capsCacheBytes -= capsCache.get(oldest)!.bytes;
      capsCache.delete(oldest);
    }
  }
  return caps;
}

function readModelCapabilitiesUncached(filePath: string): ModelCapabilities {
  return capabilitiesFromHeader(filePath, readGgufHeaderFromFile(filePath));
}

/** Read draft geometry without downloading the tokenizer or tensor data. */
export function draftFromPrefix(prefix: Buffer, filePath: string, size: number): ModelCapabilities {
  const header = readGgufHeader(new GgufReader(prefixSource(prefix, prefix.length)), true);
  return capabilitiesFromHeader(filePath, header, size);
}

export interface GgufHeaderComparison {
  chatTemplate: "same" | "changed" | "added" | "removed";
  tokenizer: "same" | "changed";
  /** Names, shapes and quantization types of the tensors. Says nothing about the weights in them. */
  tensors: "same" | "changed";
  /** Other metadata keys that differ. */
  other: string[];
}

/** Exact fingerprints of everything ahead of the weights. */
function headerFingerprint(source: GgufByteSource): { values: Map<string, string>; tensors: string } {
  const r = new GgufReader(source);
  const digest = (from: number, to: number): string => {
    const hash = createHash("sha256");
    for (let at = from; at < to; at += GGUF_READ_CHUNK) {
      hash.update(r.readBytes(at, Math.min(GGUF_READ_CHUNK, to - at)).buf);
    }
    return hash.digest("hex");
  };
  if (r.readU32(0).value !== GGUF_MAGIC) throw new Error("Not a GGUF file");
  const tensorCount = checkedCount(r.readU64(8).value, MAX_TENSORS, "tensor");
  const valueCount = checkedCount(r.readU64(16).value, MAX_KV_ENTRIES, "metadata");
  let pos = 24;
  const values = new Map<string, string>();
  for (let i = 0; i < valueCount; i++) {
    const key = readString(r, pos);
    const type = r.readU32(key.next);
    const end = skipValue(r, type.next, type.value);
    values.set(key.value, digest(key.next, end));
    pos = end;
  }
  const start = pos;
  for (let i = 0; i < tensorCount; i++) {
    const name = readString(r, pos);
    const dims = r.readU32(name.next);
    if (dims.value > MAX_TENSOR_DIMS) throw new Error("Invalid GGUF tensor dimensions");
    pos = r.skipBytes(dims.next, dims.value * 8 + 4 + 8);
  }
  return { values, tensors: digest(start, pos) };
}

/**
 * Compare the header of a local GGUF with the first bytes of another one.
 * "truncated" when those bytes end before the header does.
 */
export function compareGgufHeader(localPath: string, otherPrefix: Buffer): GgufHeaderComparison | "truncated" {
  let other: ReturnType<typeof headerFingerprint>;
  try {
    other = headerFingerprint(prefixSource(otherPrefix, Number.MAX_SAFE_INTEGER));
  } catch (err) {
    if (err instanceof Error && err.message.startsWith("Unexpected EOF")) return "truncated";
    throw err;
  }
  const fd = fs.openSync(localPath, "r");
  let own: ReturnType<typeof headerFingerprint>;
  try {
    own = headerFingerprint(fdSource(fd));
  } finally {
    fs.closeSync(fd);
  }
  const template = "tokenizer.chat_template";
  const differing = [...new Set([...own.values.keys(), ...other.values.keys()])]
    .filter((key) => own.values.get(key) !== other.values.get(key));
  return {
    chatTemplate: !differing.includes(template) ? "same"
      : !own.values.has(template) ? "added" : !other.values.has(template) ? "removed" : "changed",
    tokenizer: differing.some((key) => key.startsWith("tokenizer.") && key !== template) ? "changed" : "same",
    tensors: own.tensors === other.tensors ? "same" : "changed",
    other: differing.filter((key) => !key.startsWith("tokenizer.")).sort(),
  };
}

function capabilitiesFromHeader(filePath: string, header: GgufHeaderScan, remoteSize?: number): ModelCapabilities {
  const meta = header.meta;
  const dataStart = header.dataStart;
  const tensors = header.tensors;
  const arch = typeof meta["general.architecture"] === "string" ? meta["general.architecture"] : undefined;
  const name = typeof meta["general.name"] === "string" ? meta["general.name"] : undefined;

  const pickArchRaw = (...suffixes: string[]): GgufValue | undefined => {
    for (const suffix of suffixes) {
      if (arch) {
        const key = `${arch}.${suffix}`;
        if (key in meta) {
          return meta[key];
        }
      }
      for (const [k, raw] of Object.entries(meta)) {
        if (k.endsWith(`.${suffix}`) || k === suffix) {
          return raw;
        }
      }
    }
    return undefined;
  };

  const pickArchNumber = (...suffixes: string[]): number | undefined => {
    return asNumber(pickArchRaw(...suffixes));
  };

  const pickArchNumberArray = (...suffixes: string[]): number[] | undefined => {
    const raw = pickArchRaw(...suffixes);
    if (!Array.isArray(raw) || raw.length === 0) {
      return undefined;
    }
    const nums = raw.map((v) => asNumber(v)).filter((v): v is number => v !== undefined);
    return nums.length === raw.length ? nums : undefined;
  };

  const pickArchBoolArray = (...suffixes: string[]): boolean[] | undefined => {
    const raw = pickArchRaw(...suffixes);
    if (!Array.isArray(raw) || raw.length === 0) {
      return undefined;
    }
    if (raw.every((v) => typeof v === "boolean")) {
      return raw as boolean[];
    }
    // Some writers store 0/1
    if (raw.every((v) => typeof v === "number" || typeof v === "boolean")) {
      return raw.map((v) => !!v);
    }
    return undefined;
  };

  const maxContextLength = Math.max(512, pickArchNumber("context_length") || 8192);
  const blockCount = Math.max(1, pickArchNumber("block_count") || 32);
  if (remoteSize !== undefined && (!pickArchNumber("block_count") || blockCount > 1024)) {
    throw new Error("Missing or invalid draft layer count");
  }
  const embeddingLength = pickArchNumber("embedding_length");
  const attentionHeadCount = pickArchNumber("attention.head_count", "head_count");
  const attentionHeadCountKvPerLayer = pickArchNumberArray("attention.head_count_kv", "head_count_kv");
  const attentionHeadCountKv =
    attentionHeadCountKvPerLayer?.[0] !== undefined
      ? // Prefer a representative scalar when constant; else first entry for legacy fields.
        attentionHeadCountKvPerLayer.every((n) => n === attentionHeadCountKvPerLayer[0])
        ? attentionHeadCountKvPerLayer[0]
        : undefined
      : pickArchNumber("attention.head_count_kv", "head_count_kv");
  const keyLength = pickArchNumber("attention.key_length", "key_length");
  const valueLength = pickArchNumber("attention.value_length", "value_length");
  const keyLengthSwa = pickArchNumber("attention.key_length_swa");
  const valueLengthSwa = pickArchNumber("attention.value_length_swa");
  let slidingWindow = pickArchNumber("attention.sliding_window", "sliding_window");
  let slidingWindowPattern = resolveSlidingWindowPattern(
    pickArchRaw("attention.sliding_window_pattern"),
    blockCount
  );
  // llama.cpp hard-codes the SWA layout for several families (Gemma 2/3,
  // gpt-oss, Llama 4, …) instead of reading it from the GGUF.
  const swaDefault = defaultSwaLayout(arch);
  if (swaDefault) {
    if (!(slidingWindow && slidingWindow > 0) && swaDefault.window) {
      slidingWindow = swaDefault.window;
    }
    if (!slidingWindowPattern && slidingWindow && slidingWindow > 0) {
      slidingWindowPattern = resolveSlidingWindowPattern(swaDefault.period, blockCount);
    }
  }
  const fullAttentionInterval =
    pickArchNumber("full_attention_interval") || pickArchNumber("layer_group_size");
  let recurrentLayers = pickArchBoolArray(
    "attention.recurrent_layers",
    "attention.is_recurrent",
    "recurrent_layers"
  );
  // Qwen3.5 / similar hybrids: derive recurrent mask from full_attention_interval
  // when GGUF doesn't store an explicit array (llama.cpp does the same).
  if ((!recurrentLayers || recurrentLayers.length !== blockCount) && fullAttentionInterval && fullAttentionInterval > 1) {
    recurrentLayers = Array.from({ length: blockCount }, (_, i) => (i + 1) % fullAttentionInterval !== 0);
  }
  // Ling / bailingmoe3: KDA layers are stored as n_kv=0, MLA as n_kv=1. Treating
  // 0 as "one head" (or as the model's 16 Q-heads) inflates KV by ~10–50×.
  if (
    (!recurrentLayers || recurrentLayers.length !== blockCount) &&
    attentionHeadCountKvPerLayer &&
    attentionHeadCountKvPerLayer.length === blockCount &&
    attentionHeadCountKvPerLayer.some((n) => n <= 0) &&
    attentionHeadCountKvPerLayer.some((n) => n > 0)
  ) {
    recurrentLayers = attentionHeadCountKvPerLayer.map((n) => n <= 0);
  }
  const expertCount = pickArchNumber("expert_count");
  const expertUsedCount = pickArchNumber("expert_used_count");
  const expertFfnLength = expertCount && expertCount > 0 ? pickArchNumber("expert_feed_forward_length") ?? 0 : undefined;
  const ropeFreqBase = pickArchNumber("rope.freq_base");
  const nextnPredictLayers = pickArchNumber("nextn_predict_layers");
  // Recurrent-state geometry (Mamba-style SSM / gated delta net). Absent on
  // dense and pure-attention hybrids, so the state term stays 0 there.
  const ssmStateSize = pickArchNumber("ssm.state_size");
  const ssmInnerSize = pickArchNumber("ssm.inner_size");
  const ssmConvKernel = pickArchNumber("ssm.conv_kernel");
  const ssmGroupCount = pickArchNumber("ssm.group_count");
  const fileType = meta["general.file_type"];

  if (remoteSize !== undefined) {
    if (!attentionHeadCount || !embeddingLength) {
      throw new Error("Missing draft geometry");
    }
    // The prefix stops at the tokenizer. Without the tapped layers the draft
    // cannot be checked against its target, so it must not earn a recommendation.
    const dflashTargetLayers = pickArchNumberArray("target_layers");
    if (arch === "dflash" && !dflashTargetLayers?.length) {
      throw new Error("Missing DFlash target layers");
    }
    return {
      path: filePath, name, architecture: arch, fileSizeBytes: remoteSize, maxContextLength, blockCount,
      embeddingLength, attentionHeadCount, attentionHeadCountKv, attentionHeadCountKvPerLayer,
      keyLength, valueLength, keyLengthSwa, valueLengthSwa, slidingWindow, slidingWindowPattern,
      fullAttentionInterval, isMoe: false, dflashTargetLayers,
      ...modelLineage(meta, arch),
    };
  }
  const { bytes: fileSizeBytes, shardCount, shardsFound } = totalModelBytes(filePath);

  const isMoe = (expertCount || 0) > 0;
  const selectedTensors = { tensors, dataStart };
  let moeExpertShare: number | undefined;
  if (isMoe) {
    moeExpertShare =
      measureClassShareForModel(filePath, isMoeExpertTensor, selectedTensors, { min: 0.05, max: 0.98 }) ??
      heuristicMoeExpertShare(expertCount);
  }

  // Dense FFN pricing for --n-cpu-ffn. Only meaningful for non-MoE models —
  // MoE routers keep their experts in ffn_*_exps tensors, matched separately.
  const ffnLength = pickArchNumber("feed_forward_length");
  const denseFfnShare = !isMoe && ffnLength
    ? measureClassShareForModel(filePath, isDenseFfnTensor, selectedTensors, { min: 0.05, max: 0.95 }) ??
      heuristicDenseFfnShare(ffnLength, embeddingLength)
    : undefined;

  // Glimmer's large vocabulary makes each matrix much larger than one block.
  // Only separate them when both are present (no tied output assumption).
  let embeddingShares: ModelCapabilities["embeddingShares"];
  if (arch === "muse-glimmer" && shardsFound === shardCount) {
    const share = (name: string) =>
      measureClassShareForModel(filePath, t => t === name, selectedTensors, { min: 0, max: 1 });
    const input = share("token_embd.weight");
    const output = share("output.weight");
    if (input && output && input + output < 1) embeddingShares = { input, output };
  }
  const layerWeightShares = embeddingShares
    ? measureLayerWeightShares(filePath, blockCount, selectedTensors)
    : undefined;
  const vocabTensor = tensors.find((t) => t.name === "token_embd.weight") ||
    tensors.find((t) => t.name === "output.weight");
  const vocabSize = vocabTensor?.dimensions?.[1] || pickArchNumber("vocab_size") || undefined;

  const measuredPleShare = measureClassShareForModel(filePath, isPleTensorName, selectedTensors, { min: 0.01, max: 0.95 });
  const pleShare = measuredPleShare ??
    (isQwen4expArchitecture(arch) ? heuristicPleShare(arch) : undefined);

  return {
    path: filePath,
    name,
    architecture: arch,
    maxContextLength,
    blockCount,
    embeddingLength,
    attentionHeadCount,
    attentionHeadCountKv,
    attentionHeadCountKvPerLayer,
    keyLength,
    valueLength,
    keyLengthSwa,
    valueLengthSwa,
    slidingWindow,
    slidingWindowPattern,
    fullAttentionInterval,
    recurrentLayers,
    ssmStateSize,
    ssmInnerSize,
    ssmConvKernel,
    ssmGroupCount,
    fileSizeBytes,
    shardCount,
    shardsFound,
    moeExpertShare,
    ffnLength,
    denseFfnShare,
    embeddingShares,
    layerWeightShares,
    vocabSize,
    dflashTargetLayers: arch === "dflash" ? pickArchNumberArray("target_layers") : undefined,
    pleShare,
    tokenizerPre: typeof meta["tokenizer.ggml.pre"] === "string" ? (meta["tokenizer.ggml.pre"] as string) : undefined,
    guardKeys: Object.keys(meta).filter((key) => LLAMA_BUILD_GUARD_KEYS.has(key)),
    ...modelLineage(meta, arch),
    pleSupported: (pickArchNumber("embedding_length_per_layer_input") || 0) > 0 || (measuredPleShare || 0) > 0,
    pleMissing: (pickArchNumber("embedding_length_per_layer_input") || 0) > 0 && shardsFound === shardCount && measuredPleShare === undefined,
    expertCount,
    expertUsedCount,
    expertFfnLength,
    isMoe,
    ropeFreqBase,
    nextnPredictLayers,
    fileType: typeof fileType === "number" || typeof fileType === "string" ? fileType : undefined,
  };
}

/** `Qwen3-30B-Q4_K_M-00001-of-00003.gguf` → every shard name in the set. */
export function shardFileNames(fileName: string): string[] | undefined {
  const m = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i.exec(fileName);
  if (!m) {
    return undefined;
  }
  const [, stem, , totalRaw] = m;
  const total = Number(totalRaw);
  if (!Number.isFinite(total) || total < 1 || total > 999) {
    return undefined;
  }
  return Array.from(
    { length: total },
    (_, i) => `${stem}-${String(i + 1).padStart(5, "0")}-of-${totalRaw}.gguf`
  );
}

/**
 * Total on-disk size of a model, summing every shard of a split GGUF.
 * Sizing only the selected shard made a 3-part model look a third of its real
 * weight, which fed straight into the VRAM estimate and the offload advice.
 */
export function totalModelBytes(filePath: string): {
  bytes: number | undefined;
  shardCount: number;
  shardsFound: number;
} {
  const names = shardFileNames(path.basename(filePath));
  if (!names) {
    try {
      return { bytes: fs.statSync(filePath).size, shardCount: 1, shardsFound: 1 };
    } catch {
      return { bytes: undefined, shardCount: 1, shardsFound: 0 };
    }
  }
  const dir = path.dirname(filePath);
  let bytes = 0;
  let shardsFound = 0;
  for (const name of names) {
    try {
      bytes += fs.statSync(path.join(dir, name)).size;
      shardsFound++;
    } catch {
      // Missing shard — reported via shardsFound so callers can warn.
    }
  }
  return { bytes: bytes || undefined, shardCount: names.length, shardsFound };
}

const PLE_TENSOR = "per_layer_token_embd.weight";
const pleCapsCache = new Map<string, ModelCapabilities>();

/** External PLE is one file, even when its name resembles a numbered shard. */
export function pleFileStamp(filePath: string): string | undefined {
  try {
    const st = fs.statSync(filePath);
    return `${st.size}:${st.mtimeMs}:${st.ctimeMs}:${st.ino}`;
  } catch { return undefined; }
}

function metaString(meta: Record<string, GgufValue>, key: string): string | undefined {
  const v = meta[key];
  return typeof v === "string" && v.trim() ? v.trim() : undefined;
}

function modelLineage(meta: Record<string, GgufValue>, arch: string | undefined):
  Pick<ModelCapabilities, "builtInAdapters" | "finetune" | "baseModelName"> {
  const count = arch ? Number(meta[`${arch}.adapters.count`]) : NaN;
  const rank = arch ? Number(meta[`${arch}.adapters.lora_rank`]) : NaN;
  return {
    ...(Number.isInteger(count) && count > 0
      ? { builtInAdapters: { count, ...(Number.isFinite(rank) && rank > 0 ? { rank } : {}) } } : {}),
    finetune: metaString(meta, "general.finetune"),
    baseModelName: metaString(meta, "general.base_model.0.name"),
  };
}

/** What a LoRA adapter GGUF says about itself. */
export interface LoraAdapterInfo {
  path: string;
  name?: string;
  architecture?: string;
  /** `general.base_model.0.name`, when the converter recorded it. */
  baseModelName?: string;
  alpha?: number;
  /** Activated LoRA: only takes effect after its invocation tokens appear in the prompt. */
  activated: boolean;
  tensorCount: number;
  sizeBytes: number;
}

// The role check runs for every GGUF in a library scan, so it reads only the
// start of the file: converters write general.type among the first keys.
const loraRoleCache = new Map<string, { stamp: string; result: boolean }>();
const GGUF_TYPE_STRING = 8;
export function isLoraAdapterGguf(filePath: string): boolean {
  try {
    // One open serves the cache stamp and the read; library scans budget their path stats.
    const fd = fs.openSync(filePath, "r");
    const key = path.resolve(filePath);
    let stamp: string, read = 0, head: Buffer;
    try {
      const st = fs.fstatSync(fd);
      stamp = `${st.size}:${st.mtimeMs}:${st.ctimeMs}:${st.ino}`;
      const hit = loraRoleCache.get(key);
      if (hit?.stamp === stamp) return hit.result;
      head = Buffer.alloc(Math.min(st.size, 16 * 1024));
      read = fs.readSync(fd, head, 0, head.length, 0);
    } finally { fs.closeSync(fd); }
    let result = false;
    if (read >= 24 && head.readUInt32LE(0) === GGUF_MAGIC) {
      const name = Buffer.from("general.type");
      const at = head.subarray(0, read).indexOf(name);
      const value = at + name.length;
      // key string, then u32 value type, u64 length, bytes
      if (at >= 8 && head.readBigUInt64LE(at - 8) === BigInt(name.length) && value + 12 <= read &&
          head.readUInt32LE(value) === GGUF_TYPE_STRING) {
        const len = Number(head.readBigUInt64LE(value + 4));
        result = len === 7 && value + 12 + len <= read && head.toString("utf8", value + 12, value + 12 + len) === "adapter";
      }
    }
    if (loraRoleCache.size >= 512) loraRoleCache.delete(loraRoleCache.keys().next().value!);
    loraRoleCache.set(key, { stamp, result });
    return result;
  } catch {
    return false;
  }
}

/** Read a LoRA adapter's metadata. Throws when the file is not a LoRA adapter GGUF. */
export function readLoraAdapterInfo(filePath: string): LoraAdapterInfo {
  const header = readGgufHeaderFromFile(filePath);
  const meta = header.meta;
  if (meta["general.type"] !== "adapter") {
    throw new Error("This GGUF is a model, not a LoRA adapter.");
  }
  if (meta["adapter.type"] !== "lora") {
    throw new Error(`This adapter is of type "${String(meta["adapter.type"] ?? "unknown")}". Only LoRA adapters are supported.`);
  }
  const alpha = Number(meta["adapter.lora.alpha"]);
  const invocation = meta["adapter.alora.invocation_tokens"];
  return {
    path: filePath,
    name: metaString(meta, "general.name"),
    architecture: metaString(meta, "general.architecture"),
    baseModelName: metaString(meta, "general.base_model.0.name"),
    ...(Number.isFinite(alpha) ? { alpha } : {}),
    activated: Array.isArray(invocation) && invocation.length > 0,
    tensorCount: header.tensors.length,
    sizeBytes: fs.statSync(filePath).size,
  };
}

// Role checks are frequent during library scans. Most GGUFs have more than one
// tensor: inspect only the fixed header instead of decoding their entire metadata.
const pleRoleCache = new Map<string, { stamp: string; result: boolean }>();
export function isPleOnlyGguf(filePath: string): boolean {
  try {
    const st = fs.statSync(filePath);
    const stamp = `${st.size}:${st.mtimeMs}:${st.ctimeMs}:${st.ino}`;
    const key = path.resolve(filePath);
    const hit = pleRoleCache.get(key);
    if (hit?.stamp === stamp) return hit.result;
    const fd = fs.openSync(filePath, "r");
    const fixed = Buffer.alloc(24);
    let single = false;
    try {
      single = fs.readSync(fd, fixed, 0, fixed.length, 0) === fixed.length &&
        fixed.readUInt32LE(0) === GGUF_MAGIC && fixed.readBigUInt64LE(8) === 1n;
    } finally { fs.closeSync(fd); }
    const tensors = single ? readGgufHeaderFromFile(filePath).tensors : [];
    const result = tensors.length === 1 && tensors[0].name === PLE_TENSOR;
    if (pleRoleCache.size >= 512) pleRoleCache.delete(pleRoleCache.keys().next().value!);
    pleRoleCache.set(key, { stamp, result });
    return result;
  } catch {
    return false;
  }
}

/**
 * Validate an external table and measure the tensors llama.cpp will actually load.
 * The base metadata is authoritative; the external file needs no tokenizer.
 * Cached independently so changing/clearing an attachment never alters base caps.
 */
export function readEffectiveModelCapabilities(filePath: string, plePath = ""): ModelCapabilities {
  if (!plePath.trim()) return readModelCapabilities(filePath);
  if (plePath.includes(",")) throw new Error("PLE paths cannot contain commas (llama.cpp shard separator).");
  plePath = path.resolve(plePath.trim());
  const key = JSON.stringify([path.resolve(filePath), capsCacheStamp(filePath), plePath, pleFileStamp(plePath)]);
  const hit = pleCapsCache.get(key);
  if (hit) return structuredClone(hit);
  const base = readModelCapabilities(filePath);
  const external = readGgufHeaderFromFile(plePath);
  if (external.tensors.length !== 1 || external.tensors[0].name !== PLE_TENSOR) {
    throw new Error("Choose a PLE-only GGUF containing only per_layer_token_embd.weight.");
  }
  const replacement = external.tensors[0];
  const dims = replacement.dimensions;
  if (dims.length !== 2 || dims.some(n => !Number.isSafeInteger(n) || n <= 0)) {
    throw new Error("The PLE table must be a two-dimensional tensor with positive dimensions.");
  }
  const extSize = fs.statSync(plePath).size;
  const pleBytes = extSize - external.dataStart - replacement.offset;
  const elements = dims[0] * dims[1];
  // Common GGML row layouts (block elements, block bytes). Newer types retain
  // a conservative one-bit lower bound; llama.cpp validates their exact layout.
  const layout: Record<number, [number, number]> = {
    0: [1, 4], 1: [1, 2], 2: [32, 18], 3: [32, 20],
    6: [32, 22], 7: [32, 24], 8: [32, 34], 9: [32, 36],
    10: [256, 84], 11: [256, 110], 12: [256, 144],
    13: [256, 176], 14: [256, 210], 15: [256, 292], 30: [1, 2],
  };
  const row = layout[replacement.type];
  const minimumBytes = row ? (dims[0] / row[0]) * row[1] * dims[1] : Math.ceil(elements / 8);
  if (!Number.isSafeInteger(elements) || (row && dims[0] % row[0] !== 0) ||
      !Number.isSafeInteger(pleBytes) || pleBytes < minimumBytes) {
    throw new Error("The PLE GGUF tensor data is truncated or has an invalid quantization row size.");
  }
  const alignment = asNumber(external.meta["general.alignment"]) || 32;
  if (!Number.isSafeInteger(replacement.offset) || replacement.offset < 0 || replacement.offset % alignment !== 0 || pleBytes <= 0) {
    throw new Error("The PLE GGUF has missing or invalid tensor data.");
  }
  const main = readGgufHeaderFromFile(filePath);
  const arch = base.architecture || "";
  const externalArch = external.meta["general.architecture"];
  if (externalArch && externalArch !== arch) throw new Error("The PLE table architecture does not match the selected model.");
  const names = shardFileNames(path.basename(filePath));
  const files = names ? names.map(n => path.join(path.dirname(filePath), n)) : [filePath];
  const realPle = fs.realpathSync(plePath);
  const headers: GgufHeaderScan[] = [];
  let missing = 0, skipped = 0, tensorCount = 0;
  let fileBytes = 0, expertBytes = 0, ffnBytes = 0;
  let original: number[] | undefined;
  for (const file of files) {
    if (!fs.existsSync(file)) { missing++; continue; }
    if (fs.realpathSync(file) === realPle) {
      throw new Error("This table is already a model shard. Use Built-in, or choose an external PLE GGUF.");
    }
    const header = readGgufHeaderFromFile(file);
    headers.push(header);
    const ple = header.tensors.find(t => t.name === PLE_TENSOR);
    if (ple) original = ple.dimensions;
    // llama.cpp skips a dedicated backbone PLE shard when an external table is supplied.
    if (file !== filePath && header.tensors.length === 1 && ple) { skipped++; continue; }
    tensorCount += header.tensors.length;
    const size = fs.statSync(file).size;
    // Sort offsets once for all classes, rather than three times per shard.
    const sorted = [...header.tensors].sort((a, b) => a.offset - b.offset);
    let removed = 0;
    for (let i = 0; i < sorted.length; i++) {
      const t = sorted[i];
      const end = i + 1 < sorted.length ? sorted[i + 1].offset : size - header.dataStart;
      const bytes = Math.max(0, end - t.offset);
      if (t.name === PLE_TENSOR) removed += bytes;
      if (isMoeExpertTensor(t.name)) expertBytes += bytes;
      if (isDenseFfnTensor(t.name)) ffnBytes += bytes;
    }
    fileBytes += size - removed;
  }
  if (missing + skipped > 0 && (missing + skipped !== 1 || (missing > 0 && original) || tensorCount + 1 !== main.meta["split.tensors.count"])) {
    throw new Error("Incomplete backbone: only a single dedicated PLE shard can be replaced by an external table.");
  }
  const width = asNumber(main.meta[`${arch}.embedding_length_per_layer_input`]);
  const offsets = main.meta[`${arch}.ple.head_offsets`];
  const sizes = main.meta[`${arch}.ple.head_vocab_sizes`];
  if (offsets !== undefined || sizes !== undefined) {
    if (!Array.isArray(offsets) || !Array.isArray(sizes) || offsets.length === 0 || offsets.length !== sizes.length ||
        offsets.some((n, i) => typeof n !== "number" || !Number.isSafeInteger(n) || n < 0 ||
          typeof sizes[i] !== "number" || !Number.isSafeInteger(sizes[i]) || Number(sizes[i]) <= 0)) {
      throw new Error("Invalid PLE head ranges in the backbone metadata.");
    }
    const ranges = offsets.map((o, i) => Number(o) + Number(sizes[i]));
    const rows = ranges.reduce((max, n) => Math.max(max, n), 0);
    if (!(width && Number.isSafeInteger(rows) && rows > 0) || dims[0] !== width || dims[1] < rows) {
      throw new Error("The PLE table dimensions do not match the model's PLE head width and row ranges.");
    }
  } else {
    // Gemma's vocabulary table is [per-layer width * layers, vocabulary].
    const token = headers.map(h => h.tensors.find(t => t.name === "token_embd.weight")).find(Boolean);
    const expected = original || (width && token ? [width * base.blockCount, token.dimensions[1]] : undefined);
    if (!expected || expected.length !== 2 || dims.some((n, i) => n !== expected[i])) {
      throw new Error("The PLE table dimensions do not match the selected model. Use a table from the same checkpoint.");
    }
  }
  const effectiveBytes = fileBytes + pleBytes;
  const caps: ModelCapabilities = {
    ...base,
    fileSizeBytes: effectiveBytes,
    pleShare: pleBytes / effectiveBytes,
    moeExpertShare: base.isMoe ? expertBytes / effectiveBytes : base.moeExpertShare,
    denseFfnShare: !base.isMoe ? ffnBytes / effectiveBytes : base.denseFfnShare,
    // A verified external table satisfies an absent dedicated PLE shard.
    shardsFound: base.shardCount,
    pleOverridePath: plePath,
    pleOverrideBytes: pleBytes,
    pleMissing: false,
  };
  if (pleCapsCache.size >= 32) pleCapsCache.delete(pleCapsCache.keys().next().value!);
  pleCapsCache.set(key, caps);
  return structuredClone(caps);
}

function finite(value: number | undefined, fallback: number): number {
  return Number.isFinite(value) ? (value as number) : fallback;
}

/** True when a GGUF is a DFlash draft model (`general.architecture = dflash`). */
export function isDflashDraftArchitecture(architecture?: string): boolean {
  return (architecture || "").toLowerCase() === "dflash";
}

/**
 * True for Gemma 4 (and similar) sidecar MTP drafters
 * (`general.architecture = gemma4-assistant`).
 */
export function isMtpDraftArchitecture(architecture?: string): boolean {
  const a = (architecture || "").toLowerCase().replace(/_/g, "-");
  return a.endsWith("-assistant");
}

/** Clamp load settings to what the GGUF model actually supports. */
export function clampLoadSettingsToModel(
  settings: LlamaLoadSettings,
  caps: ModelCapabilities
): LlamaLoadSettings {
  const contextLength = Math.min(
    Math.max(512, finite(settings.contextLength, 512)),
    Math.max(512, finite(caps.maxContextLength, 512))
  );
  // -ngl 99/999 means "all"; keep that, otherwise clamp to block count.
  const gpuOffload =
    settings.gpuOffload >= 99 ? settings.gpuOffload : Math.min(Math.max(0, settings.gpuOffload), caps.blockCount);
  const nCpuMoe = caps.isMoe
    ? Math.min(Math.max(0, settings.nCpuMoe), caps.blockCount)
    : 0;
  // Dense counterpart: --n-cpu-ffn targets dense FFN tensors, which MoE models
  // only have as (tiny) shared experts — reset it there.
  const nCpuFfn = caps.isMoe
    ? 0
    : Math.min(Math.max(0, settings.nCpuFfn ?? 0), caps.blockCount);

  let speculativeMode = settings.speculativeMode;
  let draftModelPath = typeof settings.draftModelPath === "string" ? settings.draftModelPath.trim() : "";
  if (draftModelPath && isMtpBakedInFile({ path: draftModelPath })) {
    draftModelPath = "";
  }
  const bakedMtp = !!(caps.nextnPredictLayers && caps.nextnPredictLayers > 0);
  // qwen4exp Unsloth `mtp-*.gguf` is not a llama.cpp `--model-draft` (missing
  // output_hc_norm.weight). Treat as no sidecar so Start does not pass it.
  if (isQwen4expArchitecture(caps.architecture) && isMtpSidecarFile({ path: draftModelPath })) {
    draftModelPath = "";
  }
  const sidecarMtp = isMtpSidecarFile({ path: draftModelPath });
  // MTP without next-n layers and without a sidecar drafter crashes llama-server
  // ("model doesn't contain MTP layers").
  if (speculativeUsesMtp(speculativeMode) && !bakedMtp && !sidecarMtp) {
    speculativeMode = speculativeUsesNgram(speculativeMode) ? "ngram" : "off";
  }
  // DFlash without a draft GGUF path can't start speculative — leave mode but
  // serverArgs will omit flags until draftModelPath is set.

  return {
    ...settings,
    contextLength,
    gpuOffload,
    nCpuMoe,
    nCpuFfn,
    cpuThreads: Math.min(Math.max(1, settings.cpuThreads), 256),
    maxConcurrentPredictions: Math.min(Math.max(1, settings.maxConcurrentPredictions), 64),
    speculativeMode,
    draftModelPath,
    draftGpuOffload: Math.min(Math.max(0, settings.draftGpuOffload ?? 99), 999),
    mmprojPath: typeof settings.mmprojPath === "string" ? settings.mmprojPath.trim() : "",
  };
}
