import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import type { ConfigAccessor } from "./config";
import { getModelsDir } from "./paths";
import { dflashModelName, isDflashFileName, matchesDflashName } from "./dflash";
import { speculativeUsesDflash, speculativeUsesMtp } from "./types";
import { isLoraAdapterGguf, isMtpDraftArchitecture, isPleOnlyGguf, readModelCapabilities, shardFileNames } from "./ggufMetadata";

export interface LocalModelEntry {
  path: string;
  /** Display source, e.g. "LM Studio", "Llama AIO" */
  source: string;
  sizeBytes: number;
  /** When this row stands for a split GGUF (`-00001-of-00005`, …). */
  shardCount?: number;
}

interface ScanRoot {
  dir: string;
  source: string;
  /** Max directory depth relative to root (files deeper are skipped). */
  maxDepth?: number;
}

const MIN_MODEL_BYTES = 32 * 1024 * 1024; // skip vocab / tiny stubs
const MIN_MMPROJ_BYTES = 1024 * 1024; // CLIP projectors are ~20–900 MB
const MIN_MTP_BYTES = 1024 * 1024; // sidecar MTP drafters are typically hundreds of MB
const SKIP_NAME_RE = /^(ggml-vocab)/i;
const GiB = 1024 * 1024 * 1024;
/** Smaller/larger size ratio at which Foo.gguf and Foo-mtp.gguf are the same model. */
const BAKED_IN_NEAR_COPY_RATIO = 0.85;
/** Extra bytes still allowed for a baked-in MTP head on a multi-GB pair. */
const BAKED_IN_MAX_EXTRA_BYTES = 2 * GiB;
/** Unpaired `*-mtp.gguf` below this is treated as a sidecar, not a language GGUF. */
const UNPAIRED_SIDECAR_MAX_BYTES = 2 * GiB;

/** Path basename that works for OS paths and Hugging Face `dir/file.gguf` listings. */
export function listingBaseName(name: string): string {
  const n = (name || "").replace(/\\/g, "/");
  const i = n.lastIndexOf("/");
  return i >= 0 ? n.slice(i + 1) : n;
}

function listingParentName(name: string): string {
  const n = (name || "").replace(/\\/g, "/").replace(/\/+$/, "");
  const i = n.lastIndexOf("/");
  if (i <= 0) {
    return "";
  }
  return listingBaseName(n.slice(0, i));
}

/** True for llama.cpp vision projector GGUFs (`mmproj-F16.gguf`, …). */
export function isMmprojFileName(name: string): boolean {
  return /mmproj/i.test(listingBaseName(name));
}

/** Importance-matrix dumps (`imatrix-qwen3.8-27b.gguf`) — not a runnable model. */
export function isImatrixFileName(name: string): boolean {
  const base = listingBaseName(name);
  return /^imatrix[-_.]/i.test(base) || /^imatrix\.gguf$/i.test(base);
}

/**
 * Pick the best projector from a list of paths. Prefers F16, then BF16, then
 * higher-bit quants — matching what llama.cpp docs usually recommend.
 */
export function preferMmprojPath(paths: string[]): string | undefined {
  if (!paths.length) {
    return undefined;
  }
  const score = (p: string): number => {
    const n = path.basename(p).toLowerCase();
    if (/\bf16\b/.test(n) && !n.includes("bf16")) {
      return 0;
    }
    if (n.includes("bf16")) {
      return 1;
    }
    if (n.includes("f32")) {
      return 2;
    }
    if (n.includes("q8")) {
      return 3;
    }
    if (n.includes("q6") || n.includes("q5")) {
      return 4;
    }
    if (n.includes("q4")) {
      return 5;
    }
    return 6;
  };
  return [...paths].sort((a, b) => score(a) - score(b) || a.localeCompare(b))[0];
}

/**
 * A split projector is usable only through its first part, and only once every
 * declared part sits beside it — an interrupted download leaves part 1 alone,
 * and attaching that makes llama-server fail to load. Plain files always pass.
 */
function isUsableProjectorPart(filePath: string, siblingNames: ReadonlySet<string>): boolean {
  const base = listingBaseName(filePath);
  const parts = shardFileNames(base);
  if (!parts) {
    return true;
  }
  return parts[0]!.toLowerCase() === base.toLowerCase() && parts.every((part) => siblingNames.has(part.toLowerCase()));
}

function lowerNames(files: readonly string[]): Set<string> {
  return new Set(files.map((file) => listingBaseName(file).toLowerCase()));
}

/** Prefer projectors explicitly named for the selected model over unrelated siblings. */
function mmprojForModel(paths: string[], modelPath: string, repoScoped: boolean): string | undefined {
  const stem = (file: string, projector: boolean): string => {
    let name = path.basename(file).replace(/\.gguf$/i, "");
    if (projector) name = name.replace(/(?:^|[-_.])mmproj(?:[-_.]|$)/ig, "-");
    name = name.replace(/(?:^|[-_.])(?:ud[-_.])?(?:iq\d[\w.-]*|q\d[\w.-]*|bf16|f16|f32)$/i, "");
    return name.toLowerCase().replace(/[^a-z0-9]/g, "");
  };
  const wanted = stem(modelPath, false);
  const named = paths.filter(p => stem(p, true) === wanted && wanted.length > 0);
  if (named.length) return preferMmprojPath(named);
  const generic = paths.filter(p => !stem(p, true));
  if (generic.length) return preferMmprojPath(generic);
  // A downloaded repo's own directory can use different publisher naming.
  return repoScoped ? preferMmprojPath(paths) : undefined;
}

/** Current directory, then ancestors up to an enclosing downloaded HF repo. */
function companionDirectories(modelPath: string): string[] {
  const here = path.dirname(modelPath);
  const dirs: string[] = [];
  let dir = here;
  for (;;) {
    dirs.push(dir);
    if (path.basename(dir).includes("__")) return dirs;
    const parent = path.dirname(dir);
    if (parent === dir) return [here];
    dir = parent;
  }
}

/** Nearest usable projector, including shared files at a downloaded repo root. */
export function findSiblingMmproj(modelPath: string): string | undefined {
  const trimmed = (modelPath || "").trim();
  if (!trimmed) return undefined;
  for (const dir of companionDirectories(trimmed)) {
    let names: string[];
    try { names = fs.readdirSync(dir); } catch { continue; }
    const found: string[] = [];
    const present = lowerNames(names);
    for (const name of names) {
      if (!name.toLowerCase().endsWith(".gguf") || !isMmprojFileName(name)) continue;
      if (!isUsableProjectorPart(name, present)) continue;
      const full = path.join(dir, name);
      try {
        const st = fs.statSync(full);
        if (st.isFile() && st.size >= MIN_MMPROJ_BYTES) found.push(full);
      } catch { /* skip unreadable */ }
    }
    const best = mmprojForModel(found, trimmed, path.basename(dir).includes("__"));
    if (best) return best;
  }
  return undefined;
}

/**
 * Projector to load with this language GGUF.
 * Switching models drops a projector from another folder and attaches a sibling
 * `mmproj*.gguf` when one exists. Reloading the same model keeps a manual pick.
 */
export function resolveMmprojPath(
  modelPath: string,
  current: string | undefined,
  pathChanged: boolean
): string {
  if (!pathChanged) {
    const existing = (current || "").trim();
    if (existing && fs.existsSync(existing)) {
      return existing;
    }
    if (existing) {
      return findSiblingMmproj(modelPath) || "";
    }
    return "";
  }
  return findSiblingMmproj(modelPath) || "";
}

/** Size of a projector file, or 0 when missing / unreadable. */
export function mmprojFileSize(mmprojPath: string | undefined): number {
  const p = (mmprojPath || "").trim();
  if (!p) {
    return 0;
  }
  try {
    const st = fs.statSync(p);
    return st.isFile() ? st.size : 0;
  } catch {
    return 0;
  }
}

/**
 * Name looks MTP-related: `mtp-*.gguf`, files under `MTP/`, or `*-mtp.gguf`.
 * This is not enough to decide sidecar vs baked-in — use {@link classifyGgufFile}.
 */
export function isMtpDraftFileName(name: string): boolean {
  const base = listingBaseName(name);
  if (!base.toLowerCase().endsWith(".gguf") || isMmprojFileName(base) || isImatrixFileName(base)) {
    return false;
  }
  return /^mtp[-_]/i.test(base) || /-mtp\.gguf$/i.test(base) || listingParentName(name).toLowerCase() === "mtp";
}

/** Sidecar from the name alone — Unsloth `mtp-*.gguf` or anything in an `MTP/` folder. */
export function isConfidentMtpSidecarPath(name: string): boolean {
  const base = listingBaseName(name);
  if (!base.toLowerCase().endsWith(".gguf") || isMmprojFileName(base) || isImatrixFileName(base)) {
    return false;
  }
  return /^mtp[-_]/i.test(base) || listingParentName(name).toLowerCase() === "mtp";
}

function hasMtpSuffix(name: string): boolean {
  return /-mtp\.gguf$/i.test(listingBaseName(name));
}

/** Stem used to pair `Foo.gguf` with `Foo-mtp.gguf`. */
export function mtpPairStem(name: string): string {
  return listingBaseName(name)
    .toLowerCase()
    .replace(/\.gguf$/i, "")
    .replace(/-mtp$/i, "");
}

export function extractQuantToken(name: string): string | undefined {
  const base = listingBaseName(name).toLowerCase();
  const m = base.match(
    /[-_.](iq\d+_[a-z0-9]+|q\d+_k(?:_[a-z]+)?|q\d+_\d|q\d+|bf16|f16|f32)(?:-mtp)?\.gguf$/i
  );
  return m?.[1]?.toLowerCase();
}

export type GgufListedFile = { path: string; size: number };

export type GgufFileRole = "language" | "mmproj" | "imatrix" | "mtp-sidecar" | "mtp-baked" | "ple" | "lora" | "dflash";

function isNearCopySize(a: number, b: number): boolean {
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  if (lo < MIN_MODEL_BYTES || hi <= 0) {
    return false;
  }
  if (lo / hi >= BAKED_IN_NEAR_COPY_RATIO) {
    return true;
  }
  return lo >= 2 * GiB && hi - lo <= BAKED_IN_MAX_EXTRA_BYTES;
}

function findMtpLanguagePair(
  mtpPath: string,
  siblings: GgufListedFile[]
): GgufListedFile | undefined {
  const stem = mtpPairStem(mtpPath);
  const self = listingBaseName(mtpPath).toLowerCase();
  return siblings.find((s) => {
    const base = listingBaseName(s.path).toLowerCase();
    if (base === self || hasMtpSuffix(s.path) || isMmprojFileName(s.path) || isImatrixFileName(s.path)) {
      return false;
    }
    return mtpPairStem(s.path) === stem;
  });
}

/**
 * Classify a GGUF in a repo or folder listing.
 *
 * ISTA-style `Foo-mtp.gguf` next to a near-copy `Foo.gguf` is a full language
 * model with the MTP head baked in — not a Gemma 4 sidecar.
 */
export function classifyGgufFile(file: GgufListedFile, siblings: GgufListedFile[] = []): GgufFileRole {
  if (isMmprojFileName(file.path)) {
    return "mmproj";
  }
  if (isImatrixFileName(file.path)) {
    return "imatrix";
  }
  if (fs.existsSync(file.path) && isPleOnlyGguf(file.path)) return "ple";
  if (fs.existsSync(file.path) && isLoraAdapterGguf(file.path)) return "lora";
  if (isDflashFileName(file.path)) return "dflash";
  if (isConfidentMtpSidecarPath(file.path)) {
    return "mtp-sidecar";
  }
  if (hasMtpSuffix(file.path)) {
    const pair = findMtpLanguagePair(file.path, siblings);
    if (pair) {
      if (isNearCopySize(file.size, pair.size)) {
        return "mtp-baked";
      }
      if (file.size > 0 && file.size < pair.size * 0.5) {
        return "mtp-sidecar";
      }
      // Tiny equal test fixtures fall through here as baked-in.
      return file.size > 0 && file.size + BAKED_IN_MAX_EXTRA_BYTES < pair.size
        ? "mtp-sidecar"
        : "mtp-baked";
    }
    if (file.size > 0 && file.size < UNPAIRED_SIDECAR_MAX_BYTES) {
      return "mtp-sidecar";
    }
    return "language";
  }
  return "language";
}

function tryFileSize(filePath: string): number {
  try {
    const st = fs.statSync(filePath);
    return st.isFile() ? st.size : 0;
  } catch {
    return 0;
  }
}

function listGgufStats(dir: string): GgufListedFile[] {
  let names: string[];
  try {
    names = fs.readdirSync(dir);
  } catch {
    return [];
  }
  const out: GgufListedFile[] = [];
  for (const name of names) {
    if (!name.toLowerCase().endsWith(".gguf")) {
      continue;
    }
    const full = path.join(dir, name);
    try {
      const st = fs.statSync(full);
      if (st.isFile()) {
        out.push({ path: full, size: st.size });
      }
    } catch {
      // skip unreadable
    }
  }
  return out;
}

function siblingsForPath(filePath: string): GgufListedFile[] {
  const trimmed = (filePath || "").trim();
  if (!trimmed) {
    return [];
  }
  return companionDirectories(trimmed).flatMap((dir) =>
    listGgufStats(dir).concat(listGgufStats(path.join(dir, "MTP")))
  );
}

/** True when this file should be passed as `--model-draft` (sidecar), not started as the main GGUF. */
export function isMtpSidecarFile(file: { path: string; size?: number }, siblings?: GgufListedFile[]): boolean {
  const p = (file.path || "").trim();
  if (!p) {
    return false;
  }
  if (isConfidentMtpSidecarPath(p)) {
    return true;
  }
  const size = file.size != null && file.size > 0 ? file.size : tryFileSize(p);
  const sibs = siblings ?? siblingsForPath(p);
  return classifyGgufFile({ path: p, size }, sibs) === "mtp-sidecar";
}

export function isMtpBakedInFile(file: { path: string; size?: number }, siblings?: GgufListedFile[]): boolean {
  const p = (file.path || "").trim();
  if (!p || isConfidentMtpSidecarPath(p)) {
    return false;
  }
  const size = file.size != null && file.size > 0 ? file.size : tryFileSize(p);
  const sibs = siblings ?? siblingsForPath(p);
  return classifyGgufFile({ path: p, size }, sibs) === "mtp-baked";
}

/** Draft path is a full-model duplicate of `mainPath` (ISTA `Foo` + `Foo-mtp`). */
export function isBakedInMtpNearCopy(mainPath: string, draftPath: string): boolean {
  const main = (mainPath || "").trim();
  const draft = (draftPath || "").trim();
  if (!main || !draft) {
    return false;
  }
  try {
    if (fs.existsSync(main) && fs.existsSync(draft) && fs.realpathSync(main) === fs.realpathSync(draft)) {
      return true;
    }
  } catch {
    if (path.resolve(main) === path.resolve(draft)) {
      return true;
    }
  }
  const mainSize = tryFileSize(main);
  const draftSize = tryFileSize(draft);
  const siblings = siblingsForPath(main).concat(siblingsForPath(draft));
  if (mainSize) {
    siblings.push({ path: main, size: mainSize });
  }
  if (draftSize) {
    siblings.push({ path: draft, size: draftSize });
  }
  return classifyGgufFile({ path: draft, size: draftSize }, siblings) === "mtp-baked";
}

/**
 * Pick the sidecar that matches this language GGUF's stem / quant, else the
 * usual Unsloth preference (`mtp-*` at repo root, then Q4).
 */
export function matchMtpDraftToLanguage(languagePath: string, draftPaths: string[]): string | undefined {
  if (!draftPaths.length) {
    return undefined;
  }
  const stem = mtpPairStem(languagePath);
  const exact = draftPaths.filter((p) => mtpPairStem(p) === stem && listingBaseName(p) !== listingBaseName(languagePath));
  if (exact.length) {
    return preferMtpDraftPath(exact);
  }
  const quant = extractQuantToken(languagePath);
  if (quant) {
    const qMatch = draftPaths.filter((p) => extractQuantToken(p) === quant);
    if (qMatch.length) {
      return preferMtpDraftPath(qMatch);
    }
  }
  return preferMtpDraftPath(draftPaths);
}

/** MTP mode that loads a separate GGUF via `--model-draft` (Gemma 4), not baked-in next-n heads. */
export function usesSidecarMtp(settings: {
  speculativeMode?: string;
  draftModelPath?: string;
}): boolean {
  const draft = (settings.draftModelPath || "").trim();
  return speculativeUsesMtp(settings.speculativeMode) && isMtpSidecarFile({ path: draft });
}

/**
 * Pick the best sidecar MTP GGUF. Prefers the repo-root `mtp-*.gguf` llama.cpp
 * `-hf` auto-discovers (Unsloth's recommended smart Q4_0), then Q4, Q8, F16.
 */
export function preferMtpDraftPath(paths: string[]): string | undefined {
  if (!paths.length) {
    return undefined;
  }
  const score = (p: string): number => {
    const base = listingBaseName(p).toLowerCase();
    const inMtpDir = listingParentName(p).toLowerCase() === "mtp";
    const rootPrefixed = /^mtp[-_]/.test(base);
    let quant = 0;
    if (base.includes("q4")) {
      quant = 1;
    } else if (base.includes("q8")) {
      quant = 2;
    } else if (base.includes("q6") || base.includes("q5")) {
      quant = 3;
    } else if (base.includes("bf16") || (/\bf16\b/.test(base) && !base.includes("bf16"))) {
      quant = 4;
    } else if (base.includes("f32")) {
      quant = 5;
    }
    const location = rootPrefixed && !inMtpDir ? 0 : inMtpDir ? 2 : 1;
    return location * 10 + quant;
  };
  return [...paths].sort((a, b) => score(a) - score(b) || a.localeCompare(b))[0];
}

/**
 * First usable sidecar MTP GGUF next to a language model, including an `MTP/`
 * subdirectory (Unsloth's extra Q4_0 / Q8_0 / BF16 drafters). Skips ISTA-style
 * full-model `Foo-mtp.gguf` near-copies.
 */
/**
 * llama.cpp cannot load Unsloth's Flash-Next `mtp-*.gguf` as `--model-draft`
 * (`output_hc_norm.weight` missing). qwen4exp MTP stays off until the main
 * GGUF reports next-n layers.
 */
export function languageRejectsSidecarMtp(modelPath: string): boolean {
  const h = (modelPath || "").toLowerCase();
  return (
    /qwen4exp/.test(h) ||
    /qwen4_exp/.test(h) ||
    /qwen4-exp/.test(h) ||
    /qwen3\.8[-_.]?flash/.test(h) ||
    /qwen-?3\.8[-_.]?flash/.test(h) ||
    /qwen38[-_.]?flash/.test(h) ||
    /flash[-_]?next/.test(h)
  );
}

export function findSiblingMtpDraft(modelPath: string): string | undefined {
  const trimmed = (modelPath || "").trim();
  if (!trimmed || languageRejectsSidecarMtp(trimmed)) {
    return undefined;
  }
  const siblings = siblingsForPath(trimmed);
  const mainSize = tryFileSize(trimmed);
  if (mainSize) {
    siblings.push({ path: trimmed, size: mainSize });
  }
  let mainKey = path.resolve(trimmed);
  try {
    if (fs.existsSync(trimmed)) {
      mainKey = fs.realpathSync(trimmed);
    }
  } catch {
    // keep resolve()
  }
  const candidates = siblings.filter((s) => {
    if (s.size < MIN_MTP_BYTES) {
      return false;
    }
    let key = path.resolve(s.path);
    try {
      if (fs.existsSync(s.path)) {
        key = fs.realpathSync(s.path);
      }
    } catch {
      // keep resolve()
    }
    return key !== mainKey && classifyGgufFile(s, siblings) === "mtp-sidecar";
  });
  return matchMtpDraftToLanguage(
    trimmed,
    candidates.map((c) => c.path)
  );
}

function usableDraftPath(modelPath: string, draftPath: string): boolean {
  if (!draftPath || !fs.existsSync(draftPath)) {
    return false;
  }
  return !isBakedInMtpNearCopy(modelPath, draftPath);
}

/**
 * Sidecar MTP drafter to load with this language GGUF.
 * Switching models attaches a sibling `mtp-*.gguf` when one exists. Reloading
 * the same model keeps a manual pick (including a DFlash draft). A leftover
 * baked-in `*-mtp.gguf` near-copy is cleared so it is not passed as `--model-draft`.
 */
export function resolveMtpDraftPath(
  modelPath: string,
  current: string | undefined,
  pathChanged: boolean,
  speculativeMode?: string,
  /** `dflashTargets(caps)`, so a draft validated against the metadata name is kept. */
  dflashTargetName?: string | readonly string[],
  /** What the draft's header says about this model; undefined when it names no target. */
  headerFits?: (draft: string) => boolean | undefined
): string {
  const existing = (current || "").trim();
  const sibling = findSiblingMtpDraft(modelPath);

  if (!pathChanged) {
    if (usableDraftPath(modelPath, existing)) {
      return existing;
    }
    if (existing && (isMtpDraftFileName(existing) || isBakedInMtpNearCopy(modelPath, existing))) {
      return sibling || "";
    }
    return existing || "";
  }

  if (sibling) {
    return sibling;
  }
  if (speculativeUsesDflash(speculativeMode) && usableDraftPath(modelPath, existing) && !isMtpSidecarFile({ path: existing })) {
    const target = dflashTargetName ?? dflashModelName(modelPath);
    const identified = (typeof target === "string" ? [target] : target).some(t => /\d/.test(t));
    const fits = identified ? headerFits?.(existing) ?? (!isDflashFileName(existing) || matchesDflashName(target, existing)) : true;
    if (!fits) return "";
    return existing;
  }
  return "";
}

const SKIP_DIR_NAMES = new Set([
  ".git",
  "node_modules",
  "__pycache__",
  "blobs", // HF content-addressed store; named .gguf live under snapshots/
]);

/** Folders that hold whole disks, users or temporary files: never searched from a model inside them. */
function isSharedRoot(dir: string): boolean {
  return dir === path.dirname(dir) || [os.homedir(), path.dirname(os.homedir()), os.tmpdir(),
    "/mnt", "/media", "/run/media", "/Volumes"].includes(dir) || path.dirname(dir) === "/media" || path.dirname(dir) === "/run/media";
}

const NEARBY_DIR_LIMIT = 300;

/** GGUF files around a model, nearest first: its folder, then the folders beside it, up to two levels up. */
function nearbyGgufs(modelPath: string): string[] {
  const here = path.dirname(modelPath);
  const starts = [here];
  while (starts.length < 3 && !isSharedRoot(starts.at(-1)!) && !isSharedRoot(path.dirname(starts.at(-1)!))) {
    starts.push(path.dirname(starts.at(-1)!));
  }
  const seen = new Set<string>();
  const files: string[] = [];
  starts.forEach((start, level) => {
    // From the model's own folder, look one level down. From further up, reach the same depth as the model.
    let layer = [start];
    for (let depth = 0; depth <= Math.max(1, level) && layer.length; depth++) {
      const next: string[] = [];
      for (const dir of layer) {
        let entries: fs.Dirent[];
        if (!seen.has(dir) && seen.size >= NEARBY_DIR_LIMIT) return;
        try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { continue; }
        const known = seen.has(dir);
        seen.add(dir);
        for (const entry of entries) {
          const full = path.join(dir, entry.name);
          if (entry.isDirectory()) {
            if (!entry.name.startsWith(".") && !SKIP_DIR_NAMES.has(entry.name)) next.push(full);
          } else if (!known && /\.gguf$/i.test(entry.name)) files.push(full);
        }
      }
      layer = next;
    }
  });
  return files;
}

/**
 * A separately trained MTP drafter such as `gemma4-assistant`. Other `mtp-*.gguf`
 * files hold the model's own next-n head and carry the model's architecture.
 */
export function isAssistantMtpDraft(file: string | undefined): boolean {
  const p = (file || "").trim();
  if (!p) return false;
  let architecture: string | undefined;
  try {
    architecture = readModelCapabilities(p).architecture;
  } catch { /* Not readable (yet): go by the name. */ }
  return architecture ? isMtpDraftArchitecture(architecture) : isMtpSidecarFile({ path: p }) && /gemma/i.test(listingBaseName(p));
}

/** Cheap check before reading a header: the file or its folder says it is a draft. */
function mayBeDflashDraft(file: string): boolean {
  const base = listingBaseName(file);
  if (isMmprojFileName(base) || isImatrixFileName(base) || isConfidentMtpSidecarPath(file)) return false;
  const shard = SHARD_NAME_RE.exec(base);
  if (shard && Number(shard[2]) !== 1) return false;
  return isDflashFileName(file) || /(?:^|[-_. ])(?:draft|drafter|assistant)(?=$|[-_. ])/i.test(base) ||
    file.split(/[\\/]/).slice(-4, -1).some((dir) => /(?:^|[-_. ])(?:dflash(?:[-_]?2)?|drafts?)(?=$|[-_. ])/i.test(dir));
}

/** Files that may be DFlash drafts: around the model first, then in the library. Links to one file count once. */
export function listDflashDraftFiles(modelPath: string, library: readonly string[]): string[] {
  const seen = new Set([canonicalModelPath(modelPath)]);
  return [...nearbyGgufs(modelPath), ...library].filter((file) => {
    if (!mayBeDflashDraft(file)) return false;
    const key = canonicalModelPath(file);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function expand(p: string): string {
  let out = p.trim();
  // Expand %VAR% (Windows) and $VAR / ${VAR} lightly for custom dirs.
  out = out.replace(/%([^%]+)%/g, (_, name: string) => process.env[name] || process.env[name.toUpperCase()] || "");
  if (out.startsWith("~/") || out.startsWith("~\\") || out === "~") {
    out = path.join(os.homedir(), out.slice(2));
  }
  return out;
}

function readLmStudioDownloadsFolder(): string | undefined {
  const candidates = [
    path.join(os.homedir(), ".lmstudio", "settings.json"),
    ...(process.env.APPDATA
      ? [path.join(process.env.APPDATA, "LM Studio", "settings.json")]
      : []),
  ];
  for (const settingsPath of candidates) {
    try {
      const raw = JSON.parse(fs.readFileSync(settingsPath, "utf8")) as {
        downloadsFolder?: string;
      };
      const folder = (raw.downloadsFolder || "").trim();
      if (folder) {
        return expand(folder);
      }
    } catch {
      // try next
    }
  }
  return undefined;
}

function hfHubCacheDirs(): string[] {
  const dirs: string[] = [];
  const hub = (process.env.HF_HUB_CACHE || "").trim();
  if (hub) {
    dirs.push(expand(hub));
  }
  const hfHome = (process.env.HF_HOME || "").trim();
  if (hfHome) {
    dirs.push(path.join(expand(hfHome), "hub"));
  }
  const xdg = (process.env.XDG_CACHE_HOME || "").trim();
  const cacheRoot = xdg ? expand(xdg) : path.join(os.homedir(), ".cache");
  dirs.push(path.join(cacheRoot, "huggingface", "hub"));
  dirs.push(path.join(os.homedir(), ".cache", "huggingface", "hub"));
  if (process.env.LOCALAPPDATA) {
    dirs.push(path.join(process.env.LOCALAPPDATA, "huggingface", "hub"));
  }
  return dirs;
}

function strataModelDirs(): string[] {
  const home = os.homedir();
  const dataHome = (process.env.XDG_DATA_HOME || "").trim();
  const settingsFile = path.join(dataHome ? expand(dataHome) : path.join(home, ".local", "share"), "strata", "app-settings.json");
  const dataDirs: string[] = [];
  try {
    const settings = JSON.parse(fs.readFileSync(settingsFile, "utf8")) as { data_dir?: unknown };
    if (typeof settings.data_dir === "string" && settings.data_dir.trim()) {
      const dir = expand(settings.data_dir);
      if (path.isAbsolute(dir)) dataDirs.push(dir);
    }
  } catch {
    // Strata need not be installed or have saved settings yet.
  }
  dataDirs.push(path.join(home, "Documents", "Strata"));
  // Desktop uses Models; older launcher configurations also use models.
  return dataDirs.flatMap(dir => [path.join(dir, "Models"), path.join(dir, "models")]);
}

/** Default / well-known GGUF roots used by common local-LLM tools. */
export function discoverModelRoots(config: ConfigAccessor): ScanRoot[] {
  const home = os.homedir();
  const localApp = process.env.LOCALAPPDATA || "";
  const appData = process.env.APPDATA || "";
  const roots: ScanRoot[] = [{ dir: getModelsDir(config), source: "Llama AIO" }];

  const lmCustom = readLmStudioDownloadsFolder();
  if (lmCustom) {
    roots.push({ dir: lmCustom, source: "LM Studio" });
  }
  roots.push(
    { dir: path.join(home, ".lmstudio", "models"), source: "LM Studio" },
    { dir: path.join(home, ".cache", "lm-studio", "models"), source: "LM Studio" }
  );
  if (localApp) {
    roots.push({ dir: path.join(localApp, "LM Studio", "models"), source: "LM Studio" });
  }

  roots.push(
    { dir: path.join(home, ".unsloth", "studio", "cache", "huggingface", "hub"), source: "Unsloth Studio" },
    { dir: path.join(home, ".unsloth", "studio", "models"), source: "Unsloth Studio" },
    { dir: path.join(home, ".local", "share", "unsloth"), source: "Unsloth Studio" },
    // Avoid scanning entire ~/.unsloth (contains llama.cpp vocab stubs).
    { dir: path.join(home, ".unsloth", "models"), source: "Unsloth" }
  );

  for (const dir of hfHubCacheDirs()) {
    roots.push({ dir, source: "Hugging Face cache", maxDepth: 6 });
  }
  for (const dir of strataModelDirs()) {
    roots.push({ dir, source: "Strata" });
  }

  // Other common tools (Linux + Windows locations)
  roots.push(
    { dir: path.join(home, ".cache", "gpt4all", "models"), source: "GPT4All" },
    { dir: path.join(home, "Documents", "GPT4All", "Models"), source: "GPT4All" },
    { dir: path.join(home, ".local", "share", "Jan", "data", "models"), source: "Jan" },
    { dir: path.join(home, "jan", "models"), source: "Jan" },
    { dir: path.join(home, "text-generation-webui", "models"), source: "text-generation-webui" },
    { dir: path.join(home, "oobabooga", "text-generation-webui", "models"), source: "text-generation-webui" },
    { dir: path.join(home, ".cache", "llama.cpp"), source: "llama.cpp", maxDepth: 4 },
    { dir: path.join(home, ".ollama", "models", "manifests"), source: "Ollama", maxDepth: 2 } // rarely has .gguf
  );
  if (localApp) {
    roots.push(
      { dir: path.join(localApp, "nomic.ai", "GPT4All"), source: "GPT4All" },
      { dir: path.join(localApp, "jan", "data", "models"), source: "Jan" },
      { dir: path.join(localApp, "llama.cpp"), source: "llama.cpp", maxDepth: 4 }
    );
  }
  if (appData) {
    roots.push(
      { dir: path.join(appData, "jan", "data", "models"), source: "Jan" },
      { dir: path.join(appData, "GPT4All", "Models"), source: "GPT4All" }
    );
  }

  const extra = config.get<string[]>("extraModelDirs") || [];
  for (const d of extra) {
    const trimmed = (d || "").trim();
    if (trimmed) {
      roots.push({ dir: expand(trimmed), source: "Custom" });
    }
  }

  // Deduplicate by resolved path; first source wins.
  const seen = new Set<string>();
  const unique: ScanRoot[] = [];
  for (const r of roots) {
    let key: string;
    try {
      key = fs.existsSync(r.dir) ? fs.realpathSync(r.dir) : path.resolve(r.dir);
    } catch {
      key = path.resolve(r.dir);
    }
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    unique.push(r);
  }
  return unique;
}

function shouldSkipLanguageFile(name: string, size: number, siblings: GgufListedFile[] = []): boolean {
  if (!name.toLowerCase().endsWith(".gguf")) {
    return true;
  }
  if (SKIP_NAME_RE.test(listingBaseName(name)) || isMmprojFileName(name) || isImatrixFileName(name)) {
    return true;
  }
  const role = classifyGgufFile({ path: name, size }, siblings);
  if (role === "lora" || role === "mtp-sidecar" || (role === "ple" && !SHARD_NAME_RE.test(listingBaseName(name)))) {
    return true;
  }
  if (size < MIN_MODEL_BYTES) {
    // Some split models keep only metadata/small tensors in the first shard.
    // Judge the complete group so the launch path still points at shard 1.
    const group = localShardGroupKey(name);
    if (!group || siblings.filter(file => localShardGroupKey(file.path) === group)
      .reduce((sum, file) => sum + file.size, 0) < MIN_MODEL_BYTES) return true;
  }
  if (name.endsWith(".partial") || name.endsWith(".incomplete") || name.endsWith(".tmp")) {
    return true;
  }
  return false;
}

function shouldSkipMmprojFile(name: string, size: number, siblings: GgufListedFile[] = []): boolean {
  if (!name.toLowerCase().endsWith(".gguf") || !isMmprojFileName(name)) {
    return true;
  }
  if (!isUsableProjectorPart(name, lowerNames(siblings.map((f) => f.path)))) {
    return true;
  }
  if (size < MIN_MMPROJ_BYTES) {
    return true;
  }
  if (name.endsWith(".partial") || name.endsWith(".incomplete") || name.endsWith(".tmp")) {
    return true;
  }
  return false;
}

function shouldSkipMtpDraftFile(name: string, size: number, siblings: GgufListedFile[] = []): boolean {
  if (!name.toLowerCase().endsWith(".gguf")) {
    return true;
  }
  if (classifyGgufFile({ path: name, size }, siblings) !== "mtp-sidecar") {
    return true;
  }
  if (size < MIN_MTP_BYTES) {
    return true;
  }
  if (name.endsWith(".partial") || name.endsWith(".incomplete") || name.endsWith(".tmp")) {
    return true;
  }
  return false;
}

function walkGgufs(
  root: ScanRoot,
  out: Map<string, LocalModelEntry>,
  skip: (name: string, size: number, siblings: GgufListedFile[]) => boolean
): void {
  if (!fs.existsSync(root.dir)) {
    return;
  }
  const maxDepth = root.maxDepth ?? 8;
  const stack: Array<{ dir: string; depth: number }> = [{ dir: root.dir, depth: 0 }];

  while (stack.length) {
    const { dir, depth } = stack.pop()!;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    const siblingStats: GgufListedFile[] = [];
    for (const ent of entries) {
      if (!ent.isFile() && !ent.isSymbolicLink()) {
        continue;
      }
      if (!ent.name.toLowerCase().endsWith(".gguf")) {
        continue;
      }
      try {
        const st = fs.statSync(path.join(dir, ent.name));
        if (st.isFile()) {
          siblingStats.push({ path: path.join(dir, ent.name), size: st.size });
        }
      } catch {
        // skip unreadable
      }
    }
    for (const ent of entries) {
      if (ent.name.startsWith(".") && ent.name !== ".cache") {
        // skip hidden except we already handle .cache dirs as roots
        if (ent.isDirectory()) {
          continue;
        }
      }
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        if (SKIP_DIR_NAMES.has(ent.name)) {
          continue;
        }
        if (depth + 1 <= maxDepth) {
          stack.push({ dir: full, depth: depth + 1 });
        }
        continue;
      }
      if (!ent.isFile() && !ent.isSymbolicLink()) {
        continue;
      }
      try {
        const st = fs.statSync(full);
        if (!st.isFile() || skip(full, st.size, siblingStats)) {
          continue;
        }
        // Dedupe by real path (HF snapshots often symlink into blobs/) but keep the
        // user-facing .gguf path for loading / display.
        let dedupeKey = full;
        try {
          dedupeKey = fs.realpathSync(full);
        } catch {
          // keep full
        }
        if (out.has(dedupeKey)) {
          continue;
        }
        out.set(dedupeKey, {
          path: full,
          source: root.source,
          sizeBytes: st.size,
        });
      } catch {
        // ignore unreadable
      }
    }
  }
}

const SHARD_NAME_RE = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i;

/** Stem and declared part count of a split GGUF name, or undefined. */
function parseShardName(name: string): { stem: string; total: number } | undefined {
  const m = SHARD_NAME_RE.exec(listingBaseName(name));
  if (!m) {
    return undefined;
  }
  const total = Number(m[3]);
  if (!Number.isFinite(total) || total < 1 || total > 999) {
    return undefined;
  }
  return { stem: m[1]!.toLowerCase(), total };
}

/**
 * Group key for a split GGUF on disk (`Foo-00002-of-00005.gguf` → dirname +
 * stem + declared total). The total is part of the identity: a two-part and a
 * three-part copy with the same stem are different models, not one five-part
 * set. Same idea as Hugging Face `splitGgufGroupKey`, but for OS paths.
 */
export function localShardGroupKey(filePath: string): string | undefined {
  const parsed = parseShardName(filePath);
  if (!parsed) {
    return undefined;
  }
  return path.join(path.dirname(filePath), `${parsed.stem}-of-${String(parsed.total).padStart(5, "0")}`);
}

/** Drop `-00001-of-00005` so a split set shows as one model name. */
export function displayGgufTitle(filePath: string): string {
  const base = listingBaseName(filePath);
  const m = SHARD_NAME_RE.exec(base);
  const stem = m?.[1] || base.replace(/\.gguf$/i, "");
  return stem;
}

/** GGUF `general.name` values that are content hashes, not titles. */
const HASH_LIKE_MODEL_NAME = /^[0-9a-f]{12,}$/i;

export function isHashLikeModelName(name: string | undefined): boolean {
  return HASH_LIKE_MODEL_NAME.test((name || "").trim());
}

/**
 * Sidebar / toast title. Prefer `general.name`, but a hash-like value
 * ("Dec5630A5621B75…") falls back to the file name.
 */
export function displayModelTitle(name: string | undefined, filePath?: string): string {
  const trimmed = (name || "").trim();
  const fromFile = filePath ? displayGgufTitle(filePath) : "";
  if (!trimmed || isHashLikeModelName(trimmed)) {
    return fromFile || trimmed;
  }
  return trimmed;
}

const QUANT_TOKEN = /^(I?Q\d(?:_[A-Z0-9]+)*|F16|BF16|F32|MXFP4(?:_MOE)?|TQ\d_\d)$/i;
const SIZE_TOKEN = /^\d+(?:\.\d+)?[BM](?:-?A\d+(?:\.\d+)?B)?$/i;

/**
 * "family size · quant" for the sidebar header, e.g.
 * `Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf` → "Swift 1.5 Qwen3.8 27B · IQ3_XXS".
 * Keeps `general.name` when it already carries a parameter count; otherwise
 * the file name is usually the more informative of the two.
 */
export function friendlyModelTitle(name: string | undefined, filePath?: string): string {
  const fallback = displayModelTitle(name, filePath);
  const stem = filePath ? displayGgufTitle(filePath) : "";
  // Split on "-" only so quant tokens like IQ3_XXS stay whole.
  const parts = stem.split(/-/).filter(Boolean);
  let quant = parts.find((p) => QUANT_TOKEN.test(p)) || "";
  if (!quant) {
    const m = /(?:^|[-_.])(I?Q\d(?:_[A-Z0-9]+)+|MXFP4|BF16|F16)(?=$|[-_.])/i.exec(stem);
    quant = m?.[1] || "";
  }
  const trimmedName = (name || "").trim();
  const nameHasSize = /\b\d+(?:\.\d+)?\s?[BM]\b/i.test(trimmedName);
  if (trimmedName && !isHashLikeModelName(trimmedName) && nameHasSize) {
    return quant && !trimmedName.toLowerCase().includes(quant.toLowerCase())
      ? `${trimmedName} · ${quant.toUpperCase()}`
      : trimmedName;
  }
  const sizeIdx = parts.findIndex((p) => SIZE_TOKEN.test(p));
  if (sizeIdx <= 0) {
    return fallback;
  }
  // "30B-A3B" arrives as two dash parts.
  let size = parts[sizeIdx]!;
  if (/^A\d+(?:\.\d+)?B$/i.test(parts[sizeIdx + 1] || "")) {
    size = `${size}-${parts[sizeIdx + 1]}`;
  }
  const family = parts.slice(0, sizeIdx).join(" ");
  return quant ? `${family} ${size} · ${quant.toUpperCase()}` : `${family} ${size}`;
}

/**
 * One library row per split GGUF. Points at the first shard; `sizeBytes` is the
 * sum of every part we found (B-38).
 */
export function collapseLocalModelEntries(entries: LocalModelEntry[]): LocalModelEntry[] {
  const groups = new Map<string, LocalModelEntry[]>();
  const singles: LocalModelEntry[] = [];
  for (const e of entries) {
    const stem = localShardGroupKey(e.path);
    if (!stem) {
      singles.push(e);
      continue;
    }
    const key = `${e.source}\0${stem}`;
    const group = groups.get(key) || [];
    group.push(e);
    groups.set(key, group);
  }
  const collapsed = [...groups.values()].filter(group => group.some(e => !isPleOnlyGguf(e.path) && !isLoraAdapterGguf(e.path))).map((group) => {
    const sorted = [...group].sort((a, b) => listingBaseName(a.path).localeCompare(listingBaseName(b.path)));
    const first = sorted[0]!;
    return {
      ...first,
      sizeBytes: group.reduce((sum, part) => sum + (part.sizeBytes || 0), 0),
      shardCount: group.length,
    };
  });
  return [...singles, ...collapsed];
}

/**
 * Library scans walk ~25 candidate roots (LM Studio, HF cache, Jan, …) and
 * stat every GGUF. The sidebar asks for the list on every refresh, so hold the
 * result briefly; anything that adds or removes a model calls
 * {@link invalidateModelLibraryCache}.
 */
export const MODEL_LIBRARY_CACHE_TTL_MS = 10_000;
type LibraryScanKind = "language" | "mmproj" | "mtp-draft" | "lora" | "ple";
const libraryCache = new Map<string, { at: number; entries: LocalModelEntry[] }>();

/** Drop cached library scans (after downloads, imports, deletions, or a manual refresh). */
export function invalidateModelLibraryCache(): void {
  libraryCache.clear();
  libraryGroupsCache.clear();
}

function libraryCacheKey(kind: LibraryScanKind, config: ConfigAccessor): string {
  const extra = (config.get<string[]>("extraModelDirs") || []).map((d) => (d || "").trim());
  return [kind, getModelsDir(config), ...extra].join("\u0000");
}

function cachedScan(
  kind: LibraryScanKind,
  config: ConfigAccessor,
  scan: () => LocalModelEntry[]
): LocalModelEntry[] {
  const key = libraryCacheKey(kind, config);
  const now = Date.now();
  const hit = libraryCache.get(key);
  if (hit && now - hit.at < MODEL_LIBRARY_CACHE_TTL_MS) {
    return hit.entries.map((e) => ({ ...e }));
  }
  const entries = scan();
  libraryCache.set(key, { at: now, entries });
  return entries.map((e) => ({ ...e }));
}

/** Scan Llama AIO library + common third-party download folders for GGUF models. */
export function listLocalModelEntries(config: ConfigAccessor): LocalModelEntry[] {
  return cachedScan("language", config, () => scanLocalModelEntries(config));
}

function scanLocalModelEntries(config: ConfigAccessor): LocalModelEntry[] {
  const map = new Map<string, LocalModelEntry>();
  for (const root of discoverModelRoots(config)) {
    walkGgufs(root, map, shouldSkipLanguageFile);
  }
  return collapseLocalModelEntries([...map.values()]).sort((a, b) => {
    if (a.source !== b.source) {
      // Llama AIO first, then alpha by source, then name
      if (a.source === "Llama AIO") {
        return -1;
      }
      if (b.source === "Llama AIO") {
        return 1;
      }
      return a.source.localeCompare(b.source) || path.basename(a.path).localeCompare(path.basename(b.path));
    }
    return path.basename(a.path).localeCompare(path.basename(b.path));
  });
}

/** Source label for models opened from outside the scanned folders. */
export const OPENED_MODEL_SOURCE = "Opened";

/**
 * Add recently opened GGUFs that the folder scan does not cover, so a model
 * picked with "Open GGUF…" stays one click away. Missing files, companions and
 * paths already scanned (also via symlinks) are skipped. These entries are
 * never owned: ownership is decided by the models folder alone.
 */
export function withRecentExternalModels(
  entries: LocalModelEntry[],
  recentPaths: readonly string[]
): LocalModelEntry[] {
  const seen = new Set(entries.map((e) => canonicalModelPath(e.path)));
  const extra: LocalModelEntry[] = [];
  for (const raw of recentPaths) {
    const file = (raw || "").trim();
    if (!file) continue;
    const key = canonicalModelPath(file);
    if (!key || seen.has(key)) continue;
    seen.add(key);
    let size = 0;
    try {
      const st = fs.statSync(file);
      if (!st.isFile()) continue;
      size = st.size;
    } catch {
      continue;
    }
    if (shouldSkipLanguageFile(file, size)) continue;
    extra.push({ path: file, source: OPENED_MODEL_SOURCE, sizeBytes: size });
  }
  return extra.length ? [...entries, ...collapseLocalModelEntries(extra)] : entries;
}

/** Same roots as listLocalModelEntries, but only vision projector GGUFs. */
export function listMmprojEntries(config: ConfigAccessor): LocalModelEntry[] {
  return cachedScan("mmproj", config, () => {
    const map = new Map<string, LocalModelEntry>();
    for (const root of discoverModelRoots(config)) {
      walkGgufs(root, map, shouldSkipMmprojFile);
    }
    return [...map.values()].sort((a, b) => path.basename(a.path).localeCompare(path.basename(b.path)));
  });
}

/** Same roots as listLocalModelEntries, but only sidecar MTP draft GGUFs. */
export function listMtpDraftEntries(config: ConfigAccessor): LocalModelEntry[] {
  return cachedScan("mtp-draft", config, () => {
    const map = new Map<string, LocalModelEntry>();
    for (const root of discoverModelRoots(config)) {
      walkGgufs(root, map, shouldSkipMtpDraftFile);
    }
    return [...map.values()].sort((a, b) => path.basename(a.path).localeCompare(path.basename(b.path)));
  });
}

/**
 * GGUFs of one attachment role in the library folders, plus the folder of
 * `nearPath` (a model opened from outside the library keeps its companions
 * beside it). Shards of a split model are left out: they belong to the model.
 */
function listAttachmentEntries(
  kind: "lora" | "ple",
  config: ConfigAccessor,
  nearPath: string | undefined,
  isRole: (filePath: string) => boolean
): LocalModelEntry[] {
  const skip = (name: string) => !name.toLowerCase().endsWith(".gguf") ||
    SHARD_NAME_RE.test(listingBaseName(name)) || !isRole(name);
  const byName = (a: LocalModelEntry, b: LocalModelEntry) => path.basename(a.path).localeCompare(path.basename(b.path));
  const entries = cachedScan(kind, config, () => {
    const map = new Map<string, LocalModelEntry>();
    for (const root of discoverModelRoots(config)) walkGgufs(root, map, skip);
    return [...map.values()];
  });
  if (!nearPath) return entries.sort(byName);
  const map = new Map<string, LocalModelEntry>();
  for (const e of entries) map.set(canonicalModelPath(e.path), e);
  const near = new Map<string, LocalModelEntry>();
  walkGgufs({ dir: path.dirname(nearPath), source: "Next to the model", maxDepth: 0 }, near, skip);
  for (const e of near.values()) {
    const key = canonicalModelPath(e.path);
    if (!map.has(key)) map.set(key, e);
  }
  return [...map.values()].sort(byName);
}

/** LoRA adapter GGUFs in the library folders and next to `nearPath`. */
export function listLoraAdapterEntries(config: ConfigAccessor, nearPath?: string): LocalModelEntry[] {
  return listAttachmentEntries("lora", config, nearPath, isLoraAdapterGguf);
}

/** PLE-only GGUFs in the library folders and next to `nearPath`. */
export function listPleTableEntries(config: ConfigAccessor, nearPath?: string): LocalModelEntry[] {
  return listAttachmentEntries("ple", config, nearPath, isPleOnlyGguf);
}

/**
 * For each source that currently has GGUFs, pick a folder to open in the OS
 * file manager (first existing scan root for that source).
 */
export function listActiveModelSourceDirs(
  config: ConfigAccessor,
  entries = listLocalModelEntries(config)
): Array<{ source: string; dir: string }> {
  const sources = [...new Set(entries.map((e) => e.source))];
  const roots = discoverModelRoots(config);
  const out: Array<{ source: string; dir: string }> = [];
  for (const source of sources) {
    const root = roots.find((r) => r.source === source && fs.existsSync(r.dir));
    if (root) {
      out.push({ source, dir: root.dir });
      continue;
    }
    // Fallback: parent of first model file for that source.
    const sample = entries.find((e) => e.source === source);
    if (sample) {
      out.push({ source, dir: path.dirname(sample.path) });
    }
  }
  return out;
}

export interface LibraryCompanion {
  path: string;
  name: string;
  role: "mmproj" | "mtp";
  sizeBytes: number;
  /** Other quants in this folder still use the file. */
  shared: boolean;
}

export interface LibraryQuant {
  path: string;
  label: string;
  sizeBytes: number;
  shardCount: number;
  shardPaths: string[];
  source: string;
  owned: boolean;
}

export interface LibraryGroup {
  id: string;
  title: string;
  source: string;
  owned: boolean;
  /** Repo id or parent folder, for the line under the title. */
  detail: string;
  quants: LibraryQuant[];
  companions: LibraryCompanion[];
}

export interface PartialDownload {
  path: string;
  sizeBytes: number;
}

/** Canonical path for hide-list membership. Missing files keep their resolved path. */
export function canonicalModelPath(filePath: string): string {
  const trimmed = (filePath || "").trim();
  if (!trimmed) {
    return "";
  }
  try {
    return fs.realpathSync(trimmed);
  } catch {
    return path.resolve(trimmed);
  }
}

/**
 * True when `filePath` stays inside `modelsDir` after resolving symlinks.
 * A link from the downloads folder into the Hugging Face blob store is not owned.
 */
export function isOwnedModelPath(filePath: string, modelsDir: string): boolean {
  const root = (modelsDir || "").trim();
  const file = (filePath || "").trim();
  if (!root || !file) {
    return false;
  }
  const rootReal = canonicalModelPath(root);
  const fileReal = canonicalModelPath(file);
  const rel = path.relative(rootReal, fileReal);
  if (!rel || rel === ".") {
    return false;
  }
  return rel !== ".." && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel);
}

export function hiddenModelPaths(config: ConfigAccessor): string[] {
  const raw = config.get<string[]>("hiddenModels") || [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const entry of raw) {
    if (typeof entry !== "string" || !entry.trim()) {
      continue;
    }
    const canon = canonicalModelPath(entry);
    if (!canon || seen.has(canon)) {
      continue;
    }
    seen.add(canon);
    out.push(canon);
  }
  return out;
}

export function withoutHiddenModels(
  entries: LocalModelEntry[],
  hidden: readonly string[]
): LocalModelEntry[] {
  if (!hidden.length) {
    return entries;
  }
  const skip = new Set(hidden.map((p) => canonicalModelPath(p)));
  return entries.filter((entry) => !skip.has(canonicalModelPath(entry.path)));
}

/** Every shard file for a split GGUF, or just `filePath` when it is not split. */
export function listShardPaths(filePath: string): string[] {
  const wanted = parseShardName(filePath);
  if (!wanted) {
    return [filePath];
  }
  const dir = path.dirname(filePath);
  let names: string[];
  try {
    names = fs.readdirSync(dir);
  } catch {
    return [filePath];
  }
  // Match the declared total too: `X-00001-of-00002` and `X-00001-of-00003`
  // are two different copies, and deleting one must not take the other.
  const shards = names
    .filter((name) => {
      const parsed = parseShardName(name);
      return !!parsed && parsed.stem === wanted.stem && parsed.total === wanted.total;
    })
    .sort()
    .map((name) => path.join(dir, name));
  return shards.length ? shards : [filePath];
}

function familyStem(filePath: string): string {
  let stem = displayGgufTitle(filePath);
  const quant = extractQuantToken(filePath);
  if (quant) {
    stem = stem.replace(new RegExp(`[-_.]${quant.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`, "i"), "");
  }
  return stem.toLowerCase();
}

function groupTitle(filePath: string): string {
  const friendly = friendlyModelTitle(undefined, filePath);
  const split = friendly.split(" · ");
  if (split.length > 1) {
    return split.slice(0, -1).join(" · ");
  }
  return friendly;
}

function quantLabel(filePath: string): string {
  return extractQuantToken(filePath)?.toUpperCase() || displayGgufTitle(filePath);
}

function fileBytes(filePath: string): number {
  try {
    const st = fs.statSync(filePath);
    return st.isFile() ? st.size : 0;
  } catch {
    return 0;
  }
}

type GroupInventory = Map<string, GgufListedFile[]>;
type CanonicalPath = (file: string) => string;

function groupDirectories(entries: LocalModelEntry[]): string[] {
  const dirs = new Set<string>();
  for (const entry of entries) {
    for (const dir of companionDirectories(entry.path)) {
      dirs.add(dir);
      dirs.add(path.join(dir, "MTP"));
    }
  }
  return [...dirs];
}

/**
 * Group language GGUFs by download repo (an `org__repo` folder) or, otherwise,
 * by parent directory plus the filename with the quant token removed.
 * Scan each directory and canonicalize each path only once per grouping.
 */
export function buildLibraryGroups(entries: LocalModelEntry[], modelsDir: string): LibraryGroup[] {
  const inventory: GroupInventory = new Map(groupDirectories(entries).map((dir) => [dir, listGgufStats(dir)]));
  const canonical = new Map<string, string>();
  return buildLibraryGroupsFromInventory(entries, modelsDir, inventory, (file) => {
    if (!canonical.has(file)) canonical.set(file, canonicalModelPath(file));
    return canonical.get(file)!;
  });
}

const libraryGroupsCache = new Map<string, { at: number; groups: Promise<LibraryGroup[]> }>();

/** Cached grouping for UI payloads; cold filesystem work yields to the host event loop. */
export async function buildLibraryGroupsAsync(entries: LocalModelEntry[], modelsDir: string): Promise<LibraryGroup[]> {
  const key = JSON.stringify([modelsDir, entries]);
  const hit = libraryGroupsCache.get(key);
  if (hit && Date.now() - hit.at < MODEL_LIBRARY_CACHE_TTL_MS) {
    return structuredClone(await hit.groups);
  }
  const groups = loadLibraryGroups(entries, modelsDir);
  libraryGroupsCache.delete(key);
  // Bound retained snapshots when libraries or hide lists change repeatedly.
  if (libraryGroupsCache.size >= 4) libraryGroupsCache.delete(libraryGroupsCache.keys().next().value!);
  libraryGroupsCache.set(key, { at: Date.now(), groups });
  try {
    return structuredClone(await groups);
  } catch (err) {
    if (libraryGroupsCache.get(key)?.groups === groups) libraryGroupsCache.delete(key);
    throw err;
  }
}

async function loadLibraryGroups(entries: LocalModelEntry[], modelsDir: string): Promise<LibraryGroup[]> {
  const inventory: GroupInventory = new Map();
  await Promise.all(groupDirectories(entries).map(async (dir) => {
    let names: string[];
    try { names = await fs.promises.readdir(dir); } catch { names = []; }
    const files = await Promise.all(names.filter((name) => name.toLowerCase().endsWith(".gguf")).map(async (name) => {
      const file = path.join(dir, name);
      try {
        const stat = await fs.promises.stat(file);
        return stat.isFile() ? { path: file, size: stat.size } : undefined;
      } catch { return undefined; }
    }));
    inventory.set(dir, files.filter((file): file is GgufListedFile => !!file));
  }));
  const paths = new Set([modelsDir, ...entries.map((e) => e.path), ...[...inventory.values()].flat().map((f) => f.path)]);
  const canonical = new Map<string, string>();
  await Promise.all([...paths].map(async (file) => {
    try { canonical.set(file, file ? await fs.promises.realpath(file) : ""); }
    catch { canonical.set(file, path.resolve(file)); }
  }));
  return buildLibraryGroupsFromInventory(entries, modelsDir, inventory, (file) => canonical.get(file) ?? path.resolve(file));
}

function buildLibraryGroupsFromInventory(
  entries: LocalModelEntry[], modelsDir: string, inventory: GroupInventory, canonical: CanonicalPath
): LibraryGroup[] {
  const root = modelsDir.trim() ? canonical(modelsDir) : "";
  const owned = (file: string): boolean => {
    if (!root) return false;
    const rel = path.relative(root, canonical(file));
    return !!rel && rel !== ".." && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel);
  };
  // Companion inventory and shard indexing are shared across each directory;
  // projector selection remains model-specific when groups share a folder.
  const directories = new Map<string, { mmprojs: Array<{ dir: string; files: GgufListedFile[] }>; mtp: GgufListedFile[]; shards: Map<string, string[]> }>();
  const directory = (dir: string) => {
    let indexed = directories.get(dir);
    if (indexed) return indexed;
    const here = inventory.get(dir) || [];
    const parents = companionDirectories(path.join(dir, "model.gguf"));
    const siblings = parents.flatMap((parent) =>
      (inventory.get(parent) || []).concat(inventory.get(path.join(parent, "MTP")) || [])
    );
    const mmprojs = parents.map((parent) => {
      const files = inventory.get(parent) || [];
      const present = lowerNames(files.map((f) => f.path));
      return { dir: parent, files: files.filter((f) =>
        f.size >= MIN_MMPROJ_BYTES && isMmprojFileName(f.path) && isUsableProjectorPart(f.path, present)) };
    });
    const mtp = siblings.filter((f) => f.size >= MIN_MTP_BYTES && classifyGgufFile(f, siblings) === "mtp-sidecar");
    const shards = new Map<string, string[]>();
    for (const file of here) {
      const key = localShardGroupKey(file.path);
      if (key) {
        const group = shards.get(key) || [];
        group.push(file.path);
        shards.set(key, group);
      }
    }
    for (const group of shards.values()) group.sort();
    indexed = { mmprojs, mtp, shards };
    directories.set(dir, indexed);
    return indexed;
  };

  const buckets = new Map<string, LocalModelEntry[]>();
  for (const entry of entries) {
    const dir = path.dirname(entry.path);
    const folder = path.basename(dir);
    const key = folder.includes("__")
      ? `${entry.source}\0${dir}`
      : `${entry.source}\0${dir}\0${familyStem(entry.path)}`;
    const bucket = buckets.get(key) || [];
    bucket.push(entry);
    buckets.set(key, bucket);
  }

  const groups: LibraryGroup[] = [];
  for (const [key, bucket] of buckets) {
    const sorted = [...bucket].sort((a, b) => quantLabel(a.path).localeCompare(quantLabel(b.path)));
    const first = sorted[0]!;
    const dir = path.dirname(first.path);
    const folder = path.basename(dir);
    const quants: LibraryQuant[] = sorted.map((entry) => {
      const shardPaths = directory(path.dirname(entry.path)).shards.get(localShardGroupKey(entry.path) || "") || [entry.path];
      return {
        path: entry.path,
        label: quantLabel(entry.path),
        sizeBytes: entry.sizeBytes,
        shardCount: Math.max(entry.shardCount || 1, shardPaths.length),
        shardPaths,
        source: entry.source,
        owned: owned(entry.path) && shardPaths.every(owned),
      };
    });
    // Two copies of one quant split differently (2 vs 3 parts) share a label;
    // name the part count so the picker rows can be told apart.
    const labelCounts = new Map<string, number>();
    for (const quant of quants) labelCounts.set(quant.label, (labelCounts.get(quant.label) || 0) + 1);
    for (const quant of quants) {
      if ((labelCounts.get(quant.label) || 0) > 1 && quant.shardCount > 1) {
        quant.label = `${quant.label} · ${quant.shardCount} parts`;
      }
    }
    const companions: LibraryCompanion[] = [];
    const indexed = directory(dir);
    const mmproj = indexed.mmprojs.map(({ dir: parent, files }) =>
      mmprojForModel(files.map(f => f.path), first.path, path.basename(parent).includes("__"))).find(Boolean);
    if (mmproj) {
      const projector = indexed.mmprojs.flatMap(group => group.files).find(f => f.path === mmproj)!;
      companions.push({
        path: mmproj,
        name: path.basename(mmproj),
        role: "mmproj",
        sizeBytes: projector.size,
        shared: quants.length > 1,
      });
    }
    const mtp = languageRejectsSidecarMtp(first.path) ? undefined : matchMtpDraftToLanguage(
      first.path, indexed.mtp.filter((f) => canonical(f.path) !== canonical(first.path)).map((f) => f.path)
    );
    if (mtp && mtp !== mmproj) {
      companions.push({
        path: mtp,
        name: path.basename(mtp),
        role: "mtp",
        sizeBytes: indexed.mtp.find((f) => f.path === mtp)!.size,
        shared: quants.length > 1,
      });
    }
    const sources = [...new Set(quants.map((q) => q.source))];
    groups.push({
      id: key,
      title: groupTitle(first.path),
      source: sources.length === 1 ? sources[0]! : "Mixed",
      owned: quants.every((q) => q.owned),
      detail: folder.includes("__") ? folder.replace("__", "/").replace(/-gguf$/i, "") : folder,
      quants,
      companions,
    });
  }

  groups.sort((a, b) => {
    if (a.owned !== b.owned) {
      return a.owned ? -1 : 1;
    }
    if (a.source !== b.source) {
      if (a.source === "Llama AIO") {
        return -1;
      }
      if (b.source === "Llama AIO") {
        return 1;
      }
      return a.source.localeCompare(b.source);
    }
    return a.title.localeCompare(b.title);
  });
  return groups;
}

/** Incomplete `*.partial` files under the Llama AIO models folder. */
export function listPartialDownloads(modelsDir: string): PartialDownload[] {
  const root = (modelsDir || "").trim();
  if (!root || !fs.existsSync(root)) {
    return [];
  }
  const rootReal = canonicalModelPath(root);
  const out: PartialDownload[] = [];
  const stack: Array<{ dir: string; depth: number }> = [{ dir: root, depth: 0 }];
  while (stack.length) {
    const { dir, depth } = stack.pop()!;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      if (ent.name.startsWith(".")) {
        continue;
      }
      const full = path.join(dir, ent.name);
      if (ent.isSymbolicLink()) {
        continue;
      }
      if (ent.isDirectory()) {
        if (depth < 5 && !SKIP_DIR_NAMES.has(ent.name)) {
          stack.push({ dir: full, depth: depth + 1 });
        }
        continue;
      }
      if (!ent.isFile() || !ent.name.toLowerCase().endsWith(".partial")) {
        continue;
      }
      if (!isOwnedModelPath(full, rootReal)) {
        continue;
      }
      out.push({ path: full, sizeBytes: fileBytes(full) });
    }
  }
  return out.sort((a, b) => a.path.localeCompare(b.path));
}

/**
 * Hugging Face source of a partial download, recovered from its path:
 * downloads land in `<modelsDir>/<owner>__<repo>/<file>.partial` (see
 * `HuggingFaceClient.localDestFor`). Undefined for anything else.
 */
export function hfSourceForPartial(
  modelsDir: string,
  partialPath: string
): { modelId: string; filePath: string } | undefined {
  if (!partialPath.toLowerCase().endsWith(".partial")) {
    return undefined;
  }
  return hfSourceForModel(modelsDir, partialPath.slice(0, -".partial".length));
}

/** Recover the original Hub repository, including for files in quant subfolders. */
export function hfSourceForModel(modelsDir: string, modelPath: string): { modelId: string; filePath: string } | undefined {
  const rel = path.relative(path.resolve(modelsDir), path.resolve(modelPath));
  if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) {
    return undefined;
  }
  const parts = rel.split(/[\\/]+/);
  if (parts.length < 2) {
    return undefined;
  }
  const repo = parts[0]!.split("__");
  if (repo.length !== 2 || !repo[0] || !repo[1]) {
    return undefined;
  }
  const filePath = parts.slice(1).join("/");
  if (!/\.gguf$/i.test(filePath)) {
    return undefined;
  }
  return { modelId: `${repo[0]}/${repo[1]}`, filePath };
}

/**
 * Paths that may be deleted for this quant. The quant and its shards must all
 * sit inside `modelsDir`. Companion paths are included only when they are owned
 * and live in the same directory.
 */
export function removalPathsForQuant(
  quantPath: string,
  modelsDir: string,
  companionPaths: readonly string[] = []
): { files: string[]; rejected: string[] } {
  const shards = listShardPaths(quantPath);
  const rejected: string[] = [];
  const files: string[] = [];
  const seen = new Set<string>();
  const push = (filePath: string, allowCompanion: boolean) => {
    const canon = canonicalModelPath(filePath);
    if (!canon || seen.has(canon)) {
      return;
    }
    const owned = isOwnedModelPath(filePath, modelsDir);
    const sameDir = path.dirname(canon) === path.dirname(canonicalModelPath(quantPath));
    // External PLE files may be shared across quants. They are never automatic companions to delete.
    if (allowCompanion && isPleOnlyGguf(filePath)) {
      rejected.push(filePath);
      return;
    }
    if (!owned || (allowCompanion && !sameDir)) {
      rejected.push(filePath);
      return;
    }
    seen.add(canon);
    files.push(canon);
  };
  for (const shard of shards) {
    push(shard, false);
  }
  if (!files.length) {
    rejected.unshift(quantPath);
  }
  for (const extra of companionPaths) {
    push(extra, true);
  }
  return { files, rejected };
}

export function formatModelSize(n: number): string {
  if (n < 1024 * 1024) {
    return `${(n / 1024).toFixed(1)} KB`;
  }
  if (n < 1024 * 1024 * 1024) {
    return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}
