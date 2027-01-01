/**
 * Hugging Face GGUF search + download (frontend-agnostic).
 * Progress uses the same ProgressReporter shape as LlamaInstaller.
 */
import * as fs from "fs";
import type * as http from "http";
import * as https from "https";
import * as path from "path";
import { downloadHttpFile, resolveRedirect, sendsTokenTo } from "./httpDownload";
import { compareGgufHeader, draftFromPrefix, heuristicPleShare, isQwen4expArchitecture, pleBytesFromGgufPrefix, shardFileNames } from "./ggufMetadata";
import {
  licenseFromModelDetail,
  licenseFromTags,
  type ModelLicenseInfo,
} from "./hfLicense";
import type { ProgressReporter } from "./llamaInstaller";
import { formatBytes } from "./memoryEstimate";
import {
  classifyGgufFile,
  invalidateModelLibraryCache,
  isAssistantMtpDraft,
  isMmprojFileName,
  languageRejectsSidecarMtp,
  listLocalModelEntries,
  listingBaseName,
  matchMtpDraftToLanguage,
  preferMmprojPath,
  preferMtpDraftPath,
  type GgufFileRole,
} from "./modelLibrary";
import { getModelsDir } from "./paths";
import type { SettingsStore } from "./settings";
import {
  recommendedMaxDraftTokens,
  speculativeUsesNgram,
  type HfFileHit,
  type HfModelHit,
  type HfModelSort,
} from "./types";

/**
 * Conservative charset for repo ids and file paths: everything a shell or a
 * Windows console host could re-parse (`& ; % ! ^ | < > " ' * ? : \ $ `) is
 * rejected, so a downloaded name can never become command syntax.
 */
export const SAFE_HF_PATH_PART = /^[A-Za-z0-9._ +,@()[\]{}=~-]+$/;

/**
 * Where the Hugging Face token comes from. The VS Code extension registers a
 * sync provider backed by Secret Storage so the token never lands in
 * `config.json`; `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` cover the TUI.
 */
let hfTokenProvider: (() => string | undefined) | undefined;

export function setHfTokenProvider(provider: (() => string | undefined) | undefined): void {
  hfTokenProvider = provider;
}

/** Secret Storage provider → environment → legacy `config.json` value. */
export function resolveHfToken(store?: SettingsStore): string | undefined {
  const provided = hfTokenProvider?.();
  const env =
    (process.env.HF_TOKEN || "").trim() || (process.env.HUGGING_FACE_HUB_TOKEN || "").trim();
  const configured = store ? (store.getConfig().get<string>("hfToken") || "").trim() : "";
  return (provided || "").trim() || env || configured || undefined;
}

function fileRole(file: HfFileHit, files: HfFileHit[]): GgufFileRole {
  return classifyGgufFile(file, files);
}

/** Language GGUFs only — hide CLIP, imatrix dumps, sidecar MTP, and extra split shards. */
export function languageGgufFiles(files: HfFileHit[]): HfFileHit[] {
  const language = files.filter((f) => {
    const role = fileRole(f, files);
    return role === "language" || role === "mtp-baked";
  });
  return collapseSplitGgufFiles(language);
}

/** Projectors and drafts offered when a repo has no language GGUF. */
export function companionGgufFiles(files: HfFileHit[]): HfFileHit[] {
  const companions = files.filter((f) => {
    const role = fileRole(f, files);
    return role === "mmproj" || role === "mtp-sidecar" || role === "dflash";
  });
  return collapseSplitGgufFiles(companions);
}

export function downloadPickerFiles(files: HfFileHit[]): {
  files: HfFileHit[];
  companionOnly: boolean;
} {
  const language = languageGgufFiles(files);
  if (language.length) {
    return { files: language, companionOnly: false };
  }
  return { files: companionGgufFiles(files), companionOnly: true };
}

/** Attach a downloaded mmproj / MTP sidecar without replacing the selected language model. */
export async function attachDownloadedCompanion(
  store: SettingsStore,
  dest: string,
  remotePath: string,
  files: HfFileHit[]
): Promise<"mmproj" | "mtp-sidecar" | "dflash"> {
  const hit = files.find((f) => f.path === remotePath) || { path: remotePath, size: 0, url: "" };
  const role = fileRole(hit, files);
  // A generic library download has no target binding. Only the matching
  // draft picker may enable DFlash for the model that requested it.
  if (role === "dflash") return role;
  if (role === "mtp-sidecar") {
    const cur = store.getState().loadSettings;
    const mode = speculativeUsesNgram(cur.speculativeMode) ? "ngram-mtp" : "mtp";
    await store.updateLoadSettings({
      draftModelPath: dest,
      speculativeMode: mode,
      maxDraftTokens: recommendedMaxDraftTokens(mode, cur.maxDraftTokens, isAssistantMtpDraft(dest)),
    });
    return "mtp-sidecar";
  }
  await store.updateLoadSettings({ mmprojPath: dest });
  return "mmproj";
}

/**
 * One picker row per split GGUF. `Foo-00001-of-00004.gguf` keeps the first
 * shard's path; `size` is the sum of every part.
 */
export function collapseSplitGgufFiles(files: HfFileHit[]): HfFileHit[] {
  const groups = new Map<string, HfFileHit[]>();
  const singles: HfFileHit[] = [];
  for (const f of files) {
    const key = splitGgufGroupKey(f.path);
    if (!key) {
      singles.push(f);
      continue;
    }
    const group = groups.get(key) || [];
    group.push(f);
    groups.set(key, group);
  }
  const collapsed = [...groups.values()].map((group) => {
    const sorted = [...group].sort((a, b) => listingBaseName(a.path).localeCompare(listingBaseName(b.path)));
    const first = sorted[0]!;
    return {
      ...first,
      size: group.reduce((sum, part) => sum + (part.size || 0), 0),
      shardCount: group.length,
    };
  });
  return [...singles, ...collapsed].sort((a, b) => a.path.localeCompare(b.path));
}

/**
 * Identity of a split GGUF in a repo listing: directory, stem and declared
 * total. `X-00001-of-00002` and `X-00001-of-00003` are two different models.
 */
export function splitGgufGroupKey(filePath: string): string | undefined {
  const base = listingBaseName(filePath);
  const names = shardFileNames(base);
  if (!names) {
    return undefined;
  }
  const dir = posixDirname(filePath);
  const m = /^(.*)-\d{5}-of-(\d{5})\.gguf$/i.exec(base);
  const stem = m?.[1] || base;
  return `${dir}/${stem.toLowerCase()}-of-${m?.[2] || names.length}`.replace(/^\//, "");
}

/**
 * The picker row that owns `filePath`: the row itself, or — for any shard of
 * a split GGUF, e.g. an interrupted `-00002-of-00002` — the collapsed row
 * that stands for the whole set.
 */
export function listedGgufOwner(rows: HfFileHit[], filePath: string): HfFileHit | undefined {
  return (
    rows.find((f) => f.path === filePath) ||
    rows.find((f) => remoteShardPaths(f.path).includes(filePath))
  );
}

export function posixDirname(filePath: string): string {
  const n = (filePath || "").replace(/\\/g, "/");
  const i = n.lastIndexOf("/");
  return i >= 0 ? n.slice(0, i) : "";
}

export function huggingfaceOrigin(): string {
  const raw = (
    process.env.HF_ENDPOINT ||
    process.env.HUGGING_FACE_HUB_ENDPOINT ||
    "https://huggingface.co"
  ).trim();
  return raw.replace(/\/$/, "") || "https://huggingface.co";
}

export function huggingfaceUrl(pathname: string): string {
  const pathPart = pathname.startsWith("/") ? pathname : `/${pathname}`;
  return `${huggingfaceOrigin()}${pathPart}`;
}

export function huggingfaceModelPage(modelId: string): string {
  return huggingfaceUrl(`/${modelId}`);
}

/** The website's own list for a GGUF search, in the same order. */
export function huggingfaceSearchPage(query: string, sort: HfModelSort = "downloads"): string {
  const params = new URLSearchParams({
    library: "gguf", search: query.trim(), sort: sort === "lastModified" ? "modified" : sort,
  });
  return huggingfaceUrl(`/models?${params}`);
}

function lfsSha256(oid: string | undefined): string | undefined {
  if (!oid) {
    return undefined;
  }
  const hex = oid.replace(/^sha256:/i, "").trim().toLowerCase();
  return /^[0-9a-f]{64}$/.test(hex) ? hex : undefined;
}

export function ggufHitsFromTree(
  modelId: string,
  tree: Array<{
    path: string;
    type: string;
    size?: number;
    lfs?: { oid?: string; size?: number };
  }>
): HfFileHit[] {
  return tree
    .filter((f) => f.type === "file" && f.path.toLowerCase().endsWith(".gguf"))
    .map((f) => ({
      path: f.path,
      size: f.lfs?.size || f.size || 0,
      sha256: lfsSha256(f.lfs?.oid),
      url: huggingfaceUrl(`/${modelId}/resolve/main/${f.path}`),
    }))
    .sort((a, b) => a.path.localeCompare(b.path));
}

/** Remote paths for every shard of a split GGUF, or just `filePath`. */
/** True for an unsplit GGUF or part 1 of a split one. Local paths may use either separator. */
export function isFirstGgufPart(filePath: string): boolean {
  const base = listingBaseName(filePath);
  return !shardFileNames(base) || /-0*1-of-\d{5}\.gguf$/i.test(base);
}

export function remoteShardPaths(filePath: string): string[] {
  const base = listingBaseName(filePath);
  const names = shardFileNames(base);
  if (!names) {
    return [filePath];
  }
  const dir = posixDirname(filePath);
  return names.map((name) => (dir ? `${dir}/${name}` : name));
}

export function describeLanguageGgufFile(file: HfFileHit, all: HfFileHit[]): string {
  const role = fileRole(file, all);
  const bits = [formatBytes(file.size)];
  const shards = file.shardCount || shardFileNames(listingBaseName(file.path))?.length || 1;
  if (shards > 1) {
    bits.push(`${shards} shards`);
  }
  if (role === "mtp-baked") {
    bits.push("MTP head included");
  }
  if (role === "mmproj") {
    bits.push("vision projector");
  }
  if (role === "mtp-sidecar") {
    bits.push("MTP draft");
  }
  if (role === "dflash") bits.push("DFlash draft");
  return bits.join(" · ");
}

/** Extra files auto-fetched with a language GGUF (mmproj + confirmed sidecars only). */
export function companionDownloadHint(files: HfFileHit[]): string {
  const extras: string[] = [];
  const mm = preferredMmprojFile(files);
  if (mm) {
    extras.push(listingBaseName(mm.path));
  }
  const sidecars = files.filter((f) => fileRole(f, files) === "mtp-sidecar");
  if (sidecars.length === 1) {
    extras.push(listingBaseName(sidecars[0]!.path));
  } else if (sidecars.length > 1) {
    extras.push("matching MTP sidecar");
  }
  return extras.join(", ");
}

/** Best mmproj in a Hugging Face file listing, if any. */
export function preferredMmprojFile(files: HfFileHit[]): HfFileHit | undefined {
  const mm = files.filter((f) => isMmprojFileName(f.path));
  const best = preferMmprojPath(mm.map((f) => f.path));
  return best ? mm.find((f) => f.path === best) : undefined;
}

/** Best sidecar MTP drafter in a Hugging Face file listing, if any. */
export function preferredMtpDraftFile(
  files: HfFileHit[],
  languagePath?: string
): HfFileHit | undefined {
  if (languagePath && languageRejectsSidecarMtp(languagePath)) {
    return undefined;
  }
  const mtp = files.filter((f) => fileRole(f, files) === "mtp-sidecar");
  if (!mtp.length) {
    return undefined;
  }
  const best = languagePath
    ? matchMtpDraftToLanguage(
        languagePath,
        mtp.map((f) => f.path)
      )
    : preferMtpDraftPath(mtp.map((f) => f.path));
  return best ? mtp.find((f) => f.path === best) : undefined;
}

const MAX_TREE_PAGES = 20;
/** Metadata pages are small; refuse a hostile/broken endpoint that streams forever. */
const MAX_METADATA_BYTES = 32 * 1024 * 1024;

/** RFC 8288 `Link: <url>; rel="next"` used by the Hugging Face tree API. */
export function parseNextLink(linkHeader: string | string[] | undefined): string | undefined {
  const header = Array.isArray(linkHeader) ? linkHeader.join(",") : linkHeader;
  if (!header) {
    return undefined;
  }
  for (const part of header.split(",")) {
    const m = /<([^>]+)>\s*;\s*rel=["']?next["']?/i.exec(part);
    if (m?.[1]) {
      return m[1];
    }
  }
  return undefined;
}

function hfHeaders(token?: string): Record<string, string> {
  const headers: Record<string, string> = {
    "User-Agent": "llama-aio-vs",
    Accept: "application/json",
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

const MAX_METADATA_REDIRECTS = 8;

/** An answer from the Hub that is an error, as opposed to no answer at all. */
export class HubHttpError extends Error {
  constructor(public readonly status: number, message: string) {
    super(message);
    this.name = "HubHttpError";
  }
}

/** One page, following redirects without moving the credential's origin. `body` makes it a JSON POST. */
async function requestJsonPage<T>(
  initialUrl: string,
  credentialUrl: string,
  token?: string,
  body?: unknown
): Promise<{ value: T; url: string; next?: string }> {
  let url = initialUrl;
  for (let hops = 0; ; hops++) {
    if (hops > MAX_METADATA_REDIRECTS) throw new Error("Too many redirects");
    const response = await new Promise<{
      status: number; body: string; location?: string; link?: string | string[];
    }>((resolve, reject) => {
      // Promise construction catches synchronous https.get errors on every
      // hop. URL resolution and JSON parsing below run in the async function.
      const headers = hfHeaders(sendsTokenTo(credentialUrl, url) ? token : undefined);
      const onResponse = (res: http.IncomingMessage) => {
        const status = res.statusCode || 0;
        res.on("error", reject);
        res.on("aborted", () => reject(new Error("HF response aborted")));
        if (status >= 300 && status < 400 && res.headers.location) {
          res.resume();
          resolve({ status, body: "", location: res.headers.location });
          return;
        }
        const chunks: Buffer[] = [];
        let size = 0;
        res.on("data", (c: Buffer) => {
          size += c.length;
          if (size > MAX_METADATA_BYTES) {
            res.destroy(new Error(`HF response exceeds ${MAX_METADATA_BYTES} bytes`));
            return;
          }
          chunks.push(c);
        });
        res.on("end", () => resolve({
          status, body: Buffer.concat(chunks).toString("utf8"), link: res.headers.link,
        }));
      };
      if (body === undefined) {
        https.get(url, { headers }, onResponse).on("error", reject);
        return;
      }
      // Hugging Face answers a renamed repository with 307, which keeps the method and the body.
      const payload = Buffer.from(JSON.stringify(body));
      const request = https.request(url, {
        method: "POST", headers: { ...headers, "Content-Type": "application/json", "Content-Length": payload.length },
      }, onResponse);
      request.on("error", reject);
      request.end(payload);
    });
    if (response.location) {
      url = resolveRedirect(url, response.location);
      continue;
    }
    if (!response.status || response.status >= 400) {
      throw new HubHttpError(response.status, `HF HTTP ${response.status}: ${response.body.slice(0, 200)}`);
    }
    return { value: JSON.parse(response.body) as T, url, next: parseNextLink(response.link) };
  }
}

async function requestJson<T>(url: string, token?: string): Promise<T> {
  return (await requestJsonPage<T>(url, url, token)).value;
}

/** Concatenate a Hugging Face paginated JSON array (`Link: rel="next"`). */
async function requestJsonPages<T>(url: string, token?: string): Promise<T[]> {
  const all: T[] = [];
  let nextUrl = url;
  for (let page = 1; page <= MAX_TREE_PAGES; page++) {
    const result = await requestJsonPage<T[]>(nextUrl, url, token);
    if (Array.isArray(result.value)) all.push(...result.value);
    if (!result.next) break;
    nextUrl = resolveRedirect(result.url, result.next);
  }
  return all;
}

/** Prefix sizes tried per shard: split-shard headers are tiny, a first shard carries the tokenizer. */
const PLE_PROBE_PREFIXES = [256 * 1024, 4 * 1024 * 1024];
const PLE_PROBE_CONCURRENCY = 3;
const PLE_PROBE_MAX_SHARDS = 48;
const PLE_PROBE_CACHE_MAX = 512;
const plePrefixCache = new Map<string, number>();

/** First `maxBytes` of a file, following redirects without moving the credential's origin. */
async function requestPrefix(initialUrl: string, maxBytes: number, token?: string): Promise<Buffer> {
  let url = initialUrl;
  for (let hops = 0; ; hops++) {
    if (hops > MAX_METADATA_REDIRECTS) throw new Error("Too many redirects");
    const result = await new Promise<{ location?: string; body?: Buffer }>((resolve, reject) => {
      const headers = { ...hfHeaders(sendsTokenTo(initialUrl, url) ? token : undefined), Accept: "*/*", Range: `bytes=0-${maxBytes - 1}` };
      https.get(url, { headers }, (res) => {
        const status = res.statusCode || 0;
        res.on("error", reject);
        if (status >= 300 && status < 400 && res.headers.location) {
          res.resume();
          resolve({ location: res.headers.location });
          return;
        }
        if (status !== 200 && status !== 206) {
          res.resume();
          reject(new Error(`HF HTTP ${status}`));
          return;
        }
        // A server that ignores Range sends the whole file: keep the prefix only.
        // Resolve before destroy(): destroying emits `aborted`/`close` synchronously.
        const chunks: Buffer[] = [];
        let size = 0;
        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
          resolve({ body: Buffer.concat(chunks).subarray(0, maxBytes) });
        };
        res.on("data", (c: Buffer) => {
          chunks.push(c);
          size += c.length;
          if (size >= maxBytes) {
            finish();
            res.destroy();
          }
        });
        res.on("end", finish);
        res.on("aborted", () => {
          if (!settled) reject(new Error("HF response aborted"));
        });
      }).on("error", reject);
    });
    if (result.location) {
      url = resolveRedirect(url, result.location);
      continue;
    }
    return result.body!;
  }
}

/** Architectures whose `per_layer_token_embd` table llama.cpp keeps as a host-side lookup. */
export function hasHostPleTable(architecture?: string): boolean {
  return isQwen4expArchitecture(architecture) || (architecture || "").toLowerCase() === "gemma3n";
}

export interface HostPleEstimate {
  /** PLE / engram bytes inside the row's total size; never loaded into VRAM. */
  bytes: number;
  /** False when estimated from the architecture's typical share instead of the shard headers. */
  measured: boolean;
}

/**
 * Combine per-shard measurements for one picker row. `later` holds the table
 * bytes found in shards 2…N (`undefined` where a probe failed or was skipped).
 * The first shard is not read: its header carries the tokenizer and is
 * megabytes long. When the table was not found there, fall back to the
 * architecture's typical share, as the local estimate does for unmeasured files.
 */
export function combineHostPleProbe(
  rowBytes: number,
  later: Array<number | undefined>,
  architecture?: string
): HostPleEstimate | undefined {
  if (later.length && later.every((b): b is number => typeof b === "number")) {
    const bytes = later.reduce((sum, b) => sum + b, 0);
    if (bytes > 0 && bytes < rowBytes) return { bytes, measured: true };
  }
  const share = heuristicPleShare(architecture);
  return share > 0 && rowBytes > 0 ? { bytes: rowBytes * share, measured: false } : undefined;
}

/** One file of a repository at some revision. */
export interface HubFileVersion {
  path: string;
  size: number;
  sha256?: string;
  /** The commit that last changed it, and when. */
  commit?: string;
  date?: string;
}

export class HuggingFaceClient {
  constructor(private readonly store: SettingsStore) {}

  private token(): string | undefined {
    return resolveHfToken(this.store);
  }

  async searchGgufModels(query: string, limit = 25, sort: HfModelSort = "downloads"): Promise<HfModelHit[]> {
    const q = encodeURIComponent(query.trim() || "gguf");
    // The default answer has no lastModified, and asking for it means naming every field.
    const fields = ["downloads", "likes", "tags", "pipeline_tag", "lastModified"].map((f) => `&expand[]=${f}`).join("");
    const url = huggingfaceUrl(`/api/models?search=${q}&filter=gguf&sort=${sort}&direction=-1&limit=${limit}${fields}`);
    return requestJson<HfModelHit[]>(url, this.token());
  }

  async getModelLicense(modelId: string, tags?: string[]): Promise<ModelLicenseInfo> {
    try {
      const url = huggingfaceUrl(`/api/models/${modelId}`);
      const detail = await requestJson<{
        id?: string;
        tags?: string[];
        cardData?: { license?: string; license_name?: string; license_link?: string };
      }>(url, this.token());
      return licenseFromModelDetail(detail);
    } catch {
      return licenseFromTags(tags);
    }
  }

  async enrichLicenses(models: HfModelHit[]): Promise<Map<string, ModelLicenseInfo>> {
    const out = new Map<string, ModelLicenseInfo>();
    const needDetail: HfModelHit[] = [];
    for (const m of models) {
      const fromTag = licenseFromTags(m.tags);
      const tagId = (m.tags || [])
        .map((t) => /^license:(.+)$/i.exec(t)?.[1]?.toLowerCase())
        .find(Boolean);
      if (!tagId || tagId === "other" || fromTag.bucket === "unknown") {
        needDetail.push(m);
      } else {
        out.set(m.id, fromTag);
      }
    }
    const concurrency = 6;
    for (let i = 0; i < needDetail.length; i += concurrency) {
      const slice = needDetail.slice(i, i + concurrency);
      const settled = await Promise.all(
        slice.map(async (m) => {
          const info = await this.getModelLicense(m.id, m.tags);
          return [m.id, info] as const;
        })
      );
      for (const [id, info] of settled) {
        out.set(id, info);
      }
    }
    return out;
  }

  private async listRepoTree(
    modelId: string,
    options?: { recursive?: boolean; subpath?: string }
  ): Promise<Array<{ path: string; type: string; size?: number }>> {
    const suffix = options?.subpath ? `/${options.subpath}` : "";
    const query = options?.recursive ? "?recursive=true" : "";
    const url = huggingfaceUrl(`/api/models/${modelId}/tree/main${suffix}${query}`);
    return requestJsonPages(url, this.token());
  }

  async probeDraft(file: HfFileHit) {
    const prefix = await requestPrefix(file.url, 64 * 1024, this.token());
    return draftFromPrefix(prefix, file.path, file.size);
  }

  /** Repo-level GGUF architecture from the Hub's `gguf` summary, if it has one. */
  async ggufArchitecture(modelId: string): Promise<string | undefined> {
    try {
      const detail = await requestJson<{ gguf?: { architecture?: unknown } }>(
        huggingfaceUrl(`/api/models/${modelId}?expand[]=gguf`), this.token());
      const arch = detail.gguf?.architecture;
      return typeof arch === "string" && arch.trim() ? arch.trim() : undefined;
    } catch {
      return undefined;
    }
  }

  /**
   * Host-side PLE / engram table bytes per picker row (keyed by row path), for
   * architectures that have one. Reads only the small headers of split shards
   * 2…N with bounded Range requests; stops probing on the first failure (such
   * as an HTTP 429) and falls back to the architecture's typical share.
   */
  async hostPleBytes(modelId: string, files: HfFileHit[], rows: HfFileHit[]): Promise<Map<string, HostPleEstimate>> {
    const out = new Map<string, HostPleEstimate>();
    const architecture = await this.ggufArchitecture(modelId);
    if (!hasHostPleTable(architecture)) return out;
    const byPath = new Map(files.map((f) => [f.path, f]));
    const plan = rows.map((row) => ({
      row,
      later: remoteShardPaths(row.path).slice(1).map((p) => byPath.get(p)),
    }));
    const queue = plan.flatMap((p) => p.later).filter((f): f is HfFileHit => !!f && f.size > 0).slice(0, PLE_PROBE_MAX_SHARDS);
    const results = new Map<HfFileHit, number>();
    let failed = false;
    const token = this.token();
    const worker = async () => {
      for (let shard = queue.shift(); shard && !failed; shard = queue.shift()) {
        const key = `${shard.url}|${shard.size}|${shard.sha256 || ""}`;
        const cached = plePrefixCache.get(key);
        if (cached !== undefined) {
          results.set(shard, cached);
          continue;
        }
        try {
          for (const prefix of PLE_PROBE_PREFIXES) {
            const value = pleBytesFromGgufPrefix(await requestPrefix(shard.url, Math.min(prefix, shard.size), token), shard.size);
            if (value === "truncated") continue;
            if (value !== undefined) {
              results.set(shard, value);
              if (plePrefixCache.size >= PLE_PROBE_CACHE_MAX) plePrefixCache.delete(plePrefixCache.keys().next().value!);
              plePrefixCache.set(key, value);
            }
            break;
          }
        } catch {
          failed = true;
        }
      }
    };
    await Promise.all(Array.from({ length: PLE_PROBE_CONCURRENCY }, worker));
    for (const { row, later } of plan) {
      const estimate = combineHostPleProbe(row.size, later.map((f) => (f ? results.get(f) : undefined)), architecture);
      if (estimate) out.set(row.path, estimate);
    }
    return out;
  }

  /**
   * The given files as they are at `revision`, each with the commit that last
   * changed it. Files that do not exist there are left out.
   */
  async fileVersions(modelId: string, paths: string[], revision = "main"): Promise<HubFileVersion[]> {
    const out: HubFileVersion[] = [];
    for (let i = 0; i < paths.length; i += 100) {
      const { value } = await requestJsonPage<Array<{
        path: string; type: string; size?: number;
        lfs?: { oid?: string; size?: number };
        lastCommit?: { id?: string; date?: string };
      }>>(
        huggingfaceUrl(`/api/models/${modelId}/paths-info/${encodeURIComponent(revision)}`),
        huggingfaceUrl(`/api/models/${modelId}`),
        this.token(),
        { paths: paths.slice(i, i + 100), expand: true }
      );
      for (const f of Array.isArray(value) ? value : []) {
        if (f.type !== "file") continue;
        out.push({
          path: f.path,
          size: f.lfs?.size || f.size || 0,
          sha256: lfsSha256(f.lfs?.oid),
          commit: f.lastCommit?.id,
          date: f.lastCommit?.date,
        });
      }
    }
    return out;
  }

  /** Commit ids of the main branch, newest first. */
  async commitIds(modelId: string): Promise<string[]> {
    const commits = await requestJsonPages<{ id?: string }>(
      huggingfaceUrl(`/api/models/${modelId}/commits/main?limit=1000`), this.token());
    return commits.map((c) => c.id).filter((id): id is string => !!id);
  }

  /** What differs between the header of a local GGUF and one on the Hub. Undefined when it cannot be read. */
  async compareHeader(localPath: string, modelId: string, filePath: string, revision: string, size: number) {
    const url = huggingfaceUrl(`/${modelId}/resolve/${encodeURIComponent(revision)}/${filePath}`);
    // Mostly the tokenizer: 6–13 MB in current models, more in a few.
    for (const prefix of [16 * 1024 * 1024, 64 * 1024 * 1024]) {
      const bytes = await requestPrefix(url, Math.min(prefix, size), this.token());
      const result = compareGgufHeader(localPath, bytes);
      if (result !== "truncated") return result;
      if (bytes.length >= size) break;
    }
    return undefined;
  }

  async listGgufFiles(modelId: string): Promise<HfFileHit[]> {
    let tree: Array<{ path: string; type: string; size?: number }>;
    try {
      tree = await this.listRepoTree(modelId, { recursive: true });
    } catch {
      tree = await this.listRepoTree(modelId);
    }
    return ggufHitsFromTree(modelId, tree);
  }

  async downloadModelFile(
    modelId: string,
    filePath: string,
    progress?: ProgressReporter,
    files?: HfFileHit[]
  ): Promise<string> {
    const parts = remoteShardPaths(filePath);
    let primary = "";
    for (let i = 0; i < parts.length; i++) {
      const rel = parts[i]!;
      if (parts.length > 1) {
        progress?.report({
          message: `Downloading shard ${i + 1}/${parts.length} ${listingBaseName(rel)}…`,
        });
      }
      const meta = files?.find((f) => f.path === rel);
      const dest = await this.downloadOneFile(modelId, rel, progress, meta);
      if (!primary || listingBaseName(rel) === listingBaseName(filePath)) {
        primary = dest;
      }
    }
    return primary;
  }

  localDestFor(modelId: string, filePath: string): string {
    const modelsDir = getModelsDir(this.store.getConfig());
    const validParts = (value: string) => {
      const parts = value.split("/");
      if (!value || path.win32.isAbsolute(value) || parts.some((part) =>
        !part || part === "." || part === ".." || !SAFE_HF_PATH_PART.test(part)
      )) {
        throw new Error("Invalid Hugging Face repository or file path");
      }
      return parts;
    };
    const repo = validParts(modelId);
    if (repo.length !== 2) throw new Error("Expected a Hugging Face owner/repository id");
    return path.join(modelsDir, repo.join("__"), ...validParts(filePath));
  }

  private async downloadOneFile(
    modelId: string,
    filePath: string,
    progress?: ProgressReporter,
    meta?: Pick<HfFileHit, "size" | "sha256">
  ): Promise<string> {
    const dest = this.localDestFor(modelId, filePath);
    const url = huggingfaceUrl(`/${modelId}/resolve/main/${filePath}`);
    progress?.report({ message: `Downloading ${filePath}…` });
    await downloadHttpFile({
      url,
      dest,
      token: this.token(),
      expectedSize: meta?.size && meta.size > 0 ? meta.size : undefined,
      expectedSha256: meta?.sha256,
      gatedPageUrl: huggingfaceModelPage(modelId),
      onProgress: (info) => {
        const pct = info.total > 0 ? Math.floor((info.received / info.total) * 100) : 0;
        progress?.report({
          message: `Downloading ${path.basename(filePath)}… ${pct}% (${formatBytes(info.received)}${
            info.total ? " / " + formatBytes(info.total) : ""
          })`,
        });
      },
    });
    invalidateModelLibraryCache();
    return dest;
  }

  /**
   * Download the preferred sibling vision projector from a repo file listing.
   * No-op when the repo has no mmproj GGUF.
   */
  async downloadPreferredMmproj(
    modelId: string,
    files: HfFileHit[],
    progress?: ProgressReporter
  ): Promise<string | undefined> {
    const file = preferredMmprojFile(files);
    if (!file) {
      return undefined;
    }
    return this.downloadModelFile(modelId, file.path, progress, files);
  }

  /**
   * Download the preferred sibling MTP drafter from a repo file listing.
   * No-op when the repo has no `mtp-*.gguf` / `*-MTP.gguf`.
   */
  async downloadPreferredMtpDraft(
    modelId: string,
    files: HfFileHit[],
    progress?: ProgressReporter,
    languagePath?: string
  ): Promise<string | undefined> {
    const file = preferredMtpDraftFile(files, languagePath);
    if (!file) {
      return undefined;
    }
    return this.downloadModelFile(modelId, file.path, progress, files);
  }

  /** Paths only — prefer listLocalModelEntries() for source labels. */
  listLocalModels(): string[] {
    return listLocalModelEntries(this.store.getConfig()).map((e) => e.path);
  }
}

/**
 * Repo listing for a download that may reuse a local copy. The listing's sizes
 * and digests are the only proof that an existing file is complete, so when it
 * cannot be fetched while any part of `filePath` is already on disk, this
 * throws instead of letting the download accept that file unverified. With
 * nothing on disk yet, a fresh transfer is safe and the result is undefined.
 */
export async function listGgufFilesForReuse(
  hf: Pick<HuggingFaceClient, "listGgufFiles" | "localDestFor">,
  modelId: string,
  filePath: string
): Promise<HfFileHit[] | undefined> {
  try {
    return await hf.listGgufFiles(modelId);
  } catch (e) {
    const onDisk = remoteShardPaths(filePath).some((part) => fs.existsSync(hf.localDestFor(modelId, part)));
    if (!onDisk) {
      return undefined;
    }
    const why = e instanceof Error ? e.message : String(e);
    throw new Error(
      `Could not check ${listingBaseName(filePath)} against Hugging Face (${why}), so the copy already on disk ` +
        "cannot be verified. Check the connection and try again."
    );
  }
}

/** Curated first-run GGUF — small, public, widely supported. */
export const STARTER_MODEL = {
  repoId: "unsloth/Qwen3.5-2B-GGUF",
  filePath: "Qwen3.5-2B-Q4_K_M.gguf",
  label: "Qwen3.5-2B",
  approxSizeLabel: "~1.9 GB",
  detail: "~2B · Q4_K_M · includes vision projector · good for first run",
} as const;
