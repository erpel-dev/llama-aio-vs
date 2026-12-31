/**
 * New versions of local GGUFs on Hugging Face.
 *
 * A repository can replace a file under the same name. Whether a local file is
 * the current one, an older one or neither is decided by size and sha256, never
 * by dates: a re-upload often keeps the exact size, and file times only say
 * when something was copied. An update is always the whole file, downloaded
 * beside the old one and swapped in after its checksum matched.
 *
 * What is remembered (checksums, linked repositories, kept old versions, files
 * waiting to be swapped in) lives in `model-updates.json` beside `config.json`,
 * so an older Llama AIO that does not know these keys cannot drop them.
 */
import { createHash } from "crypto";
import * as fs from "fs";
import * as path from "path";
import * as lockfile from "proper-lockfile";
import { invalidateModelCapabilitiesCache } from "./ggufMetadata";
import { fileSha256, normalizeSha256 } from "./httpDownload";
import { HubHttpError, remoteShardPaths, SAFE_HF_PATH_PART, type HubFileVersion } from "./huggingFace";
import {
  canonicalModelPath,
  hfSourceForModel,
  invalidateModelLibraryCache,
  isOwnedModelPath,
  listingBaseName,
  listShardPaths,
} from "./modelLibrary";
import { getDataRoot } from "./paths";

export const MODEL_UPDATE_INTERVAL_MS = 24 * 60 * 60 * 1000;
/** Older versions looked at per file before it counts as unknown. */
const MAX_HISTORY = 40;
const REPO_CONCURRENCY = 4;

export interface HubSource {
  modelId: string;
  /** Path inside the repository; the first part of a split GGUF. */
  filePath: string;
}

export interface ModelVersionPart {
  path: string;
  size: number;
  sha256: string;
}

/** A model file, or a whole split set, as it was at one commit. */
export interface ModelVersion {
  /** Fingerprint of all parts; the sha256 itself for a single file. */
  id: string;
  sizeBytes: number;
  parts: ModelVersionPart[];
  /** The newest commit that changed a part. All parts are as described there. */
  commit?: string;
  date?: string;
}

export type ModelUpdateStatus =
  /** The local file is the one in the repository. */
  | "current"
  /** The local file is an older version of the one in the repository. */
  | "update"
  /** Same size as the current version: only its checksum can tell. */
  | "compare"
  | "unknown-source"
  /** Matches no version in the repository's history. */
  | "unknown-version"
  /** The repository no longer has a file of this name. */
  | "removed";

export interface ModelUpdateResult {
  status: ModelUpdateStatus;
  source?: HubSource;
  remote?: ModelVersion;
  /** When the local version was uploaded. Missing when several versions of its size exist. */
  localDate?: string;
  /** Local files this result is about. */
  stamp: string;
  /** The local version was identified by checksum, not by its size alone. */
  byChecksum?: boolean;
}

export interface StagedUpdate {
  state: "downloading" | "ready";
  version: ModelVersion;
  parts: Array<{ dest: string; staged: string; size: number; sha256: string }>;
  /** Stamps of the files to be replaced, in the order of `parts`, from when they were identified. */
  originals?: string[];
  keepOld: boolean;
  /** An older version being put back, rather than a download. */
  restore?: boolean;
  /** Set while files are being renamed, so an interrupted swap is finished later. */
  swapping?: string;
}

export interface KeptVersion {
  id: string;
  parts: Array<{ dest: string; file: string }>;
  sizeBytes: number;
  date?: string;
  /** Known when the file was identified by checksum. */
  version?: ModelVersion;
  /** The user has seen the note about it. */
  seen?: boolean;
}

export interface ModelUpdateRecord {
  /** Repository chosen by the user, for files whose folder does not tell. */
  linked?: HubSource;
  never?: boolean;
  /** Version the user does not want. */
  skipped?: string;
  /** Version whose notice on the Model card was closed. */
  noticeHidden?: string;
  result?: ModelUpdateResult;
  staged?: StagedUpdate;
  kept?: KeptVersion[];
}

export interface ModelUpdateData {
  lastCheckedAt?: number;
  /** Keyed by resolved path. `stamp` says which file content it belongs to. */
  checksums: Record<string, { stamp: string; sha256: string }>;
  /** Keyed by the resolved path of the model (first part of a split one). */
  models: Record<string, ModelUpdateRecord>;
}

/** The Hub requests this needs; `HuggingFaceClient` has them. */
export interface ModelUpdateHub {
  fileVersions(modelId: string, paths: string[], revision?: string): Promise<HubFileVersion[]>;
  commitIds(modelId: string): Promise<string[]>;
}

export interface ModelUpdatePlace {
  modelsDir: string;
  roots: ReadonlyArray<{ dir: string; source: string }>;
}

export function modelUpdatesPath(): string {
  return path.join(getDataRoot(), "model-updates.json");
}

export function isHubRepoId(id: string): boolean {
  const parts = id.split("/");
  return parts.length === 2 && parts.every((part) => /^[\w.-]+$/.test(part) && !part.includes(".."));
}

function isHubFilePath(filePath: string): boolean {
  return /\.gguf$/i.test(filePath) &&
    filePath.split("/").every((part) => part !== "." && part !== ".." && SAFE_HF_PATH_PART.test(part));
}

/** Where a file came from, as far as its folder tells. */
export function hubSourceFromPath(filePath: string, place: ModelUpdatePlace): HubSource | undefined {
  const valid = (source: HubSource | undefined) =>
    source && isHubRepoId(source.modelId) && isHubFilePath(source.filePath) ? source : undefined;
  const own = valid(hfSourceForModel(place.modelsDir, filePath));
  if (own) return own;
  const resolved = path.resolve(filePath);
  // Hugging Face cache: models--owner--repo/snapshots/<commit>/<file>
  const cached = /[\\/]models--([^\\/]+?)--([^\\/]+)[\\/]snapshots[\\/][^\\/]+[\\/](.+)$/.exec(resolved);
  if (cached) {
    return valid({ modelId: `${cached[1]}/${cached[2]}`, filePath: cached[3]!.replace(/\\/g, "/") });
  }
  // LM Studio: <publisher>/<repository>/<file>
  for (const root of place.roots) {
    if (root.source !== "LM Studio") continue;
    const parts = path.relative(path.resolve(root.dir), resolved).split(/[\\/]+/);
    if (parts.length < 3 || parts[0] === ".." || path.isAbsolute(parts[0]!)) continue;
    return valid({ modelId: `${parts[0]}/${parts[1]}`, filePath: parts.slice(2).join("/") });
  }
  return undefined;
}

/** A renamed file keeps its stamp; an edited or replaced one does not. */
function fileStamp(filePath: string): { stamp: string; size: number } | undefined {
  try {
    const st = fs.statSync(filePath);
    return st.isFile() ? { stamp: `${st.size}:${st.mtimeMs}:${st.ino}`, size: st.size } : undefined;
  } catch {
    return undefined;
  }
}

/** The Hugging Face cache names each blob by its sha256, so a link into it needs no reading. */
function cachedBlobSha256(filePath: string): string | undefined {
  const real = canonicalModelPath(filePath);
  return path.basename(path.dirname(real)) === "blobs" ? normalizeSha256(path.basename(real)) : undefined;
}

function versionOf(paths: readonly string[], files: readonly HubFileVersion[]): ModelVersion | undefined {
  const parts: ModelVersionPart[] = [];
  let newest: HubFileVersion | undefined;
  for (const wanted of paths) {
    const file = files.find((f) => f.path === wanted);
    if (!file?.sha256 || !file.size) return undefined;
    parts.push({ path: file.path, size: file.size, sha256: file.sha256 });
    if (!newest || (file.date || "") > (newest.date || "")) newest = file;
  }
  return {
    id: versionId(parts.map((part) => part.sha256)),
    sizeBytes: parts.reduce((sum, part) => sum + part.size, 0),
    parts,
    commit: newest?.commit,
    date: newest?.date,
  };
}

function versionId(sums: readonly string[]): string {
  return sums.length === 1 ? sums[0]! : createHash("sha256").update(sums.join("\n")).digest("hex");
}

function modelKey(filePath: string): string {
  return path.resolve(filePath);
}

function exists(filePath: string): boolean {
  return fs.existsSync(filePath);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function parseData(text: string): ModelUpdateData {
  const raw = JSON.parse(text) as Partial<ModelUpdateData>;
  if (!isRecord(raw)) throw new Error("not an object");
  const checksums: ModelUpdateData["checksums"] = {};
  for (const [file, entry] of Object.entries(isRecord(raw.checksums) ? raw.checksums : {})) {
    const sha256 = isRecord(entry) ? normalizeSha256(String(entry.sha256)) : undefined;
    if (sha256) checksums[file] = { stamp: String(entry.stamp), sha256 };
  }
  const models: ModelUpdateData["models"] = {};
  for (const [file, record] of Object.entries(isRecord(raw.models) ? raw.models : {})) {
    if (isRecord(record)) models[file] = record as ModelUpdateRecord;
  }
  return { ...(typeof raw.lastCheckedAt === "number" ? { lastCheckedAt: raw.lastCheckedAt } : {}), checksums, models };
}

export class ModelUpdates {
  constructor(
    private readonly hub: ModelUpdateHub,
    private readonly place: () => ModelUpdatePlace,
    private readonly file = modelUpdatesPath()
  ) {}

  // ---------------------------------------------------------------- storage

  read(): ModelUpdateData {
    try {
      return parseData(fs.readFileSync(this.file, "utf8"));
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") {
        console.warn(`Llama AIO: could not read ${this.file}:`, err instanceof Error ? err.message : err);
      }
      return { checksums: {}, models: {} };
    }
  }

  record(modelPath: string): ModelUpdateRecord {
    return this.read().models[modelKey(modelPath)] ?? {};
  }

  private async mutate<T>(change: (data: ModelUpdateData) => T): Promise<T> {
    await fs.promises.mkdir(path.dirname(this.file), { recursive: true });
    const release = await lockfile.lock(this.file, {
      realpath: false, stale: 10_000, retries: { retries: 250, minTimeout: 10, maxTimeout: 50 },
    });
    try {
      // It also says which kept files belong to which model: never replace what cannot be read.
      if (exists(this.file)) {
        try {
          parseData(fs.readFileSync(this.file, "utf8"));
        } catch {
          fs.copyFileSync(this.file, `${this.file}.bak`);
        }
      }
      const data = this.read();
      const result = change(data);
      for (const [file, record] of Object.entries(data.models)) {
        if (record.kept && !record.kept.length) delete record.kept;
        if (!Object.values(record).some((value) => value !== undefined)) delete data.models[file];
      }
      const tmp = `${this.file}.tmp-${process.pid}-${Date.now()}`;
      try {
        fs.writeFileSync(tmp, `${JSON.stringify({ version: 1, ...data }, null, 2)}\n`, { mode: 0o600 });
        fs.renameSync(tmp, this.file);
      } catch (err) {
        fs.rmSync(tmp, { force: true });
        throw err;
      }
      return result;
    } finally {
      await release();
    }
  }

  private edit(modelPath: string, change: (record: ModelUpdateRecord, data: ModelUpdateData) => void): Promise<void> {
    return this.mutate((data) => {
      const record = (data.models[modelKey(modelPath)] ??= {});
      change(record, data);
    });
  }

  // -------------------------------------------------------------- checksums

  /** Remember a checksum that was just verified, so the file is not read again for it. */
  async rememberChecksum(filePath: string, sha256: string): Promise<void> {
    const at = fileStamp(filePath);
    const sum = normalizeSha256(sha256);
    if (at && sum) await this.mutate((data) => void (data.checksums[path.resolve(filePath)] = { stamp: at.stamp, sha256: sum }));
  }

  /** The checksum of a file as it is now; reads the file only when it is not known. */
  private async checksumOf(filePath: string, options: { signal?: AbortSignal; onBytes?: (bytes: number) => void } = {}): Promise<string | undefined> {
    const known = this.knownChecksum(this.read(), filePath);
    if (known) return known;
    const before = fileStamp(filePath)?.stamp;
    if (!before) return undefined;
    const sha256 = await fileSha256(filePath, options);
    // A file that changed while it was read has no meaningful checksum.
    if (fileStamp(filePath)?.stamp !== before) return undefined;
    await this.rememberChecksum(filePath, sha256);
    return sha256;
  }

  private knownChecksum(data: ModelUpdateData, filePath: string): string | undefined {
    const known = data.checksums[path.resolve(filePath)];
    if (known && known.stamp === fileStamp(filePath)?.stamp) return known.sha256;
    return cachedBlobSha256(filePath);
  }

  /** The local files of a model, with the checksums known for them. */
  private localParts(data: ModelUpdateData, modelPath: string) {
    return listShardPaths(modelPath).map((file) => {
      const at = fileStamp(file);
      return { file, size: at?.size ?? 0, stamp: at?.stamp ?? "", sha256: this.knownChecksum(data, file) };
    });
  }

  /** Fingerprint of the local model, when every part's checksum is known. */
  localVersionId(modelPath: string, data = this.read()): string | undefined {
    const sums = this.localParts(data, modelPath).map((part) => part.sha256);
    return sums.every((sum): sum is string => !!sum) ? versionId(sums) : undefined;
  }

  // ---------------------------------------------------------------- checking

  sourceFor(modelPath: string, data = this.read()): HubSource | undefined {
    return data.models[modelKey(modelPath)]?.linked ?? hubSourceFromPath(modelPath, this.place());
  }

  /** Sources of many files, reading the saved data and the folders once. */
  sourcesFor(modelPaths: readonly string[]): Map<string, HubSource> {
    const { models } = this.read();
    const place = this.place();
    return new Map(modelPaths.flatMap((file) => {
      const source = models[modelKey(file)]?.linked ?? hubSourceFromPath(file, place);
      return source ? [[file, source] as const] : [];
    }));
  }

  /** The result of the last check, unless the file changed since. */
  resultFor(modelPath: string, data = this.read()): ModelUpdateResult | undefined {
    const result = data.models[modelKey(modelPath)]?.result;
    return result && result.stamp === this.localParts(data, modelPath).map((part) => part.stamp).join("|") ? result : undefined;
  }

  /**
   * Compare models with their repositories. Reads no model file: one whose size
   * equals the current version's is reported as "compare" until its checksum is
   * known. A model that could not be checked keeps its earlier result.
   */
  async check(
    modelPaths: readonly string[],
    options: {
      signal?: AbortSignal;
      onProgress?: (done: number, total: number) => void;
      /** These are all models, so the next daily check is a day away. */
      all?: boolean;
    } = {}
  ): Promise<{ checked: number; failed: Array<{ path: string; message: string }> }> {
    const start = this.read();
    const paths = [...new Set(modelPaths.map(modelKey))].filter((file) => !start.models[file]?.never);
    const results = new Map<string, ModelUpdateResult>();
    const failed: Array<{ path: string; message: string }> = [];
    const repos = new Map<string, Array<{ path: string; source: HubSource }>>();
    for (const file of paths) {
      const source = this.sourceFor(file, start);
      if (!source) {
        results.set(file, { status: "unknown-source", stamp: this.stampOf(start, file) });
        continue;
      }
      repos.set(source.modelId, [...(repos.get(source.modelId) ?? []), { path: file, source }]);
    }
    let done = results.size;
    options.onProgress?.(done, paths.length);
    const queue = [...repos];
    let refused: string | undefined;
    let answered = !queue.length;
    const worker = async () => {
      for (let next = queue.shift(); next; next = queue.shift()) {
        options.signal?.throwIfAborted();
        const [modelId, models] = next;
        try {
          if (refused) throw new Error(refused);
          const wanted = [...new Set(models.flatMap((model) => remoteShardPaths(model.source.filePath)))];
          const main = await this.hub.fileVersions(modelId, wanted);
          answered = true;
          let commits: Promise<string[]> | undefined;
          for (const model of models) {
            try {
              results.set(model.path, await this.checkOne(start, model.path, model.source, main,
                () => (commits ??= this.hub.commitIds(modelId))));
            } catch (err) {
              failed.push({ path: model.path, message: err instanceof Error ? err.message : String(err) });
            }
            options.onProgress?.(++done, paths.length);
          }
        } catch (err) {
          const linked = (file: string) => !!start.models[file]?.linked;
          // Too many requests: stop asking for the rest.
          if (err instanceof HubHttpError && err.status === 429) refused = "Hugging Face asked to slow down. Try again later.";
          for (const model of models) {
            // The folder looked like owner/repository, but there is none (HF answers 401 for that).
            if (err instanceof HubHttpError && [401, 404].includes(err.status) && !linked(model.path)) {
              results.set(model.path, { status: "unknown-source", stamp: this.stampOf(start, model.path) });
            } else {
              failed.push({ path: model.path, message: refused ?? (err instanceof Error ? err.message : String(err)) });
            }
            options.onProgress?.(++done, paths.length);
          }
        }
      }
    };
    await Promise.all(Array.from({ length: REPO_CONCURRENCY }, worker));
    await this.mutate((data) => {
      for (const [file, result] of results) (data.models[file] ??= {}).result = result;
      // Offline: try again at the next opportunity instead of tomorrow.
      if (options.all && answered) data.lastCheckedAt = Date.now();
    });
    return { checked: results.size, failed };
  }

  private stampOf(data: ModelUpdateData, modelPath: string): string {
    return this.localParts(data, modelPath).map((part) => part.stamp).join("|");
  }

  private async checkOne(
    data: ModelUpdateData,
    modelPath: string,
    source: HubSource,
    main: readonly HubFileVersion[],
    commits: () => Promise<string[]>
  ): Promise<ModelUpdateResult> {
    const paths = remoteShardPaths(source.filePath);
    const local = this.localParts(data, modelPath);
    const stamp = local.map((part) => part.stamp).join("|");
    const remote = versionOf(paths, main);
    if (!remote) return { status: "removed", source, stamp };
    const byChecksum = local.every((part) => part.sha256);
    const base = { source, remote, stamp, byChecksum };
    // Parts missing on disk, or a file linked to a split one.
    if (local.length !== remote.parts.length) return { ...base, status: "unknown-version" };
    const fits = (version: ModelVersion) => version.parts.every((part, i) =>
      part.size === local[i]!.size && (!local[i]!.sha256 || local[i]!.sha256 === part.sha256));
    if (fits(remote)) {
      return byChecksum ? { ...base, status: "current", localDate: remote.date } : { ...base, status: "compare" };
    }
    const earlier = data.models[modelKey(modelPath)]?.result;
    if (earlier?.stamp === stamp && earlier.remote?.id === remote.id && !!earlier.byChecksum === byChecksum &&
        earlier.source?.modelId === source.modelId && earlier.source.filePath === source.filePath &&
        (earlier.status === "update" || earlier.status === "unknown-version")) {
      return { ...base, status: earlier.status, localDate: earlier.localDate };
    }
    const dates: Array<string | undefined> = [];
    const order = await commits();
    let version = remote;
    let files = main.filter((file) => paths.includes(file.path));
    for (let i = 0; i < MAX_HISTORY; i++) {
      const at = Math.min(...files.map((file) => order.indexOf(file.commit || "")).map((index) => (index < 0 ? Infinity : index)));
      const before = order[at + 1];
      if (!before) break;
      files = await this.hub.fileVersions(source.modelId, paths, before);
      const older = versionOf(paths, files);
      if (!older) break;
      version = older;
      if (!fits(version)) continue;
      dates.push(version.date);
      // Without a checksum the size may fit several versions, and then the date is not known.
      if (byChecksum || dates.length > 1) break;
    }
    if (!dates.length) return { ...base, status: "unknown-version" };
    return { ...base, status: "update", ...(dates.length === 1 && dates[0] ? { localDate: dates[0] } : {}) };
  }

  /** Read the files whose checksum decides, then check the model again. */
  async compare(modelPath: string, options: { signal?: AbortSignal; onBytes?: (bytes: number) => void } = {}): Promise<void> {
    for (const file of listShardPaths(modelPath)) await this.checksumOf(file, options);
    const { failed } = await this.check([modelPath], { signal: options.signal });
    if (failed[0]) throw new Error(failed[0].message);
  }

  /** Bytes a {@link compare} would read. */
  bytesToCompare(modelPath: string, data = this.read()): number {
    return this.localParts(data, modelPath).reduce((sum, part) => sum + (part.sha256 ? 0 : part.size), 0);
  }

  // ------------------------------------------------------------- user choices

  link(modelPath: string, source: HubSource | undefined): Promise<void> {
    if (source && !(isHubRepoId(source.modelId) && isHubFilePath(source.filePath))) {
      throw new Error("Expected a Hugging Face owner/repository and a GGUF in it");
    }
    return this.edit(modelPath, (record) => {
      record.linked = source;
      delete record.result;
      delete record.never;
      delete record.skipped;
    });
  }

  neverCheck(modelPath: string, never: boolean): Promise<void> {
    return this.edit(modelPath, (record) => {
      if (never) record.never = true;
      else delete record.never;
      delete record.result;
    });
  }

  skip(modelPath: string, versionIdToSkip: string | undefined): Promise<void> {
    return this.edit(modelPath, (record) => void (record.skipped = versionIdToSkip));
  }

  hideNotice(modelPath: string, id: string): Promise<void> {
    return this.edit(modelPath, (record) => void (record.noticeHidden = id));
  }

  markSeen(modelPath: string): Promise<void> {
    return this.edit(modelPath, (record) => {
      for (const kept of record.kept ?? []) kept.seen = true;
    });
  }

  // ------------------------------------------------------- download and swap

  /** Every part really is in the Llama AIO models folder, not just linked from it. */
  canReplace(modelPath: string): boolean {
    const { modelsDir } = this.place();
    return [modelPath, ...listShardPaths(modelPath)].every((file) => isOwnedModelPath(file, modelsDir));
  }

  /**
   * Prepare a download of `version`: where its files go until they are
   * verified. The names do not end in `.gguf`, so no app takes them for models.
   * The local file must be a published version by its checksum: one that only
   * has the size of a version may hold the user's own edits.
   */
  async stage(modelPath: string, version: ModelVersion, keepOld: boolean): Promise<StagedUpdate> {
    if (!this.canReplace(modelPath)) throw new Error("Only files in the Llama AIO models folder are replaced.");
    const result = this.resultFor(modelPath);
    if (result?.status !== "update" || !result.byChecksum || result.remote?.id !== version.id) {
      throw new Error("The local file was not identified by its checksum as an older version.");
    }
    const local = listShardPaths(modelPath);
    if (local.length !== version.parts.length) throw new Error("The new version is split into a different number of files.");
    const staged: StagedUpdate = {
      state: "downloading",
      version,
      keepOld,
      originals: local.map((file) => fileStamp(file)?.stamp ?? ""),
      parts: version.parts.map((part, i) => {
        const dest = canonicalModelPath(local[i]!);
        return { dest, staged: `${dest}.update-${part.sha256.slice(0, 8)}`, size: part.size, sha256: part.sha256 };
      }),
    };
    const earlier = this.record(modelPath).staged;
    if (earlier?.swapping) throw new Error("The files of this model are being replaced right now.");
    if (earlier && earlier.version.id !== version.id) await this.discardStaged(modelPath);
    else if (earlier?.state === "ready") {
      // Downloaded before, for a local file that may have been another one.
      const ready = { ...earlier, keepOld, originals: staged.originals };
      await this.edit(modelPath, (record) => void (record.staged = ready));
      return ready;
    }
    await this.edit(modelPath, (record) => {
      record.staged = staged;
      delete record.skipped;
    });
    return staged;
  }

  setKeepOld(modelPath: string, keepOld: boolean): Promise<void> {
    return this.edit(modelPath, (record) => {
      if (record.staged && !record.staged.swapping && !record.staged.restore) record.staged.keepOld = keepOld;
    });
  }

  /** The local file is not the one that the waiting version was meant to replace. */
  stagedChanged(modelPath: string, data = this.read()): boolean {
    const staged = data.models[modelKey(modelPath)]?.staged;
    return staged?.state === "ready" && !staged.swapping && !this.originalsUnchanged(staged);
  }

  private originalsUnchanged(staged: StagedUpdate): boolean {
    return !!staged.originals && staged.parts.every((part, i) => (fileStamp(part.dest)?.stamp ?? "") === staged.originals![i]);
  }

  /**
   * Check the waiting files against their checksums; reads only those that
   * changed since they were verified. Returns the stamps they were checked with.
   */
  private async verifyStaged(staged: StagedUpdate): Promise<Map<string, string>> {
    const stamps = new Map<string, string>();
    for (const part of staged.parts) {
      if (staged.swapping && !exists(part.staged)) continue; // Moved before the interruption.
      const at = fileStamp(part.staged);
      if (at?.size !== part.size) throw new Error(`${path.basename(part.staged)} is missing or incomplete.`);
      // An older version that was kept without ever being identified has no checksum to match.
      if (part.sha256 && (await this.checksumOf(part.staged)) !== part.sha256) {
        throw new Error(`${path.basename(part.staged)} changed after its download and no longer matches its checksum.`);
      }
      stamps.set(part.staged, at.stamp);
    }
    return stamps;
  }

  /** Every part was downloaded and matched its checksum. */
  async markReady(modelPath: string): Promise<void> {
    const staged = this.record(modelPath).staged;
    if (!staged) throw new Error("This update was cancelled.");
    await this.verifyStaged(staged);
    await this.edit(modelPath, (record) => {
      if (record.staged) record.staged.state = "ready";
    });
  }

  /** Drop a version that is not in use yet. A kept one that was to be restored is kept again. */
  async discardStaged(modelPath: string): Promise<void> {
    const staged = this.record(modelPath).staged;
    if (!staged || staged.swapping) return;
    if (!staged.restore) {
      for (const part of staged.parts) {
        for (const file of [part.staged, `${part.staged}.partial`]) await fs.promises.rm(file, { force: true });
      }
    }
    await this.edit(modelPath, (record, data) => {
      if (staged.restore) {
        (record.kept ??= []).push(keptFrom(staged.version, staged.parts.map((part) => ({ dest: part.dest, file: part.staged }))));
      } else {
        for (const part of staged.parts) delete data.checksums[path.resolve(part.staged)];
      }
      delete record.staged;
    });
  }

  /** Models whose new version is complete and only waits for the file to be free. */
  readyToSwap(): string[] {
    return Object.entries(this.read().models)
      .filter(([, record]) => record.staged?.state === "ready")
      .map(([file]) => file);
  }

  /**
   * Put a complete new version in place. The path stays the same, so settings
   * and profiles stay with it. Either every part is swapped or none is; a swap
   * that a crash interrupted is finished by the next call. Both the new files
   * and the ones they replace must still be the ones that were checked.
   */
  async swap(modelPath: string): Promise<void> {
    if (this.record(modelPath).staged?.state !== "ready") return;
    // Two windows may open at the same time and both find the file ready.
    const release = await lockfile.lock(`${this.file}.swap`, {
      realpath: false, stale: 10_000, retries: { retries: 250, minTimeout: 10, maxTimeout: 50 },
    });
    try {
      await this.swapLocked(modelPath);
    } finally {
      await release();
    }
  }

  private async swapLocked(modelPath: string): Promise<void> {
    const staged = this.record(modelPath).staged;
    if (staged?.state !== "ready") return;
    const suffix = staged.swapping ?? `.previous-${Date.now().toString(36)}`;
    const oldFile = (dest: string) => `${dest}${suffix}`;
    let verified: Map<string, string>;
    try {
      verified = await this.verifyStaged(staged);
    } catch (err) {
      if (staged.swapping) this.rollBack(staged.parts, oldFile);
      await this.edit(modelPath, (record) => {
        delete record.staged?.swapping;
        // The current file is fine; only the new one has to be fetched again.
        if (record.staged && !record.staged.restore) record.staged.state = "downloading";
      });
      throw err;
    }
    const before = this.read();
    const oldResult = this.resultFor(modelPath, before);
    const requireUnchanged = () => {
      const { modelsDir } = this.place();
      if (!staged.parts.every((part) => isOwnedModelPath(part.dest, modelsDir))) {
        throw new Error("Only files in the Llama AIO models folder are replaced.");
      }
      if (!this.originalsUnchanged(staged)) {
        throw new Error("The model file changed after this update was started, so it was not replaced.");
      }
    };
    if (!staged.swapping) {
      requireUnchanged();
      await this.edit(modelPath, (record) => {
        if (record.staged) record.staged.swapping = suffix;
      });
    }
    const undo: Array<() => void> = [];
    const rename = (from: string, to: string) => {
      fs.renameSync(from, to);
      undo.push(() => fs.renameSync(to, from));
    };
    try {
      // Again, with nothing awaited between this and the first rename.
      if (!staged.swapping) requireUnchanged();
      for (const [file, stamp] of verified) {
        if (fileStamp(file)?.stamp !== stamp) throw new Error(`${path.basename(file)} changed while it was being checked.`);
      }
      for (const part of staged.parts) {
        if (!exists(part.staged)) continue; // Moved before the interruption.
        if (exists(part.dest) && exists(oldFile(part.dest))) {
          throw new Error(`${path.basename(part.dest)} was added while its update was interrupted. Move it elsewhere and try again.`);
        }
        if (exists(part.dest) && !exists(oldFile(part.dest))) rename(part.dest, oldFile(part.dest));
        rename(part.staged, part.dest);
      }
    } catch (err) {
      for (const step of undo.reverse()) step();
      // An interrupted swap stays marked: some parts were already moved earlier.
      if (!staged.swapping) await this.edit(modelPath, (record) => void delete record.staged?.swapping);
      throw err;
    }
    const old = staged.parts.map((part) => ({ dest: part.dest, file: oldFile(part.dest) })).filter((part) => exists(part.file));
    // Deleting is the last step: until here the old version can be put back.
    // Only what the user agreed to lose is deleted, also after an interruption.
    const agreed = old.length === staged.parts.length && old.every((part, i) => fileStamp(part.file)?.stamp === staged.originals?.[i]);
    const keepOld = staged.keepOld || !agreed;
    if (!keepOld) for (const part of old) await fs.promises.rm(part.file, { force: true });
    await this.edit(modelPath, (record, data) => {
      // A renamed file keeps its stamp. If it differs, nobody knows the checksum.
      const moveSum = (from: string, to: string) => {
        const known = data.checksums[path.resolve(from)];
        delete data.checksums[path.resolve(from)];
        delete data.checksums[path.resolve(to)];
        if (known && known.stamp === fileStamp(to)?.stamp) data.checksums[path.resolve(to)] = known;
      };
      if (keepOld && old.length === staged.parts.length) {
        old.forEach((part) => moveSum(part.dest, part.file));
        const sums = old.map((part) => data.checksums[path.resolve(part.file)]?.sha256);
        const known = sums.every((sum): sum is string => !!sum) ? sums : undefined;
        const kept = keptFrom(undefined, old);
        kept.date = oldResult?.localDate;
        if (known) {
          kept.version = {
            id: versionId(known), sizeBytes: kept.sizeBytes, date: kept.date,
            parts: staged.parts.map((part, i) => ({
              path: staged.version.parts[i]!.path, size: fileStamp(old[i]!.file)?.size ?? 0, sha256: known[i]!,
            })),
          };
        }
        (record.kept ??= []).push(kept);
      }
      staged.parts.forEach((part) => moveSum(part.staged, part.dest));
      const stamp = staged.parts.map((part) => fileStamp(part.dest)?.stamp ?? "").join("|");
      const remote = oldResult?.remote ?? record.result?.remote;
      if (record.result && remote) {
        // Going back to an older version must not offer the newer one again at once.
        const current = remote.id === staged.version.id;
        if (current) delete record.skipped;
        else if (staged.restore) record.skipped = remote.id;
        record.result = {
          ...record.result, remote, status: current ? "current" : "update", localDate: staged.version.date, stamp,
          byChecksum: staged.parts.every((part) => data.checksums[path.resolve(part.dest)]?.sha256 === part.sha256),
        };
        // The new file is known by its checksum or, for an unidentified kept version, not at all.
        if (!record.result.byChecksum && staged.parts.every((part) => part.sha256)) delete record.result;
      }
      delete record.staged;
    });
    for (const part of staged.parts) invalidateModelCapabilitiesCache(part.dest);
    invalidateModelLibraryCache();
  }

  /** Undo the part of an interrupted swap that was done. */
  private rollBack(parts: StagedUpdate["parts"], oldFile: (dest: string) => string): void {
    for (const part of parts) {
      if (!exists(oldFile(part.dest))) continue;
      if (exists(part.dest)) {
        if (exists(part.staged)) throw new Error(`${path.basename(part.dest)} was added while its update was interrupted. Move it elsewhere and try again.`);
        fs.renameSync(part.dest, part.staged);
      }
      fs.renameSync(oldFile(part.dest), part.dest);
    }
  }

  /** Go back to a version that was kept: it takes the place of the current one at the next {@link swap}. */
  async restore(modelPath: string, keptId: string): Promise<void> {
    const record = this.record(modelPath);
    const kept = record.kept?.find((entry) => entry.id === keptId);
    if (!kept) throw new Error("That version is no longer on disk.");
    if (record.staged?.swapping) throw new Error("The files of this model are being replaced right now.");
    const missing = kept.parts.find((part) => !exists(part.file));
    if (missing) throw new Error(`${path.basename(missing.file)} is no longer on disk.`);
    if (record.staged) await this.discardStaged(modelPath);
    await this.edit(modelPath, (current) => {
      current.kept = current.kept?.filter((entry) => entry.id !== keptId);
      const parts = kept.parts.map((part, i) => ({
        dest: part.dest, staged: part.file, size: fileStamp(part.file)?.size ?? 0, sha256: kept.version?.parts[i]?.sha256 ?? "",
      }));
      current.staged = {
        state: "ready", restore: true, keepOld: true, parts,
        originals: parts.map((part) => fileStamp(part.dest)?.stamp ?? ""),
        version: kept.version ?? {
          id: `kept-${kept.id}`, sizeBytes: kept.sizeBytes, date: kept.date,
          parts: parts.map((part) => ({ path: listingBaseName(part.dest), size: part.size, sha256: "" })),
        },
      };
    });
  }

  async deleteKept(modelPath: string, keptId: string): Promise<void> {
    const kept = this.record(modelPath).kept?.find((entry) => entry.id === keptId);
    if (!kept) return;
    for (const part of kept.parts) await fs.promises.rm(part.file, { force: true });
    await this.edit(modelPath, (record, data) => {
      record.kept = record.kept?.filter((entry) => entry.id !== keptId);
      for (const part of kept.parts) delete data.checksums[path.resolve(part.file)];
    });
  }

  /** Forget files and models that are gone, except models with a kept old version. */
  async prune(): Promise<void> {
    const data = this.read();
    // Without its folder it may be on a drive that is not connected right now.
    const removed = (file: string) => !exists(file) && exists(path.dirname(file));
    const gone = (file: string, record: ModelUpdateRecord) => removed(file) && !record.staged && !record.kept?.length;
    const keptGone = (kept: KeptVersion) => kept.parts.every((part) => removed(part.file));
    if (!Object.keys(data.checksums).some(removed) &&
        !Object.entries(data.models).some(([file, record]) => gone(file, record) || record.kept?.some(keptGone))) return;
    await this.mutate((current) => {
      for (const file of Object.keys(current.checksums)) if (removed(file)) delete current.checksums[file];
      for (const [file, record] of Object.entries(current.models)) {
        if (record.kept) record.kept = record.kept.filter((kept) => !keptGone(kept));
        if (gone(file, record)) delete current.models[file];
      }
    });
  }
}

function keptFrom(version: ModelVersion | undefined, parts: KeptVersion["parts"]): KeptVersion {
  return {
    id: parts[0]!.file.split("-").pop() || Date.now().toString(36),
    parts,
    sizeBytes: parts.reduce((sum, part) => sum + (fileStamp(part.file)?.size ?? 0), 0),
    ...(version?.date ? { date: version.date } : {}),
    ...(version?.parts.every((part) => part.sha256) ? { version } : {}),
  };
}

/** Bytes free on the disk that holds `dir`, or undefined when it cannot be told. */
export async function freeDiskBytes(dir: string): Promise<number | undefined> {
  for (let at = path.resolve(dir); ; at = path.dirname(at)) {
    try {
      const st = await fs.promises.statfs(at);
      return st.bavail * st.bsize;
    } catch {
      if (path.dirname(at) === at) return undefined;
    }
  }
}

/**
 * The file of a repository listing that a local file was probably downloaded
 * from: same name, else the only one of the same size.
 */
export function matchHubFile<T extends { path: string; size: number }>(modelPath: string, sizeBytes: number, files: readonly T[]): T | undefined {
  const name = listingBaseName(modelPath).toLowerCase();
  const named = files.filter((file) => listingBaseName(file.path).toLowerCase() === name);
  if (named.length) return named.find((file) => file.size === sizeBytes) ?? named[0];
  const sized = files.filter((file) => file.size === sizeBytes && remoteShardPaths(file.path).length === 1);
  return sized.length === 1 ? sized[0] : undefined;
}
