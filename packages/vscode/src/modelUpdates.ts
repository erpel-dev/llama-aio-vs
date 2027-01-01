/**
 * New versions of local GGUFs: the daily check, downloads and what the sidebar
 * shows about them. The rules (what counts as an update, how files are swapped)
 * live in core's `ModelUpdates`.
 */
import * as fs from "fs";
import * as path from "path";
import * as vscode from "vscode";
import {
  buildLibraryGroupsAsync,
  canonicalModelPath,
  discoverModelRoots,
  DownloadAbortError,
  downloadManager,
  fileSha256,
  formatModelSize,
  freeDiskBytes,
  GatedDownloadError,
  getModelsDir,
  hiddenModelPaths,
  huggingfaceModelPage,
  huggingfaceUrl,
  invalidateModelLibraryCache,
  isHubRepoId,
  isOwnedModelPath,
  friendlyModelTitle,
  listLocalModelEntries,
  listShardPaths,
  matchHubFile,
  MODEL_UPDATE_INTERVAL_MS,
  ModelUpdates,
  partialDownloadPath,
  resolveHfToken,
  sameModelFile,
  withoutHiddenModels,
  withRecentExternalModels,
  type HuggingFaceClient,
  type ModelUpdateData,
  type ModelVersion,
  type ProcessManager,
  type SettingsStore,
} from "@llama-aio/core";
import type { ModelUpdateAction, ModelUpdateItem, ToWebviewMessage } from "./webview/protocol";

export interface ModelUpdateHost {
  post: (msg: ToWebviewMessage) => void;
  /** Rescan the library and refresh every page. */
  refresh: () => Promise<void>;
  selectModel: (filePath: string) => Promise<void>;
}

interface Tracked {
  path: string;
  sizeBytes: number;
  source: string;
  owned: boolean;
}

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e));
const quiet = (e: unknown) => e instanceof DownloadAbortError || e instanceof GatedDownloadError;
const short = (sha256: string | undefined) => (sha256 ? sha256.slice(0, 10) : undefined);

export class ModelUpdateController {
  readonly updates: ModelUpdates;
  private checking?: { done: number; total: number };
  private comparing?: { name: string; done: number; total: number; abort: AbortController };
  private error?: string;
  private readonly fileErrors = new Map<string, string>();
  private readonly swapProblems = new Map<string, string>();
  /** Models with an update request that is being worked on in this window. */
  private readonly running = new Set<string>();
  private postTimer?: ReturnType<typeof setTimeout>;
  /** Model files are read one after another; Stop also drops the ones that wait. */
  private reads: Promise<unknown> = Promise.resolve();
  private readStops = 0;
  /** Verified checksums that are being written down. */
  private remembering: Promise<unknown> = Promise.resolve();

  constructor(
    private readonly hf: HuggingFaceClient,
    private readonly store: SettingsStore,
    private readonly processManager: ProcessManager,
    private readonly host: ModelUpdateHost,
    stateFile?: string
  ) {
    this.updates = new ModelUpdates(hf, () => ({
      modelsDir: this.modelsDir(),
      roots: discoverModelRoots(this.store.getConfig()),
    }), stateFile);
    // Every checksum the downloader verifies is one the user need not wait for later.
    downloadManager.onVerified = (dest, sha256) => {
      const saved = this.updates.rememberChecksum(dest, sha256).catch(() => undefined);
      this.remembering = Promise.all([this.remembering, saved]);
    };
  }

  dispose(): void {
    clearTimeout(this.postTimer);
    this.comparing?.abort.abort();
  }

  private modelsDir(): string {
    return getModelsDir(this.store.getConfig());
  }

  // ------------------------------------------------------------------- view

  /** Library models except hidden ones, and the projectors and drafters beside them in the Llama AIO folder. */
  private async tracked(): Promise<Tracked[]> {
    const config = this.store.getConfig();
    const recent = [this.store.getState().selectedModelPath, ...(config.get<string[]>("recentModels") || [])];
    const entries = withoutHiddenModels(withRecentExternalModels(listLocalModelEntries(config), recent), hiddenModelPaths(config));
    const groups = await buildLibraryGroupsAsync(entries, this.modelsDir());
    const out = new Map<string, Tracked>();
    for (const group of groups) {
      for (const quant of group.quants) {
        out.set(path.resolve(quant.path), { path: quant.path, sizeBytes: quant.sizeBytes, source: quant.source, owned: quant.owned });
      }
      for (const file of group.companions) {
        if (out.has(path.resolve(file.path)) || !isOwnedModelPath(file.path, this.modelsDir())) continue;
        out.set(path.resolve(file.path), { path: file.path, sizeBytes: file.sizeBytes, source: group.source, owned: true });
      }
    }
    return [...out.values()];
  }

  /** Files the local server has open right now. */
  private filesInUse(): string[] {
    const status = this.processManager.getStatus();
    if (!status.running && !status.starting) return [];
    const launched = this.processManager.getLaunchedConfig();
    const load = launched?.loadSettings;
    return [status.modelPath || launched?.modelPath || this.store.getState().selectedModelPath,
      load?.mmprojPath, load?.draftModelPath, load?.plePath].filter((file): file is string => !!file);
  }

  /** The library lists it under the Llama AIO folder, but replacing it would write somewhere else. */
  private isLinked(model: string): boolean {
    const inside = path.relative(path.resolve(this.modelsDir()), path.resolve(model));
    return !!inside && inside.split(path.sep)[0] !== ".." && !path.isAbsolute(inside) && !this.updates.canReplace(model);
  }

  private item(model: Tracked, data: ModelUpdateData, inUse: string[]): ModelUpdateItem {
    const record = data.models[path.resolve(model.path)] ?? {};
    const result = this.updates.resultFor(model.path, data);
    const source = this.updates.sourceFor(model.path, data);
    const next = result?.remote;
    const staged = record.staged;
    const live = this.running.has(path.resolve(model.path)) ||
      this.jobsFor(model.path).some((job) => job.state !== "done" && job.state !== "cancelled");
    return {
      path: model.path,
      name: path.basename(model.path),
      status: record.never ? "never" : result?.status ?? "unchecked",
      skipped: !!next && record.skipped === next.id,
      noticeHidden: !!next && record.noticeHidden === next.id,
      selected: sameModelFile(model.path, this.store.getState().selectedModelPath),
      loaded: inUse.some((file) => sameModelFile(file, model.path)),
      owned: model.owned,
      linked: this.isLinked(model.path),
      source: model.source,
      repo: source?.modelId,
      repoUrl: source && huggingfaceModelPage(source.modelId),
      sizeBytes: model.sizeBytes,
      sizeLabel: formatModelSize(model.sizeBytes),
      date: result?.localDate,
      checksum: short(this.updates.localVersionId(model.path, data)),
      next: next && {
        id: next.id, date: next.date, sizeBytes: next.sizeBytes, sizeLabel: formatModelSize(next.sizeBytes), checksum: short(next.id)!,
      },
      compareBytes: result?.status === "compare" ? this.updates.bytesToCompare(model.path, data) : 0,
      stage: staged && {
        state: staged.state === "ready" ? "ready" : live ? "downloading" : "stopped",
        keepOld: staged.keepOld,
        restore: !!staged.restore,
        date: staged.version.date,
        changed: this.updates.stagedChanged(model.path, data),
        problem: this.swapProblems.get(path.resolve(model.path)),
      },
      kept: (record.kept ?? []).filter((kept) => kept.parts.some((part) => fs.existsSync(part.file)))
        .map((kept) => ({ id: kept.id, date: kept.date, sizeLabel: formatModelSize(kept.sizeBytes), seen: !!kept.seen })),
      error: this.fileErrors.get(path.resolve(model.path)),
    };
  }

  async postView(): Promise<void> {
    clearTimeout(this.postTimer);
    this.postTimer = undefined;
    const data = this.updates.read();
    const tracked = await this.tracked();
    const known = new Set(tracked.map((model) => path.resolve(model.path)));
    // A deleted model whose old version is still on disk must stay reachable.
    for (const [file, record] of Object.entries(data.models)) {
      if (!known.has(file) && record.kept?.length && !fs.existsSync(file)) {
        tracked.push({ path: file, sizeBytes: 0, source: "Llama AIO", owned: true });
      }
    }
    const inUse = this.filesInUse();
    this.host.post({
      type: "modelUpdates",
      view: {
        lastCheckedAt: data.lastCheckedAt,
        checking: this.checking,
        comparing: this.comparing && { name: this.comparing.name, done: this.comparing.done, total: this.comparing.total },
        error: this.error,
        items: tracked.map((model) => this.item(model, data, inUse)),
      },
    });
  }

  private jobStates = "";

  /** A download row was added, finished or dismissed. */
  downloadsChanged(): void {
    const states = downloadManager.list().filter((job) => job.updates).map((job) => `${job.id}:${job.state}`).join();
    if (states === this.jobStates) return;
    this.jobStates = states;
    this.postSoon();
  }

  /** For progress: at most a few posts a second. */
  private postSoon(): void {
    this.postTimer ??= setTimeout(() => void this.postView().catch(() => undefined), 300);
  }

  // ------------------------------------------------------------------ checks

  /** The daily check, called every so often. It only tells; it never downloads. */
  async tick(now = Date.now()): Promise<void> {
    if (this.store.getConfig().get<boolean>("checkModelUpdates") === false || this.checking) return;
    // Another window may have checked meanwhile: the time is in the shared file.
    if (now - (this.updates.read().lastCheckedAt ?? 0) < MODEL_UPDATE_INTERVAL_MS) return;
    await this.check();
  }

  async check(): Promise<{ updates: number; failed: number }> {
    if (this.checking) return { updates: 0, failed: 0 };
    this.checking = { done: 0, total: 0 };
    this.error = undefined;
    try {
      await this.postView();
      await this.updates.prune();
      const paths = (await this.tracked()).map((model) => model.path);
      const { failed } = await this.updates.check(paths, {
        all: true,
        onProgress: (done, total) => {
          this.checking = { done, total };
          this.postSoon();
        },
      });
      this.fileErrors.clear();
      for (const entry of failed) this.fileErrors.set(path.resolve(entry.path), entry.message);
      if (failed.length) {
        this.error = `${failed.length === 1 ? "1 file" : `${failed.length} files`} could not be checked: ${failed[0]!.message}`;
      }
      const data = this.updates.read();
      const updates = paths.filter((file) => {
        const result = this.updates.resultFor(file, data);
        return result?.status === "update" && data.models[path.resolve(file)]?.skipped !== result.remote?.id;
      }).length;
      return { updates, failed: failed.length };
    } finally {
      this.checking = undefined;
      await this.postView();
    }
  }

  /** Read the files whose checksum is not known and check them again. False when the user stopped it. */
  private compare(paths: string[]): Promise<boolean> {
    const stops = this.readStops;
    const run = this.reads.then(() => stops === this.readStops && this.readAndCheck(paths));
    this.reads = run.catch(() => undefined);
    return run;
  }

  private async readAndCheck(paths: string[]): Promise<boolean> {
    const total = paths.reduce((sum, file) => sum + this.updates.bytesToCompare(file), 0);
    const job = (this.comparing = { name: "", done: 0, total, abort: new AbortController() });
    try {
      for (const file of paths) {
        job.name = path.basename(file);
        this.postSoon();
        await this.updates.compare(file, {
          signal: job.abort.signal,
          onBytes: (bytes) => {
            job.done += bytes;
            this.postSoon();
          },
        });
      }
      return true;
    } catch (e) {
      if (!job.abort.signal.aborted) throw e;
      return false;
    } finally {
      this.comparing = undefined;
      await this.postView();
    }
  }

  // ----------------------------------------------------------- user requests

  async handle(msg: ModelUpdateAction): Promise<void> {
    try {
      await this.run(msg);
    } catch (e) {
      if (!quiet(e)) void vscode.window.showErrorMessage(`Llama AIO: ${messageOf(e)}`);
      await this.postView();
    }
  }

  private async run(msg: ModelUpdateAction): Promise<void> {
    switch (msg.action) {
      case "check": await this.check(); return;
      case "compare": await this.compare(await this.known(msg.paths)); return;
      case "stopCompare":
        this.readStops++;
        this.comparing?.abort.abort();
        return;
      case "updateAll": return this.updateAll();
    }
    const [model] = await this.known([msg.path]);
    if (!model) return;
    switch (msg.action) {
      case "review": return this.review(model);
      case "update": return this.update(model, msg.keepOld);
      case "find": return this.find(model);
      case "link": return this.link(model, msg.repo, msg.file);
      case "hide": {
        const id = this.updates.resultFor(model)?.remote?.id;
        if (id) await this.updates.hideNotice(model, id);
        break;
      }
      case "skip": await this.updates.skip(model, this.updates.resultFor(model)?.remote?.id); break;
      case "unskip": await this.updates.skip(model, undefined); break;
      case "never": await this.updates.neverCheck(model, true); break;
      case "watch":
        await this.updates.neverCheck(model, false);
        await this.updates.check([model]);
        break;
      case "discard": await this.discard(model); break;
      case "keepOld": await this.updates.setKeepOld(model, msg.keepOld); break;
      case "swap": await this.trySwap(model); break;
      case "recheck":
        await this.compare([model]);
        await this.postView();
        return this.review(model);
      case "seen": await this.updates.markSeen(model); break;
      case "restore":
        await this.updates.restore(model, msg.id);
        await this.trySwap(model);
        break;
      case "deleteKept": await this.deleteKept(model, msg.id); break;
    }
    await this.postView();
  }

  /** Paths come from the page: only ones it was shown are acted on. */
  private async known(paths: unknown[]): Promise<string[]> {
    const data = this.updates.read();
    const tracked = await this.tracked();
    return paths.filter((file): file is string => typeof file === "string" &&
      (tracked.some((model) => sameModelFile(model.path, file)) || !!data.models[path.resolve(file)]));
  }

  /** Details that cost a request or a disk read, only for the panel that shows them. */
  private async review(model: string): Promise<void> {
    const result = this.updates.resultFor(model);
    const { source, remote } = result ?? {};
    if (!source || !remote) return;
    const free = await freeDiskBytes(path.dirname(model));
    const details = { type: "modelUpdateDetails" as const, path: model, id: remote.id, freeLabel: free === undefined ? "" : formatModelSize(free) };
    const first = remote.parts[0]!;
    const header = await this.hf.compareHeader(model, source.modelId, first.path, remote.commit || "main", first.size).catch(() => undefined);
    this.host.post({
      ...details,
      // The tensor table of a split model is spread over its parts, and only the first was read.
      header: header && { ...header, tensors: remote.parts.length > 1 ? undefined : header.tensors },
    });
  }

  private async find(model: string): Promise<void> {
    const send = (candidates: Extract<ToWebviewMessage, { type: "modelUpdateSources" }>["candidates"], error?: string) =>
      this.host.post({ type: "modelUpdateSources", path: model, candidates, error });
    try {
      const size = fs.statSync(model).size;
      const name = friendlyModelTitle(undefined, model) || path.basename(model, ".gguf");
      const stem = path.basename(model).replace(/(-\d{5}-of-\d{5})?\.gguf$/i, "").replace(/[-_.](I?Q\d\w*|F16|BF16|F32)$/i, "");
      const hits = new Set<string>();
      for (const query of new Set([stem, name.replace(/\s+/g, "-")])) {
        for (const hit of await this.hf.searchGgufModels(query, 15)) if (isHubRepoId(hit.id)) hits.add(hit.id);
      }
      const known = this.updates.localVersionId(model);
      const listings = await Promise.all([...hits].slice(0, 12).map(async (repo) => ({
        repo, file: matchHubFile(model, size, await this.hf.listGgufFiles(repo).catch(() => [])),
      })));
      const rank = { checksum: 0, size: 1, name: 2 };
      send(listings.flatMap(({ repo, file }) => file ? [{
        repo, file: file.path, sizeLabel: formatModelSize(file.size),
        match: known && file.sha256 === known ? "checksum" as const : file.size === size ? "size" as const : "name" as const,
      }] : []).sort((a, b) => rank[a.match] - rank[b.match]).slice(0, 6));
    } catch (e) {
      send([], messageOf(e));
    }
  }

  private async link(model: string, repoArg: string, fileArg?: string): Promise<void> {
    const repo = String(repoArg).trim().replace(/^https?:\/\/(www\.)?huggingface\.co\//i, "").split(/[/?#]/).slice(0, 2).join("/");
    if (!isHubRepoId(repo)) throw new Error("Enter the repository as owner/name, for example unsloth/Qwen3-0.6B-GGUF.");
    const files = await this.hf.listGgufFiles(repo);
    const file = fileArg ? files.find((entry) => entry.path === fileArg) : matchHubFile(model, fs.statSync(model).size, files);
    if (!file) throw new Error(`${repo} has no file named ${path.basename(model)}.`);
    await this.updates.link(model, { modelId: repo, filePath: file.path });
    await this.updates.check([model]);
    await this.postView();
    // The library's Hugging Face link and "In library" marks follow the source.
    await this.host.refresh();
  }

  private async deleteKept(model: string, id: string): Promise<void> {
    const kept = this.updates.record(model).kept?.find((entry) => entry.id === id);
    if (!kept) return;
    const choice = await vscode.window.showWarningMessage(
      `Delete the old version of ${path.basename(model)} (${formatModelSize(kept.sizeBytes)})? It is deleted permanently.`,
      { modal: true }, "Delete");
    if (choice === "Delete") await this.updates.deleteKept(model, id);
  }

  // --------------------------------------------------------------- downloads

  private jobsFor(model: string) {
    return downloadManager.list().filter((job) => job.updates && sameModelFile(job.updates, model));
  }

  /** Bytes still to come for these files. */
  private missingBytes(parts: Array<{ dest: string; size: number }>): number {
    return parts.reduce((sum, part) => {
      for (const file of [part.dest, partialDownloadPath(part.dest)]) {
        try {
          return sum + Math.max(0, part.size - fs.statSync(file).size);
        } catch {
          // Not there: look at the next one.
        }
      }
      return sum + part.size;
    }, 0);
  }

  private async requireSpace(dir: string, bytes: number): Promise<void> {
    const free = await freeDiskBytes(dir);
    if (free !== undefined && bytes > free) {
      throw new Error(`Not enough disk space: ${formatModelSize(bytes)} needed, ${formatModelSize(free)} free.`);
    }
  }

  /** One job per file. They finish together: when one fails, the others pause and keep what they have. */
  private async download(model: string, modelId: string, version: ModelVersion, dests: string[]): Promise<void> {
    const jobs = version.parts.map((part, i) => downloadManager.enqueue({
      label: `Update: ${path.basename(part.path)}`,
      dest: dests[i]!,
      // Pinned, so a file replaced during the download cannot mix two versions.
      url: huggingfaceUrl(`/${modelId}/resolve/${version.commit || "main"}/${part.path}`),
      token: resolveHfToken(this.store),
      expectedSize: part.size,
      expectedSha256: part.sha256,
      gatedPageUrl: huggingfaceModelPage(modelId),
      modelId,
      filePath: part.path,
      updates: model,
    }));
    try {
      await Promise.all(jobs.map((job) => job.done));
    } catch (e) {
      for (const job of jobs) {
        if (e instanceof DownloadAbortError) downloadManager.cancel(job.job.id);
        else downloadManager.pause(job.job.id);
      }
      throw e;
    }
  }

  async update(model: string, keepOld: boolean): Promise<void> {
    const key = path.resolve(model);
    if (this.running.has(key)) return;
    this.running.add(key);
    try {
      // The repository may have changed since the check.
      const { failed } = await this.updates.check([model]);
      if (failed[0]) throw new Error(failed[0].message);
      const owned = this.updates.canReplace(model);
      if (!owned && this.isLinked(model)) {
        throw new Error(`${path.basename(model)} is a link to a file outside the Llama AIO folder, so it is not replaced.`);
      }
      let result = this.updates.resultFor(model);
      // The size alone does not tell an older version from one the user edited.
      if (owned && result?.status === "update" && !result.byChecksum) {
        if (!(await this.compare([model]))) return;
        result = this.updates.resultFor(model);
      }
      if (result?.status !== "update" || !result.remote || !result.source) {
        void vscode.window.showInformationMessage(result?.status === "unknown-version"
          ? `Llama AIO: ${path.basename(model)} matches no version in its repository. It may have been edited, so it was not updated.`
          : `Llama AIO: there is no update for ${path.basename(model)} any more.`);
        return;
      }
      if (owned) await this.replace(model, result.source.modelId, result.remote, keepOld);
      else await this.downloadBeside(model, result.source.modelId, result.remote);
    } finally {
      this.running.delete(key);
      await this.postView();
    }
  }

  private async replace(model: string, modelId: string, version: ModelVersion, keepOld: boolean): Promise<void> {
    const staged = await this.updates.stage(model, version, keepOld);
    if (staged.state !== "ready") {
      const parts = staged.parts.map((part) => ({ dest: part.staged, size: part.size }));
      await this.requireSpace(path.dirname(parts[0]!.dest), this.missingBytes(parts));
      await this.postView();
      try {
        await this.download(model, modelId, version, parts.map((part) => part.dest));
      } catch (e) {
        if (e instanceof DownloadAbortError) await this.discard(model);
        throw e;
      }
      await this.remembering;
      await this.updates.markReady(model);
    }
    this.swapProblems.delete(path.resolve(model));
    await this.trySwap(model);
  }

  /** A file that another app manages stays as it is; the new version goes to the Llama AIO folder. */
  private async downloadBeside(model: string, modelId: string, version: ModelVersion): Promise<void> {
    const dests = version.parts.map((part) => this.hf.localDestFor(modelId, part.path));
    for (const [i, dest] of dests.entries()) {
      if (!fs.existsSync(dest)) continue;
      // A part that an earlier attempt finished is fine; another version is the user's own copy.
      const part = version.parts[i]!;
      if (fs.statSync(dest).size === part.size && (await fileSha256(dest)) === part.sha256) continue;
      throw new Error(`Your Llama AIO folder already has another version of ${path.basename(dest)}. Update that one instead.`);
    }
    await this.requireSpace(this.modelsDir(), this.missingBytes(dests.map((dest, i) => ({ dest, size: version.parts[i]!.size }))));
    await this.postView();
    await this.download(model, modelId, version, dests);
    const dest = dests[0]!;
    const wasSelected = sameModelFile(model, this.store.getState().selectedModelPath);
    await this.store.copyModelSettings(model, dest);
    await this.updates.skip(model, version.id);
    invalidateModelLibraryCache();
    await this.updates.check([dest]);
    if (wasSelected) await this.host.selectModel(dest);
    else await this.host.refresh();
    void vscode.window.showInformationMessage(
      `Llama AIO: the new version of ${path.basename(dest)} is in the Llama AIO folder and has your settings and profiles. The other app's file was not changed.`);
  }

  private async updateAll(): Promise<void> {
    const data = this.updates.read();
    const inUse = this.filesInUse();
    const todo = (await this.tracked()).map((model) => this.item(model, data, inUse))
      .filter((item) => item.status === "update" && !item.skipped && !item.linked && (!item.stage || item.stage.state === "stopped"));
    if (!todo.length) return;
    const keep = "Update and keep old versions";
    const drop = "Update and delete old versions";
    const bytes = todo.reduce((sum, item) => sum + (item.next?.sizeBytes ?? 0), 0);
    const others = todo.filter((item) => !item.owned).length;
    const choice = await vscode.window.showWarningMessage(
      `Download ${todo.length} new version${todo.length === 1 ? "" : "s"}, up to ${formatModelSize(bytes)}?`,
      {
        modal: true,
        detail: todo.map((item) => `${item.name} · ${item.next?.sizeLabel}`).join("\n") +
          "\n\nEach file is replaced only after its download passes its checksum. Files whose own checksum is not known yet are read first; one that matches no published version is left alone." +
          (others ? ` ${others === 1 ? "One file belongs" : `${others} files belong`} to another app and stays as it is; the new version is saved in the Llama AIO folder.` : ""),
      },
      keep, drop);
    if (choice !== keep && choice !== drop) return;
    await this.requireSpace(this.modelsDir(), bytes);
    const results = await Promise.allSettled(todo.map((item) => this.update(item.path, choice === keep)));
    const failure = results.find((r): r is PromiseRejectedResult => r.status === "rejected" && !quiet(r.reason));
    if (failure) throw failure.reason;
  }

  /** Retry of a failed row in the download list. */
  async retry(model: string): Promise<void> {
    try {
      await this.update(model, this.updates.record(model).staged?.keepOld ?? true);
    } catch (e) {
      if (!quiet(e)) void vscode.window.showErrorMessage(`Llama AIO: ${messageOf(e)}`);
    }
  }

  private async discard(model: string): Promise<void> {
    for (const job of this.jobsFor(model)) downloadManager.cancel(job.id);
    const parts = this.updates.record(model).staged?.parts ?? [];
    // Windows cannot delete a file whose writer is still closing.
    for (let i = 0; i < 50 && parts.some((part) => downloadManager.isPartialInUse(partialDownloadPath(part.staged))); i++) {
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    for (const part of parts) {
      const partial = partialDownloadPath(part.staged);
      if (!fs.existsSync(partial)) continue;
      if (!(await downloadManager.removePartialIfIdle(partial, () => fs.promises.rm(partial, { force: true })))) {
        throw new Error("Another window is downloading this update. Cancel it there.");
      }
    }
    this.swapProblems.delete(path.resolve(model));
    await this.updates.discardStaged(model);
  }

  /** The user deleted these files: a new version of them is not wanted either. Kept old versions stay listed. */
  async forget(files: readonly string[]): Promise<void> {
    for (const [model, record] of Object.entries(this.updates.read().models)) {
      if (record.staged && files.some((file) => sameModelFile(file, canonicalModelPath(model)) || sameModelFile(file, model))) {
        await this.discard(model);
      }
    }
  }

  // -------------------------------------------------------------------- swap

  /** Put a finished download in place now, unless the server has the file open. */
  private async trySwap(model: string): Promise<void> {
    const parts = [model, ...listShardPaths(model)];
    await this.processManager.refreshStatus();
    if (this.filesInUse().some((file) => parts.some((part) => sameModelFile(file, part)))) return;
    await this.swap(model);
    await this.host.refresh();
  }

  private async swap(model: string): Promise<boolean> {
    const key = path.resolve(model);
    try {
      await this.updates.swap(model);
      this.swapProblems.delete(key);
    } catch (e) {
      const busy = ["EBUSY", "EPERM", "EACCES"].includes((e as NodeJS.ErrnoException)?.code || "");
      this.swapProblems.set(key, busy ? "Another program is using the file. Close it and try again." : messageOf(e));
      return false;
    }
    if (sameModelFile(model, this.store.getState().selectedModelPath)) {
      // Same path, new header: refresh what is known about the model and keep its settings.
      await this.store.applySelectedModel(this.store.getState().selectedModelPath).catch(() => undefined);
    }
    return true;
  }

  /** No server runs and one is about to start. The old version still works, so nothing here stops the start. */
  async beforeLaunch(): Promise<void> {
    for (const model of this.updates.readyToSwap()) {
      const known = this.swapProblems.get(path.resolve(model));
      // The library keeps showing the problem; say it once.
      if (!(await this.swap(model)) && known !== this.swapProblems.get(path.resolve(model))) {
        void vscode.window.showWarningMessage(
          `Llama AIO: the new version of ${path.basename(model)} could not replace the old one, which stays in use. ${this.swapProblems.get(path.resolve(model))}`);
      }
    }
  }

  /** At startup: finish what a closed window left behind, unless the server has the files open. */
  async resume(): Promise<void> {
    if (!this.updates.readyToSwap().length) return;
    // A server that another window or an earlier session started counts too.
    await this.processManager.refreshStatus();
    for (const model of this.updates.readyToSwap()) await this.trySwap(model);
  }
}
