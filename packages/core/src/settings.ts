import * as fs from "fs";
import * as path from "path";
import {
  AppConfig,
  ConfigAccessor,
  ConfigFile,
  DEFAULT_SERVER_PREFERENCES,
  ServerMode,
  ServerPreferences,
  toExtensionState,
} from "./config";
import { isLoopbackHost, isWildcardHost, urlHostname } from "./serverHttp";
import { Event } from "./events";
import { checkLoraAdapter } from "./loraAdapter";
import { dflashFit, dflashTargets, validateDflashDraft } from "./dflash";
import { clampLoadSettingsToModel, isDflashDraftArchitecture, isLoraAdapterGguf, isPleOnlyGguf, isQwen4expArchitecture, readEffectiveModelCapabilities, readModelCapabilities, totalModelBytes } from "./ggufMetadata";
import { detectGpusAsync, preferredMainGpu, type GpuMemoryInfo } from "./gpuInfo";
import { normalizeTensorSplit, parseTensorSplit, remapLegacyGpuOrder } from "./gpuSplit";
import { GLIMMER_PROFILE_ONLY, glimmerDraft, glimmerProfile, isGlimmerInt4, supportsGlimmerVision } from "./glimmerProfile";
import { LlamaInstaller } from "./llamaInstaller";
import { listLocalModelEntries, resolveMmprojPath, resolveMtpDraftPath, findSiblingMtpDraft, isMtpSidecarFile } from "./modelLibrary";
import { recommendLoadSettings } from "./recommendSettings";
import {
  findLlamaServerOnPath,
  getDefaultPromptReplacementsPath,
  getLlamaServerBinary,
} from "./paths";
import {
  ChatTemplateChoice,
  DEFAULT_CHAT_TEMPLATE,
  DEFAULT_LOAD_SETTINGS,
  ExtensionState,
  isDefaultChatTemplate,
  LlamaLoadSettings,
  normalizeChatTemplate,
  normalizeLoadSettings,
  normalizeRequestSettings,
  RequestSettings,
  recommendedMaxDraftTokens,
  speculativeUsesNgram,
  speculativeUsesMtp,
} from "./types";

const RECENT_MODELS_MAX = 8;

/**
 * Everything the frontends read and write, backed by the shared config file so
 * the extension and the TUI always agree on model, tuning, and server address.
 */
export class SettingsStore {
  private selectionGeneration = 0;
  constructor(private readonly config: ConfigFile) {}

  /** Fires when any frontend (this one included) changes the configuration. */
  get onDidChange(): Event<AppConfig> {
    return this.config.onDidChange;
  }

  /** Fires only for changes written by another process. */
  get onDidChangeExternally(): Event<AppConfig> {
    return this.config.onDidChangeExternally;
  }

  get configPath(): string {
    return this.config.path;
  }

  getState(): ExtensionState {
    const raw = toExtensionState(this.config.getState());
    let loadSettings = normalizeLoadSettings(raw.loadSettings);
    let caps = raw.modelCapabilities;
    if (loadSettings.plePath && raw.selectedModelPath) {
      try {
        caps = readEffectiveModelCapabilities(raw.selectedModelPath, loadSettings.plePath);
      } catch (e) {
        // Keep the picker and Clear usable if an attached file is moved/deleted.
        // Do not display a misleading fit verdict for an invalid attachment.
        if (caps) caps = { ...caps, fileSizeBytes: undefined,
          pleOverrideError: e instanceof Error ? e.message : String(e) };
      }
    }
    if (caps?.maxContextLength) {
      loadSettings = clampLoadSettingsToModel(loadSettings, caps);
    }
    return {
      selectedModelPath: raw.selectedModelPath || "",
      loadSettings,
      requestSettings: normalizeRequestSettings(raw.requestSettings),
      modelMaxContext: caps?.maxContextLength ?? raw.modelMaxContext,
      modelCapabilities: caps,
    };
  }

  /**
   * Re-read GGUF caps when MoE expert-share, PLE share, or other newer fields
   * are missing from a previously persisted modelCapabilities blob.
   */
  async refreshCapabilitiesIfStale(): Promise<boolean> {
    const state = this.getState();
    const path = (state.selectedModelPath || "").trim();
    const caps = state.modelCapabilities;
    if (!path || !caps) {
      return false;
    }
    const moeNeedsShare =
      caps.isMoe &&
      (caps.moeExpertShare === undefined || !Number.isFinite(caps.moeExpertShare) || caps.expertFfnLength === undefined);
    const qwen4NeedsPle =
      isQwen4expArchitecture(caps.architecture) &&
      (caps.pleShare === undefined || !Number.isFinite(caps.pleShare));
    // Blobs saved before the llama.cpp build guard lack the tokenizer / key fields.
    const buildGuardMissing = caps.guardKeys === undefined;
    // Blobs saved before measured vocabularies and Glimmer weight shares
    // under-bill DFlash draft logits and skip the Glimmer compute terms.
    const vocabMissing = caps.vocabSize === undefined;
    const glimmerSharesMissing = caps.architecture === "muse-glimmer" &&
      (caps.embeddingShares === undefined || caps.layerWeightShares === undefined);
    if (!moeNeedsShare && !qwen4NeedsPle && !buildGuardMissing && !vocabMissing && !glimmerSharesMissing) {
      return false;
    }
    try {
      const fresh = readModelCapabilities(path);
      // Some GGUFs never yield these fields. Do not rewrite them on every start.
      const gained = (vocabMissing && fresh.vocabSize !== undefined) ||
        (glimmerSharesMissing && (fresh.embeddingShares !== undefined || fresh.layerWeightShares !== undefined));
      if (!moeNeedsShare && !qwen4NeedsPle && !buildGuardMissing && !gained) {
        return false;
      }
      await this.setState({
        modelCapabilities: fresh,
        modelMaxContext: fresh.maxContextLength,
        loadSettings: clampLoadSettingsToModel(state.loadSettings, fresh),
      });
      return true;
    } catch {
      return false;
    }
  }

  /** Effective tokens per parallel slot (what llama-server actually allows per request). */
  getSlotContextSize(load = this.getState().loadSettings): number {
    return Math.floor(load.contextLength / Math.max(1, load.maxConcurrentPredictions));
  }

  async setState(patch: Partial<ExtensionState>): Promise<ExtensionState> {
    await this.config.setState(patch);
    return this.getState();
  }

  async updateLoadSettings(patch: Partial<LlamaLoadSettings>): Promise<ExtensionState> {
    await this.config.updateState((raw) => {
      const state = toExtensionState(raw);
      let loadSettings = normalizeLoadSettings({ ...state.loadSettings, ...patch });
      if (patch.plePath !== undefined && loadSettings.plePath) {
        if (!state.selectedModelPath) throw new Error("Select the main model before attaching a PLE table.");
        if (loadSettings.plePath.includes(",")) throw new Error("PLE paths cannot contain commas (llama.cpp shard separator).");
        readEffectiveModelCapabilities(state.selectedModelPath, loadSettings.plePath);
      }
      if (patch.loraAdapters !== undefined) {
        const before = new Set(state.loadSettings.loraAdapters?.map(a => a.path));
        for (const adapter of loadSettings.loraAdapters.filter(a => !before.has(a.path))) {
          if (!state.selectedModelPath) throw new Error("Select the main model before adding a LoRA adapter.");
          if (adapter.path.includes(",")) throw new Error("LoRA paths cannot contain commas (llama.cpp separator).");
          const check = checkLoraAdapter(adapter.path, state.modelCapabilities);
          if (check.fit === "invalid" || check.fit === "wrong-architecture") throw new Error(check.message);
        }
      }
      if (
        speculativeUsesMtp(patch.speculativeMode) &&
        !isMtpSidecarFile({ path: loadSettings.draftModelPath || "" }) &&
        !(state.modelCapabilities?.nextnPredictLayers && state.modelCapabilities.nextnPredictLayers > 0)
      ) {
        const sibling = findSiblingMtpDraft(state.selectedModelPath);
        if (sibling) {
          loadSettings = { ...loadSettings, draftModelPath: sibling };
        }
      }
      if (state.modelCapabilities) {
        loadSettings = clampLoadSettingsToModel(loadSettings, state.modelCapabilities);
      }
      return { loadSettings };
    });
    const next = this.getState();
    if (patchTouchesChatTemplate(patch) && next.selectedModelPath) {
      await this.writeChatTemplateForModel(next.selectedModelPath, next.loadSettings);
    }
    return this.getState();
  }

  async updateRequestSettings(patch: Partial<RequestSettings>): Promise<ExtensionState> {
    await this.config.updateState((current) => ({
      requestSettings: normalizeRequestSettings({ ...current.requestSettings, ...patch }),
    }));
    return this.getState();
  }

  /** A download can finish after a model switch, or a new draft choice in another window. */
  async attachMatchingDflash(file: string, before: ExtensionState): Promise<boolean> {
    const model = before.modelCapabilities;
    if (!model || model.path !== before.selectedModelPath) throw new Error("Select the target model first.");
    validateDflashDraft(model, readModelCapabilities(file));
    let attached = false;
    await this.config.updateState(raw => {
      const current = normalizeLoadSettings(raw.loadSettings);
      if (raw.selectedModelPath !== model.path ||
          current.draftModelPath !== before.loadSettings.draftModelPath ||
          current.speculativeMode !== before.loadSettings.speculativeMode) return {};
      const mode = speculativeUsesNgram(current.speculativeMode) ? "ngram-dflash" : "dflash";
      attached = true;
      return { loadSettings: {
        ...current, draftModelPath: file, speculativeMode: mode,
        maxDraftTokens: recommendedMaxDraftTokens(mode, current.maxDraftTokens),
      } };
    });
    return attached;
  }

  /**
   * Read GGUF metadata for a model, clamp settings, and persist capabilities.
   * When the selected path changes (or `recommendDefaults` is true), also apply
   * MoE/dense/CPU recommended context + offload defaults, and enable MTP when
   * the GGUF reports nextn_predict_layers > 0 or a sibling `mtp-*.gguf` is attached.
   */
  async applySelectedModel(
    modelPath: string,
    options?: { recommendDefaults?: boolean; cpuOnly?: boolean; attachMmproj?: boolean; downloadedDraft?: boolean }
  ): Promise<ExtensionState> {
    const generation = ++this.selectionGeneration;
    const prev = this.getState();
    if (isLoraAdapterGguf(modelPath)) {
      throw new Error("This is a LoRA adapter. Select the main model, then add it under LoRA adapters.");
    }
    if (isPleOnlyGguf(modelPath)) {
      const split = totalModelBytes(modelPath);
      if (split.shardCount <= 1 || split.shardsFound !== split.shardCount) {
        throw new Error("This is a PLE-only table. Select the main model, then attach it under PLE table.");
      }
    }
    const caps = readModelCapabilities(modelPath);
    const pathChanged = !!modelPath && modelPath !== prev.selectedModelPath;
    const recommend = options?.recommendDefaults ?? pathChanged;

    let loadSettings = prev.loadSettings;
    const attachCompanions = options?.attachMmproj || pathChanged;
    loadSettings = {
      ...loadSettings,
      plePath: pathChanged ? "" : loadSettings.plePath,
      // An adapter belongs to the model it was trained on.
      loraAdapters: pathChanged ? [] : loadSettings.loraAdapters,
      mmprojPath: resolveMmprojPath(modelPath, loadSettings.mmprojPath, attachCompanions),
      draftModelPath: resolveMtpDraftPath(
        modelPath,
        loadSettings.draftModelPath,
        attachCompanions,
        loadSettings.speculativeMode,
        dflashTargets(caps),
        (file) => {
          try {
            const draft = readModelCapabilities(file);
            if (!isDflashDraftArchitecture(draft.architecture)) return undefined;
            return dflashFit(caps, draft) ? true : draft.baseModelName ? false : undefined;
          } catch {
            return undefined;
          }
        }
      ),
    };
    if (pathChanged && isGlimmerInt4(prev.modelCapabilities) && !loadSettings.draftModelPath &&
        loadSettings.speculativeMode === "dflash" && prev.loadSettings.draftModelPath) {
      // The next model cannot use Glimmer's drafter or its ROCm device binding.
      loadSettings.speculativeMode = "off";
      loadSettings.draftDevice = "";
      // Nor its benchmark-only values (no draft gate, no prompt cache, CPU vision).
      const restore: Partial<LlamaLoadSettings> = {};
      for (const key of Object.keys(GLIMMER_PROFILE_ONLY) as (keyof typeof GLIMMER_PROFILE_ONLY)[]) {
        if (loadSettings[key] === GLIMMER_PROFILE_ONLY[key]) Object.assign(restore, { [key]: DEFAULT_LOAD_SETTINGS[key] });
      }
      loadSettings = { ...loadSettings, ...restore };
    }
    const newCompanion = options?.downloadedDraft && !prev.loadSettings.draftModelPath && isGlimmerInt4(caps);
    if (recommend || newCompanion) {
      const installer = new LlamaInstaller(this);
      const configured = installer.getBackend();
      let profile: LlamaLoadSettings | undefined;
      if (!options?.cpuOnly && process.platform === "linux" && isGlimmerInt4(caps) &&
          (configured === "auto" || configured === "rocm") && installer.hasBackendInstalled("rocm")) {
        const binary = getLlamaServerBinary(installer.getActiveInstallDir("rocm"));
        if (supportsGlimmerVision(binary)) {
          const draft = glimmerDraft(caps, loadSettings.draftModelPath,
            () => listLocalModelEntries(this.getConfig()).map(e => e.path));
          if (draft) profile = glimmerProfile(caps, draft, loadSettings, await detectGpusAsync(false, binary));
        } else if (configured === "rocm" && attachCompanions && /^mmproj-Muse-Glimmer-1\.5-/i.test(path.basename(loadSettings.mmprojPath))) {
          // A stock pre-vision ROCm build cannot even start with this projector.
          loadSettings.mmprojPath = "";
        }
      }
      if (profile) {
        loadSettings = profile;
      } else if (recommend) {
        const active = options?.cpuOnly === true ? "cpu" : await installer.resolveActiveUiBackendAsync(configured, false);
        const cpuOnly = options?.cpuOnly ?? active === "cpu";
        const llamaBinary = cpuOnly
          ? undefined
          : active === "path"
            ? findLlamaServerOnPath()
            : getLlamaServerBinary(installer.getActiveInstallDir(active));
        const gpus = cpuOnly ? [] : await detectGpusAsync(false, llamaBinary);
        const gpu = gpus.reduce<(typeof gpus)[number] | undefined>((best, next) =>
          !best || next.totalBytes > best.totalBytes ? next : best, undefined
        );
        const effectiveCaps = loadSettings.plePath ? readEffectiveModelCapabilities(modelPath, loadSettings.plePath) : caps;
        loadSettings = recommendLoadSettings(loadSettings, effectiveCaps, { cpuOnly, gpu, gpus });
      }
    }
    loadSettings = clampLoadSettingsToModel(loadSettings, caps);
    if (pathChanged) {
      const choice = this.savedChatTemplate(modelPath);
      loadSettings = {
        ...loadSettings,
        chatTemplateSource: choice.source,
        chatTemplateName: choice.name,
        chatTemplateFile: choice.file,
        chatTemplateJinja: choice.jinja,
      };
    }

    await this.config.updateState(() => generation === this.selectionGeneration ? {
      selectedModelPath: modelPath,
      modelCapabilities: caps,
      modelMaxContext: caps.maxContextLength,
      loadSettings,
    } : {});
    const next = this.getState();
    if (pathChanged && generation === this.selectionGeneration) {
      await this.rememberRecentModels([modelPath, prev.selectedModelPath]);
    }
    return next;
  }

  private savedChatTemplate(modelPath: string): ChatTemplateChoice {
    const map = this.config.get().app.chatTemplates || {};
    const key = path.resolve(modelPath);
    const raw = map[key] ?? map[modelPath];
    return raw ? normalizeChatTemplate(raw) : { ...DEFAULT_CHAT_TEMPLATE };
  }

  /** Remember the active choice for this model file. Default choices are removed. */
  private async writeChatTemplateForModel(
    modelPath: string,
    loadSettings: LlamaLoadSettings
  ): Promise<void> {
    const key = path.resolve(modelPath);
    const choice = normalizeChatTemplate({
      source: loadSettings.chatTemplateSource,
      name: loadSettings.chatTemplateName,
      file: loadSettings.chatTemplateFile,
      jinja: loadSettings.chatTemplateJinja,
    });
    await this.config.updatePreferences((current) => {
      const map = { ...current.chatTemplates };
      if (isDefaultChatTemplate(choice)) delete map[key];
      else map[key] = choice;
      return { chatTemplates: map };
    });
  }

  /** Newest first, one entry per file. */
  private async rememberRecentModels(newest: string[]): Promise<void> {
    await this.config.updatePreferences((current) => {
      const list = [...newest, ...current.recentModels].filter(Boolean);
      const seen = new Set<string>();
      const out = list.filter((p) => {
        const key = path.resolve(p);
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
      return { recentModels: out.slice(0, RECENT_MODELS_MAX) };
    });
  }

  getConfig(): ConfigAccessor {
    return this.config.accessor();
  }

  getPort(): number {
    return this.getConfig().get<number>("port", 8742);
  }

  getHost(): string {
    return this.getConfig().get<string>("host", "127.0.0.1");
  }

  getServerPreferences(): ServerPreferences {
    return this.getConfig().get<ServerPreferences>("server", DEFAULT_SERVER_PREFERENCES);
  }

  isRemote(): boolean {
    return this.getServerTarget().mode === "remote";
  }

  /** The one switch every request goes through: which server, and how to label it. */
  getServerTarget(): ServerTarget {
    const server = this.getServerPreferences();
    if (server.mode === "remote" && server.remoteUrl) {
      return {
        mode: "remote",
        baseUrl: server.remoteUrl,
        label: server.remoteLabel || urlHostname(server.remoteUrl) || server.remoteUrl,
      };
    }
    return { mode: "local", baseUrl: localEndpoint(this.getHost(), this.getPort()), label: "this machine" };
  }

  getEndpoint(): string {
    return this.getServerTarget().baseUrl;
  }

  private async updateServer(patch: Partial<ServerPreferences>): Promise<void> {
    await this.config.updatePreferences((current) => ({ server: { ...current.server, ...patch } }));
  }

  /** Switch to a remote server. `url` must already be normalized. */
  async setRemoteServer(url: string, label = ""): Promise<void> {
    const prev = this.getServerPreferences();
    await this.updateServer({
      mode: "remote",
      remoteUrl: url,
      remoteLabel: label.trim(),
      lastRemoteModelId: prev.remoteUrl === url ? prev.lastRemoteModelId : "",
    });
  }

  async setServerMode(mode: ServerMode): Promise<void> {
    const prev = this.getServerPreferences();
    await this.updateServer({ mode: mode === "remote" && prev.remoteUrl ? "remote" : "local" });
  }

  /**
   * Remember the model id a remote serves. Pass `forUrl` — the URL that was
   * probed — so a probe that answers after the user switched endpoints cannot
   * store A's id under B; the check runs inside the locked config update.
   */
  async setLastRemoteModelId(id: string, forUrl?: string): Promise<void> {
    const saved = this.getServerPreferences();
    if (!id || (saved.lastRemoteModelId === id && (forUrl === undefined || saved.remoteUrl === forUrl))) {
      return;
    }
    await this.config.updatePreferences((current) => {
      const server = current.server;
      if (forUrl !== undefined && server.remoteUrl !== forUrl) {
        return {};
      }
      return server.lastRemoteModelId === id ? {} : { server: { ...server, lastRemoteModelId: id } };
    });
  }

  isPlainHttpConfirmed(url: string): boolean {
    return this.getServerPreferences().plainHttpConfirmed.includes(url);
  }

  async confirmPlainHttp(url: string): Promise<void> {
    if (!this.isPlainHttpConfirmed(url)) {
      const prev = this.getServerPreferences();
      await this.updateServer({ plainHttpConfirmed: [...prev.plainHttpConfirmed, url] });
    }
  }

  /**
   * Older configs pointed `host` at another machine to reach a remote server.
   * Turn that into remote mode once. Returns the remote URL when it migrated.
   */
  async migrateLegacyRemoteHost(localAddresses: string[]): Promise<string | undefined> {
    const remoteUrl = legacyRemoteHostUrl(this.getHost(), this.getPort(), localAddresses);
    if (!remoteUrl || this.getServerPreferences().remoteUrl) {
      return undefined;
    }
    await this.getConfig().update("host", "127.0.0.1");
    await this.updateServer({ mode: "remote", remoteUrl, remoteLabel: "" });
    return remoteUrl;
  }

  /**
   * Once per config, on the first multi-GPU detection with llama.cpp ids:
   * - re-point a saved main GPU / tensor split from the pre-fix GPU order (an
   *   lspci "RX 9050 / 9060 XT" card used to sort last without an id), or
   * - when the main GPU was never moved off the default (0, no split), start
   *   on the strongest card ({@link preferredMainGpu}) instead of Vulkan0.
   * Returns true when settings changed.
   */
  async migrateLegacyGpuOrder(gpus: GpuMemoryInfo[]): Promise<boolean> {
    if (gpus.length < 2 || !gpus.every((g) => !!g.llamaDeviceId)) {
      return false;
    }
    if ((this.config.getState().gpuOrderRevision ?? 0) >= 1) {
      return false;
    }
    // Older Llama AIO windows and TUIs rewrite config.json with the fields they
    // know, dropping gpuOrderRevision. Migrating again would swap two cards back
    // (seen live: 0.3.9 running beside a newer build). A marker file next to the
    // config records the migrated GPU values and survives those rewrites:
    // - values still equal to the marker: an older version only dropped the
    //   flag, so restore it;
    // - values differ: a new choice saved by an older version (in its old GPU
    //   order), a restored backup, or a fresh config, so migrate again.
    const marker = this.gpuOrderMarkerPath();
    const recorded = this.readGpuOrderMarker(marker);
    if (recorded) {
      const now = this.config.getState().loadSettings;
      if (now.mainGpu === recorded.mainGpu && normalizeTensorSplit(now.tensorSplit) === normalizeTensorSplit(recorded.tensorSplit)) {
        await this.config.updateState(() => ({ gpuOrderRevision: 1 }));
        return false;
      }
    }
    let changed = false;
    await this.config.updateState((raw) => {
      if ((raw.gpuOrderRevision ?? 0) >= 1) {
        return {};
      }
      const load = raw.loadSettings;
      let patch: Partial<LlamaLoadSettings> | undefined = gpus.every((g) => g.legacyIndex !== undefined)
        ? remapLegacyGpuOrder(load, gpus)
        : undefined;
      if (!patch && (load.mainGpu || 0) === 0 && parseTensorSplit(load.tensorSplit).length < 2) {
        const best = preferredMainGpu(gpus);
        patch = best > 0 ? { mainGpu: best } : undefined;
      }
      changed = !!patch;
      return patch
        ? { gpuOrderRevision: 1, loadSettings: { ...load, ...patch } }
        : { gpuOrderRevision: 1 };
    });
    try {
      const done = this.config.getState().loadSettings;
      fs.writeFileSync(marker, JSON.stringify({ revision: 1, mainGpu: done.mainGpu, tensorSplit: done.tensorSplit || "", at: new Date().toISOString() }) + "\n");
    } catch {
      // The config flag still guards this config; the marker only adds robustness.
    }
    return changed;
  }

  private readGpuOrderMarker(file: string): { mainGpu: number; tensorSplit: string } | undefined {
    try {
      const m = JSON.parse(fs.readFileSync(file, "utf8")) as { revision?: number; mainGpu?: number; tensorSplit?: string };
      return m.revision === 1 && typeof m.mainGpu === "number"
        ? { mainGpu: m.mainGpu, tensorSplit: String(m.tensorSplit || "") }
        : undefined;
    } catch {
      return undefined;
    }
  }

  /** `gpu-order-v1` beside config.json: set once the GPU-order migration ran. */
  private gpuOrderMarkerPath(): string {
    return path.join(path.dirname(this.config.path), "gpu-order-v1");
  }

  /** Put `host` back after the user chose Undo on the migration toast. */
  async undoLegacyRemoteHostMigration(remoteUrl: string): Promise<void> {
    const u = new URL(remoteUrl);
    await this.updateServer({ ...DEFAULT_SERVER_PREFERENCES });
    await this.getConfig().update("host", u.hostname.replace(/^\[|\]$/g, ""));
  }

  isPromptReplacementsEnabled(): boolean {
    return this.getConfig().get<boolean>("promptReplacementsEnabled", true);
  }

  isWikipediaLookupEnabled(): boolean {
    return this.getConfig().get<boolean>("wikipediaLookupEnabled", false);
  }

  isDuplicateToolCallGuardEnabled(): boolean {
    return this.getConfig().get<boolean>("duplicateToolCallGuardEnabled", false);
  }

  /** Configured replacements file, falling back to the bundled defaults. */
  getPromptReplacementsFile(): string {
    const override = (this.getConfig().get<string>("promptReplacementsFile", "") || "").trim();
    return override || getDefaultPromptReplacementsPath();
  }
}

export interface ServerTarget {
  mode: ServerMode;
  /** Base URL without a trailing slash (may carry a path prefix). */
  baseUrl: string;
  /** "gpu-box" for remotes, "this machine" locally. */
  label: string;
}

function bracketIpv6(host: string): string {
  return host.includes(":") && !host.startsWith("[") ? `[${host}]` : host;
}

/** Where to connect for a local server bound to `host`. A wildcard bind is reached via loopback. */
export function localEndpoint(host: string, port: number): string {
  const h = host.trim().replace(/^\[|\]$/g, "");
  const connect = h === "::" ? "::1" : isWildcardHost(h) ? "127.0.0.1" : h;
  return `http://${bracketIpv6(connect)}:${port}`;
}

/**
 * Remote URL implied by a legacy `host`, or undefined when that host is this
 * machine (loopback, wildcard bind, or one of `localAddresses`).
 */
export function legacyRemoteHostUrl(host: string, port: number, localAddresses: string[]): string | undefined {
  const h = (host || "").trim().replace(/^\[|\]$/g, "").toLowerCase();
  if (!h || isLoopbackHost(h) || isWildcardHost(h)) {
    return undefined;
  }
  const local = new Set(localAddresses.map((a) => a.toLowerCase().replace(/%.*$/, "")));
  if (local.has(h)) {
    return undefined;
  }
  return `http://${bracketIpv6(h)}:${port}`;
}

export {
  buildServerArgs,
  chatTemplateFileProblem,
  serverConfigFingerprint,
  normalizeLoadSettingsForCpuBackend,
} from "./serverArgs";

const CHAT_TEMPLATE_PATCH_KEYS = [
  "chatTemplateSource",
  "chatTemplateName",
  "chatTemplateFile",
  "chatTemplateJinja",
] as const;

function patchTouchesChatTemplate(patch: Partial<LlamaLoadSettings>): boolean {
  return CHAT_TEMPLATE_PATCH_KEYS.some((key) => Object.prototype.hasOwnProperty.call(patch, key));
}
