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
import { pickCpuIgnoredFields } from "./serverArgs";
import { DFLASH_NEEDS_MODEL, dflashMatches, dflashShapeProblem, dflashTargets, validateDflashDraft } from "./dflash";
import { clampLoadSettingsToModel, isDflashDraftArchitecture, isLoraAdapterGguf, isPleOnlyGguf, isQwen4expArchitecture, readEffectiveModelCapabilities, readModelCapabilities, totalModelBytes, type ModelCapabilities } from "./ggufMetadata";
import { detectGpusAsync, preferredMainGpu, type GpuMemoryInfo } from "./gpuInfo";
import { normalizeTensorSplit, parseTensorSplit, remapLegacyGpuOrder } from "./gpuSplit";
import { glimmerDraft, glimmerProfile, isGlimmerInt4, supportsGlimmerVision } from "./glimmerProfile";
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
  speculativeUsesDflash,
  speculativeUsesNgram,
  speculativeUsesMtp,
} from "./types";

import {
  AUTO_PROFILE,
  AUTO_PROFILE_NAME,
  cleanProfileName,
  describeLoadSettings,
  modelMemoryKey,
  newModelMemory,
  openNotices,
  profileChanges,
  profileNameProblem,
  profileSpeed,
  resolveSavedSettings,
  suggestProfileName,
  toSavedCards,
  updatedProfileLoad,
  withoutMissing,
  withSpeed,
  type ModelMemory,
  type ProfileChange,
  type ProfileNotice,
  type SavedCard,
  type SavedSettings,
  type SettingsProfile,
} from "./settingsProfiles";

const RECENT_MODELS_MAX = 8;

/** A profile as the frontends list it. Auto comes first. */
export interface ProfileListItem {
  id: string;
  name: string;
  /** "96k · KV q8/q8 · both GPUs · DFlash"; empty while Auto was not computed yet. */
  detail: string;
  /** Median generation speed in tok/s. */
  speed?: number;
  /** The profile brings its own Chat Requests. */
  request: boolean;
}

export interface ProfilesView {
  active: string;
  activeName: string;
  items: ProfileListItem[];
  /** Unsaved edits to the active profile. */
  changes: ProfileChange[];
  notices: ProfileNotice[];
  suggestion: string;
}

/** Which profile a server was started with. */
export interface LaunchedProfile {
  id: string;
  name: string;
  edited: boolean;
  rev: number;
}

/** Everything a profile action can change for one model, to undo it. */
export interface ProfileSnapshot {
  model: string;
  memory: ModelMemory;
  load: LlamaLoadSettings;
  request: RequestSettings;
  generalRequest?: RequestSettings;
}

/**
 * Everything the frontends read and write, backed by the shared config file so
 * the extension and the TUI always agree on model, tuning, and server address.
 */
export class SettingsStore {
  private selectionGeneration = 0;
  /** Cards from the last detection, stored with saved settings to recognise them later. */
  private cards: SavedCard[] = [];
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
    // A template picked inside a saved profile belongs to that profile.
    if (patchTouchesChatTemplate(patch) && next.selectedModelPath && (this.memoryOf()?.active ?? AUTO_PROFILE) === AUTO_PROFILE) {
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
    if (isDflashDraftArchitecture(caps.architecture)) throw new Error(DFLASH_NEEDS_MODEL);
    // Only a file that can be selected replaces a selection still being worked on.
    const generation = ++this.selectionGeneration;
    const pathChanged = !!modelPath && modelPath !== prev.selectedModelPath;
    const key = modelMemoryKey(modelPath);
    const known = pathChanged ? this.config.getProfiles().models[key] : undefined;
    // A model comes back as it was left. An untouched Auto is recommended afresh.
    const last = known?.last && (known.active !== AUTO_PROFILE || !known.base ||
      profileChanges(known.base, known.last, caps.blockCount).length > 0) ? known.last : undefined;
    const recommend = !last && (options?.recommendDefaults ?? pathChanged);
    const attachCompanions = options?.attachMmproj || pathChanged;
    // Before looking at the new model: device settings of the old one refer to these.
    const leavingCards = pathChanged && prev.selectedModelPath
      ? await this.knownCards(prev.loadSettings, options?.cpuOnly) : [];

    let loadSettings: LlamaLoadSettings;
    let request: RequestSettings | undefined;
    let base: SavedSettings | undefined;
    let notices: ProfileNotice[] | undefined;
    if (last) {
      const cards = await this.currentCards(options?.cpuOnly);
      loadSettings = clampLoadSettingsToModel(resolveSavedSettings(last, cards).load, caps);
      request = last.request;
      const profile = known!.profiles.find(p => p.id === known!.active);
      const from = profile ?? known!.base;
      if (from) {
        const resolved = resolveSavedSettings({ ...from, cards: from.cards ?? last.cards }, cards);
        base = { load: clampLoadSettingsToModel(resolved.load, caps), request: from.request };
        notices = profile ? resolved.notices : [];
      }
      // Companions that were just downloaded fill an empty slot; a choice made earlier stays.
      if (options?.attachMmproj) {
        loadSettings.mmprojPath ||= resolveMmprojPath(modelPath, "", true);
        loadSettings.draftModelPath ||= findSiblingMtpDraft(modelPath) || "";
      }
    } else {
      loadSettings = this.withCompanions(prev.loadSettings, modelPath, caps, attachCompanions);
      // The draft this model used before comes ahead of one that happens to fit it.
      if (recommend && known?.draft) {
        const own = this.withCompanions(
          { ...prev.loadSettings, draftModelPath: known.draft, speculativeMode: "dflash" }, modelPath, caps, attachCompanions);
        if (own.draftModelPath === known.draft) loadSettings = own;
      }
      if (pathChanged) {
        loadSettings.plePath = "";
        // An adapter belongs to the model it was trained on.
        loadSettings.loraAdapters = [];
      }
      const newCompanion = !!options?.downloadedDraft && !prev.loadSettings.draftModelPath && isGlimmerInt4(caps);
      if (recommend) {
        loadSettings = await this.recommendFor(modelPath, caps, loadSettings, options?.cpuOnly);
      } else if (newCompanion) {
        const profile = await this.glimmerSettings(caps, loadSettings, options?.cpuOnly);
        if (profile) base = { load: loadSettings = profile };
      }
      if (recommend) base = { load: loadSettings };
      loadSettings = clampLoadSettingsToModel(loadSettings, caps);
      if (pathChanged) loadSettings = { ...loadSettings, ...this.savedChatTemplate(modelPath) };
      if (base) base = { load: loadSettings };
      else if (pathChanged) base = known?.base;
    }

    await this.config.transaction((cfg) => {
      if (generation !== this.selectionGeneration) return cfg;
      const models = { ...cfg.profiles.models };
      if (pathChanged && cfg.state.selectedModelPath) {
        const leaving = modelMemoryKey(cfg.state.selectedModelPath);
        models[leaving] = {
          ...this.rememberDraft(models[leaving] ?? newModelMemory(), cfg.state.loadSettings),
          last: this.currentSettings(cfg, leavingCards),
          usedAt: Date.now(),
        };
      }
      let memory: ModelMemory = { ...(models[key] ?? newModelMemory()), usedAt: Date.now() };
      delete memory.last;
      if (last) {
        memory = { ...memory, base, notices: notices ?? [] };
      } else if (base) {
        memory = { ...memory, active: AUTO_PROFILE, notices: [], base,
          auto: this.autoMemory(memory, base.load) };
      } else if (memory.active === AUTO_PROFILE && memory.base) {
        // A projector or drafter found beside the model is part of the recommendation.
        const load = { ...memory.base.load };
        for (const name of ["mmprojPath", "draftModelPath"] as const) {
          if (cfg.state.loadSettings[name] === load[name]) load[name] = loadSettings[name];
        }
        memory = { ...memory, base: { ...memory.base, load }, auto: { ...memory.auto, load } };
      }
      models[key] = memory;
      const next: AppConfig = {
        ...cfg,
        state: { ...cfg.state, selectedModelPath: modelPath, modelCapabilities: caps, modelMaxContext: caps.maxContextLength, loadSettings },
        profiles: { ...cfg.profiles, models },
      };
      return pathChanged || recommend ? this.withRequest(next, request) : next;
    });
    const next = this.getState();
    if (pathChanged && generation === this.selectionGeneration) {
      await this.rememberRecentModels([modelPath, prev.selectedModelPath]);
    }
    return next;
  }

  /**
   * Give another file the settings, profiles and chat template of this one, as
   * they are now. For a new version of a model that is saved in another folder.
   */
  async copyModelSettings(from: string, to: string): Promise<void> {
    const source = modelMemoryKey(from);
    const target = modelMemoryKey(to);
    if (source === target) return;
    const isSelected = (cfg: AppConfig) =>
      !!cfg.state.selectedModelPath && modelMemoryKey(cfg.state.selectedModelPath) === source;
    const cards = isSelected(this.config.get()) ? await this.knownCards(this.getState().loadSettings) : [];
    await this.config.transaction((cfg) => {
      const known = cfg.profiles.models[source];
      const selected = isSelected(cfg);
      const chatTemplates = { ...cfg.app.chatTemplates };
      const template = chatTemplates[source] ?? chatTemplates[from];
      if (template) chatTemplates[target] = template;
      if (!known && !selected) return template ? { ...cfg, app: { ...cfg.app, chatTemplates } } : cfg;
      const memory: ModelMemory = {
        ...structuredClone(known ?? newModelMemory()),
        ...(selected ? { last: this.currentSettings(cfg, cards) } : {}),
        usedAt: Date.now(),
      };
      return {
        ...cfg,
        app: { ...cfg.app, chatTemplates },
        profiles: { ...cfg.profiles, models: { ...cfg.profiles.models, [target]: memory } },
      };
    });
  }

  /** Projector and drafter for this model: its own ones, else a draft that also fits it. */
  private withCompanions(
    load: LlamaLoadSettings, modelPath: string, caps: ModelCapabilities, attach: boolean
  ): LlamaLoadSettings {
    return {
      ...load,
      mmprojPath: resolveMmprojPath(modelPath, load.mmprojPath, attach),
      draftModelPath: resolveMtpDraftPath(
        modelPath,
        load.draftModelPath,
        attach,
        load.speculativeMode,
        dflashTargets(caps),
        (file) => {
          try {
            const draft = readModelCapabilities(file);
            if (!isDflashDraftArchitecture(draft.architecture)) return undefined;
            if (dflashMatches(caps, draft)) return true;
            // Sizes that differ rule a draft out. A different name only does when both sides have one.
            return dflashShapeProblem(caps, draft) || (draft.baseModelName && dflashTargets(caps).some(t => /\d/.test(t)))
              ? false : undefined;
          } catch {
            return undefined;
          }
        }
      ),
    };
  }

  /**
   * The recommendation for a model on this machine. It starts from the app
   * defaults, so nothing tuned for another model leaks into it. `from` only
   * supplies the files that belong to the model.
   */
  private async recommendFor(
    modelPath: string, caps: ModelCapabilities, from: LlamaLoadSettings, cpuOnlyOption?: boolean
  ): Promise<LlamaLoadSettings> {
    const drafts = !!from.draftModelPath && speculativeUsesDflash(from.speculativeMode) && !isMtpSidecarFile({ path: from.draftModelPath });
    const start: LlamaLoadSettings = {
      ...DEFAULT_LOAD_SETTINGS,
      mmprojPath: from.mmprojPath,
      draftModelPath: from.draftModelPath,
      speculativeMode: drafts ? "dflash" : "off",
      plePath: from.plePath,
    };
    const profile = await this.glimmerSettings(caps, start, cpuOnlyOption);
    if (profile) return profile;
    const { cpuOnly, gpus } = await this.detectCards(cpuOnlyOption);
    const gpu = gpus.reduce<GpuMemoryInfo | undefined>((best, next) =>
      !best || next.totalBytes > best.totalBytes ? next : best, undefined
    );
    if (gpus.length > 1) start.mainGpu = preferredMainGpu(gpus);
    const effectiveCaps = start.plePath ? readEffectiveModelCapabilities(modelPath, start.plePath) : caps;
    return recommendLoadSettings(start, effectiveCaps, { cpuOnly, gpu, gpus });
  }

  /** The benchmarked Glimmer setup, where this machine and its llama.cpp build match it. */
  private async glimmerSettings(
    caps: ModelCapabilities, load: LlamaLoadSettings, cpuOnly?: boolean
  ): Promise<LlamaLoadSettings | undefined> {
    const installer = new LlamaInstaller(this);
    const configured = installer.getBackend();
    if (cpuOnly || process.platform !== "linux" || !isGlimmerInt4(caps) ||
        (configured !== "auto" && configured !== "rocm") || !installer.hasBackendInstalled("rocm")) return undefined;
    const binary = getLlamaServerBinary(installer.getActiveInstallDir("rocm"));
    if (supportsGlimmerVision(binary)) {
      const draft = glimmerDraft(caps, load.draftModelPath,
        () => listLocalModelEntries(this.getConfig()).map(e => e.path));
      if (!draft) return undefined;
      const gpus = await detectGpusAsync(false, binary);
      if (gpus.length) this.cards = toSavedCards(gpus);
      return glimmerProfile(caps, draft, load, gpus);
    }
    if (configured === "rocm" && /^mmproj-Muse-Glimmer-1\.5-/i.test(path.basename(load.mmprojPath))) {
      // A stock pre-vision ROCm build cannot even start with this projector.
      load.mmprojPath = "";
    }
    return undefined;
  }

  private async detectCards(cpuOnlyOption?: boolean): Promise<{ cpuOnly: boolean; gpus: GpuMemoryInfo[] }> {
    const installer = new LlamaInstaller(this);
    const active = cpuOnlyOption === true ? "cpu" : await installer.resolveActiveUiBackendAsync(installer.getBackend(), false);
    const cpuOnly = cpuOnlyOption ?? active === "cpu";
    if (cpuOnly) return { cpuOnly, gpus: [] };
    const binary = active === "path"
      ? findLlamaServerOnPath()
      : getLlamaServerBinary(installer.getActiveInstallDir(active));
    const gpus = await detectGpusAsync(false, binary);
    if (gpus.length) this.cards = toSavedCards(gpus);
    return { cpuOnly, gpus };
  }

  private async currentCards(cpuOnly?: boolean): Promise<SavedCard[]> {
    return toSavedCards((await this.detectCards(cpuOnly)).gpus);
  }

  /**
   * The cards that `load` refers to, to store with it. That is the current
   * list, unless `load` still names a device of the backend used before. On a
   * CPU backend it is what was known earlier.
   */
  private async knownCards(load: LlamaLoadSettings, cpuOnly?: boolean): Promise<SavedCard[]> {
    const memory = this.memoryOf();
    const before = this.cards.length ? this.cards
      : memory?.profiles.find(p => p.id === memory.active)?.cards ?? [];
    const now = await this.currentCards(cpuOnly);
    const names = (cards: SavedCard[]) => [load.draftDevice, load.mmprojDevice].every(id => !id || id === "none" || cards.some(c => c.id === id));
    return now.length && (names(now) || !names(before)) ? now : before;
  }

  private currentSettings(cfg: AppConfig, cards: SavedCard[]): SavedSettings {
    return {
      load: this.savedLoad(cfg),
      ...(cfg.profiles.generalRequest ? { request: cfg.state.requestSettings } : {}),
      ...(cards.length ? { cards } : {}),
    };
  }

  private savedLoad(cfg: AppConfig): LlamaLoadSettings {
    const load = normalizeLoadSettings(cfg.state.loadSettings);
    return cfg.state.modelCapabilities?.maxContextLength ? clampLoadSettingsToModel(load, cfg.state.modelCapabilities) : load;
  }

  private rememberDraft(memory: ModelMemory, load: LlamaLoadSettings): ModelMemory {
    return load.draftModelPath && speculativeUsesDflash(load.speculativeMode) && !isMtpSidecarFile({ path: load.draftModelPath })
      ? { ...memory, draft: load.draftModelPath } : memory;
  }

  private autoMemory(memory: ModelMemory, load: LlamaLoadSettings): ModelMemory["auto"] {
    return JSON.stringify(memory.auto.load) === JSON.stringify(load) ? memory.auto : { load, rev: Date.now(), speeds: [] };
  }

  /** Put a profile's own Chat Requests in use, or the general ones back. */
  private withRequest(cfg: AppConfig, request: RequestSettings | undefined): AppConfig {
    const general = cfg.profiles.generalRequest ?? cfg.state.requestSettings;
    const { generalRequest: _general, ...profiles } = cfg.profiles;
    return {
      ...cfg,
      state: { ...cfg.state, requestSettings: request ?? general },
      profiles: request ? { ...profiles, generalRequest: general } : profiles,
    };
  }

  private memoryOf(cfg: AppConfig = this.config.get()): ModelMemory | undefined {
    return cfg.state.selectedModelPath ? cfg.profiles.models[modelMemoryKey(cfg.state.selectedModelPath)] : undefined;
  }

  /** Change the selected model's profiles in one write. A changed selection makes it a no-op. */
  private async editProfiles(
    model: string,
    edit: (memory: ModelMemory, cfg: AppConfig) => { memory: ModelMemory; load?: LlamaLoadSettings; request?: RequestSettings | null }
  ): Promise<boolean> {
    let done = false;
    await this.config.transaction((cfg) => {
      if (!model || cfg.state.selectedModelPath !== model) return cfg;
      const key = modelMemoryKey(model);
      const { memory, load, request } = edit(cfg.profiles.models[key] ?? newModelMemory(), cfg);
      done = true;
      const next: AppConfig = {
        ...cfg,
        state: load ? { ...cfg.state, loadSettings: load } : cfg.state,
        profiles: { ...cfg.profiles, models: { ...cfg.profiles.models, [key]: { ...memory, usedAt: Date.now() } } },
      };
      return request === undefined ? next : this.withRequest(next, request ?? undefined);
    });
    return done;
  }

  /** Undo point for {@link restoreProfiles}. */
  private snapshot(): ProfileSnapshot {
    const cfg = this.config.get();
    return {
      model: cfg.state.selectedModelPath,
      memory: this.memoryOf(cfg) ?? newModelMemory(),
      load: cfg.state.loadSettings,
      request: cfg.state.requestSettings,
      generalRequest: cfg.profiles.generalRequest,
    };
  }

  /** Bring back what a profile action replaced. False when another model is selected now. */
  async restoreProfiles(before: ProfileSnapshot): Promise<boolean> {
    let done = false;
    await this.config.transaction((cfg) => {
      if (!before.model || cfg.state.selectedModelPath !== before.model) return cfg;
      done = true;
      const { generalRequest: _general, ...profiles } = cfg.profiles;
      const general = cfg.profiles.generalRequest ?? cfg.state.requestSettings;
      return {
        ...cfg,
        state: { ...cfg.state, loadSettings: before.load, requestSettings: before.generalRequest ? before.request : general },
        profiles: {
          ...profiles,
          models: { ...profiles.models, [modelMemoryKey(before.model)]: before.memory },
          ...(before.generalRequest ? { generalRequest: general } : {}),
        },
      };
    });
    return done;
  }

  /** The selected model's profiles, for display. Undefined without a local model. */
  getProfilesView(cardCount = this.cards.length): ProfilesView | undefined {
    const cfg = this.config.get();
    if (!cfg.state.selectedModelPath || this.isRemote()) return undefined;
    const memory = this.memoryOf(cfg) ?? newModelMemory();
    const load = this.savedLoad(cfg);
    const changes = this.unsavedChanges(memory, cfg);
    const auto = memory.auto.load ?? (memory.active === AUTO_PROFILE ? memory.base?.load : undefined);
    return {
      active: memory.active,
      activeName: this.profileName(memory, memory.active),
      items: [
        { id: AUTO_PROFILE, name: AUTO_PROFILE_NAME, detail: auto ? describeLoadSettings(auto, cardCount) : "",
          speed: profileSpeed(memory.auto.speeds), request: false },
        ...memory.profiles.map(p => ({ id: p.id, name: p.name, detail: describeLoadSettings(p.load, cardCount || p.cards?.length || 0),
          speed: profileSpeed(p.speeds), request: !!p.request })),
      ],
      changes,
      notices: openNotices(memory.notices, load),
      suggestion: suggestProfileName(load, changes, memory.profiles, cardCount),
    };
  }

  private profileName(memory: ModelMemory, id: string): string {
    return memory.profiles.find(p => p.id === id)?.name ?? AUTO_PROFILE_NAME;
  }

  private unsavedChanges(memory: ModelMemory, cfg: AppConfig): ProfileChange[] {
    return memory.base
      ? profileChanges(memory.base, { load: this.savedLoad(cfg), request: cfg.state.requestSettings }, cfg.state.modelCapabilities?.blockCount)
      : [];
  }

  /** What a start records about the profile in use. */
  getActiveProfile(): LaunchedProfile | undefined {
    const cfg = this.config.get();
    const memory = this.memoryOf(cfg);
    if (!memory) return undefined;
    const profile = memory.profiles.find(p => p.id === memory.active);
    return {
      id: memory.active,
      name: this.profileName(memory, memory.active),
      edited: !memory.base || this.unsavedChanges(memory, cfg).length > 0,
      rev: profile ? profile.rev : memory.auto.rev,
    };
  }

  /** A launched profile under its current name; the recorded one when it was deleted. */
  getProfileName(modelPath: string, launched: LaunchedProfile): string {
    const memory = this.config.getProfiles().models[modelMemoryKey(modelPath)];
    return memory?.profiles.find(p => p.id === launched.id)?.name ?? launched.name;
  }

  /**
   * Settings saved before profiles existed have no recommendation to compare
   * with. Compute it once, without changing any setting.
   */
  async ensureAutoProfile(options?: { cpuOnly?: boolean }): Promise<boolean> {
    const cfg = this.config.get();
    const model = cfg.state.selectedModelPath;
    if (!model || this.memoryOf(cfg)?.base) return false;
    const load = await this.autoSettings(model, options?.cpuOnly);
    return this.editProfiles(model, (memory) => ({
      memory: memory.base || memory.active !== AUTO_PROFILE ? memory
        : { ...memory, base: { load }, auto: this.autoMemory(memory, load) },
    }));
  }

  private async autoSettings(model: string, cpuOnly?: boolean): Promise<LlamaLoadSettings> {
    const caps = readModelCapabilities(model);
    const current = this.config.getState().loadSettings;
    const memory = this.rememberDraft(this.memoryOf() ?? newModelMemory(), current);
    const from = this.withCompanions({
      ...DEFAULT_LOAD_SETTINGS,
      // The model cannot start without an external table, so that choice stays.
      plePath: caps.pleMissing ? current.plePath : "",
      draftModelPath: memory.draft || "",
      speculativeMode: memory.draft ? "dflash" : "off",
    }, model, caps, true);
    const load = clampLoadSettingsToModel(await this.recommendFor(model, caps, from, cpuOnly), caps);
    return { ...load, ...this.savedChatTemplate(model) };
  }

  /**
   * Load a profile's settings; Auto recommends afresh. The server is not
   * touched. Returns what was replaced, for undo, or undefined when the
   * profile or model is gone.
   */
  async selectProfile(id: string, options?: { cpuOnly?: boolean }): Promise<{ before: ProfileSnapshot; edited: boolean } | undefined> {
    const before = this.snapshot();
    const model = before.model;
    const wanted = before.memory.profiles.find(p => p.id === id);
    if (!model || (!wanted && id !== AUTO_PROFILE)) return undefined;
    const edited = this.unsavedChanges(before.memory, this.config.get()).length > 0;
    const applied = await this.applyProfile(model, wanted, options?.cpuOnly);
    const done = await this.editProfiles(model, (memory) => {
      const target = applied(this.rememberDraft(memory, this.config.getState().loadSettings));
      return { memory: target.memory, load: target.base.load, request: target.base.request ?? null };
    });
    return done ? { before, edited } : undefined;
  }

  /** Resolve a profile (Auto when undefined) for this machine; the result marks it active. */
  private async applyProfile(
    model: string, profile: SettingsProfile | undefined, cpuOnly?: boolean
  ): Promise<(memory: ModelMemory) => { memory: ModelMemory; base: SavedSettings }> {
    if (!profile) {
      const base: SavedSettings = { load: await this.autoSettings(model, cpuOnly) };
      return (memory) => ({
        base,
        memory: { ...memory, active: AUTO_PROFILE, notices: [], base, auto: this.autoMemory(memory, base.load) },
      });
    }
    const resolved = resolveSavedSettings(profile, await this.currentCards(cpuOnly));
    const caps = this.config.getState().modelCapabilities;
    const base: SavedSettings = { load: caps ? clampLoadSettingsToModel(resolved.load, caps) : resolved.load, request: profile.request };
    return (memory) => ({ base, memory: { ...memory, active: profile.id, notices: resolved.notices, base } });
  }

  /** Drop the unsaved edits. */
  async revertProfile(): Promise<ProfileSnapshot | undefined> {
    const before = this.snapshot();
    if (!before.memory.base) return undefined;
    const template = before.memory.base.load;
    const done = await this.editProfiles(before.model, (memory) => ({
      memory, load: memory.base?.load, request: memory.base?.request ?? undefined,
    }));
    if (done && before.memory.active === AUTO_PROFILE) await this.writeChatTemplateForModel(before.model, template);
    return done ? before : undefined;
  }

  /** Save the current settings under a new name and make that profile active. */
  async saveProfile(name: string, includeRequest: boolean, options?: { cpuOnly?: boolean }): Promise<SettingsProfile> {
    const { selectedModelPath: model, loadSettings } = this.getState();
    const cards = model ? await this.knownCards(loadSettings, options?.cpuOnly) : [];
    let saved: SettingsProfile | undefined;
    await this.editProfiles(model, (memory, cfg) => {
      const problem = profileNameProblem(name, memory.profiles);
      if (problem) throw new Error(problem);
      const now = Date.now();
      let id = `p${now.toString(36)}`;
      while (memory.profiles.some(p => p.id === id)) id += "x";
      const load = this.savedLoad(cfg);
      const request = includeRequest ? cfg.state.requestSettings : undefined;
      saved = {
        id, name: cleanProfileName(name), load, ...(request ? { request } : {}),
        ...(cards.length ? { cards } : {}), rev: now, speeds: [],
      };
      return {
        memory: { ...this.rememberDraft(memory, load), active: id, notices: [], base: { load, request }, profiles: [...memory.profiles, saved] },
        request: request ?? null,
      };
    });
    if (!saved) throw new Error("Select a model first.");
    return saved;
  }

  /** Overwrite the active profile with the current settings. */
  async updateProfile(options?: { cpuOnly?: boolean }): Promise<ProfileSnapshot | undefined> {
    const before = this.snapshot();
    if (before.memory.active === AUTO_PROFILE) return undefined;
    const cards = await this.knownCards(before.load, options?.cpuOnly);
    const done = await this.editProfiles(before.model, (memory, cfg) => {
      const load = this.savedLoad(cfg);
      return {
        memory: {
          ...memory,
          base: { load, request: memory.base?.request ? cfg.state.requestSettings : undefined },
          profiles: memory.profiles.map(p => p.id !== memory.active ? p : {
            ...p,
            load: updatedProfileLoad(p, memory.base?.load, load),
            ...(p.request ? { request: cfg.state.requestSettings } : {}),
            ...(cards.length ? { cards } : {}),
            rev: Date.now(),
            speeds: [],
          }),
        },
      };
    });
    return done ? before : undefined;
  }

  /** Take a missing part, as reported in a notice, out of the active profile. */
  async forgetMissing(kind: ProfileNotice["kind"], options?: { cpuOnly?: boolean }): Promise<void> {
    const cards = kind === "device" ? await this.currentCards(options?.cpuOnly) : [];
    await this.editProfiles(this.config.getState().selectedModelPath, (memory) => ({ memory: memory.base ? {
      ...memory,
      notices: memory.notices.filter(n => n.kind !== kind),
      profiles: memory.profiles.map(p => p.id === memory.active ? withoutMissing(p, memory.base!.load, kind, cards) : p),
    } : memory }));
  }

  /** Throws when the name is empty, too long or taken. */
  async renameProfile(id: string, name: string): Promise<void> {
    await this.editProfiles(this.config.getState().selectedModelPath, (memory) => {
      const problem = profileNameProblem(name, memory.profiles, id);
      if (problem) throw new Error(problem);
      return { memory: { ...memory, profiles: memory.profiles.map(p => p.id === id ? { ...p, name: cleanProfileName(name) } : p) } };
    });
  }

  /** Delete a profile. Deleting the active one goes back to Auto. */
  async deleteProfile(id: string, options?: { cpuOnly?: boolean }): Promise<ProfileSnapshot | undefined> {
    const before = this.snapshot();
    if (!before.memory.profiles.some(p => p.id === id)) return undefined;
    const auto = before.memory.active === id ? await this.applyProfile(before.model, undefined, options?.cpuOnly) : undefined;
    const done = await this.editProfiles(before.model, (memory) => {
      const rest = { ...memory, profiles: memory.profiles.filter(p => p.id !== id) };
      if (!auto || memory.active !== id) return { memory: rest };
      const target = auto(rest);
      return { memory: target.memory, load: target.base.load, request: null };
    });
    return done ? before : undefined;
  }

  /** Make the settings and profile of a running server current again. */
  async restoreLaunched(
    launchedLoad: LlamaLoadSettings, launched?: LaunchedProfile, options?: { cpuOnly?: boolean; cpuBackend?: boolean }
  ): Promise<void> {
    // A CPU start records zeroed GPU fields. Keep the saved ones, so a later backend switch still has them.
    const load = () => options?.cpuBackend
      ? { ...launchedLoad, ...pickCpuIgnoredFields(this.getState().loadSettings) } : launchedLoad;
    const before = this.snapshot();
    const profile = before.memory.profiles.find(p => p.id === launched?.id);
    const switched = launched && before.memory.active !== launched.id && (profile || launched.id === AUTO_PROFILE);
    if (!switched) {
      await this.updateLoadSettings(load());
      return;
    }
    const applied = await this.applyProfile(before.model, profile, options?.cpuOnly);
    await this.editProfiles(before.model, (memory) => {
      const target = applied(memory);
      return { memory: target.memory, load: target.base.load, request: target.base.request ?? null };
    });
    await this.updateLoadSettings(load());
  }

  /** Count a finished reply towards the speed of the profile that produced it. */
  async recordProfileSpeed(modelPath: string, launched: LaunchedProfile, tokPerSec: number): Promise<void> {
    const key = modelMemoryKey(modelPath);
    if (launched.edited || !(tokPerSec > 0) || !this.config.getProfiles().models[key]) return;
    await this.config.transaction((cfg) => {
      const memory = cfg.profiles.models[key];
      if (!memory) return cfg;
      let next = memory;
      if (launched.id === AUTO_PROFILE) {
        if (memory.auto.rev === launched.rev) next = { ...memory, auto: { ...memory.auto, speeds: withSpeed(memory.auto.speeds, tokPerSec) } };
      } else {
        next = { ...memory, profiles: memory.profiles.map(p =>
          p.id === launched.id && p.rev === launched.rev ? { ...p, speeds: withSpeed(p.speeds, tokPerSec) } : p) };
      }
      return { ...cfg, profiles: { ...cfg.profiles, models: { ...cfg.profiles.models, [key]: next } } };
    });
  }

  /** The template chosen for this model file, as load settings. */
  private savedChatTemplate(modelPath: string): Pick<LlamaLoadSettings, "chatTemplateSource" | "chatTemplateName" | "chatTemplateFile" | "chatTemplateJinja"> {
    const choice = this.savedTemplateChoice(modelPath);
    return {
      chatTemplateSource: choice.source,
      chatTemplateName: choice.name,
      chatTemplateFile: choice.file,
      chatTemplateJinja: choice.jinja,
    };
  }

  private savedTemplateChoice(modelPath: string): ChatTemplateChoice {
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
    if (changed) {
      // The recommendation was computed for the old card order: ask for a new one.
      await this.config.transaction((cfg) => {
        const memory = this.memoryOf(cfg);
        if (!memory?.base || memory.active !== AUTO_PROFILE) return cfg;
        const { base: _base, ...rest } = memory;
        return { ...cfg, profiles: { ...cfg.profiles,
          models: { ...cfg.profiles.models, [modelMemoryKey(cfg.state.selectedModelPath)]: rest } } };
      });
    }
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
