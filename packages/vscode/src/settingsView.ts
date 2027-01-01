import { randomBytes } from "crypto";
import * as fs from "fs";
import { dflashModelName, estimateRemoteFit, formatBytes, lazyModeReadsFromDisk, type HostPleEstimate } from "@llama-aio/core";
import { joinServerUrl, openChatStream, parseChatStream, serverJson, WebUiGateway } from "@llama-aio/core";
import { explainLocalModelModes, explainRemoteModelModes, resolveServerModelModes, serverReasoningLevels, type ModelCapabilities } from "@llama-aio/core";
import { readLocalApiKey } from "@llama-aio/core";
import { ModelUpdateController } from "./modelUpdates";
import { syncPerfTarget } from "./perfTarget";
import type { LlamaAioChatProvider } from "./chatProvider";
import { isReasoningControlUnavailable, requestReasoningEnd } from "./reasoningControl";
import * as os from "os";
import * as path from "path";
import * as vscode from "vscode";
import { isCopilotChatAvailable, promptUseInCopilotChat } from "./copilotChatPrompt";
import { copyServerCommandLine, openServerLog, reportLaunchFailure } from "./serverDiagnostics";
import type { LibraryDrafter, ProfileAction, ToHostMessage, ToWebviewMessage } from "./webview/protocol";
import type { LaunchedProfile, ProfileNotice, ProfileSnapshot } from "@llama-aio/core";
import {
  applyProfileLora,
  loraStrengthsApplied,
  connectionHint,
  detectGpusAsync,
  discoverLoopbackLlamaServersOnThisMachineAsync,
  activeInstallLock,
  formatRemoteDiagnostics,
  isPublicPlainHttp,
  normalizeServerUrl,
  originOf,
  probeRemoteServer,
  remoteStateLabel,
  effectiveLoraScale,
  remoteLifecycleMessage,
  type GpuMemoryInfo,
  type DiscoveredLlamaServer,
} from "@llama-aio/core";
import { LlamaInstaller, UiBackend } from "@llama-aio/core";
import { clampLoadSettingsToModel, computeMemoryView, diffLoadSettings, fittingContextLength, memoryEstimateInputs, mmprojFileSize, resolveDraftCapabilities, shortGpuName, type SettingChange } from "@llama-aio/core";
import { effectiveServerCacheSettings, NO_SERVER_FEATURES, supportedPerformanceSettings, type LlamaServerFeatures } from "@llama-aio/core";
import { normalizeLoadSettings, normalizeLoadSettingsForCpuBackend } from "@llama-aio/core";
import { resolveLocalModelModes, resolveModelModes, resolveRemoteModelModes } from "@llama-aio/core";
import {
  buildLibraryGroupsAsync,
  canonicalModelPath,
  displayModelTitle,
  formatModelSize,
  friendlyModelTitle,
  hiddenModelPaths,
  isOwnedModelPath,
  listActiveModelSourceDirs,
  listLocalModelEntries,
  listMmprojEntries,
  listMtpDraftEntries,
  listPartialDownloads,
  hfSourceForPartial,
  withRecentExternalModels,
  listShardPaths,
  splitGgufGroupKey,
  findSiblingMtpDraft,
  invalidateModelLibraryCache,
  isAssistantMtpDraft,
  isMtpSidecarFile,
  readPickerCapabilities,
  removalPathsForQuant,
  sameModelFile,
  normalizePathForCompare,
  withoutHiddenModels,
  type LibraryGroup,
} from "@llama-aio/core";
import { getModelsDir } from "@llama-aio/core";
import { PerfStats } from "@llama-aio/core";
import { LaunchToken, LAUNCH_IN_PROGRESS_MSG, ProcessManager } from "@llama-aio/core";
import { SettingsStore } from "@llama-aio/core";
import { resolveLaunchMode } from "@llama-aio/core";
import { parseServerPortList } from "@llama-aio/core";
import { checkLoraAdapter, findLoraCandidates, findPleCandidates, modelLineage, type AttachmentCandidate, type LoraAdapterSetting } from "@llama-aio/core";
import { BUILTIN_CHAT_TEMPLATES, capsMissDefaultSwaPattern, chatTemplateFileProblem, COMMON_CHAT_TEMPLATES, DEFAULT_LOAD_SETTINGS, DEFAULT_REQUEST_SETTINGS, effectiveServerUiState, isQwen4expArchitecture, LlamaLoadSettings, normalizeSpeculativeMode, RequestSettings } from "@llama-aio/core";
import { dflashMatches, isDflashDraftArchitecture, isDflashDraftFile, speculativeUsesDflash, speculativeUsesMtp, validateDflashDraft } from "@llama-aio/core";
import {
  companionDownloadHint,
  describeLanguageGgufFile,
  DownloadAbortError,
  downloadManager,
  downloadPickerFiles,
  GatedDownloadError,
  huggingfaceModelPage,
  huggingfaceSearchPage,
  licenseFromTags,
  listingBaseName,
  remoteShardPaths,
  resolveLicenseUrl,
  type DownloadJobSnapshot,
} from "@llama-aio/core";
import { repoDflashDrafts, estimateDraftChoices, discoverDflashDrafts, fetchDflashDraft, type DflashChoice, downloadGgufSelection, HuggingFaceClient, STARTER_MODEL } from "./huggingFace";

/** Repositories the library search shows at a time. */
const HF_SEARCH_PAGE = 8;

/** Secret Storage keyed by server origin, with a sync cache for request headers. */
/** globalState: the Get started checklist finished (first reply or dismissed). */
const SETUP_DONE_KEY = "llamaAio.setupDone";
/** globalState: last port of the web UI gateway (keeps the page origin stable). */
const WEB_UI_GATEWAY_PORT_KEY = "llamaAio.webUiGatewayPort";

export interface ApiKeyStore {
  /** Cached key; may miss a key stored in another window or before activation. */
  get(origin: string): string | undefined;
  /** Read Secret Storage into the cache, then return the key. */
  load(origin: string): Promise<string | undefined>;
  set(origin: string, value: string): Promise<void>;
  delete(origin: string): Promise<void>;
}

/** Hugging Face token in Secret Storage, with a sync cache for request headers. */
export interface HfTokenStore {
  get(): string | undefined;
  load(): Promise<string | undefined>;
  set(value: string): Promise<void>;
  delete(): Promise<void>;
}

export type ModelActions = {
  downloadStarter: () => Promise<void>;
  openGgufFile: () => Promise<void>;
  pickDraftModel: () => Promise<void>;
  pickMmproj: () => Promise<void>;
  pickChatTemplate: () => Promise<void>;
  installLlamaCpp: (backend?: UiBackend) => Promise<void>;
  reinstallLlamaCpp: () => Promise<void>;
  installLlamaCppByTag: () => Promise<void>;
  installLlamaCppFromArchive: () => Promise<void>;
  /** Install the newest release now if auto-update is on and no local server runs. */
  autoUpdateLlamaCpp: () => Promise<void>;
  /**
   * The shared start / reload flow (automatic update, llama.cpp build check,
   * launch claim, spill confirmation, progress, failure diagnosis). `prepare`
   * runs first, before any check, to apply pending sidebar settings.
   */
  launch: (kind: "start" | "reload", prepare?: () => Promise<void>) => Promise<boolean>;
  cancelLlamaInstall: () => void;
  retryLlamaInstall: () => Promise<void>;
  switchBackend: (backend: UiBackend) => Promise<void>;
  selectModel: (filePath: string, downloadedDraft?: boolean) => Promise<void>;
};

/**
 * Curated model modes overwrite temperature/top_p/top_k on every request, so the
 * Request defaults below them are inert for those models. Describe the active
 * mode set so the panel can say so instead of showing numbers that never ship.
 */
function chatTemplateNameOptions(): string {
  const common = new Set<string>(COMMON_CHAT_TEMPLATES);
  const opt = (name: string) => `<option value="${name}">${name}</option>`;
  const other = BUILTIN_CHAT_TEMPLATES.filter((name) => !common.has(name))
    .slice()
    .sort((a, b) => a.localeCompare(b))
    .map(opt)
    .join("");
  return (
    `<optgroup label="Common">${COMMON_CHAT_TEMPLATES.map(opt).join("")}</optgroup>` +
    `<optgroup label="Other">${other}</optgroup>`
  );
}

function describeModeSampling(
  modeSet: ReturnType<typeof resolveModelModes>
): { familyLabel: string; defaultMode: string; samplingFree: boolean; temperature: number; topP: number; topK: number } | null {
  if (!modeSet) {
    return null;
  }
  const params = modeSet.modes[modeSet.defaultMode] || {};
  return {
    familyLabel: modeSet.familyLabel,
    defaultMode: modeSet.defaultMode,
    // Modes only switch the template; the user's own sampling still applies.
    samplingFree: modeSet.samplingFree === true,
    temperature: params.temperature ?? 0,
    topP: params.top_p ?? 0,
    topK: params.top_k ?? 0,
  };
}

type TestResult = Extract<ToWebviewMessage, { type: "testResult" }>;

const TEST_MESSAGE_TIMEOUT_MS = 180_000;
/** The time limit is ours, not the user's Cancel: say what happened and what to try. */
const TEST_TIMEOUT_RESULT = {
  type: "testResult",
  status: "error",
  error: "No reply within 3 minutes. Try again, or try a smaller model if the server is slow to respond.",
} as const;

/** Validate the draft credential against the normalized target in the host. */
function draftKeyForOrigin(apiKey: string, keyOrigin: string | undefined, origin: string | undefined): string {
  return origin && keyOrigin === origin ? apiKey.trim() : "";
}

/** Every file in `files` is one of `confirmed` (canonical paths, any order). */
function allConfirmed(files: readonly string[], confirmed: readonly string[]): boolean {
  const shown = new Set(confirmed.map((filePath) => canonicalModelPath(filePath) || filePath));
  return files.every((filePath) => shown.has(canonicalModelPath(filePath) || filePath));
}

export class SettingsViewProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = "llamaAio.settingsView";

  private view?: vscode.WebviewView;
  private readonly updateChecksInFlight = new Set<string>();
  /** GPUs from the last full state push; live estimates reuse them instead of re-probing. */
  private lastGpus: GpuMemoryInfo[] = [];
  private serverFeatures: LlamaServerFeatures = { ...NO_SERVER_FEATURES };
  /** Drops fit-badge work from an older library scan when a newer state arrives. */
  private libraryFitGen = 0;
  /** What the last posted fit badges were computed from (see postLibraryFits). */
  private libraryFitsPosted: { signature: string; at: number } | undefined;
  private hfClient?: HuggingFaceClient;
  private readonly draftSearches = new WeakMap<vscode.Webview, { model: string; requestId: number; choices: DflashChoice[] }>();
  private downloadsBound = false;
  private latestJobs: DownloadJobSnapshot[] = [];
  private postedJobState = "";
  private downloadPostTimer: ReturnType<typeof setTimeout> | undefined;
  private libraryFocus: { filter?: boolean; downloads?: boolean; query?: string; search?: boolean } | null = null;
  /** The sidebar page listens. The Advanced tab does not count, and a hidden sidebar is rebuilt when shown. */
  private sidebarReady = false;
  private lastInstall?: Parameters<SettingsViewProvider["postLlamaInstall"]>[0];
  private wantConnectForm = false;
  private pushInFlight: Promise<void> | undefined;
  private pushTrailing: Promise<void> | undefined;
  /** Last loopback scan. The 5s status poll reuses this instead of running `ss` every tick. */
  /** Results and in-flight scan, both tied to the port list they were started with. */
  private localServerScan?: { at: number; key: string; servers: DiscoveredLlamaServer[] };
  private localServerScanRun?: { key: string; run: Promise<DiscoveredLlamaServer[]> };
  /** The machine-wide scan; a field so tests can hold a scan open. */
  private discoverLocalServers = discoverLoopbackLlamaServersOnThisMachineAsync;
  private apiKeys?: ApiKeyStore;
  private hfTokens?: HfTokenStore;
  private chatProvider?: LlamaAioChatProvider;

  bindChatThinking(provider: LlamaAioChatProvider): vscode.Disposable {
    this.chatProvider = provider;
    return provider.onDidChangeChatThinking(() => this.postChatThinking());
  }

  private postChatThinking(from?: vscode.Webview): void {
    this.post({ type: "chatThinking", control: this.chatProvider?.chatThinkingControl() }, from);
  }

  /** Advanced settings in an editor tab: the same page, `advanced` mode. */
  private advancedPanel?: vscode.WebviewPanel;

  /** Typed send to the sidebar and the Advanced tab; a no-op while both are closed. */
  private post(msg: ToWebviewMessage, only?: vscode.Webview): void {
    if (!only || only === this.view?.webview) void this.view?.webview.postMessage(msg);
    if (!only || only === this.advancedPanel?.webview) void this.advancedPanel?.webview.postMessage(msg);
  }

  /**
   * A silent save from one page (sidebar or Advanced tab) refreshes the other
   * page's form without re-filling the one the user is typing in.
   */
  private async syncOtherPage(from: vscode.Webview | undefined): Promise<void> {
    const pages = [this.view?.webview, this.advancedPanel?.webview].filter((w): w is vscode.Webview => !!w);
    const other = pages.find((w) => w !== from);
    if (pages.length < 2 || !other) return;
    await this.pushStateNow(other);
  }

  private hasViews(): boolean {
    return !!(this.view || this.advancedPanel);
  }

  /**
   * Open (or reveal) Advanced settings in an editor tab. It shares this
   * provider's state and message handling with the sidebar; each page saves
   * only the settings it shows, so neither overwrites the other's edits.
   */
  openAdvancedPanel(): void {
    if (this.advancedPanel) {
      this.advancedPanel.reveal(undefined, false);
      return;
    }
    const panel = vscode.window.createWebviewPanel(
      "llamaAio.advancedSettings",
      "Llama AIO: Advanced settings",
      { viewColumn: vscode.ViewColumn.Active, preserveFocus: false },
      { enableScripts: true, localResourceRoots: [this.extensionUri], retainContextWhenHidden: true }
    );
    panel.iconPath = vscode.Uri.joinPath(this.extensionUri, "media", "llama-aio-activity.svg");
    this.advancedPanel = panel;
    panel.onDidDispose(() => {
      if (this.advancedPanel === panel) this.advancedPanel = undefined;
      this.post({ type: "advancedPanel", open: false });
    });
    panel.webview.html = this.getHtml(panel.webview, "advanced");
    panel.webview.onDidReceiveMessage((msg: ToHostMessage) => this.handleMessage(msg, panel.webview));
    this.post({ type: "advancedPanel", open: true });
  }

  /** Secret Storage cache owned by the extension. Keys never go in config.json. */
  attachApiKeyStore(store: ApiKeyStore): void {
    this.apiKeys = store;
  }

  /** Hugging Face token keeps the same treatment as remote API keys. */
  attachHfTokenStore(store: HfTokenStore): void {
    this.hfTokens = store;
  }

  constructor(
    private readonly extensionUri: vscode.Uri,
    private readonly store: SettingsStore,
    private readonly processManager: ProcessManager,
    private readonly installer: LlamaInstaller,
    private readonly perf: PerfStats,
    private readonly onReload: (token?: LaunchToken) => Promise<void>,
    private readonly modelActions: ModelActions,
    private readonly notifyChatModels: () => void = () => undefined,
    private readonly globalState?: vscode.Memento
  ) {}

  resolveWebviewView(
    webviewView: vscode.WebviewView,
    _context: vscode.WebviewViewResolveContext,
    _token: vscode.CancellationToken
  ): void {
    this.view = webviewView;
    this.sidebarReady = false;
    webviewView.onDidDispose(() => {
      if (this.view === webviewView) {
        this.view = undefined;
        this.sidebarReady = false;
      }
    });
    webviewView.onDidChangeVisibility(() => {
      if (this.view === webviewView && !webviewView.visible) this.sidebarReady = false;
    });
    webviewView.webview.options = {
      enableScripts: true,
      localResourceRoots: [this.extensionUri],
    };
    webviewView.webview.html = this.getHtml(webviewView.webview);
    this.bindDownloads();
    webviewView.webview.onDidReceiveMessage((msg: ToHostMessage) => this.handleMessage(msg, webviewView.webview));
  }

  /** One handler for the sidebar and the Advanced tab. */
  private async handleMessage(msg: ToHostMessage, from?: vscode.Webview): Promise<void> {
      try {
        switch (msg.type) {
          case "ready":
            this.postChatThinking(from);
            // A (re)created webview starts without badges.
            this.libraryFitsPosted = undefined;
            try {
              await this.pushState();
            } finally {
              if (from && from === this.view?.webview) this.sidebarReady = this.view.visible;
            }
            if (this.lastTestResult) this.post(this.lastTestResult, from);
            if (this.lastInstall) this.post({ type: "llamaInstall", payload: this.lastInstall }, from);
            this.flushDownloadPost();
            this.flushSidebarRequests();
            break;
          case "saveLoad":
            await this.store.updateLoadSettings(msg.payload as Partial<LlamaLoadSettings>);
            this.syncSpeculativeMode();
            if (msg.silent) {
              await this.postStatusNow();
              await this.syncOtherPage(from);
            } else {
              await this.pushState();
            }
            break;
          case "saveRequest":
            await this.store.updateRequestSettings(msg.payload as Partial<RequestSettings>);
            // Don't pushState — the webview already shows the edited values, and a
            // full state round-trip can overwrite in-progress typing. A profile
            // with its own Chat Requests now counts as edited, though.
            await this.postStatusNow();
            await this.syncOtherPage(from);
            break;
          case "refreshLibrary":
            try {
              invalidateModelLibraryCache();
              await this.pushState();
            } catch (e) {
              vscode.window.showErrorMessage(`Llama AIO: Could not refresh the model library: ${e instanceof Error ? e.message : String(e)}`);
            } finally {
              this.post({ type: "libraryRefreshComplete" });
            }
            break;
          case "resetAdvancedLoad": {
            const d = DEFAULT_LOAD_SETTINGS;
            await this.store.updateLoadSettings({
              cpuThreads: d.cpuThreads,
              evalBatchSize: d.evalBatchSize,
              physicalBatchSize: d.physicalBatchSize,
              moeCacheMiB: d.moeCacheMiB,
              moeCacheCpuPercent: d.moeCacheCpuPercent,
              maxConcurrentPredictions: d.maxConcurrentPredictions,
              offloadKvCacheToGpu: d.offloadKvCacheToGpu,
              cacheTypeK: d.cacheTypeK,
              cacheTypeV: d.cacheTypeV,
              keepModelInMemory: d.keepModelInMemory,
              tryMmap: d.tryMmap,
              lazyMode: d.lazyMode,
              unifiedKvCache: d.unifiedKvCache,
              flashAttention: d.flashAttention,
              contextCheckpoints: d.contextCheckpoints,
              cacheReuse: d.cacheReuse,
              cacheRamMiB: undefined,
              mmprojDevice: d.mmprojDevice,
              draftDevice: d.draftDevice,
              reasoningFormat: d.reasoningFormat,
              reasoningBudget: d.reasoningBudget,
              chatTemplateSource: d.chatTemplateSource,
              chatTemplateName: d.chatTemplateName,
              chatTemplateFile: d.chatTemplateFile,
              chatTemplateJinja: d.chatTemplateJinja,
              ropeFreqBase: d.ropeFreqBase,
              ropeFreqScale: d.ropeFreqScale,
              seed: d.seed,
              speculativeMode: d.speculativeMode,
              maxDraftTokens: d.maxDraftTokens,
              minDraftTokens: d.minDraftTokens,
              draftProbability: d.draftProbability,
              dflashProbability: d.dflashProbability,
              draftSampling: d.draftSampling,
              draftBatchSize: d.draftBatchSize,
              ngramVariant: d.ngramVariant,
              ngramSizeN: d.ngramSizeN,
              ngramSizeM: d.ngramSizeM,
              ngramMinHits: d.ngramMinHits,
              draftModelPath: d.draftModelPath,
              draftGpuOffload: d.draftGpuOffload,
            });
            // The one request setting shown there.
            await this.store.updateRequestSettings({
              overthinkingPenalty: DEFAULT_REQUEST_SETTINGS.overthinkingPenalty,
              overthinkingPenaltyStrength: DEFAULT_REQUEST_SETTINGS.overthinkingPenaltyStrength,
            });
            this.syncSpeculativeMode();
            await this.pushState();
            break;
          }
          case "resetRequestDefaults": {
            // The overthinking penalty resets with Advanced settings.
            const { overthinkingPenalty: _penalty, overthinkingPenaltyStrength: _strength, ...request } = DEFAULT_REQUEST_SETTINGS;
            await this.store.updateRequestSettings(request);
            await this.pushState();
            break;
          }
          case "estimate": {
            // Live estimate for unsaved form values; the webview only renders it.
            const draft = {
              ...this.store.getState().loadSettings,
              ...((msg.payload || {}) as Partial<LlamaLoadSettings>),
            };
            const cpuOnly = !!msg.cpuOnly;
            const gpus = cpuOnly ? [] : this.lastGpus;
            const { view } = computeMemoryView(this.store.getState().modelCapabilities, supportedPerformanceSettings(draft, this.serverFeatures), gpus, {
              cpuOnly,
              withFixes: true,
            });
            const search = from && this.draftSearches.get(from);
            const model = this.store.getState().modelCapabilities;
            const drafts = search && model && search.model === model.path && search.requestId === msg.draftRequestId
              ? estimateDraftChoices(search.choices, model, supportedPerformanceSettings(draft, this.serverFeatures), gpus, cpuOnly, this.serverFeatures?.draftDevice)
              : undefined;
            this.post({ type: "memoryEstimate", seq: msg.seq, view: view ?? null, drafts, draftRequestId: msg.draftRequestId }, from);
            break;
          }
          case "applyLoadPatch": {
            const patch = { ...((msg.payload || {}) as Partial<LlamaLoadSettings>) };
            if (msg.fitContext) {
              const caps = this.store.getState().modelCapabilities;
              if (caps) {
                patch.contextLength = fittingContextLength(
                  caps,
                  supportedPerformanceSettings({ ...this.store.getState().loadSettings, ...patch }, this.serverFeatures),
                  { cpuOnly: !!msg.cpuOnly, gpus: msg.cpuOnly ? [] : this.lastGpus }
                );
              }
            }
            await this.store.updateLoadSettings(patch);
            this.syncSpeculativeMode();
            await this.pushState();
            break;
          }
          case "discardAttachments":
            if (this.store.isRemote()) break;
            if (msg.payload) await this.store.updateLoadSettings(msg.payload as Partial<LlamaLoadSettings>);
            try {
              await this.discardUnappliedAttachments();
            } finally {
              await this.pushState();
            }
            break;
          case "pickProfile":
          case "saveProfile":
          case "updateProfile":
          case "revertProfile":
          case "renameProfile":
          case "deleteProfile":
          case "forgetMissing":
          case "undoProfile":
            try {
              await this.profileAction(msg);
            } finally {
              await this.pushState();
            }
            break;
          case "discardChanges":
            await this.discardUnappliedChanges();
            await this.pushState();
            break;
          case "reload":
          case "start": {
            const kind = msg.type;
            if (await this.refuseRemote(kind)) {
              break;
            }
            this.postBootProgress(kind === "reload" ? "Reloading llama-server…" : "Starting llama-server…");
            try {
              // The shared launch flow claims the launch, confirms memory
              // spill, checks the llama.cpp build and reports failures with
              // the update offer; it applies this panel's pending settings first.
              await this.modelActions.launch(kind, async () => {
                if (msg.payload) await this.store.updateLoadSettings(msg.payload as Partial<LlamaLoadSettings>);
                this.syncSpeculativeMode();
              });
              this.notifyChatModels();
            } finally {
              await this.postStatusNow();
              await this.pushState();
            }
            break;
          }
          case "stop":
            if (await this.refuseRemote("stop")) {
              break;
            }
            await this.processManager.stop(true);
            await this.pushState();
            break;
          case "openLog":
            await openServerLog();
            break;
          case "copyCommandLine":
            await copyServerCommandLine();
            break;
          case "refreshRemote":
            await this.processManager.remote.refresh(true);
            this.rememberRemoteModel();
            this.notifyChatModels();
            await this.pushState();
            break;
          case "testRemote":
            await this.testRemote(String(msg.url || ""), String(msg.apiKey || ""), msg.requestId, msg.keyOrigin);
            break;
          case "connectRemote":
            await this.connectRemote(String(msg.url || ""), String(msg.label || ""), String(msg.apiKey || ""), msg.keyOrigin);
            break;
          case "switchToLocal":
            await this.switchToLocal();
            break;
          case "setApiKey":
            await this.promptApiKey();
            break;
          case "forgetApiKey":
            await this.forgetApiKey();
            break;
          case "copyDiagnostics":
            await this.copyDiagnostics();
            break;
          case "setLaunchMode": {
            const mode = msg.payload === "background" ? "background" : "externalTerminal";
            await this.store
              .getConfig()
              .update("launchMode", mode);
            await this.pushState();
            break;
          }
          case "downloadStarter":
            await this.modelActions.downloadStarter();
            await this.pushState();
            break;
          case "openModelFile":
            await this.modelActions.openGgufFile();
            await this.pushState();
            break;
          case "findDflash":
          case "useDflash":
            if (from) await this.handleDflash(msg, from);
            break;
          case "pickDraftModel":
            // Prefer the command so QuickPick/file dialog get focus (webview clicks
            // can otherwise look like a no-op on Linux when the picker is hidden).
            try {
              await vscode.commands.executeCommand("llamaAio.selectDraftModel");
            } catch {
              await this.modelActions.pickDraftModel();
            }
            await this.pushState();
            break;
          case "clearDraftModel":
            await this.store.updateLoadSettings({ draftModelPath: "" });
            this.post({ type: "draftModelSelected", path: "" });
            this.syncSpeculativeMode();
            await this.pushState();
            break;
          case "pickMmproj":
            try {
              await vscode.commands.executeCommand("llamaAio.selectMmproj");
            } catch {
              await this.modelActions.pickMmproj();
            }
            await this.pushState();
            break;
          case "clearMmproj":
            await this.store.updateLoadSettings({ mmprojPath: "" });
            this.post({ type: "mmprojSelected", path: "" });
            this.notifyChatModels();
            await this.pushState();
            break;
          case "pickPle":
            await this.pickPle();
            break;
          case "clearPle":
            if (!this.store.isRemote()) await this.store.updateLoadSettings({ plePath: "" });
            await this.pushState();
            break;
          case "extraServerPorts":
            await this.editExtraServerPorts(from, msg.requestId);
            break;
          case "pickLora":
            await this.pickLora();
            break;
          case "removeLora":
            await this.changeLora(list => list.filter(a => a.path !== msg.path));
            break;
          case "setLora":
            await this.changeLora(list => list.map(a => a.path !== msg.path ? a : {
              ...a,
              ...(typeof msg.scale === "number" ? { scale: msg.scale } : {}),
              ...(typeof msg.enabled === "boolean" ? { enabled: msg.enabled } : {}),
            }));
            break;
          case "pickChatTemplate":
            try {
              await vscode.commands.executeCommand("llamaAio.selectChatTemplate");
            } catch {
              await this.modelActions.pickChatTemplate();
            }
            await this.pushState();
            break;
          case "installLlamaCpp":
            await this.modelActions.installLlamaCpp(msg.payload as UiBackend | undefined);
            await this.pushState();
            break;
          case "reinstallLlamaCpp":
            await this.modelActions.reinstallLlamaCpp();
            await this.pushState();
            break;
          case "checkUpdates":
            await this.refreshUpdateCheck();
            break;
          case "viewLastCall":
            await this.openLastRequestContext();
            break;
          case "viewLastResponse":
            await this.openLastResponseTrace();
            break;
          case "setPromptReplacementsEnabled": {
            const enabled = !!(msg.payload && (msg.payload as { enabled?: boolean }).enabled);
            await this.store
              .getConfig()
              .update("promptReplacementsEnabled", enabled);
            await this.pushState();
            break;
          }
          case "setWikipediaLookupEnabled": {
            const enabled = !!(msg.payload && (msg.payload as { enabled?: boolean }).enabled);
            await this.store.getConfig().update("wikipediaLookupEnabled", enabled);
            await this.pushState();
            break;
          }
          case "setAutoUpdateLlamaCpp": {
            const enabled = !!(msg.payload && (msg.payload as { enabled?: boolean }).enabled);
            await this.store.getConfig().update("autoUpdateLlamaCpp", enabled);
            await this.pushState();
            if (enabled) {
              await this.modelActions.autoUpdateLlamaCpp();
              await this.pushState();
            }
            break;
          }
          case "setCheckModelUpdates": {
            const enabled = !!(msg.payload && (msg.payload as { enabled?: boolean }).enabled);
            await this.store.getConfig().update("checkModelUpdates", enabled);
            if (enabled) await this.modelUpdates.tick();
            break;
          }
          case "modelUpdate":
            // Not awaited: a download or a checksum takes minutes.
            void this.modelUpdates.handle(msg);
            break;
          case "setDuplicateToolCallGuardEnabled": {
            const enabled = !!(msg.payload && (msg.payload as { enabled?: boolean }).enabled);
            await this.store.getConfig().update("duplicateToolCallGuardEnabled", enabled);
            await this.pushState();
            break;
          }
          case "installLlamaCppByTag":
            await this.modelActions.installLlamaCppByTag();
            await this.pushState();
            break;
          case "installLlamaCppFromArchive":
            await this.modelActions.installLlamaCppFromArchive();
            await this.pushState();
            break;
          case "cancelLlamaInstall":
            this.modelActions.cancelLlamaInstall();
            break;
          case "retryLlamaInstall":
            await this.modelActions.retryLlamaInstall();
            await this.pushState();
            break;
          case "dismissLlamaInstall":
            if (this.lastInstall?.status !== "running") this.postLlamaInstall({ status: "idle" });
            break;
          case "switchBackend":
            await this.modelActions.switchBackend(msg.payload as UiBackend);
            await this.pushState();
            break;
          case "openExternal": {
            const url = typeof msg.url === "string" ? msg.url : "";
            if (/^https?:\/\//i.test(url)) {
              // As a string: a Uri decodes "%26" in a query and VS Code then opens it
              // as "&". openExternal accepts strings, only its types do not say so.
              await vscode.env.openExternal(url as unknown as vscode.Uri);
            }
            break;
          }
          case "useLibraryModel": {
            const filePath = typeof msg.path === "string" ? msg.path : "";
            if (filePath && isDflashDraftFile(filePath)) {
              await this.inspectLibraryDraft(filePath, msg.requestId);
            } else if (filePath) {
              await this.modelActions.selectModel(filePath);
            }
            break;
          }
          case "inspectLibraryDraft":
            if (typeof msg.path === "string" && msg.path) await this.inspectLibraryDraft(msg.path, msg.requestId);
            break;
          case "useLibraryDraft": {
            const filePath = typeof msg.path === "string" ? msg.path : "";
            if (filePath) {
              await this.useDflashDraft(filePath, msg.model, msg.drafter);
            }
            break;
          }
          case "copyPath": {
            const filePath = typeof msg.path === "string" ? msg.path : "";
            if (filePath) {
              await vscode.env.clipboard.writeText(filePath);
              vscode.window.setStatusBarMessage("Llama AIO: path copied", 2000);
            }
            break;
          }
          case "hideLibraryModel": {
            await this.hideLibraryPath(typeof msg.path === "string" ? msg.path : "");
            break;
          }
          case "unhideLibraryModel": {
            await this.unhideLibraryPath(typeof msg.path === "string" ? msg.path : "");
            break;
          }
          case "removeLibraryQuant": {
            const quantPath = typeof msg.path === "string" ? msg.path : "";
            const companions = Array.isArray(msg.companionPaths)
              ? msg.companionPaths.filter((p: unknown): p is string => typeof p === "string")
              : [];
            const confirmed = Array.isArray(msg.confirmedPaths)
              ? msg.confirmedPaths.filter((p: unknown): p is string => typeof p === "string")
              : undefined;
            await this.removeOwnedQuant(quantPath, companions, confirmed);
            break;
          }
          case "cleanPartialDownloads":
            await this.cleanPartialDownloads();
            break;
          case "resumePartialDownloads":
            await this.resumePartialDownloads();
            break;
          case "openWebUi":
            await this.openWebUi();
            break;
          case "copyLocalApiKey":
            await this.copyLocalApiKey();
            break;
          case "copyText": {
            const text = typeof msg.text === "string" ? msg.text : "";
            if (text) {
              await vscode.env.clipboard.writeText(text);
              vscode.window.setStatusBarMessage("Llama AIO: copied", 2500);
            }
            break;
          }
          case "setShowRouterModels":
            await this.store.getConfig().update("showRouterModels", msg.enabled === true);
            this.notifyChatModels();
            await this.pushState();
            break;
          case "finishChatThinking":
            await this.chatProvider?.finishChatThinking(msg.requestId);
            break;
          case "sendTest":
            await this.runTestMessage(typeof msg.text === "string" ? msg.text : "", msg.thinking === true);
            break;
          case "finishTestThinking":
            await this.finishTestThinking();
            break;
          case "cancelTest":
            this.testCancel?.cancel();
            break;
          case "openAdvanced":
            this.openAdvancedPanel();
            break;
          case "openCopilotChat":
            await vscode.commands.executeCommand("workbench.action.chat.open").then(undefined, () =>
              vscode.window.showInformationMessage("Open Copilot Chat and choose a Llama AIO model in its model picker.")
            );
            break;
          case "dismissSetup":
            this.lastTestResult = undefined;
            this.testCancel?.cancel();
            await this.globalState?.update(SETUP_DONE_KEY, true);
            await this.pushState();
            break;
          case "searchLibraryHf":
            await this.searchLibraryHf(typeof msg.query === "string" ? msg.query : "", msg.requestId, msg.sort, msg.offset);
            break;
          case "listLibraryHfFiles":
            await this.listLibraryHfFiles(typeof msg.modelId === "string" ? msg.modelId : "", msg.requestId);
            break;
          case "downloadLibraryHf":
            void this.runLibraryDownload(
              typeof msg.modelId === "string" ? msg.modelId : "",
              typeof msg.filePath === "string" ? msg.filePath : "",
              msg.includeDraft
            );
            break;
          case "pauseDownload":
            downloadManager.pause(typeof msg.id === "string" ? msg.id : "");
            break;
          case "resumeDownload":
            downloadManager.resume(typeof msg.id === "string" ? msg.id : "");
            break;
          case "retryDownload":
            void this.retryDownload(typeof msg.id === "string" ? msg.id : "");
            break;
          case "cancelDownload":
            downloadManager.cancel(typeof msg.id === "string" ? msg.id : "");
            break;
          case "setHfToken": {
            const token = await vscode.window.showInputBox({
              title: "Hugging Face access token",
              prompt:
                "Paste a token with access to gated repos (stored in VS Code Secret Storage; leave empty to clear).",
              password: true,
              ignoreFocusOut: true,
            });
            if (token !== undefined) {
              const trimmed = token.trim();
              if (this.hfTokens) {
                if (trimmed) {
                  await this.hfTokens.set(trimmed);
                } else {
                  await this.hfTokens.delete();
                }
              } else {
                // No secret store available (e.g. tests): keep the legacy path.
                await this.store.getConfig().update("hfToken", trimmed);
              }
              vscode.window.setStatusBarMessage(
                trimmed ? "Llama AIO: Hugging Face token saved" : "Llama AIO: Hugging Face token cleared",
                4000
              );
            }
            break;
          }
          case "revealInOs": {
            const targetPath = typeof msg.path === "string" ? msg.path : "";
            if (!targetPath) {
              break;
            }
            if (!fs.existsSync(targetPath)) {
              vscode.window.showWarningMessage(`Llama AIO: Path not found:\n${targetPath}`);
              break;
            }
            const uri = vscode.Uri.file(targetPath);
            try {
              const st = fs.statSync(targetPath);
              if (st.isDirectory()) {
                // Open the folder itself in the OS file manager.
                await vscode.env.openExternal(uri);
              } else {
                await vscode.commands.executeCommand("revealFileInOS", uri);
              }
            } catch (e) {
              vscode.window.showErrorMessage(
                `Llama AIO: Could not open path: ${e instanceof Error ? e.message : String(e)}`
              );
            }
            break;
          }
        }
      } catch (e) {
        if (msg.type === "start" || msg.type === "reload") {
          const kind = msg.type;
          await reportLaunchFailure(kind === "reload" ? "Reload failed" : "Start failed", e, async () => {
            await this.store.getConfig().update("launchMode", "background");
            await vscode.commands.executeCommand(kind === "reload" ? "llamaAio.reloadServer" : "llamaAio.startServer");
          });
        } else {
          vscode.window.showErrorMessage(
            `Llama AIO: ${e instanceof Error ? e.message : String(e)}`
          );
        }
        await this.pushState();
      }
  }

  private async detectGpusForEstimate(cpuOnly: boolean): Promise<GpuMemoryInfo[]> {
    if (cpuOnly || activeInstallLock()) {
      return [];
    }
    // Async: nvidia-smi / rocm-smi / --list-devices must not block the extension host.
    const gpus = await detectGpusAsync(false, this.processManager.resolveBinary());
    // A saved main GPU / split from the pre-fix GPU order: keep it on the same cards.
    await this.processManager.migrateLegacyGpuOrder(gpus);
    return gpus;
  }

  /**
   * The one memory path for the sidebar: core estimate + fit verdict for the
   * saved settings. Spill confirmation, the state push and live edits all go
   * through `computeMemoryView`, so the bars and the dialog cannot disagree.
   */
  private async memoryForSaved(cpuOnly: boolean) {
    const [gpus, features] = await Promise.all([
      this.detectGpusForEstimate(cpuOnly), this.processManager.getServerFeatures(),
    ]);
    this.serverFeatures = features;
    const state = this.store.getState();
    this.lastGpus = gpus;
    return {
      gpus,
      ...computeMemoryView(state.modelCapabilities, supportedPerformanceSettings(state.loadSettings, features), gpus, {
        cpuOnly,
        draftCaps: resolveDraftCapabilities(state.loadSettings),
        withFixes: true,
      }),
    };
  }

  /**
   * What the profile resolver decided for the model being served: the same
   * `explain*` calls the request path uses, plus the mode sent last on this
   * target. Local: the running model (a pending selection is reported apart).
   */
  private profileInfo(caps: ModelCapabilities | undefined, launchedPath: string | undefined, selectedPath: string | undefined) {
    const lastMode = this.perf.get().modelMode;
    if (this.store.isRemote()) {
      const info = this.processManager.remote.current();
      if (!info) return null;
      const match = explainRemoteModelModes(info);
      const levels = serverReasoningLevels(info.chatTemplateCaps);
      const set = resolveServerModelModes(match.profile, info.chatTemplateCaps);
      return {
        advertised: info.modelId || info.modelAlias || info.modelName || "",
        family: set?.familyLabel || "",
        via: match.via,
        nameSource: match.nameSource || "",
        identityField: match.identityField || "",
        defaultMode: set?.defaultMode || "",
        modes: set ? Object.keys(set.modes) : [],
        serverLevels: levels,
        lastMode: lastMode || "",
        pendingModel: "",
      };
    }
    const served = launchedPath || selectedPath;
    if (!served) return null;
    const match = explainLocalModelModes(caps, served, launchedPath);
    return {
      advertised: path.basename(served),
      family: match.profile?.familyLabel || "",
      via: match.via,
      nameSource: match.nameSource || "",
      identityField: match.identityField || "",
      defaultMode: match.profile?.defaultMode || "",
      modes: match.profile ? Object.keys(match.profile.modes) : [],
      serverLevels: [] as string[],
      lastMode: lastMode || "",
      pendingModel: launchedPath && selectedPath && path.resolve(launchedPath) !== path.resolve(selectedPath) ? path.basename(selectedPath) : "",
    };
  }

  /** Get started is finished once a reply completed (or the user dismissed it). Sticky. */
  private async onboardingDone(): Promise<boolean> {
    if (this.globalState?.get<boolean>(SETUP_DONE_KEY)) {
      return true;
    }
    const replied = (this.perf.get().history || []).some((h) => !h.outcome || h.outcome === "completed");
    if (replied) {
      await this.globalState?.update(SETUP_DONE_KEY, true);
    }
    return replied;
  }

  private cpuOnlyBackend(): boolean {
    return this.installer.resolveActiveUiBackend() === "cpu" || this.processManager.isCpuBackend();
  }

  /** Model / load settings / launch mode edits that the running server has not picked up. */
  private pendingChanges(): SettingChange[] {
    const launched = this.processManager.getLaunchedConfig();
    if (!launched) {
      return [];
    }
    const state = this.store.getState();
    // Compare what start would ship: CPU builds ignore the GPU fields, so saved GPU
    // preferences must not show up as "changes" (same rule as the dirty fingerprint).
    const cpu = this.processManager.isCpuBackend();
    const running = launched.loadSettings && (cpu ? normalizeLoadSettingsForCpuBackend(launched.loadSettings) : launched.loadSettings);
    const desired = cpu ? normalizeLoadSettingsForCpuBackend(state.loadSettings) : state.loadSettings;
    const features = this.serverFeatures.probed ? this.serverFeatures : launched.serverFeatures;
    const effective = features ? effectiveServerCacheSettings(desired, features, state.modelCapabilities) : undefined;
    const changes = diffLoadSettings(
      running && effective && launched.cacheSettings ? { ...running, ...launched.cacheSettings } : running,
      effective && launched.cacheSettings ? { ...desired, ...effective } : desired,
    );
    if (launched.modelPath && state.selectedModelPath && !sameModelFile(launched.modelPath, state.selectedModelPath)) {
      changes.unshift({
        key: "model",
        label: "model",
        from: path.basename(launched.modelPath),
        to: path.basename(state.selectedModelPath),
      });
    }
    const mode = this.processManager.effectiveLaunchMode();
    if (launched.launchMode && launched.launchMode !== mode) {
      changes.push({ key: "launchMode", label: "launch mode", from: launched.launchMode, to: mode });
    }
    return changes;
  }

  /** Undo offer under the profile buttons. It ends with the next edit or model change. */
  private profileNote: { text: string; action: string; before: ProfileSnapshot; after: string } | undefined;

  private profileNoteKey(): string {
    const state = this.store.getState();
    const view = this.store.getProfilesView();
    return JSON.stringify([state.selectedModelPath, state.loadSettings, state.requestSettings, view?.items.map(i => [i.id, i.name]), view?.active]);
  }

  private async profileAction(msg: ProfileAction): Promise<void> {
    if (this.store.isRemote() || !msg.model || this.store.getState().selectedModelPath !== msg.model) return;
    if (msg.payload && Object.keys(msg.payload).length) await this.store.updateLoadSettings(msg.payload as Partial<LlamaLoadSettings>);
    if (msg.request && Object.keys(msg.request).length) await this.store.updateRequestSettings(msg.request as Partial<RequestSettings>);
    const name = this.store.getProfilesView()?.activeName || "";
    const options = { cpuOnly: this.cpuOnlyBackend() };
    let note: { text: string; action: string; before: ProfileSnapshot } | undefined;
    await this.queueLoraChange(async () => {
      switch (msg.type) {
        case "pickProfile": {
          const done = await this.store.selectProfile(msg.id, options);
          if (done?.edited) note = { text: `Unsaved edits to ${name} set aside.`, action: "Bring back", before: done.before };
          break;
        }
        case "saveProfile":
          await this.store.saveProfile(msg.name, msg.includeRequest, options);
          break;
        case "updateProfile": {
          const before = await this.store.updateProfile(options);
          if (before) note = { text: `${name} updated.`, action: "Undo", before };
          break;
        }
        case "revertProfile": {
          const before = await this.store.revertProfile();
          if (before) note = { text: "Edits reverted.", action: "Undo", before };
          break;
        }
        case "renameProfile":
          await this.store.renameProfile(msg.id, msg.name);
          break;
        case "deleteProfile": {
          const before = await this.store.deleteProfile(msg.id, options);
          if (before) note = { text: `${before.memory.profiles.find(p => p.id === msg.id)?.name} deleted.`, action: "Undo", before };
          break;
        }
        case "forgetMissing":
          await this.store.forgetMissing(msg.kind as ProfileNotice["kind"], options);
          break;
        case "undoProfile":
          if (this.profileNote) await this.store.restoreProfiles(this.profileNote.before);
          break;
      }
      const failed = await applyProfileLora(this.store, this.processManager);
      if (failed) vscode.window.showErrorMessage(failed);
    });
    this.profileNote = note && { ...note, after: this.profileNoteKey() };
    this.syncSpeculativeMode();
  }

  /** The profile the running server uses, under its current name. */
  private runningProfile(changes = this.pendingChanges()): { model: string; profile: LaunchedProfile } | undefined {
    const launched = this.store.isRemote() ? undefined : this.processManager.getLaunchedConfig();
    if (!launched?.profile) return undefined;
    // Same settings as the selection: then it runs the selected profile, whatever it was started as.
    const same = !changes.length && loraStrengthsApplied(launched.loadSettings, this.store.getState().loadSettings);
    const active = same ? this.store.getActiveProfile() : undefined;
    const profile = active ?? { ...launched.profile, name: this.store.getProfileName(launched.modelPath, launched.profile) };
    return { model: launched.modelPath, profile };
  }

  /** When the last reply that counted towards a profile's speed finished. */
  private lastSpeedAt = Date.now();

  /** Add a finished reply to the speed of the profile that produced it. */
  noteReplySpeed(): void {
    const reply = this.store.isRemote() ? undefined : this.perf.get().history?.[0];
    if (!reply || reply.finishedAt <= this.lastSpeedAt) return;
    this.lastSpeedAt = reply.finishedAt;
    // A few tokens say little about speed.
    if ((reply.outcome && reply.outcome !== "completed") || !reply.genTokPerSec || (reply.completionTokens ?? 0) < 32) return;
    const running = this.runningProfile();
    if (running) void this.store.recordProfileSpeed(running.model, running.profile, reply.genTokPerSec).then(() => this.postStatusNow()).catch(() => undefined);
  }

  /** Profile row of the Model card and the profile named in the Server card. */
  private profileFields(changes = this.pendingChanges()) {
    const view = this.store.getProfilesView(this.lastGpus.length);
    if (this.profileNote && this.profileNote.after !== this.profileNoteKey()) this.profileNote = undefined;
    const running = this.runningProfile(changes);
    return {
      profiles: view ? { ...view, model: this.store.getState().selectedModelPath,
        note: this.profileNote ? { text: this.profileNote.text, action: this.profileNote.action } : null } : null,
      runningProfile: running ? { id: running.profile.id, name: running.profile.name, edited: running.profile.edited } : null,
    };
  }

  /** Command palette: pick a profile, load it, and reload the server when it needs that. */
  async switchProfile(): Promise<void> {
    const view = this.store.getProfilesView(this.lastGpus.length);
    if (!view) {
      vscode.window.showInformationMessage(this.store.isRemote()
        ? "Llama AIO: profiles are for models on this computer." : "Llama AIO: select a model first.");
      return;
    }
    const model = this.store.getState().selectedModelPath;
    const running = this.runningProfile();
    const runs = (id: string) => !!running && running.profile.id === id && sameModelFile(running.model, model);
    const picked = await vscode.window.showQuickPick(view.items.map(item => ({
      id: item.id,
      label: item.name,
      description: [
        ...(item.id === view.active ? [view.changes.length ? "selected, edited" : "selected"] : []), ...(runs(item.id) ? ["running"] : []),
      ].join(" · "),
      detail: [item.detail, item.speed ? `${Math.round(item.speed)} tok/s` : "not measured"].filter(Boolean).join(" · "),
    })), { title: `Profile for ${friendlyModelTitle(this.store.getState().modelCapabilities?.name, model)}`, placeHolder: "Loads the profile and reloads the server if it is running" });
    if (!picked) return;
    try {
      if (picked.id !== view.active) await this.profileAction({ type: "pickProfile", id: picked.id, model });
    } finally {
      await this.pushState();
    }
    if (this.processManager.getLaunchedConfig() && this.pendingChanges().length) await this.modelActions.launch("reload");
  }

  private discardUnappliedAttachments(): Promise<void> {
    return this.queueLoraChange(async () => {
      const launched = this.processManager.getLaunchedConfig();
      const state = this.store.getState();
      if (this.store.isRemote() || !launched?.loadSettings || !sameModelFile(launched.modelPath, state.selectedModelPath)) return;

      const loraPending = diffLoadSettings(launched.loadSettings, state.loadSettings).some(change => change.key === "loraAdapters");
      const { mmprojPath, plePath, loraAdapters } = launched.loadSettings;
      const ran = normalizeLoadSettings(launched.loadSettings);
      await this.store.updateLoadSettings({
        mmprojPath: mmprojPath || "", plePath: plePath || "", loraAdapters: loraAdapters || [],
        // Where the projector runs, and the Drafting row.
        mmprojOffloadToGpu: ran.mmprojOffloadToGpu, mmprojDevice: ran.mmprojDevice,
        speculativeMode: ran.speculativeMode, maxDraftTokens: ran.maxDraftTokens, draftModelPath: ran.draftModelPath,
        draftGpuOffload: ran.draftGpuOffload, draftDevice: ran.draftDevice,
      });
      this.syncSpeculativeMode();
      if (loraPending) {
        try {
          await this.processManager.applyLoraScales();
        } catch (error) {
          const current = this.store.getState();
          if (current.selectedModelPath === state.selectedModelPath &&
            JSON.stringify(current.loadSettings.loraAdapters) === JSON.stringify(loraAdapters || [])) {
            await this.store.updateLoadSettings({ loraAdapters: state.loadSettings.loraAdapters });
          }
          throw error;
        }
      }
    });
  }

  /** Restore the running server settings, including live LoRA edits. */
  private discardUnappliedChanges(): Promise<void> {
    return this.queueLoraChange(() => this.restoreLaunchedSettings());
  }

  private async restoreLaunchedSettings(): Promise<void> {
    const launched = this.processManager.getLaunchedConfig();
    if (!launched) {
      return;
    }
    const state = this.store.getState();
    if (launched.modelPath && launched.modelPath !== state.selectedModelPath) {
      await this.store.applySelectedModel(launched.modelPath);
    }
    if (launched.loadSettings) {
      const restore = launched.loadSettings;
      await this.store.restoreLaunched({ ...restore, plePath: restore.plePath || "", loraAdapters: restore.loraAdapters || [] },
        launched.profile, { cpuOnly: this.cpuOnlyBackend(), cpuBackend: this.processManager.isCpuBackend() });
    }
    const mode = this.processManager.effectiveLaunchMode();
    if (launched.launchMode && launched.launchMode !== mode) {
      await this.store.getConfig().update("launchMode", launched.launchMode);
    }
    this.syncSpeculativeMode();
  }

  /** Keep sidebar speculative line in sync with Load settings (clears stale % when off). */
  syncSpeculativeMode(): void {
    if (this.store.isRemote()) {
      this.perf.setSpeculativeMode(undefined);
      return;
    }
    const mode = this.store.getState().loadSettings.speculativeMode || "off";
    this.perf.setSpeculativeMode(normalizeSpeculativeMode(mode));
  }

  /** Ask to switch back when a local lifecycle action arrives in remote mode. */
  private async refuseRemote(action: string): Promise<boolean> {
    if (!this.store.isRemote()) {
      return false;
    }
    const choice = await vscode.window.showWarningMessage(
      remoteLifecycleMessage(action, this.store.getServerTarget().label),
      "Switch to this machine"
    );
    if (choice === "Switch to this machine") {
      await this.switchToLocal();
    }
    return true;
  }

  /**
   * Hand-started llama-server processes on loopback, while this machine's own
   * server is stopped. Empty while a server we own is running or remote mode is on.
   * Cached for 20s so status polling does not rescan; the scan itself is async.
   */
  private async localServersForSidebar(
    status: ReturnType<ProcessManager["getStatus"]>,
    httpReady = false,
    explicitScan = false
  ): Promise<DiscoveredLlamaServer[]> {
    if (!explicitScan && (this.store.isRemote() || status.running || status.starting || httpReady)) {
      this.localServerScan = undefined;
      return [];
    }
    // A scan started for another port list is never used or cached: after the list
    // changes, the next look starts a scan for the new list at once.
    const extraPorts = this.store.getConfig().get<number[]>("extraServerPorts") || [];
    const skip = status.ownedByThisExtension && status.pid ? [status.pid] : [];
    const key = JSON.stringify([extraPorts, skip]);
    const now = Date.now();
    if (this.localServerScan?.key === key && now - this.localServerScan.at < 20_000) {
      return this.localServerScan.servers;
    }
    if (this.localServerScanRun?.key !== key) {
      const scan: { key: string; run: Promise<DiscoveredLlamaServer[]> } = {
        key,
        run: this.discoverLocalServers(skip, extraPorts)
          .catch(() => [])
          .then((servers) => {
            if (this.localServerScanRun === scan) this.localServerScan = { at: Date.now(), key, servers };
            return servers;
          })
          .finally(() => {
            if (this.localServerScanRun === scan) this.localServerScanRun = undefined;
          }),
      };
      this.localServerScanRun = scan;
    }
    return this.localServerScanRun.run;
  }

  /** Fields the sidebar needs to draw remote mode. Included in state and status patches. */
  private remoteFields(): Record<string, unknown> {
    const remote = this.store.isRemote();
    const target = this.store.getServerTarget();
    const info = remote ? this.processManager.remote.current() : undefined;
    return {
      serverMode: remote ? "remote" : "local",
      remoteUrl: this.store.getServerPreferences().remoteUrl,
      remoteLabel: remote ? target.label : "",
      showRouterModels: this.store.getConfig().get<boolean>("showRouterModels") === true,
      hasApiKey: this.currentHasApiKey(),
      remote: info,
      nextRetryAt: remote ? this.processManager.remote.nextRetryAt() : undefined,
      remoteHint: info?.error ? connectionHint(info.error.kind, target.baseUrl) : "",
    };
  }

  private currentHasApiKey(): boolean {
    if (!this.apiKeys || !this.store.isRemote()) {
      return false;
    }
    const origin = originOf(this.store.getEndpoint());
    return !!origin && !!this.apiKeys.get(origin);
  }

  private rememberRemoteModel(): void {
    const info = this.processManager.remote.current();
    if (info?.modelId) {
      void this.store.setLastRemoteModelId(info.modelId, info.url).catch(() => undefined);
    }
  }

  /** Show the connect form. If the sidebar is not open yet, it opens on the next ready. */
  openConnectForm(): void {
    this.wantConnectForm = true;
    this.flushSidebarRequests();
  }

  private async testRemote(rawUrl: string, apiKey: string, requestId: number, keyOrigin?: string): Promise<void> {
    let url: string;
    try {
      url = normalizeServerUrl(rawUrl);
    } catch (e) {
      this.post({
        type: "remoteProbe", requestId,
        error: e instanceof Error ? e.message : String(e),
      });
      return;
    }
    const origin = originOf(url);
    const key = draftKeyForOrigin(apiKey, keyOrigin, origin) || (origin ? await this.apiKeys?.load(origin) : undefined);
    try {
      const info = await probeRemoteServer(url, { apiKey: key });
      this.post({
        type: "remoteProbe", requestId, payload: info,
        label: remoteStateLabel(info.state, { modelConfirmed: Boolean(info.modelId) }),
      });
    } catch (e) {
      this.post({
        type: "remoteProbe", requestId,
        error: e instanceof Error ? e.message : String(e),
      });
    }
  }

  /** Save a remote URL and probe it. Confirms plain HTTP to a public address once. */
  async connectRemote(rawUrl: string, label: string, apiKey: string, keyOrigin?: string): Promise<void> {
    let url: string;
    try {
      url = normalizeServerUrl(rawUrl);
    } catch (e) {
      void vscode.window.showErrorMessage(e instanceof Error ? e.message : String(e));
      return;
    }
    if (isPublicPlainHttp(url) && !this.store.isPlainHttpConfirmed(url)) {
      const choice = await vscode.window.showWarningMessage(
        `${url} is plain HTTP on a public address. The API key and chat will travel unencrypted. Connect anyway?`,
        { modal: true },
        "Connect"
      );
      if (choice !== "Connect") {
        return;
      }
      await this.store.confirmPlainHttp(url);
    }
    const local = this.store.isRemote() ? undefined : this.processManager.getStatus();
    if (local?.running || local?.starting) {
      const choice = await vscode.window.showWarningMessage(
        `A local llama-server is still ${local.starting ? "loading" : "running"}. Stop it, or leave it running in the background?`,
        { modal: true },
        "Stop",
        "Keep running"
      );
      if (!choice) {
        return;
      }
      if (choice === "Stop") {
        await this.processManager.stop(true);
      }
    }
    const origin = originOf(url)!;
    const typedKey = draftKeyForOrigin(apiKey, keyOrigin, origin);
    if (typedKey) {
      if (!this.apiKeys) {
        void vscode.window.showWarningMessage("API key storage is not available in this window.");
      } else {
        await this.apiKeys.set(origin, typedKey);
      }
    } else {
      // Reconnecting to a server used before: its key may only be in Secret Storage.
      await this.apiKeys?.load(origin);
    }
    await this.store.setRemoteServer(url, label);
    this.processManager.remote.reset();
    this.perf.setSpeculativeMode(undefined);
    await this.processManager.remote.refresh(true);
    this.rememberRemoteModel();
    this.notifyChatModels();
    await this.pushState();
    // Closes the connect form once the new target is live, including when the
    // user edited an existing connection (the mode does not change then).
    this.post({ type: "remoteConnected" });
  }

  async switchToLocal(): Promise<void> {
    await this.store.setServerMode("local");
    this.processManager.remote.reset();
    this.syncSpeculativeMode();
    this.notifyChatModels();
    await this.pushState();
  }

  async promptApiKey(): Promise<void> {
    if (!this.store.isRemote()) {
      return;
    }
    const target = this.store.getServerTarget();
    const value = await vscode.window.showInputBox({
      title: `API key for ${target.label}`,
      prompt: "Stored in VS Code Secret Storage. Leave empty to forget the key. It is never written to config.json.",
      password: true,
      ignoreFocusOut: true,
    });
    if (value === undefined) {
      return;
    }
    const origin = originOf(target.baseUrl);
    if (!origin) {
      return;
    }
    if (!value.trim()) {
      await this.apiKeys?.delete(origin);
    } else if (this.apiKeys) {
      await this.apiKeys.set(origin, value.trim());
    } else {
      void vscode.window.showWarningMessage("API key storage is not available in this window.");
      return;
    }
    this.processManager.remote.reset();
    await this.processManager.remote.refresh(true);
    this.rememberRemoteModel();
    this.notifyChatModels();
    await this.pushState();
  }

  async forgetApiKey(): Promise<void> {
    if (!this.store.isRemote()) {
      return;
    }
    const origin = originOf(this.store.getEndpoint());
    if (!origin) {
      return;
    }
    await this.apiKeys?.delete(origin);
    this.processManager.remote.reset();
    await this.processManager.remote.refresh(true);
    this.notifyChatModels();
    await this.pushState();
  }

  async copyDiagnostics(): Promise<void> {
    const target = this.store.getServerTarget();
    const text = formatRemoteDiagnostics(this.processManager.remote.current(), {
      url: target.baseUrl,
      label: target.label,
      hasApiKey: this.currentHasApiKey(),
    });
    await vscode.env.clipboard.writeText(text);
    void vscode.window.showInformationMessage("Connection diagnostics copied. The API key is not included.");
  }

  /**
   * Ask before start/reload when core's memory estimate says the load will spill.
   * The webview's live chart is display-only and is not consulted here.
   */
  async confirmIfMemorySpill(): Promise<boolean> {
    const { estimate: est, view } = await this.memoryForSaved(this.cpuOnlyBackend());
    if (!est?.willSpill) {
      return true;
    }
    const warning =
      view?.headline ||
      est.warnings[0] ||
      "These settings leave too little memory headroom and may spill or thrash (much slower).";
    // Modal dialogs already include a localized Cancel — passing "Cancel" too
    // shows two Abbrechen buttons.
    const choice = await vscode.window.showWarningMessage(
      warning,
      { modal: true },
      "Continue anyway"
    );
    return choice === "Continue anyway";
  }

  /**
   * Rebuild and post the full sidebar state. Calls are coalesced: while one
   * push runs, every further caller shares a single trailing push, so a burst
   * of events (save + config echo + remote change) costs two rebuilds, not N,
   * and an older rebuild can never land after a newer one.
   */
  pushState(): Promise<void> {
    if (!this.pushInFlight) {
      this.pushInFlight = this.pushStateNow().finally(() => {
        this.pushInFlight = undefined;
      });
      return this.pushInFlight;
    }
    if (!this.pushTrailing) {
      this.pushTrailing = this.pushInFlight
        .catch(() => undefined)
        .then(() => {
          this.pushTrailing = undefined;
          return this.pushState();
        });
    }
    return this.pushTrailing;
  }

  /** Models whose recommendation was looked up for settings from before profiles. */
  private readonly autoTried = new Set<string>();

  private async pushStateNow(only?: vscode.Webview): Promise<void> {
    syncPerfTarget(this.perf, this.store, this.processManager);
    if (!this.hasViews()) {
      return;
    }
    // Paint Server ready/stopped before GPU probes and library scans. Reuse
    // that probe below instead of a second /health round-trip.
    const httpReady = await this.postStatusNow();
    this.syncSpeculativeMode();
    const remoteMode = this.store.isRemote();
    let state = this.store.getState();
    // Refresh GGUF caps when older state lacks size / arch dims needed for estimates.
    if (
      !remoteMode &&
      state.selectedModelPath &&
      (!state.modelCapabilities?.fileSizeBytes ||
        state.modelCapabilities.path !== state.selectedModelPath ||
        // Stale caps from before SWA / per-layer KV support (e.g. Gemma 4).
        (state.modelCapabilities.architecture === "gemma4" &&
          !state.modelCapabilities.slidingWindowPattern) ||
        // Stale caps from before llama.cpp's hard-coded SWA layouts were known
        // (Muse Glimmer, Gemma 2/3, gpt-oss, Llama 4, …).
        capsMissDefaultSwaPattern(state.modelCapabilities) ||
        // Stale caps from before hybrid full-attention interval (e.g. Qwen3.5 / qwen4exp).
        ((state.modelCapabilities.architecture === "qwen35" ||
          state.modelCapabilities.architecture === "qwen35moe" ||
          isQwen4expArchitecture(state.modelCapabilities.architecture)) &&
          !state.modelCapabilities.fullAttentionInterval) ||
        (isQwen4expArchitecture(state.modelCapabilities.architecture) &&
          (state.modelCapabilities.pleShare === undefined ||
            !Number.isFinite(state.modelCapabilities.pleShare) ||
            // Stale 40% heuristic from scanning only shard 1 (PLE often lives in shard 2).
            ((state.modelCapabilities.shardCount ?? 1) > 1 &&
              state.modelCapabilities.pleShare === 0.4))))
    ) {
      try {
        state = await this.store.applySelectedModel(state.selectedModelPath);
      } catch {
        // keep previous
      }
    }

    const status = this.processManager.getStatus();
    const binary = this.processManager.resolveBinary();
    const modelsDir = getModelsDir(this.store.getConfig());
    const localEntries = remoteMode ? [] : listLocalModelEntries(this.store.getConfig());
    const localModelCount = localEntries.length;
    const library = remoteMode ? null : await this.libraryPayload(state.selectedModelPath, status);
    const localSourceDirs = listActiveModelSourceDirs(this.store.getConfig(), localEntries);
    const localSources = localSourceDirs.map((s) => s.source);

    const caps = state.modelCapabilities;
    const build = this.installer.getInstalledInfoCached();
    const backendOptions = this.installer.getUiBackendOptions();
    // Active UI backend only — do not OR stale resolved/configured flags
    // (those stuck Load settings in CPU mode after switching back to Vulkan).
    const selectedUiBackend = (build.activeBackend ||
      build.resolvedBackend ||
      (build.configuredBackend === "auto" ? "vulkan" : build.configuredBackend)) as string;
    const cpuOnly = selectedUiBackend === "cpu";
    const { gpus, view: memoryView } = remoteMode
      ? { gpus: [] as GpuMemoryInfo[], view: undefined }
      : await this.memoryForSaved(cpuOnly);
    if (!remoteMode && state.selectedModelPath && !this.autoTried.has(state.selectedModelPath)) {
      this.autoTried.add(state.selectedModelPath);
      await this.store.ensureAutoProfile({ cpuOnly }).catch(() => undefined);
    }
    const draftCaps = resolveDraftCapabilities(state.loadSettings);
    const launched = this.processManager.getLaunchedConfig();
    const changes = this.pendingChanges();
    const updateCheck = this.installer.peekUpdateCheck();

    this.post({
      type: "state",
      payload: {
        state,
        status: { ...status, httpReady },
        perf: this.perf.get(),
        perfLines: this.perf.detailLines(),
        hasLastContext: this.perf.hasLastRequestContext(),
        hasLastResponse: this.perf.hasLastResponseTrace(),
        promptReplacementsEnabled: this.store.isPromptReplacementsEnabled(),
        wikipediaLookupEnabled: this.store.isWikipediaLookupEnabled(),
        duplicateToolCallGuardEnabled: this.store.isDuplicateToolCallGuardEnabled(),
        copilotChatAvailable: isCopilotChatAvailable(),
        onboardingDone: await this.onboardingDone(),
        endpoint: this.store.getEndpoint(),
        localServers: await this.localServersForSidebar(status, httpReady),
        ...this.remoteFields(),
        binary,
        binaryExists: fs.existsSync(binary),
        modelsDir,
        localModelCount,
        library,
        localSources,
        localSourceDirs,
        modelName: friendlyModelTitle(caps?.name, state.selectedModelPath),
        modelNameRaw: displayModelTitle(caps?.name, state.selectedModelPath),
        changes,
        ...this.profileFields(changes),
        startedAt: launched?.startedAt,
        launchedSettings: launched?.loadSettings ?? null,
        defaults: DEFAULT_LOAD_SETTINGS,
        requestDefaults: DEFAULT_REQUEST_SETTINGS,
        serverFeatures: remoteMode ? NO_SERVER_FEATURES : this.serverFeatures,
        chatTemplateProblem: chatTemplateFileProblem(state.loadSettings) || "",
        lora: this.loraPayload(state, caps, launched, remoteMode),
        pleTable: {
          supported: !!caps?.pleSupported || (caps?.pleShare || 0) > 0,
          path: state.loadSettings.plePath,
          bytes: caps?.pleOverrideBytes || 0,
          problem: caps?.pleOverrideError || "",
          missing: !!caps?.pleMissing,
        },
        build,
        backendOptions,
        selectedUiBackend,
        cpuOnly,
        launchMode: resolveLaunchMode(this.store.getConfig().get<string>("launchMode")),
        launchModeFallback: this.processManager.launchModeFallbackReason() || "",
        updateCheck,
        autoUpdateLlamaCpp: this.store.getConfig().get<boolean>("autoUpdateLlamaCpp") === true,
        checkModelUpdates: this.store.getConfig().get<boolean>("checkModelUpdates") !== false,
        memoryView: memoryView ?? null,
        profile: this.profileInfo(caps, launched?.modelPath, state.selectedModelPath),
        modeSampling: remoteMode
          ? describeModeSampling(resolveRemoteModelModes(this.processManager.remote.current()))
          : describeModeSampling(resolveLocalModelModes(caps, launched?.modelPath || state.selectedModelPath, launched?.modelPath)),
        memInputs: memoryEstimateInputs(
          caps,
          draftCaps,
          mmprojFileSize(state.loadSettings.mmprojPath)
        ),
        cpuCount: Math.max(1, os.cpus().length || 1),
        isWindows: process.platform === "win32",
        gpus: gpus.map((g, i) => ({
          totalBytes: g.totalBytes,
          usedBytes: g.usedBytes,
          name: g.name,
          shortName: shortGpuName(g, g.index ?? i),
          index: g.index ?? i,
          llamaDeviceId: g.llamaDeviceId,
        })),
        mtpSidecarPath:
          findSiblingMtpDraft(state.selectedModelPath || "") ||
          (isMtpSidecarFile({ path: state.loadSettings.draftModelPath }) ? state.loadSettings.draftModelPath : "") ||
          "",
        mtpAssistant: !remoteMode && isAssistantMtpDraft(
          isMtpSidecarFile({ path: state.loadSettings.draftModelPath })
            ? state.loadSettings.draftModelPath : findSiblingMtpDraft(state.selectedModelPath || "")),
        capabilities: caps
          ? {
              maxContextLength: caps.maxContextLength,
              blockCount: caps.blockCount,
              isMoe: caps.isMoe,
              expertCount: caps.expertCount,
              expertUsedCount: caps.expertUsedCount,
              architecture: caps.architecture,
              ropeFreqBase: caps.ropeFreqBase,
              nextnPredictLayers: caps.nextnPredictLayers,
              fileSizeBytes: caps.fileSizeBytes,
              embeddingLength: caps.embeddingLength,
              attentionHeadCount: caps.attentionHeadCount,
              attentionHeadCountKv: caps.attentionHeadCountKv,
              attentionHeadCountKvPerLayer: caps.attentionHeadCountKvPerLayer,
              keyLength: caps.keyLength,
              valueLength: caps.valueLength,
              keyLengthSwa: caps.keyLengthSwa,
              valueLengthSwa: caps.valueLengthSwa,
              slidingWindow: caps.slidingWindow,
              slidingWindowPattern: caps.slidingWindowPattern,
              fullAttentionInterval: caps.fullAttentionInterval,
              recurrentLayers: caps.recurrentLayers,
              ssmStateSize: caps.ssmStateSize,
              ssmInnerSize: caps.ssmInnerSize,
              ssmConvKernel: caps.ssmConvKernel,
              ssmGroupCount: caps.ssmGroupCount,
              pleShare: caps.pleShare,
            }
          : null,
      },
    }, only);
    if (library) {
      void this.modelUpdates.postView().catch((e) => console.warn("Llama AIO: model updates:", e));
      void this.postLibraryFits(
        [...library.groups, ...library.hiddenGroups].flatMap((group) => group.quants.map((quant) => quant.path)),
        cpuOnly
      );
    }

    // A backend switch can start a different lookup before the first one finishes.
    // Patch the hint immediately — a full pushState re-probes the binary and
    // would leave "Checking for updates…" on screen for a long time.
    if (updateCheck.pending && !this.updateChecksInFlight.has(selectedUiBackend)) {
      this.updateChecksInFlight.add(selectedUiBackend);
      void this.installer
        .getUpdateCheck(false)
        .then((check) => {
          if (this.installer.resolveActiveUiBackend() === selectedUiBackend) this.postUpdateCheck(check);
        })
        .catch(() => undefined)
        .finally(() => {
          this.updateChecksInFlight.delete(selectedUiBackend);
        });
    }
  }

  /** Live llama.cpp install/upgrade progress for the sidebar card. */
  postLlamaInstall(payload: {
    status: "idle" | "running" | "done" | "error" | "cancelled";
    phase?: string;
    message?: string;
    error?: string;
    percent?: number;
    received?: number;
    total?: number;
    bytesPerSec?: number;
    etaSeconds?: number;
    fileIndex?: number;
    fileCount?: number;
    assetName?: string;
    releaseTag?: string;
  }): void {
    // Kept for a sidebar opened later. A finished install needs no box.
    this.lastInstall = payload.status === "idle" || payload.status === "done" ? undefined : payload;
    this.post({ type: "llamaInstall", payload });
  }

  /** Show the real install state again after the page announced one that was refused. */
  repostLlamaInstall(): void {
    this.post({ type: "llamaInstall", payload: this.lastInstall ?? { status: "idle" } });
  }

  /** Push live start/reload progress into the Server card without a full state rebuild. */
  postBootProgress(message: string): void {
    this.post({
      type: "bootProgress",
      payload: {
        starting: true,
        message,
        running: false,
        configDirty: false,
      },
    });
  }

  /**
   * Patch the Server card from live process state (does not wait on Copilot
   * dialogs). Returns the /health result so callers can reuse it.
   */
  async postStatusNow(knownHttpReady?: boolean): Promise<boolean> {
    if (!this.hasViews()) {
      return knownHttpReady ?? false;
    }
    const status = await this.processManager.refreshStatus();
    const httpReady = knownHttpReady ?? (await this.processManager.isHttpReady());
    syncPerfTarget(this.perf, this.store, this.processManager);
    const ui = effectiveServerUiState({
      starting: status.starting,
      running: status.running,
      httpReady,
    });
    const changes = this.pendingChanges();
    this.post({
      type: "statusPatch",
      payload: {
        configDirty: ui.starting ? false : !!status.configDirty,
        changes: ui.starting ? changes.filter(change => change.key === "model") :
          status.configDirty ? changes : [],
        ...this.profileFields(changes),
        running: ui.ready,
        starting: ui.starting,
        httpReady,
        endpoint: status.endpoint,
        pid: status.pid,
        startMessage: status.startMessage || status.message,
        failure: status.failure,
        message: status.message,
        localServers: await this.localServersForSidebar(status, httpReady),
        perf: this.perf.get(),
        perfLines: this.perf.detailLines(),
        ...this.remoteFields(),
      },
    });
    return httpReady;
  }

  /** Update the DFlash draft hint immediately (before a full pushState finishes). */
  postDraftModelSelected(draftPath: string): void {
    this.post({
      type: "draftModelSelected",
      path: draftPath || "",
    });
  }

  private loraPayload(
    state: ReturnType<SettingsStore["getState"]>,
    caps: ReturnType<SettingsStore["getState"]>["modelCapabilities"],
    launched: ReturnType<ProcessManager["getLaunchedConfig"]>,
    remote: boolean
  ) {
    const saved = state.loadSettings.loraAdapters;
    const loaded = sameModelFile(launched?.modelPath, state.selectedModelPath)
      ? launched?.loadSettings?.loraAdapters || [] : [];
    const loadedPaths = new Set(loaded.map(a => normalizePathForCompare(a.path)));
    const savedPaths = new Set(saved.map(a => normalizePathForCompare(a.path)));
    return {
      adapters: remote ? [] : saved.map(a => {
        const check = checkLoraAdapter(a.path, caps);
        return {
          path: a.path, scale: a.scale, enabled: a.enabled,
          bytes: check.info?.sizeBytes || 0,
          fit: check.fit, message: check.message,
          activated: !!check.info?.activated,
          // Loaded adapters take strength changes at once; new ones wait for a reload.
          loaded: loadedPaths.has(normalizePathForCompare(a.path)),
        };
      }),
      pendingRemovals: remote ? [] : loaded.filter(a => !savedPaths.has(normalizePathForCompare(a.path)))
        .map(a => ({ path: a.path, scale: effectiveLoraScale(a) })),
      builtIn: caps?.builtInAdapters ?? null,
      lineage: modelLineage(caps) ?? null,
    };
  }

  /** Ask which extra loopback ports to look on for servers, save them, and look again at once. */
  async editExtraServerPorts(from?: vscode.Webview, requestId?: number): Promise<void> {
    const current = this.store.getConfig().get<number[]>("extraServerPorts") || [];
    const text = await vscode.window.showInputBox({
      title: "Look for servers on more ports",
      prompt: "Ports on this machine to check for an OpenAI-compatible server, besides the known defaults. " +
        "Separate them with commas or spaces. Leave empty to check only the defaults.",
      placeHolder: "8001, 9000",
      value: current.join(", "),
      ignoreFocusOut: true,
      validateInput: (value) => {
        const parsed = parseServerPortList(value);
        return "invalid" in parsed ? `"${parsed.invalid}" is not a port number (1 to 65535).` : undefined;
      },
    });
    if (text === undefined) return;
    const parsed = parseServerPortList(text);
    if ("invalid" in parsed) return;
    await this.store.getConfig().update("extraServerPorts", parsed.ports);
    this.localServerScan = undefined;
    if (from) {
      const servers = await this.localServersForSidebar(this.processManager.getStatus(), false, true);
      this.post({ type: "connectScan", requestId, servers }, from);
    }
    await this.pushState();
    void vscode.window.showInformationMessage(parsed.ports.length
      ? `Llama AIO also looks for servers on port${parsed.ports.length === 1 ? "" : "s"} ${parsed.ports.join(", ")}.`
      : "Llama AIO looks for servers on the known default ports only.");
  }

  /**
   * Offer the files found in the model folders, best fit first, with "Browse…"
   * for anything else. Returns a path, "browse", or undefined when dismissed or
   * when the chosen file cannot be used (the reason is shown).
   */
  private async pickAttachment(
    title: string,
    emptyText: string,
    candidates: AttachmentCandidate[],
    attachedText: string
  ): Promise<string | undefined> {
    type Item = vscode.QuickPickItem & { candidate?: AttachmentCandidate; browse?: boolean };
    const row = (c: AttachmentCandidate): Item => ({
      label: (c.attached ? "$(check) " : "") + path.basename(c.path),
      description: [c.attached ? attachedText : c.verdict, formatModelSize(c.sizeBytes), c.source].filter(Boolean).join(" · "),
      detail: [c.note, path.dirname(c.path)].filter(Boolean).join("  —  "),
      candidate: c,
    });
    const usable = candidates.filter(c => c.usable);
    const unusable = candidates.filter(c => !c.usable);
    const items: Item[] = [
      ...usable.map(row),
      ...(unusable.length
        ? [{ label: "Cannot be used with this model", kind: vscode.QuickPickItemKind.Separator } as Item, ...unusable.map(row)]
        : []),
      { label: "", kind: vscode.QuickPickItemKind.Separator },
      { label: "$(folder-opened) Browse for a file…", description: "Pick a GGUF from anywhere on disk", browse: true },
    ];
    const picked = await vscode.window.showQuickPick(items, {
      title,
      placeHolder: usable.length ? `${usable.length} found in your model folders. Choose one, or browse.`
        : `${emptyText}. Browse for a file.`,
      matchOnDescription: true, matchOnDetail: true, ignoreFocusOut: true,
    });
    if (!picked) return undefined;
    if (picked.browse) return "browse";
    const c = picked.candidate;
    if (!c || c.attached) return undefined;
    if (!c.usable) {
      void vscode.window.showWarningMessage(`${path.basename(c.path)} cannot be used with this model. ${c.note}`);
      return undefined;
    }
    return c.path;
  }

  /** Add LoRA adapter files to the selected model. The file list applies on reload. */
  async pickLora(): Promise<void> {
    if (this.store.isRemote()) throw new Error("LoRA adapters are configured on the remote server.");
    const model = this.store.getState().selectedModelPath;
    if (!model) throw new Error("Select the main model before adding a LoRA adapter.");
    const features = await this.processManager.getServerFeatures();
    if (!features.lora) throw new Error("This llama.cpp build has no --lora option. Update llama.cpp to use LoRA adapters.");
    const state = this.store.getState();
    const choice = await this.pickAttachment(
      "Add a LoRA adapter to " + path.basename(model),
      "No LoRA adapters found in your model folders",
      findLoraCandidates(this.store.getConfig(), model, state.modelCapabilities, state.loadSettings.loraAdapters.map(a => a.path)),
      "Already added"
    );
    if (!choice) return;
    let picked: string[];
    if (choice === "browse") {
      const selected = await vscode.window.showOpenDialog({
        canSelectMany: true, canSelectFiles: true, canSelectFolders: false,
        title: "Select LoRA adapters (GGUF) trained on this model",
        openLabel: "Add LoRA adapter", filters: { "GGUF files": ["gguf"] },
        defaultUri: vscode.Uri.file(path.dirname(model)),
      });
      if (!selected?.length) return;
      picked = selected.map(uri => uri.fsPath);
    } else {
      picked = [choice];
    }
    if (this.store.isRemote() || this.store.getState().selectedModelPath !== model) {
      throw new Error("The selected model changed. Add the adapter again for the current model.");
    }
    await this.changeLora(list => [
      ...list,
      ...picked.filter(p => !list.some(a => a.path === p)).map(p => ({ path: p, scale: 1, enabled: true })),
    ]);
  }

  /** Save an adapter change, then send strengths to the running server when no reload is needed. */
  private changeLora(change: (list: LoraAdapterSetting[]) => LoraAdapterSetting[]): Promise<void> {
    const model = this.store.getState().selectedModelPath;
    return this.queueLoraChange(async () => {
      if (!this.store.isRemote() && this.store.getState().selectedModelPath === model) await this.saveLoraChange(change);
      else await this.pushState();
    });
  }

  private loraChange = Promise.resolve();

  private queueLoraChange(action: () => Promise<void>): Promise<void> {
    const pending = this.loraChange.then(action);
    this.loraChange = pending.catch(() => undefined);
    return pending;
  }

  private async saveLoraChange(change: (list: LoraAdapterSetting[]) => LoraAdapterSetting[]): Promise<void> {
    if (this.store.isRemote()) return;
    const state = this.store.getState();
    const before = state.loadSettings.loraAdapters;
    const next = normalizeLoadSettings({ ...state.loadSettings, loraAdapters: change(before) }).loraAdapters;
    try {
      await this.store.updateLoadSettings({ loraAdapters: next });
    } catch (e) {
      vscode.window.showErrorMessage(`LoRA adapter: ${e instanceof Error ? e.message : String(e)}`);
      await this.pushState();
      return;
    }
    try {
      await this.processManager.applyLoraScales();
    } catch (e) {
      // Roll back only if the failed edit still owns the current selection.
      const current = this.store.getState();
      const canRestore = current.selectedModelPath === state.selectedModelPath &&
        JSON.stringify(current.loadSettings.loraAdapters) === JSON.stringify(next);
      if (canRestore) {
        await this.store.updateLoadSettings({ loraAdapters: before });
      }
      vscode.window.showErrorMessage(
        `The running server did not take the LoRA change${canRestore ? ", so it was undone" : ""}: ${e instanceof Error ? e.message : String(e)}`);
    }
    await this.pushState();
  }

  /** Attach a local table without changing the main model selection. */
  async pickPle(): Promise<void> {
    if (this.store.isRemote()) throw new Error("PLE tables are configured on the remote server.");
    const model = this.store.getState().selectedModelPath;
    if (!model) throw new Error("Select the main model before attaching a PLE table.");
    const features = await this.processManager.getServerFeatures();
    if (!features.externalPle) throw new Error("Update llama.cpp to b12233 or a compatible build with --shard/--ple support.");
    const choice = await this.pickAttachment(
      "Choose a PLE table for " + path.basename(model),
      "No PLE-only GGUFs found in your model folders",
      findPleCandidates(this.store.getConfig(), model, this.store.getState().loadSettings.plePath),
      "Attached now"
    );
    if (!choice) return;
    let picked = choice;
    if (choice === "browse") {
      const selected = await vscode.window.showOpenDialog({
        canSelectMany: false, canSelectFiles: true, canSelectFolders: false,
        title: "Select a PLE-only GGUF from the same model checkpoint",
        openLabel: "Attach PLE table", filters: { "GGUF files": ["gguf"] },
        defaultUri: vscode.Uri.file(path.dirname(model)),
      });
      if (!selected?.[0]) return;
      picked = selected[0].fsPath;
    }
    if (this.store.isRemote()) throw new Error("The connection changed to a remote server. Configure its PLE table on the server machine.");
    if (this.store.getState().selectedModelPath !== model) throw new Error("The selected model changed. Choose the PLE table again for the current model.");
    await this.store.updateLoadSettings({ plePath: picked });
    await this.pushState();
  }

  /** Update the vision projector hint immediately (before a full pushState finishes). */
  postMmprojSelected(mmprojPath: string): void {
    this.post({
      type: "mmprojSelected",
      path: mmprojPath || "",
    });
  }

  /** Swap the backend hint without rebuilding the rest of the sidebar. */
  postUpdateCheck(check: ReturnType<LlamaInstaller["peekUpdateCheck"]>): void {
    this.post({
      type: "updateCheck",
      payload: check,
    });
  }

  /** Patch Performance tiles without a full sidebar rebuild (library scan, binary probe). */
  postPerf(): void {
    this.post({
      type: "perfPatch",
      payload: {
        perf: this.perf.get(),
        perfLines: this.perf.detailLines(),
        hasLastContext: this.perf.hasLastRequestContext(),
        hasLastResponse: this.perf.hasLastResponseTrace(),
      },
    });
  }

  /** Force-refresh latest release tag and refresh the sidebar. */
  async refreshUpdateCheck(): Promise<void> {
    await this.installer.getUpdateCheck(true);
    await this.pushState();
  }

  /** Open the last Copilot → llama.cpp request dump in an editor. */
  async openLastRequestContext(): Promise<void> {
    const text = this.perf.formatLastRequestContext();
    if (!text) {
      vscode.window.showInformationMessage(
        "Llama AIO: No chat call captured yet. Send a Copilot Chat message using Llama AIO first."
      );
      return;
    }
    const doc = await vscode.workspace.openTextDocument({
      content: text,
      language: "markdown",
    });
    await vscode.window.showTextDocument(doc, { preview: false, viewColumn: vscode.ViewColumn.Active });
  }

  /** Open the last assistant stream dump (empty-response debugging). */
  async openLastResponseTrace(): Promise<void> {
    const text = this.perf.formatLastResponseTrace();
    if (!text) {
      vscode.window.showInformationMessage(
        "Llama AIO: No chat response captured yet. Send a Copilot Chat message using Llama AIO first."
      );
      return;
    }
    const doc = await vscode.workspace.openTextDocument({
      content: text,
      language: "markdown",
    });
    await vscode.window.showTextDocument(doc, { preview: false, viewColumn: vscode.ViewColumn.Active });
  }

  private async handleDflash(msg: Extract<ToHostMessage, { type: "findDflash" | "useDflash" }>, from: vscode.Webview): Promise<void> {
    const { model, requestId } = msg;
    const done = (note: string) => this.post({ type: "dflashDone", requestId, note }, from);
    // The webview cancelled its debounced save and marked these edits as sent.
    // Store them before any check below can return, or they are lost.
    if (msg.type === "useDflash" && msg.payload && typeof msg.payload === "object" && Object.keys(msg.payload).length) {
      try {
        await this.store.updateLoadSettings(msg.payload);
      } catch (e) {
        return done(e instanceof Error ? e.message : String(e));
      }
      this.syncSpeculativeMode();
    }
    const state = this.store.getState();
    const caps = state.modelCapabilities;
    if (this.store.isRemote() || !model || model !== state.selectedModelPath || caps?.path !== model) {
      return done("Select a local model first.");
    }
    try {
      if (msg.type === "findDflash") {
        const search = { model, requestId, choices: [] as DflashChoice[] };
        this.draftSearches.set(from, search);
        const { choices, note } = await discoverDflashDrafts(this.hf(), this.store, caps);
        if (this.draftSearches.get(from) !== search) return;
        search.choices = choices;
        this.post({
          type: "dflashChoices", requestId, model, note,
          choices: choices.map(c => ({
            name: listingBaseName(c.path), source: c.repo || "Local", size: c.size, local: !c.repo,
            folder: c.repo ? undefined : path.dirname(c.path), madeFor: c.madeFor,
          })),
        }, from);
        return;
      }
      // Only accept an index into this panel's results. URLs and filesystem
      // paths come from the host's listing, never from a download message.
      const search = this.draftSearches.get(from);
      const choice = search?.choices[msg.index];
      if (!choice || search?.model !== model || search.requestId !== requestId || !Number.isInteger(msg.index)) {
        return done("Find drafts again to refresh the list.");
      }
      const before = this.store.getState();
      if (before.selectedModelPath !== model) return done("The selected model changed.");
      const file = await fetchDflashDraft(this.hf(), this.store, caps, choice);
      if (!file) return done("");
      if (this.store.isRemote() || !await this.store.attachMatchingDflash(file, before)) {
        return done("The model or draft settings changed. The draft is available in the library.");
      }
      this.postDraftModelSelected(file);
      this.syncSpeculativeMode();
      await this.pushState();
      done("Draft attached.");
    } catch (e) {
      done(e instanceof DownloadAbortError ? "Download cancelled." : e instanceof Error ? e.message : String(e));
    }
  }

  /** A DFlash draft is never the model itself: tell what it can be used for. */
  private async inspectLibraryDraft(filePath: string, requestId?: number): Promise<void> {
    if (this.store.isRemote()) return;
    const { selectedModelPath, modelCapabilities, loadSettings: load } = this.store.getState();
    const caps = modelCapabilities?.path === selectedModelPath ? modelCapabilities : undefined;
    const model = caps && !isDflashDraftArchitecture(caps.architecture) ? caps : undefined;
    const reply = (answer: Pick<Extract<ToWebviewMessage, { type: "libraryDraft" }>, "fit" | "reason" | "replaces" | "hosts">) =>
      this.post({
        type: "libraryDraft", requestId, path: filePath, model: model?.path ?? "",
        drafter: { draftModelPath: load.draftModelPath, speculativeMode: load.speculativeMode }, ...answer,
      });
    const attached = this.isDrafter(filePath);
    const draft = readPickerCapabilities(filePath);
    if (!draft) return reply({ fit: "unreadable" });
    let reason = "";
    if (model) {
      try {
        validateDflashDraft(model, draft);
        if (attached) return reply({ fit: "attached" });
        const drafting = speculativeUsesDflash(load.speculativeMode) || speculativeUsesMtp(load.speculativeMode);
        const replaces = drafting && load.draftModelPath && !sameModelFile(filePath, load.draftModelPath) ? path.basename(load.draftModelPath) : undefined;
        return reply({ fit: "match", replaces });
      } catch (e) {
        reason = e instanceof Error ? e.message : String(e);
      }
    }
    // The draft picker lets a user attach one that does not match.
    if (model && attached) return reply({ fit: "attached", reason });
    const hosts: string[] = [];
    const config = this.store.getConfig();
    const entries = withoutHiddenModels(
      withRecentExternalModels(listLocalModelEntries(config), config.get<string[]>("recentModels") || []), hiddenModelPaths(config));
    for (const entry of entries) {
      const host = readPickerCapabilities(entry.path);
      if (host && !isDflashDraftArchitecture(host.architecture) && dflashMatches(host, draft)) hosts.push(entry.path);
      // Headers that are not cached yet are read from disk.
      await new Promise((resolve) => setImmediate(resolve));
    }
    reply({ fit: model ? "other" : "no-model", reason, hosts });
  }

  /** The file is the DFlash drafter the selected model starts with. */
  private isDrafter(filePath: string): boolean {
    const load = this.store.getState().loadSettings;
    return speculativeUsesDflash(load.speculativeMode) && !!load.draftModelPath && sameModelFile(filePath, load.draftModelPath);
  }

  /** Attach a library DFlash GGUF as the drafter of the selected model, if model and drafter still are the ones the user saw. */
  private async useDflashDraft(filePath: string, model: unknown, drafter?: LibraryDrafter): Promise<void> {
    const before = this.store.getState();
    const { draftModelPath, speculativeMode } = before.loadSettings;
    const changed = model !== before.selectedModelPath ||
      drafter?.draftModelPath !== draftModelPath || drafter.speculativeMode !== speculativeMode;
    if (this.store.isRemote() || changed || !await this.store.attachMatchingDflash(filePath, before)) {
      void vscode.window.showInformationMessage("The model or draft settings changed. Check the draft in the library again.");
      await this.pushState();
      return;
    }
    this.postDraftModelSelected(filePath);
    this.syncSpeculativeMode();
    await this.pushState();
  }

  private async libraryPayload(selectedPath: string, status: { running: boolean; starting?: boolean; modelPath?: string }) {
    const config = this.store.getConfig();
    const modelsDir = getModelsDir(config);
    const hidden = hiddenModelPaths(config);
    const present = hidden.filter((filePath) => fs.existsSync(filePath));
    if (present.length !== hidden.length) {
      void config.update("hiddenModels", present);
    }
    const hiddenSet = new Set(present);
    const all = withRecentExternalModels(listLocalModelEntries(config), [
      selectedPath,
      ...(config.get<string[]>("recentModels") || []),
    ]);
    const visible = withoutHiddenModels(all, present);
    const hiddenEntries = all.filter((entry) => hiddenSet.has(canonicalModelPath(entry.path)));
    const [groups, hiddenGroups] = await Promise.all([
      buildLibraryGroupsAsync(visible, modelsDir),
      buildLibraryGroupsAsync(hiddenEntries, modelsDir),
    ]);
    // Projectors and MTP drafters count wherever they are: a group lists only the
    // ones it uses, a folder without a model has no group at all, and the scans do
    // not see the files beside a model opened from another folder.
    const files = [
      ...[...groups, ...hiddenGroups].flatMap((group) => [
        ...group.quants.map(({ path, label }) => ({ path, label })),
        ...group.companions.map(({ path, role }) => ({ path, label: role === "mtp" ? "MTP" : role })),
      ]),
      ...listMmprojEntries(config).map(({ path }) => ({ path, label: "mmproj" })),
      ...listMtpDraftEntries(config).map(({ path }) => ({ path, label: "MTP" })),
    ];
    const sources = this.modelUpdates.updates.sourcesFor(files.map((file) => file.path));
    const complete = (filePath: string) => {
      const parts = remoteShardPaths(path.basename(filePath)).length;
      return parts === 1 || listShardPaths(filePath).length === parts;
    };
    const hubFiles = files.flatMap((file) => {
      const source = sources.get(file.path);
      return source && complete(file.path) ? [[file.path, { ...file, repo: source.modelId, file: source.filePath }] as const] : [];
    });
    const decorate = (groups: LibraryGroup[]) =>
      groups.map((group) => ({
        id: group.id,
        title: group.title,
        source: group.source,
        owned: group.owned,
        detail: group.detail,
        companions: group.companions.map((companion) => ({
          path: companion.path,
          name: companion.name,
          role: companion.role,
          sizeBytes: companion.sizeBytes,
          sizeLabel: formatModelSize(companion.sizeBytes),
          shared: companion.shared,
        })),
        quants: group.quants.map((quant) => ({
          path: quant.path,
          label: quant.label,
          sizeBytes: quant.sizeBytes,
          sizeLabel: formatModelSize(quant.sizeBytes),
          shardCount: quant.shardCount,
          // The exact files a delete confirmation shows, so the host can tell
          // when the folder changed under the dialog.
          shardPaths: quant.shardPaths,
          source: quant.source,
          owned: quant.owned,
          hubUrl: sources.has(quant.path) ? huggingfaceModelPage(sources.get(quant.path)!.modelId) : undefined,
          current: sameModelFile(quant.path, selectedPath),
          drafter: this.isDrafter(quant.path),
          loaded: !!(
            status.running &&
            (sameModelFile(quant.path, status.modelPath) ||
              (!status.modelPath && sameModelFile(quant.path, selectedPath)))
          ),
        })),
      }));
    // A partial that a live job is writing is shown as that job, not as leftover.
    const partials = listPartialDownloads(modelsDir).filter((file) => !downloadManager.isPartialInUse(file.path));
    const partialBytes = partials.reduce((sum, file) => sum + file.sizeBytes, 0);
    return {
      groups: decorate(groups),
      hiddenGroups: decorate(hiddenGroups),
      hubFiles: [...new Map(hubFiles).values()],
      partials: partials.map((file) => ({
        path: file.path,
        sizeBytes: file.sizeBytes,
        name: path.basename(file.path),
        sizeLabel: formatModelSize(file.sizeBytes),
        resumable: !!hfSourceForPartial(modelsDir, file.path),
      })),
      partialBytes,
      partialSizeLabel: formatModelSize(partialBytes),
      serverStarting: !!status.starting,
      recent: [selectedPath, ...(config.get<string[]>("recentModels") || [])].filter(
        (p, i, all) => !!p && fs.existsSync(p) && all.findIndex((q) => sameModelFile(q, p)) === i
      ),
    };
  }

  private async postLibraryFits(paths: string[], cpuOnly: boolean): Promise<void> {
    // Every state push used to re-run the fit pass for every quant. Skip it
    // when nothing the verdicts depend on changed (the webview keeps the last
    // badges). Used VRAM is bucketed so normal jitter does not count.
    const state = this.store.getState();
    const bucket = 512 * 1024 ** 2;
    const signature = JSON.stringify([
      paths,
      state.loadSettings,
      this.serverFeatures,
      state.selectedModelPath,
      cpuOnly,
      cpuOnly ? [] : this.lastGpus.map((g) => [g.totalBytes, Math.round((g.usedBytes || 0) / bucket)]),
    ]);
    const now = Date.now();
    if (this.libraryFitsPosted && this.libraryFitsPosted.signature === signature && now - this.libraryFitsPosted.at < 60_000) {
      return;
    }
    const gen = ++this.libraryFitGen;
    const fits: Record<string, string> = {};
    const ratios: Record<string, number> = {};
    const drafts: Record<string, boolean> = {};
    let capacityBytes = 0;
    const settings = supportedPerformanceSettings(this.store.getState().loadSettings, this.serverFeatures);
    for (const filePath of paths) {
      if (gen !== this.libraryFitGen) {
        return;
      }
      try {
        const current = sameModelFile(filePath, state.selectedModelPath);
        const caps = current ? state.modelCapabilities : readPickerCapabilities(filePath);
        if (!caps) {
          continue;
        }
        if (isDflashDraftArchitecture(caps.architecture)) {
          drafts[filePath] = true;
        }
        const load = clampLoadSettingsToModel(settings, caps);
        const { view } = computeMemoryView(
          caps,
          current ? load : { ...load, draftModelPath: "", mmprojPath: "", plePath: "" },
          cpuOnly ? [] : this.lastGpus,
          { cpuOnly }
        );
        // Same verdict as the Memory card: tight means under the 1.5 GiB
        // headroom, not merely under 4 GiB free.
        const level = view?.level;
        if (level === "good") {
          fits[filePath] = "fits";
        } else if (level === "tight") {
          fits[filePath] = "tight";
        } else if (level === "spill") {
          fits[filePath] = "wont-fit";
        }
        const devices = (view?.devices || []).filter((d) => (d.capacityBytes || 0) > 0);
        const cap = devices.reduce((sum, d) => sum + (d.capacityBytes || 0), 0);
        if (cap > 0) {
          ratios[filePath] = devices.reduce((sum, d) => sum + d.usedBytes, 0) / cap;
          capacityBytes = Math.max(capacityBytes, cap);
        }
      } catch {
        // Leave the badge blank when the GGUF header cannot be read.
      }
      await new Promise((resolve) => setImmediate(resolve));
    }
    if (gen !== this.libraryFitGen || !this.view) {
      return;
    }
    this.libraryFitsPosted = { signature, at: now };
    this.post({
      type: "libraryFits",
      fits,
      ratios,
      drafts,
      budgetLabel: capacityBytes > 0 ? `${formatModelSize(capacityBytes)} ${cpuOnly ? "RAM" : "VRAM"}` : "",
    });
  }

  /** Palette and the status-bar chip land in this list instead of a second picker. */
  focusLibrary(opts: { filter?: boolean; downloads?: boolean; query?: string; search?: boolean } = {}): void {
    this.libraryFocus = opts;
    void vscode.commands.executeCommand("llamaAio.settingsView.focus").then(() => this.flushSidebarRequests());
  }

  /** Send what the sidebar was asked to show, once its page listens. */
  private flushSidebarRequests(): void {
    if (!this.view || !this.sidebarReady) {
      return;
    }
    if (this.libraryFocus) {
      this.post({ type: "focusLibrary", ...this.libraryFocus }, this.view.webview);
      this.libraryFocus = null;
    }
    if (this.wantConnectForm) {
      this.wantConnectForm = false;
      this.post({ type: "openConnect" }, this.view.webview);
    }
  }

  private hf(): HuggingFaceClient {
    if (!this.hfClient) {
      this.hfClient = new HuggingFaceClient(this.store);
    }
    return this.hfClient;
  }

  private modelUpdateController?: ModelUpdateController;

  /** New versions of local models. */
  get modelUpdates(): ModelUpdateController {
    return (this.modelUpdateController ??= new ModelUpdateController(this.hf(), this.store, this.processManager, {
      post: (msg) => this.post(msg),
      refresh: async () => {
        invalidateModelLibraryCache();
        await this.pushState();
      },
      selectModel: (filePath) => this.modelActions.selectModel(filePath),
    }));
  }

  /** Palette: the result shows in the library. */
  async checkModelUpdates(): Promise<void> {
    this.focusLibrary();
    const { updates, failed } = await this.modelUpdates.check();
    if (failed) return; // The library says which files and why.
    vscode.window.setStatusBarMessage(
      updates ? `Llama AIO: ${updates} model update${updates === 1 ? "" : "s"} available` : "Llama AIO: no model updates", 5000);
  }

  private bindDownloads(): void {
    if (this.downloadsBound) {
      return;
    }
    this.downloadsBound = true;
    downloadManager.subscribe((jobs) => this.postLibraryDownloads(jobs));
  }

  private postLibraryDownloads(jobs: DownloadJobSnapshot[]): void {
    this.latestJobs = jobs;
    const sig = jobs.map((job) => job.id + ":" + job.state).join("|");
    if (sig !== this.postedJobState) {
      this.postedJobState = sig;
      if (this.downloadPostTimer) {
        clearTimeout(this.downloadPostTimer);
        this.downloadPostTimer = undefined;
      }
      this.flushDownloadPost();
      return;
    }
    if (this.downloadPostTimer) {
      return;
    }
    this.downloadPostTimer = setTimeout(() => {
      this.downloadPostTimer = undefined;
      this.flushDownloadPost();
    }, 300);
  }

  private flushDownloadPost(): void {
    if (!this.view) {
      return;
    }
    const jobs = this.latestJobs
      .filter((job) => job.state !== "done" && job.state !== "cancelled")
      .map((job) => ({
        id: job.id,
        label: job.label,
        received: job.received,
        total: job.total,
        bytesPerSec: job.bytesPerSec,
        etaSeconds: job.etaSeconds,
        state: job.state,
        error: job.error || "",
        pageUrl: job.pageUrl || "",
        ...(job.updates ? { updates: true } : {}),
      }));
    this.post({ type: "libraryDownloads", jobs });
    this.modelUpdateController?.downloadsChanged();
  }

  private async searchLibraryHf(query: string, requestId: number, sortArg?: unknown, offsetArg?: unknown): Promise<void> {
    const q = query.trim();
    if (q.length < 2 || !this.view) {
      return;
    }
    const sort = sortArg === "likes" || sortArg === "lastModified" ? sortArg : "downloads";
    const offset = Number.isSafeInteger(offsetArg) && Number(offsetArg) > 0 ? Number(offsetArg) : 0;
    try {
      // The search API has no offset: ask for everything up to the end of this
      // page, plus one result that tells whether there are more.
      const end = offset + HF_SEARCH_PAGE;
      const found = await this.hf().searchGgufModels(q, end + 1, sort);
      const models = found.slice(offset, end);
      const licenses = await this.hf().enrichLicenses(models);
      const repos = models.map((model) => {
        const license = licenses.get(model.id) || licenseFromTags(model.tags);
        return {
          id: model.id,
          url: huggingfaceModelPage(model.id),
          downloads: model.downloads,
          likes: model.likes,
          updated: model.lastModified,
          badge: license.badge,
          needsConfirm: license.needsConfirm,
          summary: license.summary,
          licenseUrl: resolveLicenseUrl(model.id, license) || "",
        };
      });
      this.post({
        type: "libraryHfResults", requestId, query: q, offset, more: found.length > end,
        pageUrl: huggingfaceSearchPage(q, sort), repos,
      });
    } catch (e) {
      this.post({
        type: "libraryHfError",
        requestId,
        query: q,
        message: e instanceof Error ? e.message : String(e),
      });
    }
  }

  private async listLibraryHfFiles(modelId: string, requestId: number): Promise<void> {
    if (!modelId || !this.view) {
      return;
    }
    try {
      const files = await this.hf().listGgufFiles(modelId);
      const picker = downloadPickerFiles(files);
      const draftsFor = repoDflashDrafts(files);
      const gpus = this.lastGpus;
      // Total RAM is a capacity ceiling. Free pages alone omit reclaimable
      // memory on some systems, and missing GPU readings cannot predict VRAM fit.
      const usesRam = this.cpuOnlyBackend() || !gpus.length || gpus.some(g => g.usedBytes == null);
      const capacity = usesRam ? os.totalmem() :
        gpus.reduce((sum, g) => sum + Math.max(0, g.totalBytes - (g.usedBytes ?? 0)), 0);
      const capacityLabel = `${formatBytes(capacity)} ${usesRam ? "total system RAM" :
        gpus.length > 1 ? "total free VRAM across GPUs now" : "free VRAM now"}`;
      const load = this.store.getState().loadSettings;
      const post = (ple?: Map<string, HostPleEstimate>) => this.post({
        type: "libraryHfFiles",
        requestId,
        modelId,
        companionOnly: picker.companionOnly,
        companionHint: picker.companionOnly ? "" : companionDownloadHint(files),
        capacityLabel,
        usesRam,
        files: picker.files.map((file) => ({
          path: file.path,
          label: listingBaseName(file.path),
          detail: describeLanguageGgufFile(file, files),
          drafts: picker.companionOnly ? [] : draftsFor(dflashModelName(file.path)).map(({ path, size }) => ({ path, size })),
          ...(() => {
            if (picker.companionOnly || (usesRam && capacity <= 0)) return {};
            const table = ple?.get(file.path);
            // The PLE / engram table is a host-side lookup: never in VRAM. In
            // RAM it is resident only unless mmap + --lazy-mode read it from disk.
            const offCapacity = !!table && (!usesRam ||
              (load.tryMmap && lazyModeReadsFromDisk(load.lazyMode || "auto", table.bytes)));
            const est = estimateRemoteFit(file.size, capacity, offCapacity ? table!.bytes : 0);
            if (!est) return {};
            const size = `${table?.measured ? "" : "≈"}${formatBytes(table?.bytes ?? 0)}`;
            const pleNote = !table ? undefined : offCapacity
              ? `Includes a ${size} PLE table that ${usesRam ? "is read from disk" : "is kept outside VRAM"}.`
              : `Includes a ${size} PLE table kept in RAM.`;
            return { fit: est.fit, needLabel: formatBytes(est.needBytes), ...(pleNote ? { pleNote } : {}) };
          })(),
        })),
      });
      post();
      // Second pass: architectures with a host-side PLE table re-post with the
      // table measured from shard headers. The webview replaces the list for
      // the same requestId and ignores it once the user has moved on.
      if (!picker.companionOnly) {
        const ple = await this.hf().hostPleBytes(modelId, files, picker.files);
        if (ple.size && this.view) post(ple);
      }
    } catch (e) {
      this.post({
        type: "libraryHfError",
        requestId,
        query: "",
        message: e instanceof Error ? e.message : String(e),
      });
    }
  }

  private async runLibraryDownload(modelId: string, filePath: string, draftArg?: unknown): Promise<void> {
    if (!modelId || !filePath) {
      return;
    }
    const raw = draftArg as { path?: unknown; size?: unknown } | undefined;
    const includeDraft = raw && typeof raw === "object" && typeof raw.path === "string" && Number.isFinite(raw.size)
      ? { path: raw.path, size: Number(raw.size) }
      : undefined;
    if (draftArg !== undefined && !includeDraft) {
      vscode.window.showErrorMessage("Download failed: the DFlash draft choice was invalid. Reopen the repository and choose again.");
      return;
    }
    try {
      const dest = await downloadGgufSelection(this.hf(), this.store, modelId, filePath, includeDraft);
      invalidateModelLibraryCache();
      if (dest && isDflashDraftFile(dest)) {
        // The listing did not name it as a draft.
        await this.pushState();
        await this.inspectLibraryDraft(dest);
      } else if (dest) {
        if (includeDraft) await this.modelActions.selectModel(dest, true);
        else await this.modelActions.selectModel(dest);
        // Only a benchmarked profile attaches the draft by itself. Drafting stays
        // opt-in everywhere else, so say where the file went and how to use it.
        const draftDest = includeDraft ? this.hf().localDestFor(modelId, includeDraft.path) : "";
        if (draftDest && fs.existsSync(draftDest) && this.store.getState().loadSettings.draftModelPath !== draftDest) {
          void vscode.window.showInformationMessage(
            `Downloaded DFlash draft ${listingBaseName(draftDest)}. Click it in the library to use it.`
          );
        }
      } else {
        await this.pushState();
      }
    } catch (e) {
      if (e instanceof DownloadAbortError || e instanceof GatedDownloadError) {
        return;
      }
      vscode.window.showErrorMessage(
        `Download failed: ${e instanceof Error ? e.message : String(e)}`
      );
    }
  }

  private readonly retryingDownloads = new Set<string>();

  /**
   * Request a failed download again. This is a new library download, not a
   * resumed job: whoever waited for the failed one has given up, and a token
   * may have been added since. It continues from the partial file, replaces
   * the failed row, and selects the model when it finishes.
   */
  async retryDownload(id: string): Promise<void> {
    const job = downloadManager.list().find((j) => j.id === id);
    if (!job?.modelId || !job.filePath || (job.state !== "error" && job.state !== "gated")) {
      return;
    }
    // A new version of a model has its own way to the same file name.
    if (job.updates) {
      await this.modelUpdates.retry(job.updates);
      return;
    }
    // The failed row stays until the repository is listed again; ignore a second click until then.
    if (this.retryingDownloads.has(id)) {
      return;
    }
    this.retryingDownloads.add(id);
    try {
      await this.runLibraryDownload(job.modelId, job.filePath);
    } finally {
      this.retryingDownloads.delete(id);
    }
  }

  /**
   * Deletes for good. Model files are tens of GB: the trash only moved them
   * to a folder on the same disk, so removing a model freed no space.
   */
  private async deleteOwnedFile(filePath: string): Promise<void> {
    await fs.promises.rm(filePath, { force: true });
  }

  private async removeEmptyOwnedDir(dir: string, modelsDir: string): Promise<void> {
    const dirReal = canonicalModelPath(dir);
    const rootReal = canonicalModelPath(modelsDir);
    if (!dirReal || dirReal === rootReal || !isOwnedModelPath(dir, modelsDir)) {
      return;
    }
    let names: string[] = [];
    try {
      names = fs.readdirSync(dirReal);
    } catch {
      return;
    }
    if (names.length) {
      return;
    }
    try {
      await fs.promises.rmdir(dirReal);
    } catch {
      // Another file appeared, or the directory is busy.
    }
  }

  async hideLibraryPath(filePath: string): Promise<void> {
    const canon = canonicalModelPath(filePath);
    if (!canon || !fs.existsSync(canon)) {
      vscode.window.showWarningMessage("Llama AIO: That model file is not on disk.");
      return;
    }
    const config = this.store.getConfig();
    const hidden = hiddenModelPaths(config);
    if (!hidden.includes(canon)) {
      await config.update("hiddenModels", [...hidden, canon]);
    }
    await this.pushState();
  }

  async unhideLibraryPath(filePath: string): Promise<void> {
    const canon = canonicalModelPath(filePath);
    if (!canon) {
      return;
    }
    const config = this.store.getConfig();
    const hidden = hiddenModelPaths(config).filter((entry) => entry !== canon);
    await config.update("hiddenModels", hidden);
    await this.pushState();
  }

  async hideSelectedModel(): Promise<void> {
    const selected = this.store.getState().selectedModelPath;
    if (!selected) {
      vscode.window.showInformationMessage("Llama AIO: Select a model first.");
      return;
    }
    await this.hideLibraryPath(selected);
    void vscode.window.showInformationMessage(
      "Hidden from the library. Use Show hidden in the sidebar to bring it back."
    );
  }

  /**
   * Delete an owned quant (and any checked companions). The webview confirm
   * dialog is the prompt; this re-checks every path and stops the server when
   * a mapped file is in the set.
   */
  /**
   * Deletes a quant's shards and the chosen companions, permanently.
   * `confirmedPaths` are the files the user was shown when confirming: the
   * folder is scanned again here, and if a shard appeared or vanished since
   * (a download finishing while the dialog was open), the new set is
   * confirmed before anything is deleted.
   */
  async removeOwnedQuant(quantPath: string, companionPaths: string[], confirmedPaths?: readonly string[]): Promise<void> {
    const trimmed = quantPath.trim();
    if (!trimmed) {
      return;
    }
    const modelsDir = getModelsDir(this.store.getConfig());
    let plan = removalPathsForQuant(trimmed, modelsDir, companionPaths);
    for (let attempt = 0; ; attempt++) {
      const shardSet = new Set(listShardPaths(trimmed).map((filePath) => canonicalModelPath(filePath)));
      const shardRejected = plan.rejected.some((filePath) => shardSet.has(canonicalModelPath(filePath)));
      if (shardRejected || !plan.files.some((filePath) => shardSet.has(filePath))) {
        vscode.window.showWarningMessage(
          "Llama AIO only removes files inside its own models folder. Use Hide for models found in other apps, or delete them in your file manager."
        );
        return;
      }
      // Fewer files than confirmed (a shard went away) is fine; an unconfirmed one is not.
      if (!confirmedPaths || allConfirmed(plan.files, confirmedPaths)) {
        break;
      }
      if (attempt >= 2) {
        vscode.window.showWarningMessage("Llama AIO: the model's files keep changing. Wait for its downloads to finish, then delete it.");
        return;
      }
      const names = plan.files.map((filePath) => path.basename(filePath));
      const shown = names.length > 6 ? names.slice(0, 6).join(", ") + `, and ${names.length - 6} more` : names.join(", ");
      const label = `Delete ${names.length} file${names.length === 1 ? "" : "s"}`;
      const choice = await vscode.window.showWarningMessage(
        `The files of ${path.basename(trimmed)} changed while you were confirming. Delete all ${names.length} file${names.length === 1 ? "" : "s"} permanently? ${shown}`,
        { modal: true },
        label
      );
      if (choice !== label) {
        return;
      }
      confirmedPaths = plan.files;
      plan = removalPathsForQuant(trimmed, modelsDir, companionPaths);
    }
    const status = this.processManager.getStatus();
    if (status.starting) {
      vscode.window.showWarningMessage("Llama AIO: the server is still starting. Wait, then remove the model.");
      return;
    }
    const state = this.store.getState();
    const hits = (candidate: string | undefined) =>
      !!candidate && plan.files.some((filePath) => sameModelFile(filePath, canonicalModelPath(candidate)));
    if (hits(state.loadSettings.plePath) || hits(this.processManager.getLaunchedConfig?.()?.loadSettings?.plePath)) {
      vscode.window.showWarningMessage("This file is attached as a PLE table. Clear the attachment and reload or stop the server before removing it.");
      return;
    }
    // Resolve aliases before unlinking: afterward realpath cannot resolve a
    // selected path reached through a symlinked models directory.
    const clearModel = hits(state.selectedModelPath);
    const clearMm = hits(state.loadSettings.mmprojPath);
    const clearDraft = hits(state.loadSettings.draftModelPath);
    const mapped =
      hits(status.modelPath) ||
      clearModel || clearMm || clearDraft;
    if (status.running && mapped) {
      await this.processManager.stop(true);
    }
    await this.modelUpdateController?.forget(plan.files);
    for (const filePath of plan.files) {
      await this.deleteOwnedFile(filePath);
    }
    await this.removeEmptyOwnedDir(path.dirname(plan.files[0] || trimmed), modelsDir);
    if (clearModel || clearMm || clearDraft) {
      await this.store.setState({
        ...(clearModel
          ? { selectedModelPath: "", modelCapabilities: undefined, modelMaxContext: undefined }
          : {}),
        loadSettings: {
          ...state.loadSettings,
          ...(clearMm ? { mmprojPath: "" } : {}),
          ...(clearDraft ? { draftModelPath: "" } : {}),
          ...(clearModel ? { plePath: "" } : {}),
        },
      });
    }
    invalidateModelLibraryCache();
    await this.pushState();
  }

  async removeSelectedModel(): Promise<void> {
    const state = this.store.getState();
    const selected = state.selectedModelPath;
    if (!selected) {
      vscode.window.showInformationMessage("Llama AIO: Select a model first.");
      return;
    }
    const modelsDir = getModelsDir(this.store.getConfig());
    const plan = removalPathsForQuant(selected, modelsDir, []);
    if (!plan.files.length || plan.rejected.length) {
      vscode.window.showWarningMessage(
        "Llama AIO only removes files inside its own models folder. Use Hide for models found in other apps, or delete them in your file manager."
      );
      return;
    }
    const status = this.processManager.getStatus();
    const loaded =
      status.running &&
      (sameModelFile(status.modelPath, selected) ||
        (!status.modelPath && sameModelFile(state.selectedModelPath, selected)));
    const extra = plan.files.length > 1 ? ` and ${plan.files.length - 1} other shard${plan.files.length > 2 ? "s" : ""}` : "";
    const choice = await vscode.window.showWarningMessage(
      `Delete ${path.basename(selected)}${extra}? The files are deleted permanently and cannot be restored.`,
      { modal: true },
      loaded ? "Stop and delete" : "Delete"
    );
    if (choice !== "Delete" && choice !== "Stop and delete") {
      return;
    }
    await this.removeOwnedQuant(selected, [], plan.files);
  }

  /**
   * llama.cpp's web UI. The managed local server requires the key Llama AIO
   * generated, so copy it first and say why. The key never goes in the URL,
   * the log or diagnostics.
   */
  private async openWebUi(): Promise<void> {
    const endpoint = this.store.getEndpoint();
    if (!/^https?:\/\//i.test(endpoint)) {
      return;
    }
    // The managed local server: open its UI through the loopback gateway, which
    // adds the key itself, so the page works without pasting anything.
    if (!this.store.isRemote() && readLocalApiKey()) {
      try {
        const url = await this.ensureWebUiGateway();
        const external = await vscode.env.asExternalUri(vscode.Uri.parse(url));
        await vscode.env.openExternal(external);
        vscode.window.setStatusBarMessage("Llama AIO: opened the llama.cpp web UI (signed in through the local gateway)", 6000);
        return;
      } catch (e) {
        void vscode.window.showWarningMessage(
          `Llama AIO could not start its web UI gateway (${e instanceof Error ? e.message : String(e)}); opening the server directly instead.`
        );
      }
    }
    // Fallback: the llama.cpp web UI keeps its key in that browser's own
    // settings and cannot receive one except by pasting (a URL would leak it).
    if (!this.store.isRemote()) {
      const key = readLocalApiKey();
      if (key) {
        const already = (await vscode.env.clipboard.readText().then(undefined, () => "")) === key;
        if (!already) {
          await vscode.env.clipboard.writeText(key);
        }
        void vscode.window.showInformationMessage(
          (already ? "Your clipboard already holds the local API key. " : "Llama AIO replaced your clipboard with the local API key. ") +
            "If the llama.cpp page shows “Enter API Key”, paste it there; that browser then remembers it until the key changes."
        );
      }
    }
    await vscode.env.openExternal(vscode.Uri.parse(endpoint));
  }

  private testCancel?: vscode.CancellationTokenSource;
  private lastTestResult?: TestResult;
  private testResponseInFlight?: Promise<string>;
  private testThinking?: { endpoint: string; model: string; id?: string; signal: AbortSignal; requested: boolean };

  private async finishTestThinking(): Promise<void> {
    const run = this.testThinking;
    if (!run?.id || run.requested || run.signal.aborted || !this.lastTestResult?.canFinishThinking) return;
    run.requested = true;
    this.publishTestResult({ type: "testResult", status: "running", thinkingStatus: "Requesting a final answer…" });
    try {
      await requestReasoningEnd(run.endpoint, run.model, run.id, run.signal);
    } catch (error) {
      if (this.testThinking !== run || run.signal.aborted || this.lastTestResult?.thinkingStatus !== "Requesting a final answer…") return;
      const unavailable = isReasoningControlUnavailable(error);
      this.publishTestResult({ type: "testResult", status: "running",
        thinkingStatus: unavailable ? "This llama.cpp build cannot finish thinking on request. The test is still running."
          : "Could not finish thinking. The test is still running.",
        canFinishThinking: !unavailable });
      run.requested = unavailable;
    }
  }

  /** The sidebar owns this stream and can control it independently of Copilot. */
  private async streamThinkingTest(prompt: string, token: vscode.CancellationToken): Promise<string> {
    if (this.store.isRemote()) throw new Error("Model thinking can only be tested on this machine's llama.cpp server.");
    if (!await this.processManager.isHttpReady()) {
      throw new Error("Start the local llama.cpp server before testing model thinking.");
    }
    if (token.isCancellationRequested) return "";
    const endpoint = this.store.getEndpoint();
    const state = this.store.getState();
    const launched = this.processManager.getLaunchedConfig();
    const abort = new AbortController();
    const sub = token.onCancellationRequested(() => abort.abort());
    const run: NonNullable<typeof this.testThinking> = {
      endpoint, model: launched?.modelPath || state.selectedModelPath, signal: abort.signal, requested: false,
    };
    this.testThinking = run;
    try {
      const stream = await openChatStream(endpoint, {
        model: run.model,
        messages: [{ role: "user", content: prompt }],
        stream: true,
        reasoning_format: "deepseek",
        chat_template_kwargs: { enable_thinking: true },
        reasoning_control: true,
        max_tokens: Math.min(state.requestSettings.maxTokens, Math.floor(this.store.getSlotContextSize(launched?.loadSettings ?? state.loadSettings) / 4)),
      }, abort.signal);
      let reply = "";
      let phase: "waiting" | "thinking" | "answer" = "waiting";
      try {
        for await (const part of parseChatStream(stream, {
          toolsEnabled: false, separateReasoning: true, signal: abort.signal,
          onCompletionId: id => {
            run.id = id;
            if (phase === "thinking" && !abort.signal.aborted) {
              this.publishTestResult({ type: "testResult", status: "running",
                canFinishThinking: true, thinkingStatus: "The model is thinking…" });
            }
          },
        })) {
          if (part.kind === "reasoning" && phase === "waiting") {
            phase = "thinking";
            this.publishTestResult({ type: "testResult", status: "running",
              canFinishThinking: !!run.id, thinkingStatus: "The model is thinking…" });
          } else if (part.kind === "text") {
            if (phase !== "answer") {
              phase = "answer";
              this.publishTestResult({ type: "testResult", status: "running", thinkingStatus: "Writing the answer…" });
            }
            reply += part.text;
          }
        }
      } finally {
        stream.destroy();
      }
      return reply.trim().slice(0, 1200);
    } finally {
      sub.dispose();
      if (this.testThinking === run) this.testThinking = undefined;
    }
  }

  private publishTestResult(result: TestResult): void {
    this.lastTestResult = result;
    this.post(result);
  }

  /** Send one quick request through the Language Model provider Copilot Chat uses. */
  private async readTestReply(prompt: string, token: vscode.CancellationToken, thinking: boolean): Promise<string> {
    const [model] = thinking ? [] : await vscode.lm.selectChatModels({ vendor: "llama-aio" });
    if (token.isCancellationRequested) return "";
    if (!model && !thinking) {
      throw new Error("The server is not ready yet. Start it, then try again.");
    }
    // A cancelled model lookup has no server request to drain. Once streaming
    // starts, wait for the previous request to unwind before using the slot.
    if (this.testResponseInFlight) await this.testResponseInFlight.catch(() => undefined);
    if (token.isCancellationRequested) return "";
    const request = model ? this.streamTestReply(model, prompt, token) : this.streamThinkingTest(prompt, token);
    this.testResponseInFlight = request;
    try {
      return await request;
    } finally {
      this.testResponseInFlight = undefined;
    }
  }

  private async streamTestReply(
    model: vscode.LanguageModelChat, prompt: string, token: vscode.CancellationToken
  ): Promise<string> {
    const response = await model.sendRequest([vscode.LanguageModelChatMessage.User(prompt)],
      { modelOptions: { llamaAioQuickReply: true } }, token);
    let reply = "";
    for await (const part of response.stream) {
      if (token.isCancellationRequested) break;
      if (part instanceof vscode.LanguageModelTextPart) reply += part.value;
    }
    return reply.trim().slice(0, 1200);
  }

  private async runTestMessage(text: string, thinking = false): Promise<void> {
    const prompt = text.trim().slice(0, 2000);
    if (!prompt || this.testCancel) return;

    const cancel = new vscode.CancellationTokenSource();
    this.testCancel = cancel;
    const token = cancel.token;
    const started = Date.now();
    let timedOut = false;
    let result: TestResult;
    let subscription: vscode.Disposable | undefined;
    // Model discovery and response streams can outlive cancellation. Settle the
    // sidebar independently so it can retry even while an old operation unwinds.
    const cancelled = new Promise<undefined>(resolve => {
      subscription = token.onCancellationRequested(() => resolve(undefined));
    });
    const timer = setTimeout(() => { timedOut = true; cancel.cancel(); }, TEST_MESSAGE_TIMEOUT_MS);
    this.publishTestResult({ type: "testResult", status: "running" });
    try {
      const reply = await Promise.race([this.readTestReply(prompt, token, thinking), cancelled]);
      result = reply
        ? { type: "testResult", status: "done", text: reply, ms: Date.now() - started }
        : { type: "testResult", status: "error", error: "The model returned no text. Try again with a short test message." };
    } catch (e) {
      result = { type: "testResult", status: "error", error: e instanceof Error ? e.message : String(e) };
    } finally {
      clearTimeout(timer);
      subscription?.dispose();
      if (token.isCancellationRequested) {
        result = timedOut ? TEST_TIMEOUT_RESULT : { type: "testResult", status: "cancelled" };
      }
      cancel.dispose();
      this.testCancel = undefined;
    }
    if (this.lastTestResult?.status === "running") this.publishTestResult(result);
    await this.pushState();
  }

  private webUiGateway?: WebUiGateway;

  /**
   * Start (once) the loopback gateway in front of the managed server. Its port
   * is remembered so the web UI's origin, and its saved chats, stay stable.
   */
  private async ensureWebUiGateway(): Promise<string> {
    if (!this.webUiGateway) {
      this.webUiGateway = new WebUiGateway({
        // Keep the gateway port for saved chats, but never send the managed
        // local key to a remote connection selected after the UI was opened.
        upstream: () => this.store.isRemote() ? "" : this.store.getEndpoint(),
        apiKey: () => readLocalApiKey(),
        // A browser-hosted or remote editor forwards the port itself, so the
        // Host is the editor's; same-site checks still apply there.
        strictHost: () => vscode.env.uiKind !== vscode.UIKind.Web && !vscode.env.remoteName,
      });
    }
    if (!this.webUiGateway.running) {
      const preferred = this.globalState?.get<number>(WEB_UI_GATEWAY_PORT_KEY) || 0;
      const port = await this.webUiGateway.start(preferred);
      if (port !== preferred) await this.globalState?.update(WEB_UI_GATEWAY_PORT_KEY, port);
    }
    return this.webUiGateway.url();
  }

  dispose(): void {
    this.testCancel?.cancel();
    this.modelUpdateController?.dispose();
    this.webUiGateway?.close();
    this.webUiGateway = undefined;
  }

  private async copyLocalApiKey(): Promise<void> {
    const key = readLocalApiKey();
    if (!key) {
      vscode.window.showInformationMessage("No local API key yet. Llama AIO creates one the first time it starts llama-server.");
      return;
    }
    await vscode.env.clipboard.writeText(key);
    vscode.window.showInformationMessage(
      "Llama AIO replaced your clipboard with the local llama.cpp server key (generated for the server on this machine). Paste it where a client asks for an API key."
    );
  }

  /**
   * Restart interrupted Hugging Face downloads; each resumes from its
   * `.partial` bytes. Every interrupted file is resumed explicitly — a language
   * download fetches only its *preferred* companion, which need not be the one
   * that was interrupted. Identical jobs (that preferred companion, say) are
   * merged by the download manager, which coalesces a second request for the
   * same destination.
   */
  async resumePartialDownloads(): Promise<void> {
    const modelsDir = getModelsDir(this.store.getConfig());
    const sources = listPartialDownloads(modelsDir)
      .filter((file) => !downloadManager.isPartialInUse(file.path))
      .map((file) => hfSourceForPartial(modelsDir, file.path))
      .filter((src): src is { modelId: string; filePath: string } => !!src);
    if (!sources.length) {
      vscode.window.showInformationMessage("No interrupted Hugging Face downloads to resume.");
      return;
    }
    // Any interrupted shard resumes its whole set (the download maps it to the
    // owning row), so several partials of one split GGUF are one run. Only
    // exact shard groups are merged here.
    const seen = new Set<string>();
    const todo = sources.filter((s) => {
      const key = `${s.modelId}\0${splitGgufGroupKey(s.filePath) || s.filePath}`;
      if (seen.has(key)) {
        return false;
      }
      seen.add(key);
      return true;
    });
    const runs = todo.map((s) => this.runLibraryDownload(s.modelId, s.filePath));
    await this.pushState();
    await Promise.all(runs);
  }

  async cleanPartialDownloads(): Promise<void> {
    const modelsDir = getModelsDir(this.store.getConfig());
    const partials = listPartialDownloads(modelsDir).filter((file) =>
      isOwnedModelPath(file.path, modelsDir) && !downloadManager.isPartialInUse(file.path)
    );
    if (!partials.length) {
      vscode.window.showInformationMessage("No unused incomplete downloads in the Llama AIO models folder.");
      return;
    }
    const bytes = partials.reduce((sum, file) => sum + file.sizeBytes, 0);
    const choice = await vscode.window.showWarningMessage(
      `Remove ${partials.length} incomplete download${partials.length === 1 ? "" : "s"} (${formatModelSize(bytes)})? They are deleted permanently.`,
      { modal: true },
      "Clean"
    );
    if (choice !== "Clean") {
      return;
    }
    for (const file of partials) {
      await downloadManager.removePartialIfIdle(file.path, async () => {
        // Ownership and job activity may have changed while confirmation was open.
        if (isOwnedModelPath(file.path, modelsDir)) await this.deleteOwnedFile(file.path);
      });
    }
    invalidateModelLibraryCache();
    await this.pushState();
  }

  /**
   * Sidebar page: src/webview/sidebar.{html,css,ts}, built into out/webview by
   * esbuild.mjs. The markup is a static template; the few values that come
   * from core (starter model, built-in chat templates) are filled in here.
   */
  getHtml(webview: vscode.Webview, mode: "sidebar" | "advanced" = "sidebar"): string {
    const dir = vscode.Uri.joinPath(this.extensionUri, "out", "webview");
    const nonce = getNonce();
    const values: Record<string, string> = {
      cspSource: webview.cspSource,
      nonce,
      styleUri: webview.asWebviewUri(vscode.Uri.joinPath(dir, "sidebar.css")).toString(),
      scriptUri: webview.asWebviewUri(vscode.Uri.joinPath(dir, "sidebar.js")).toString(),
      starterLabel: escapeHtml(STARTER_MODEL.label),
      starterSize: escapeHtml(STARTER_MODEL.approxSizeLabel),
      starterDetail: escapeHtml(STARTER_MODEL.detail),
      chatTemplateOptions: chatTemplateNameOptions(),
      viewMode: mode,
    };
    return sidebarTemplate(vscode.Uri.joinPath(dir, "sidebar.html").fsPath).replace(
      /\{\{(\w+)\}\}/g,
      (match, key: string) => values[key] ?? match
    );
  }
}

let cachedTemplate: { file: string; text: string } | undefined;

function sidebarTemplate(file: string): string {
  if (cachedTemplate?.file !== file) {
    cachedTemplate = { file, text: fs.readFileSync(file, "utf8") };
  }
  return cachedTemplate.text;
}

function escapeHtml(text: string): string {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function getNonce(): string {
  return randomBytes(16).toString("base64");
}
