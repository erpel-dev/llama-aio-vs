/**
 * Messages between the sidebar webview (./sidebar.ts) and SettingsViewProvider.
 * Both sides import this file, so adding, renaming or removing a message is a
 * compile error on whichever side was not updated. Type-only: no runtime code.
 *
 * Load / request settings travel as loose records — the webview reads them
 * straight from form fields and the host validates through SettingsStore.
 */

type SettingsPatch = Record<string, unknown>;

export type ChatThinkingControl = {
  requestId: number;
  model: string;
  status: "ready" | "requesting" | "requested" | "retry" | "unavailable";
};

/** `model` guards against a selection that changed in the meantime; `payload` / `request` are edits not saved yet. */
export type ProfileAction = { model: string; payload?: SettingsPatch; request?: SettingsPatch } & (
  | { type: "pickProfile"; id: string }
  | { type: "saveProfile"; name: string; includeRequest: boolean }
  | { type: "updateProfile" }
  | { type: "revertProfile" }
  | { type: "renameProfile"; id: string; name: string }
  | { type: "deleteProfile"; id: string }
  | { type: "forgetMissing"; kind: string }
  | { type: "undoProfile" }
);

/** Webview → extension host. */
export type ToHostMessage =
  // Lifecycle
  | { type: "ready" }
  | { type: "start"; payload?: SettingsPatch }
  | { type: "reload"; payload?: SettingsPatch }
  | { type: "stop" }
  | { type: "openLog" }
  | { type: "copyCommandLine" }
  | { type: "setLaunchMode"; payload: "background" | "externalTerminal" }
  // Load / request settings
  | { type: "saveLoad"; payload: SettingsPatch; silent?: boolean }
  | { type: "saveRequest"; payload: SettingsPatch }
  | { type: "resetAdvancedLoad" }
  | { type: "resetRequestDefaults" }
  | { type: "estimate"; draftRequestId?: number; seq: number; payload: SettingsPatch; cpuOnly?: boolean }
  | { type: "applyLoadPatch"; payload: SettingsPatch; fitContext?: boolean; cpuOnly?: boolean }
  | { type: "discardChanges" }
  // Settings profiles of the selected model
  | ProfileAction
  | { type: "discardAttachments"; payload?: ViewModel }
  // Model, draft, projector, template pickers
  | { type: "downloadStarter" }
  | { type: "openModelFile" }
  | { type: "pickDraftModel" }
  | { type: "findDflash"; model: string; requestId: number }
  | { type: "useDflash"; model: string; requestId: number; index: number; payload: SettingsPatch }
  | { type: "clearDraftModel" }
  | { type: "pickMmproj" }
  | { type: "clearMmproj" }
  | { type: "pickPle" }
  | { type: "clearPle" }
  | { type: "extraServerPorts"; requestId?: number }
  | { type: "pickLora" }
  | { type: "removeLora"; path: string }
  | { type: "setLora"; path: string; scale?: number; enabled?: boolean }
  | { type: "pickChatTemplate" }
  // llama.cpp install
  | { type: "installLlamaCpp"; payload?: string }
  | { type: "reinstallLlamaCpp" }
  | { type: "installLlamaCppByTag" }
  | { type: "installLlamaCppFromArchive" }
  | { type: "cancelLlamaInstall" }
  | { type: "retryLlamaInstall" }
  | { type: "dismissLlamaInstall" }
  | { type: "checkUpdates" }
  | { type: "switchBackend"; payload: string }
  // Copilot request helpers
  | { type: "finishChatThinking"; requestId: number }
  | { type: "viewLastCall" }
  | { type: "viewLastResponse" }
  | { type: "setPromptReplacementsEnabled"; payload: { enabled: boolean } }
  | { type: "setWikipediaLookupEnabled"; payload: { enabled: boolean } }
  | { type: "setDuplicateToolCallGuardEnabled"; payload: { enabled: boolean } }
  | { type: "setAutoUpdateLlamaCpp"; payload: { enabled: boolean } }
  // Remote server
  | { type: "refreshRemote" }
  | { type: "testRemote"; url: string; apiKey?: string; keyOrigin?: string; requestId: number }
  | { type: "connectRemote"; url: string; label?: string; apiKey?: string; keyOrigin?: string }
  | { type: "switchToLocal" }
  | { type: "setApiKey" }
  | { type: "forgetApiKey" }
  | { type: "copyDiagnostics" }
  // Model library
  | { type: "refreshLibrary" }
  | { type: "useLibraryModel"; path: string }
  | { type: "useLibraryDraft"; path: string }
  | { type: "copyPath"; path: string }
  | { type: "revealInOs"; path: string }
  | { type: "hideLibraryModel"; path: string }
  | { type: "unhideLibraryModel"; path: string }
  | { type: "removeLibraryQuant"; path: string; companionPaths: string[]; confirmedPaths?: string[] }
  | { type: "cleanPartialDownloads" }
  | { type: "resumePartialDownloads" }
  | { type: "openWebUi" }
  | { type: "copyLocalApiKey" }
  | { type: "copyText"; text: string }
  | { type: "openCopilotChat" }
  | { type: "openAdvanced" }
  | { type: "setShowRouterModels"; enabled: boolean }
  | { type: "sendTest"; text: string; thinking?: boolean }
  | { type: "finishTestThinking" }
  | { type: "cancelTest" }
  | { type: "dismissSetup" }
  // Hugging Face search and downloads
  | { type: "searchLibraryHf"; query: string; requestId: number }
  | { type: "listLibraryHfFiles"; modelId: string; requestId: number }
  | { type: "downloadLibraryHf"; modelId: string; filePath: string; includeDraft?: { path: string; size: number } }
  | { type: "pauseDownload"; id: string }
  | { type: "resumeDownload"; id: string }
  | { type: "retryDownload"; id: string }
  | { type: "cancelDownload"; id: string }
  | { type: "setHfToken" }
  | { type: "openExternal"; url: string };

export type ToHostType = ToHostMessage["type"];

/**
 * Large view-model payloads (full state, status patch, memory view) are built
 * by the host from core types and rendered by untyped sidebar code, so their
 * inner shape is not modelled here; the message envelope is.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type ViewModel = any;

/** Extension host → webview. */
export type ToWebviewMessage =
  | { type: "chatThinking"; control?: ChatThinkingControl }
  | { type: "libraryRefreshComplete" }
  | { type: "state"; payload: ViewModel }
  | { type: "statusPatch"; payload: ViewModel }
  | { type: "bootProgress"; payload: { starting: boolean; message: string; running: boolean; configDirty: boolean } }
  | {
      type: "perfPatch";
      payload: { perf: ViewModel; perfLines: string[]; hasLastContext: boolean; hasLastResponse: boolean };
    }
  | { type: "memoryEstimate"; seq: number; view: ViewModel; draftRequestId?: number;
      drafts?: { rows: { bytes?: number; level: string; detail: string; alternative?: { device: string; label: string } }[]; recommended: number } }
  | {
      type: "llamaInstall";
      payload: {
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
      };
    }
  | { type: "updateCheck"; payload: ViewModel }
  | { type: "draftModelSelected"; path: string }
  | { type: "dflashChoices"; requestId: number; model: string; choices: { name: string; source: string; size: number; local: boolean; folder?: string; madeFor?: string }[]; note: string }
  | { type: "dflashDone"; requestId: number; note: string }
  | { type: "mmprojSelected"; path: string }
  | { type: "openConnect" }
  | { type: "advancedPanel"; open: boolean }
  | { type: "testResult"; status: "running" | "done" | "error" | "cancelled"; canFinishThinking?: boolean; thinkingStatus?: string; text?: string; error?: string; ms?: number }
  | { type: "remoteConnected" }
  | { type: "remoteProbe"; requestId: number; payload?: ViewModel; error?: string; label?: string }
  | { type: "connectScan"; requestId?: number; servers: ViewModel[] }
  | {
      type: "focusLibrary";
      filter?: boolean;
      downloads?: boolean;
      query?: string;
      search?: boolean;
    }
  | {
      type: "libraryFits";
      fits: Record<string, string>;
      ratios: Record<string, number>;
      drafts: Record<string, boolean>;
      budgetLabel: string;
    }
  | {
      type: "libraryDownloads";
      jobs: Array<{
        id: string;
        label: string;
        received: number;
        total: number;
        bytesPerSec?: number;
        etaSeconds?: number;
        state: string;
        error: string;
        pageUrl: string;
      }>;
    }
  | {
      type: "libraryHfResults";
      requestId: number;
      query: string;
      repos: Array<{
        id: string;
        downloads?: number;
        badge: string;
        needsConfirm: boolean;
        summary: string;
        licenseUrl: string;
      }>;
    }
  | { type: "libraryHfError"; requestId: number; query: string; message: string }
  | {
      type: "libraryHfFiles";
      requestId: number;
      modelId: string;
      companionOnly: boolean;
      companionHint: string;
      capacityLabel?: string;
      usesRam?: boolean;
      files: Array<{ path: string; label: string; detail: string; drafts?: { path: string; size: number }[]; fit?: "fits" | "tight" | "wont-fit"; needLabel?: string; pleNote?: string }>;
    };

export type ToWebviewType = ToWebviewMessage["type"];
