/**
 * Messages between the sidebar webview (./sidebar.ts) and SettingsViewProvider.
 * Both sides import this file, so adding, renaming or removing a message is a
 * compile error on whichever side was not updated. Type-only: no runtime code.
 *
 * Load / request settings travel as loose records — the webview reads them
 * straight from form fields and the host validates through SettingsStore.
 */

type SettingsPatch = Record<string, unknown>;

/** `HfModelSort` in core. */
export type HfSearchSort = "downloads" | "likes" | "lastModified";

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

/** One local GGUF (or split set) and what is known about newer versions of it. */
export type ModelUpdateItem = {
  /** Identifies the model in every message about it. */
  path: string;
  name: string;
  status:
    | "update" | "compare" | "current" | "unknown-source" | "unknown-version" | "removed"
    /** Not checked yet, or the file changed since. */
    | "unchecked"
    /** The user asked not to check this file. */
    | "never";
  /** The user does not want the version in `next`. */
  skipped: boolean;
  /** The notice on the Model card was closed for the version in `next`. */
  noticeHidden: boolean;
  selected: boolean;
  /** The running server uses this file. */
  loaded: boolean;
  /** In the Llama AIO models folder. Files of other apps are never replaced. */
  owned: boolean;
  /** In that folder, but some part is a link to a file elsewhere: it cannot be updated. */
  linked: boolean;
  source: string;
  repo?: string;
  repoUrl?: string;
  sizeBytes: number;
  sizeLabel: string;
  date?: string;
  checksum?: string;
  next?: { id: string; date?: string; sizeBytes: number; sizeLabel: string; checksum: string };
  /** Bytes a checksum comparison would read. */
  compareBytes: number;
  stage?: {
    /** `stopped`: partly downloaded, nothing is transferring now. */
    state: "downloading" | "stopped" | "ready";
    keepOld: boolean;
    restore: boolean;
    date?: string;
    problem?: string;
    /** The local file is no longer the one this was downloaded to replace. */
    changed: boolean;
  };
  /** Older versions still on disk. */
  kept: Array<{ id: string; date?: string; sizeLabel: string; seen: boolean }>;
  /** Why the last check of this file failed. */
  error?: string;
};

export type ModelUpdatesView = {
  /** Epoch ms of the last complete check. */
  lastCheckedAt?: number;
  checking?: { done: number; total: number };
  comparing?: { name: string; done: number; total: number };
  error?: string;
  items: ModelUpdateItem[];
};

export type ModelUpdateAction = { type: "modelUpdate" } & (
  | { action: "check" }
  | { action: "review" | "stopCompare" | "hide" | "skip" | "unskip" | "never" | "watch" | "find" | "discard" | "swap" | "recheck" | "seen"; path: string }
  | { action: "compare"; paths: string[] }
  | { action: "update"; path: string; keepOld: boolean }
  | { action: "updateAll" }
  | { action: "keepOld"; path: string; keepOld: boolean }
  | { action: "link"; path: string; repo: string; file?: string }
  | { action: "restore" | "deleteKept"; path: string; id: string }
);

/** The drafter settings of the selected model. */
export type LibraryDrafter = { draftModelPath: string; speculativeMode: string };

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
  | { type: "setCheckModelUpdates"; payload: { enabled: boolean } }
  | ModelUpdateAction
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
  | { type: "useLibraryModel"; path: string; requestId: number }
  | { type: "inspectLibraryDraft"; path: string; requestId: number }
  /** `model` and `drafter` are what the offer was made for. */
  | { type: "useLibraryDraft"; path: string; model: string; drafter?: LibraryDrafter }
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
  | { type: "searchLibraryHf"; query: string; requestId: number; sort: HfSearchSort; offset: number }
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
  | {
      /** What a DFlash draft in the library can be used for. */
      type: "libraryDraft";
      /** Absent when a download turned out to be a draft: nobody clicked it. */
      requestId?: number;
      path: string;
      /** The selected model, or "". */
      model: string;
      fit: "attached" | "match" | "other" | "no-model" | "unreadable";
      /** Why it does not fit the selected model. */
      reason?: string;
      drafter: LibraryDrafter;
      /** File name of the drafter this one would replace. */
      replaces?: string;
      /** Library models it was made for, when the selected one is not. */
      hosts?: string[];
    }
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
        /** The download is a new version of a model that stays in place until it is verified. */
        updates?: boolean;
      }>;
    }
  | { type: "modelUpdates"; view: ModelUpdatesView }
  | {
      type: "modelUpdateDetails";
      path: string;
      /** The version in `next` that this is about. */
      id: string;
      freeLabel: string;
      /** Undefined when the headers could not be compared. */
      header?: { chatTemplate: "same" | "changed" | "added" | "removed"; tokenizer: "same" | "changed"; tensors?: "same" | "changed"; other: string[] };
    }
  | {
      type: "modelUpdateSources";
      path: string;
      candidates: Array<{ repo: string; file: string; sizeLabel: string; match: "checksum" | "size" | "name" }>;
      error?: string;
    }
  | {
      type: "libraryHfResults";
      requestId: number;
      query: string;
      /** Results before this page; 0 for a new search. */
      offset: number;
      more: boolean;
      /** The same search on the Hugging Face website. */
      pageUrl: string;
      repos: Array<{
        id: string;
        url: string;
        downloads?: number;
        likes?: number;
        updated?: string;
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
