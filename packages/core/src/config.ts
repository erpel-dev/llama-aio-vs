import * as fs from "fs";
import * as path from "path";
import * as lockfile from "proper-lockfile";
import { Emitter } from "./events";
import { getConfigPath, getDataRoot } from "./paths";
import {
  ChatTemplateChoice,
  ExtensionState,
  isDefaultChatTemplate,
  LlamaLoadSettings,
  normalizeChatTemplate,
  normalizeLoadSettings,
  normalizeRequestSettings,
  RequestSettings,
} from "./types";
import type { ModelCapabilities } from "./ggufMetadata";
import { normalizeProfileData, type ProfileData } from "./settingsProfiles";

export const CONFIG_VERSION = 1;

export type ServerMode = "local" | "remote";

/** Which llama-server the frontends talk to. Local `host`/`port` stay the bind address. */
export interface ServerPreferences {
  mode: ServerMode;
  /** Normalized `http(s)://host[:port][/prefix]`; empty until a remote is set. */
  remoteUrl: string;
  /** Short name shown in the sidebar and status bar; empty = URL host. */
  remoteLabel: string;
  /** Last model id the remote reported, so the Copilot picker stays stable while offline. */
  lastRemoteModelId: string;
  /** Plain-http URLs to public addresses the user confirmed once. */
  plainHttpConfirmed: string[];
}

export const DEFAULT_SERVER_PREFERENCES: ServerPreferences = {
  mode: "local",
  remoteUrl: "",
  remoteLabel: "",
  lastRemoteModelId: "",
  plainHttpConfirmed: [],
};

/**
 * Frontend-agnostic preferences. These used to live in VS Code settings under
 * `llamaAio.*`; they now live in the shared config file so the TUI and the
 * extension drive the same server.
 */
export interface AppPreferences {
  port: number;
  host: string;
  /** Empty means `<dataRoot>/llama.cpp`. */
  installDir: string;
  /** Empty means `<dataRoot>/models`. */
  modelsDir: string;
  extraModelDirs: string[];
  /**
   * More loopback ports to look on for a server to connect to, besides the
   * known servers' defaults. Any OpenAI-compatible server there is offered.
   */
  extraServerPorts: number[];
  showRouterModels: boolean;
  hfToken: string;
  /**
   * Off by default. Install the newest llama.cpp release for the active backend
   * before a local start, and while no local server is running.
   */
  autoUpdateLlamaCpp: boolean;
  /** Look once a day whether a GGUF has a newer version on Hugging Face. Only tells; never downloads. */
  checkModelUpdates: boolean;
  autoStart: boolean;
  backend: string;
  launchMode: string;
  promptReplacementsEnabled: boolean;
  /** Empty means the defaults bundled with the core package. */
  promptReplacementsFile: string;
  /** Off by default: Copilot may call wikipedia_lookup for encyclopedic facts. */
  wikipediaLookupEnabled: boolean;
  /**
   * Off by default. When true, skip a Copilot tool that already ran with the
   * same arguments in this turn. Can block a legitimate retry (e.g. Wikipedia).
   */
  duplicateToolCallGuardEnabled: boolean;
  /**
   * Real paths omitted from the model library and the quick pick.
   * The files stay on disk. Discovered models (LM Studio, HF cache) are hidden
   * this way instead of deleted.
   */
  hiddenModels: string[];
  /** Most recently selected model paths, newest first (quick switch in the sidebar). */
  recentModels: string[];
  /**
   * Chat-template override per model file (`path.resolve` key).
   * Missing entry means the GGUF's own Jinja template.
   */
  chatTemplates: Record<string, ChatTemplateChoice>;
  server: ServerPreferences;
}

/** Model selection plus the tuning that gets turned into llama-server flags. */
export interface ModelState {
  selectedModelPath: string;
  loadSettings: LlamaLoadSettings;
  requestSettings: RequestSettings;
  modelMaxContext?: number;
  modelCapabilities?: ModelCapabilities;
  /**
   * 1 once `mainGpu` / `tensorSplit` were re-pointed from the pre-fix GPU
   * order (lspci "RX 9050 / 9060 XT" names left a card unmatched and last).
   */
  gpuOrderRevision?: number;
}

export interface AppConfig {
  version: number;
  app: AppPreferences;
  state: ModelState;
  /**
   * Saved profiles and remembered settings per model. Kept in its own file:
   * older versions rewrite config.json with only the fields they know.
   */
  profiles: ProfileData;
}

export const DEFAULT_APP_PREFERENCES: AppPreferences = {
  port: 8742,
  host: "127.0.0.1",
  installDir: "",
  modelsDir: "",
  extraModelDirs: [],
  extraServerPorts: [],
  showRouterModels: false,
  hfToken: "",
  autoUpdateLlamaCpp: false,
  checkModelUpdates: true,
  autoStart: false,
  backend: "auto",
  launchMode: "externalTerminal",
  promptReplacementsEnabled: true,
  promptReplacementsFile: "",
  wikipediaLookupEnabled: false,
  duplicateToolCallGuardEnabled: false,
  hiddenModels: [],
  recentModels: [],
  chatTemplates: {},
  server: DEFAULT_SERVER_PREFERENCES,
};

/** Only http(s) URLs without embedded credentials survive a hand-edited config. */
function validRemoteUrl(value: string): string {
  if (!value) {
    return "";
  }
  try {
    const url = new URL(value);
    return (url.protocol === "http:" || url.protocol === "https:") && url.hostname && !url.username && !url.password
      ? value
      : "";
  } catch {
    return "";
  }
}

function normalizeServerPreferences(raw: unknown): ServerPreferences {
  const src = (raw && typeof raw === "object" ? raw : {}) as Partial<ServerPreferences>;
  const str = (v: unknown) => (typeof v === "string" ? v.trim() : "");
  const remoteUrl = validRemoteUrl(str(src.remoteUrl));
  return {
    mode: src.mode === "remote" && remoteUrl ? "remote" : "local",
    remoteUrl,
    remoteLabel: str(src.remoteLabel),
    lastRemoteModelId: str(src.lastRemoteModelId),
    plainHttpConfirmed: Array.isArray(src.plainHttpConfirmed)
      ? [...new Set(src.plainHttpConfirmed.filter((u): u is string => typeof u === "string" && !!u.trim()))]
      : [],
  };
}

/**
 * Read/write access to {@link AppPreferences}, shaped like
 * `vscode.WorkspaceConfiguration` so path and installer helpers work with
 * either without a translation layer.
 */
export interface ConfigAccessor {
  get<T>(key: string): T | undefined;
  get<T>(key: string, fallback: T): T;
  update(key: string, value: unknown): Promise<void>;
}

export const MAX_EXTRA_SERVER_PORTS = 16;

/** Whole port numbers 1 to 65535, each once, at most {@link MAX_EXTRA_SERVER_PORTS}. */
export function normalizeServerPorts(raw: unknown): number[] {
  if (!Array.isArray(raw)) return [];
  const out: number[] = [];
  for (const v of raw) {
    const n = typeof v === "string" && v.trim() !== "" ? Number(v.trim()) : v;
    if (typeof n === "number" && Number.isInteger(n) && n > 0 && n < 65536 && !out.includes(n)) out.push(n);
    if (out.length >= MAX_EXTRA_SERVER_PORTS) break;
  }
  return out;
}

/** Parse what a person types, e.g. "8001, 9000 9100". Returns the ports, or the first entry that is not one. */
export function parseServerPortList(text: string): { ports: number[] } | { invalid: string } {
  const parts = text.split(/[\s,;]+/).filter(Boolean);
  for (const p of parts) {
    const n = Number(p);
    if (!/^\d+$/.test(p) || n < 1 || n > 65535) return { invalid: p };
  }
  return { ports: normalizeServerPorts(parts.map(Number)) };
}

function normalizePreferences(raw: Partial<AppPreferences> | undefined): AppPreferences {
  const src = raw || {};
  const str = (value: unknown, fallback: string): string =>
    typeof value === "string" ? value : fallback;
  const port = Number(src.port);
  return {
    port: Number.isFinite(port) && port > 0 && port < 65536 ? Math.round(port) : 8742,
    host: str(src.host, DEFAULT_APP_PREFERENCES.host) || DEFAULT_APP_PREFERENCES.host,
    installDir: str(src.installDir, ""),
    modelsDir: str(src.modelsDir, ""),
    extraModelDirs: Array.isArray(src.extraModelDirs)
      ? src.extraModelDirs.filter((d): d is string => typeof d === "string")
      : [],
    extraServerPorts: normalizeServerPorts(src.extraServerPorts),
    showRouterModels: src.showRouterModels === true,
    hfToken: str(src.hfToken, ""),
    autoUpdateLlamaCpp: src.autoUpdateLlamaCpp === true,
    checkModelUpdates: src.checkModelUpdates !== false,
    autoStart: src.autoStart === true,
    backend: str(src.backend, DEFAULT_APP_PREFERENCES.backend) || DEFAULT_APP_PREFERENCES.backend,
    launchMode:
      str(src.launchMode, DEFAULT_APP_PREFERENCES.launchMode) || DEFAULT_APP_PREFERENCES.launchMode,
    promptReplacementsEnabled: src.promptReplacementsEnabled !== false,
    promptReplacementsFile: str(src.promptReplacementsFile, ""),
    wikipediaLookupEnabled: src.wikipediaLookupEnabled === true,
    duplicateToolCallGuardEnabled: src.duplicateToolCallGuardEnabled === true,
    hiddenModels: Array.isArray(src.hiddenModels)
      ? src.hiddenModels.filter((p): p is string => typeof p === "string" && p.trim().length > 0)
      : [],
    recentModels: Array.isArray(src.recentModels)
      ? src.recentModels.filter((p): p is string => typeof p === "string" && p.trim().length > 0)
      : [],
    chatTemplates: normalizeChatTemplateMap(src.chatTemplates),
    server: normalizeServerPreferences(src.server),
  };
}

/** Drop default and invalid entries. Keys are absolute paths. */
function normalizeChatTemplateMap(raw: unknown): Record<string, ChatTemplateChoice> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return {};
  }
  const out: Record<string, ChatTemplateChoice> = {};
  for (const [key, value] of Object.entries(raw as Record<string, unknown>)) {
    const trimmed = key.trim();
    if (!trimmed) {
      continue;
    }
    const choice = normalizeChatTemplate(value);
    if (isDefaultChatTemplate(choice)) {
      continue;
    }
    out[path.resolve(trimmed)] = choice;
  }
  return out;
}

export function normalizeConfig(raw: Partial<AppConfig> | undefined): AppConfig {
  const src = raw || {};
  const state: Partial<ModelState> = src.state || {};
  return {
    version: CONFIG_VERSION,
    app: normalizePreferences(src.app),
    state: {
      selectedModelPath:
        typeof state.selectedModelPath === "string" ? state.selectedModelPath : "",
      loadSettings: normalizeLoadSettings(state.loadSettings),
      requestSettings: normalizeRequestSettings(state.requestSettings),
      modelMaxContext: state.modelCapabilities?.maxContextLength ?? state.modelMaxContext,
      modelCapabilities: state.modelCapabilities,
      ...(typeof state.gpuOrderRevision === "number" ? { gpuOrderRevision: state.gpuOrderRevision } : {}),
    },
    profiles: normalizeProfileData(src.profiles),
  };
}

/** `profiles.json` beside `config.json`. */
export function profilesPath(configFile: string): string {
  const name = path.basename(configFile);
  return path.join(path.dirname(configFile), name === "config.json" ? "profiles.json" : `${name.replace(/\.json$/i, "")}.profiles.json`);
}

/**
 * The shared `~/.llama-aio-vs/config.json`.
 *
 * Writes go through a temp file + rename so a crashed or concurrent writer can
 * never leave a half-written config behind, and the directory is watched so a
 * change made in one frontend shows up in the other without a restart.
 */
export class ConfigFile {
  private readonly file: string;
  private cache: AppConfig;
  /** Exact text of our own last write, so the watcher can ignore the echo. */
  private lastWritten = "";
  /** `file` exists but could not be read: keep a copy before replacing it. */
  private configUnreadable = false;
  private readonly profilesFile: string;
  private lastWrittenProfiles = "";
  /** The file on disk could not be read: keep a copy before replacing it. */
  private profilesUnreadable = false;
  private watcher: fs.FSWatcher | undefined;
  private debounce: NodeJS.Timeout | undefined;

  private readonly _onDidChangeExternally = new Emitter<AppConfig>();
  /** Fires when *another* process changed the file on disk. */
  readonly onDidChangeExternally = this._onDidChangeExternally.event;

  private readonly _onDidChange = new Emitter<AppConfig>();
  /** Fires on every change, local writes included. */
  readonly onDidChange = this._onDidChange.event;

  constructor(file = getConfigPath()) {
    this.file = file;
    this.profilesFile = profilesPath(file);
    this.cache = { ...this.readFromDisk(), profiles: this.readProfiles() ?? normalizeProfileData(undefined) };
  }

  get path(): string {
    return this.file;
  }

  /** True while the config file on disk cannot be read and other values are in use. */
  get unreadable(): boolean {
    return this.configUnreadable;
  }

  /** Copy of an unreadable config file, made before its first replacement. */
  get backupPath(): string {
    return `${this.file}.bak`;
  }

  private readFromDisk(): AppConfig {
    try {
      const text = fs.readFileSync(this.file, "utf8");
      const config = normalizeConfig(JSON.parse(text) as Partial<AppConfig>);
      this.lastWritten = text;
      return config;
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code !== "ENOENT") {
        this.configUnreadable = true;
        console.warn(
          `Llama AIO: could not read ${this.file}, falling back to defaults:`,
          err instanceof Error ? err.message : err
        );
      }
      return normalizeConfig(undefined);
    }
  }

  /** Undefined when the file is missing, unreadable, or unchanged since the last read. */
  private readProfiles(text = tryReadText(this.profilesFile)): ProfileData | undefined {
    if (text === undefined || text === this.lastWrittenProfiles) return undefined;
    try {
      const data = normalizeProfileData(JSON.parse(text));
      this.lastWrittenProfiles = text;
      this.profilesUnreadable = false;
      return data;
    } catch (err) {
      this.profilesUnreadable = true;
      console.warn(`Llama AIO: could not read ${this.profilesFile}:`, err instanceof Error ? err.message : err);
      return undefined;
    }
  }

  get(): AppConfig {
    return this.cache;
  }

  getProfiles(): ProfileData {
    return this.cache.profiles;
  }

  getPreferences(): AppPreferences {
    return this.cache.app;
  }

  getState(): ModelState {
    return this.cache.state;
  }

  async setPreferences(patch: Partial<AppPreferences>): Promise<AppConfig> {
    return this.updatePreferences(() => patch);
  }

  /** Compute read/modify/write preferences from the latest cross-process snapshot. */
  async updatePreferences(update: (current: AppPreferences) => Partial<AppPreferences>): Promise<AppConfig> {
    return this.mutate((current) => ({ ...current, app: { ...current.app, ...update(current.app) } }));
  }

  async setState(patch: Partial<ModelState>): Promise<AppConfig> {
    return this.updateState(() => patch);
  }

  async updateState(update: (current: ModelState) => Partial<ModelState>): Promise<AppConfig> {
    return this.mutate((current) => {
      const patch = update(current.state);
      return {
        ...current,
        state: {
          ...current.state,
          ...patch,
          loadSettings: { ...current.state.loadSettings, ...(patch.loadSettings || {}) },
          requestSettings: { ...current.state.requestSettings, ...(patch.requestSettings || {}) },
        },
      };
    });
  }

  /** One read/modify/write across model state and profiles. Return `current` to change nothing. */
  async transaction(update: (current: AppConfig) => AppConfig): Promise<AppConfig> {
    return this.mutate(update);
  }

  private async mutate(update: (current: AppConfig) => AppConfig, createOnly = false): Promise<AppConfig> {
    await fs.promises.mkdir(path.dirname(this.file), { recursive: true });
    // Atomic rename protects file contents; this lock also protects the
    // preceding read/merge from another window or TUI writing concurrently.
    const release = await lockfile.lock(this.file, {
      realpath: false,
      stale: 10_000,
      retries: { retries: 250, minTimeout: 10, maxTimeout: 50 },
    });
    let absorbed = false;
    let next: AppConfig;
    let changed = false;
    try {
      if (createOnly && fs.existsSync(this.file)) {
        absorbed = this.syncFromDisk();
        next = this.cache;
      } else {
        absorbed = this.syncForSave();
        next = this.write(update(this.cache));
        changed = true;
      }
    } finally {
      await release();
    }
    // Subscribers may write config too: notify only after releasing the lock.
    if (changed || absorbed) this._onDidChange.fire(next);
    return this.announceAbsorbed(absorbed, next);
  }

  /**
   * A write that first pulled in a peer's newer file (TUI, other window) must
   * still announce that edit: the debounced watcher will find nothing new.
   */
  private announceAbsorbed(absorbed: boolean, config: AppConfig): AppConfig {
    if (absorbed) {
      this._onDidChangeExternally.fire(config);
    }
    return config;
  }

  private write(next: AppConfig): AppConfig {
    const { profiles, ...config } = normalizeConfig(next);
    const profilesText = `${JSON.stringify({ version: CONFIG_VERSION, ...profiles }, null, 2)}\n`;
    // No profiles file until there is something to keep in it.
    if (profilesText !== this.lastWrittenProfiles && (this.lastWrittenProfiles || Object.keys(profiles.models).length)) {
      if (this.profilesUnreadable) {
        fs.copyFileSync(this.profilesFile, `${this.profilesFile}.bak`);
        this.profilesUnreadable = false;
      }
      this.replaceFile(this.profilesFile, profilesText);
      this.lastWrittenProfiles = profilesText;
    }
    const text = `${JSON.stringify(config, null, 2)}\n`;
    if (text !== this.lastWritten) {
      if (this.configUnreadable) {
        fs.copyFileSync(this.file, this.backupPath);
        this.configUnreadable = false;
      }
      this.replaceFile(this.file, text);
      this.lastWritten = text;
    }

    this.cache = { ...config, profiles };
    return this.cache;
  }

  private replaceFile(file: string, text: string): void {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    const tmp = `${file}.tmp-${process.pid}-${Date.now()}`;
    try {
      fs.writeFileSync(tmp, text, { encoding: "utf8", mode: 0o600 });
      fs.renameSync(tmp, file);
    } catch (err) {
      fs.rmSync(tmp, { force: true });
      throw err;
    }
  }

  /** Create the file on disk if it is missing, so it is discoverable/editable. */
  async ensureExists(): Promise<void> {
    await this.mutate((current) => current, true);
  }

  /**
   * Watch the containing directory (not the file): an atomic rename replaces
   * the inode, which a file watch would stop following after the first write.
   */
  watch(): Disposable {
    if (this.watcher) {
      return { dispose: () => this.unwatch() };
    }
    const dir = path.dirname(this.file);
    const names = [path.basename(this.file), path.basename(this.profilesFile)];
    try {
      fs.mkdirSync(dir, { recursive: true });
      this.watcher = fs.watch(dir, (_event, changed) => {
        if (changed && !names.includes(changed)) {
          return;
        }
        clearTimeout(this.debounce);
        this.debounce = setTimeout(() => this.reloadIfChanged(), 120);
      });
    } catch (err) {
      console.warn(
        `Llama AIO: cannot watch ${dir} for config changes:`,
        err instanceof Error ? err.message : err
      );
    }
    return { dispose: () => this.unwatch() };
  }

  /** Pull newer on-disk files into the cache without firing events. */
  private syncFromDisk(): boolean {
    return this.absorb(tryReadText(this.file), tryReadText(this.profilesFile));
  }

  /**
   * {@link syncFromDisk} for a save. The save replaces the files, so one that
   * exists but cannot be read stops it: a peer's edit may be in there.
   */
  private syncForSave(): boolean {
    const text = readText(this.file);
    const profilesText = readText(this.profilesFile);
    // Deleted: nothing is left to keep a copy of.
    if (text === undefined) this.configUnreadable = false;
    if (profilesText === undefined) this.profilesUnreadable = false;
    return this.absorb(text, profilesText);
  }

  private absorb(text: string | undefined, profilesText: string | undefined): boolean {
    const profiles = profilesText === undefined ? undefined : this.readProfiles(profilesText);
    if (profiles) this.cache = { ...this.cache, profiles };
    return this.absorbConfig(text) || !!profiles;
  }

  private absorbConfig(text: string | undefined): boolean {
    if (text === undefined) {
      return false;
    }
    if (text === this.lastWritten) {
      this.configUnreadable = false;
      return false;
    }
    try {
      this.cache = { ...normalizeConfig(JSON.parse(text) as Partial<AppConfig>), profiles: this.cache.profiles };
      this.lastWritten = text;
      this.configUnreadable = false;
      return true;
    } catch (err) {
      // A peer may be mid-write with a non-atomic editor; the next event wins.
      // If one of our own writes comes first, it keeps a copy of this text.
      this.configUnreadable = true;
      console.warn(
        "Llama AIO: ignoring unparseable config change:",
        err instanceof Error ? err.message : err
      );
      return false;
    }
  }

  private reloadIfChanged(): void {
    if (!this.syncFromDisk()) {
      return;
    }
    this._onDidChangeExternally.fire(this.cache);
    this._onDidChange.fire(this.cache);
  }

  private unwatch(): void {
    clearTimeout(this.debounce);
    this.debounce = undefined;
    this.watcher?.close();
    this.watcher = undefined;
  }

  dispose(): void {
    this.unwatch();
    this._onDidChange.dispose();
    this._onDidChangeExternally.dispose();
  }

  /** `WorkspaceConfiguration`-shaped view over {@link AppPreferences}. */
  accessor(): ConfigAccessor {
    const self = this;
    return {
      get<T>(key: string, fallback?: T): T | undefined {
        const value = (self.cache.app as unknown as Record<string, unknown>)[key];
        return (value === undefined ? fallback : value) as T | undefined;
      },
      async update(key: string, value: unknown): Promise<void> {
        await self.setPreferences({ [key]: value } as Partial<AppPreferences>);
      },
    };
  }
}

interface Disposable {
  dispose(): void;
}

/** Undefined when the file does not exist; any other read error is thrown. */
function readText(file: string): string | undefined {
  try {
    return fs.readFileSync(file, "utf8");
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === "ENOENT") return undefined;
    const reason = err instanceof Error ? err.message : String(err);
    throw new Error(`Nothing was saved, because ${file} could not be read: ${reason}`, { cause: err });
  }
}

/** Undefined when the file is missing or cannot be read right now. */
function tryReadText(file: string): string | undefined {
  try {
    return readText(file);
  } catch {
    return undefined;
  }
}

/** Where the shared configuration lives, for logs and "reveal in folder". */
export function describeConfigLocation(): { root: string; file: string } {
  return { root: getDataRoot(), file: getConfigPath() };
}

/** Convert the file's model state into the legacy {@link ExtensionState} shape. */
export function toExtensionState(state: ModelState): ExtensionState {
  return {
    selectedModelPath: state.selectedModelPath,
    loadSettings: state.loadSettings,
    requestSettings: state.requestSettings,
    modelMaxContext: state.modelMaxContext,
    modelCapabilities: state.modelCapabilities,
  };
}
