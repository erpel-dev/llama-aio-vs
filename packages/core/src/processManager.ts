import * as fs from "fs";
import * as path from "path";
import { spawn } from "child_process";
import { runStepsAsync, type ExecSteps } from "./execRunner";
import {
  ensureDirs,
  findLlamaServerOnPath,
  getLlamaServerBinary,
  getLockDir,
  getLockPath,
  getLogPath,
} from "./paths";
import {
  captureChildError,
  childSpawnError,
  resolveLaunchMode,
  spawnInExternalTerminal,
  externalTerminalUnavailableReason,
  TerminalLaunchError,
  type LaunchMode,
} from "./externalTerminal";
import { DFLASH_NEEDS_MODEL, isDflashDraftFile } from "./dflash";
import { clampLoadSettingsToModel, readEffectiveModelCapabilities, readModelCapabilities } from "./ggufMetadata";
import { detectGpus, detectGpusAsync, type GpuMemoryInfo } from "./gpuInfo";
import { remapLegacyGpuOrder } from "./gpuSplit";
import { envForInstalledBinary, LlamaInstaller } from "./llamaInstaller";
import {
  hasUsableFhsDynamicLinker,
  isNixOS,
  LaunchPlan,
  nixOsIncompatibilityHint,
  resolveLaunchPlan,
} from "./nixCompat";
import {
  isLlamaServerProcess,
  isLlamaServerProcessAsync,
  isPidAlive,
  sameModelFile,
  stopProcessTree,
  uniquePids,
} from "./processIdentity";
import {
  buildServerArgs,
  chatTemplateFileProblem,
  localEndpoint,
  serverConfigFingerprint,
  SettingsStore,
  type LaunchedProfile,
} from "./settings";
import {
  probeHealth,
  remoteStateLabel,
  remoteStateUsable,
  RemoteServerMonitor,
  REMOTE_HEALTH_TIMEOUT_MS,
} from "./remoteServer";
import { joinServerUrl, serverJson, serverRequest } from "./serverHttp";
import { formatCommandDisplay, normalizeLoadSettingsForCpuBackend, performanceFeatureNotes, type ServerCacheSettings } from "./serverArgs";
import { checkLoraAdapter, describeLoraLoadError, planLoraScales } from "./loraAdapter";
import { NO_SERVER_FEATURES, probeLlamaServerFeatures, probeLlamaServerFeaturesSync, type LlamaServerFeatures } from "./llamaFeatures";
import { ExtensionState, LlamaLoadSettings, ServerStatus } from "./types";
import { activeInstallLock } from "./installSwap";
import { acquireLaunchLock, activeLaunchLock, LaunchLockHandle, LaunchLockHeldError } from "./launchLock";
import { ensureLocalApiKey } from "./localApiKey";
import { rocmRuntimeMissingReason } from "./rocmRuntime";
import { syclRuntimeMissingReason } from "./syclRuntime";

/** Validate before stopping a healthy server, including the explicit Reload path. */
async function validatePleSelection(
  model: string, state: ExtensionState, features: () => Promise<LlamaServerFeatures>
) {
  const caps = state.loadSettings.plePath
    ? readEffectiveModelCapabilities(model, state.loadSettings.plePath) : undefined;
  if (!state.loadSettings.plePath && state.modelCapabilities?.pleMissing) {
    throw new Error("This backbone has no PLE table. Attach a compatible PLE-only GGUF before starting.");
  }
  if (caps && !(await features()).externalPle) {
    throw new Error("External PLE tables require llama.cpp b12233 or a compatible build advertising --shard/--ple. Update llama.cpp or clear the PLE attachment.");
  }
  return caps;
}

/** Reject invalid adapters before replacing a working server. */
async function validateLoraSelection(
  model: string, state: ExtensionState, features: () => Promise<LlamaServerFeatures>
): Promise<void> {
  const adapters = state.loadSettings.loraAdapters;
  if (!adapters.length) return;
  if (!(await features()).lora) {
    throw new Error("LoRA adapters need a llama.cpp build with --lora. Update llama.cpp or remove the adapters.");
  }
  const caps = readModelCapabilities(model);
  for (const adapter of adapters) {
    if (adapter.path.includes(",")) {
      throw new Error(`LoRA paths cannot contain commas: ${adapter.path}`);
    }
    const check = checkLoraAdapter(adapter.path, caps);
    if (check.fit === "invalid" || check.fit === "wrong-architecture") {
      throw new Error(`LoRA adapter ${path.basename(adapter.path)}: ${check.message}`);
    }
  }
}

interface LockFile {
  pid: number;
  port: number;
  host: string;
  modelPath: string;
  startedAt: string;
  binary: string;
  args: string[];
  launchMode?: string;
  /** Fingerprint of model + load settings (+ launch mode) applied at start. */
  configFingerprint?: string;
  /** Running settings for "what changed" / Discard, including live LoRA strengths. */
  loadSettings?: LlamaLoadSettings;
  /** Settings profile in use at start. */
  profile?: LaunchedProfile;
  serverFeatures?: LlamaServerFeatures;
  /** The server was started but has not answered yet; other windows show it as loading. */
  loading?: boolean;
}

/** Model + settings of the running server, as recorded in the lock at start. */
/** External terminal: no llama-server output by then means the window never ran it. */
const TERMINAL_NO_OUTPUT_MS = 8_000;

function fileSize(file: string): number {
  try {
    return fs.statSync(file).size;
  } catch {
    return 0;
  }
}

export interface LaunchedConfig {
  modelPath: string;
  loadSettings?: LlamaLoadSettings;
  profile?: LaunchedProfile;
  launchMode?: string;
  startedAt: string;
  cacheSettings?: ServerCacheSettings;
  serverFeatures?: LlamaServerFeatures;
}

function appliedCacheSettings(args?: readonly string[]): ServerCacheSettings | undefined {
  if (!Array.isArray(args)) return undefined;
  const read = (flag: string): string | undefined => {
    const index = args.indexOf(flag);
    return index < 0 ? undefined : args[index + 1];
  };
  const cacheTypeK = read("--cache-type-k") as ServerCacheSettings["cacheTypeK"] | undefined;
  const cacheTypeV = read("--cache-type-v") as ServerCacheSettings["cacheTypeV"] | undefined;
  if (!cacheTypeK || !cacheTypeV) return undefined;
  const share = Number(read("--moe-cache-cpu-share"));
  return { cacheTypeK, cacheTypeV, moeCacheCpuPercent: Number.isFinite(share) ? Math.round(share * 100) : 0 };
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Tail a log from the last byte offset. The start-wait loop used to
 * `readFileSync` the whole file (and run `ss`/`netstat`) on every tick.
 */
class IncrementalLog {
  private offset = 0;
  private remainder = "";

  constructor(private readonly logPath: string) {}

  async poll(): Promise<{ fatal?: string; sawLoading: boolean }> {
    let chunk = "";
    try {
      const fh = await fs.promises.open(this.logPath, "r");
      try {
        const st = await fh.stat();
        if (st.size < this.offset) {
          this.offset = 0;
          this.remainder = "";
        }
        const len = st.size - this.offset;
        if (len > 0) {
          const buf = Buffer.alloc(len);
          const { bytesRead } = await fh.read(buf, 0, len, this.offset);
          this.offset += bytesRead;
          chunk = buf.subarray(0, bytesRead).toString("utf8");
        }
      } finally {
        await fh.close();
      }
    } catch {
      return { sawLoading: false };
    }

    const text = this.remainder + chunk;
    const lines = text.split(/\r?\n/);
    this.remainder = lines.pop() ?? "";
    let sawLoading = false;
    let fatal: string | undefined;
    const consider = (line: string) => {
      if (/loading model/i.test(line)) {
        sawLoading = true;
      }
      if (FATAL_LOG_RE.test(line)) {
        fatal = line.trim();
      }
    };
    for (const line of lines) {
      consider(line);
    }
    if (this.remainder) {
      consider(this.remainder);
    }
    return { fatal, sawLoading };
  }
}

/**
 * Last `maxBytes` of a log, decoded from the first full line. A server left
 * running for days can write tens of MB; the failure summary only needs the end.
 */
/** Start time from a log's `# llama-aio-vs start <ISO time>` header, if the tail still has it. */
export function logStartedAt(logText: string): number | undefined {
  const m = /^# llama-aio-vs start (\S+)$/m.exec(logText);
  const t = m ? Date.parse(m[1]) : NaN;
  return Number.isFinite(t) ? t : undefined;
}

/** First bytes of the log, where the start header is. */
function readLogHead(logPath: string, maxBytes = 4096): string {
  let fd: number | undefined;
  try {
    fd = fs.openSync(logPath, "r");
    const buf = Buffer.alloc(maxBytes);
    return buf.subarray(0, fs.readSync(fd, buf, 0, maxBytes, 0)).toString("utf8");
  } catch {
    return "";
  } finally {
    if (fd !== undefined) fs.closeSync(fd);
  }
}

export function readLogTail(logPath: string, maxBytes = 256 * 1024): string {
  let fd: number | undefined;
  try {
    fd = fs.openSync(logPath, "r");
    const size = fs.fstatSync(fd).size;
    const start = Math.max(0, size - maxBytes);
    const buf = Buffer.alloc(size - start);
    const read = fs.readSync(fd, buf, 0, buf.length, start);
    const text = buf.subarray(0, read).toString("utf8");
    // Drop the partial first line when we started mid-file.
    return start > 0 ? text.slice(text.indexOf("\n") + 1) : text;
  } catch {
    return "";
  } finally {
    if (fd !== undefined) {
      fs.closeSync(fd);
    }
  }
}

/** Fatal / terminal failure lines from llama-server logs. */
const FATAL_LOG_RE =
  /error loading model|failed to load|ErrorDeviceLost|out of memory|insufficient memory|CUDA error|VK_ERROR|ggml_vulkan.*failed|llama_init_from_model.*failed|common_init_from_params.*failed|srv\s+load_model:\s+failed/i;

export type StartProgress = (message: string) => void;

/** How long a "nothing of ours on the port" / "adopt pid N" verdict is trusted. */
const ADOPTION_SCAN_TTL_MS = 10_000;

/** `ss` / `lsof` / `netstat` lookup of the PIDs listening on `port`. */
function* pidsOnPortSteps(port: number): ExecSteps<number[] | undefined> {
  if (process.platform === "win32") {
    const res = yield { command: "netstat", args: ["-ano", "-p", "tcp"], timeoutMs: 8000 };
    if (!res.ok) {
      console.warn(`Llama AIO: could not determine what is listening on port ${port}: netstat failed`);
      return undefined;
    }
    const pids = new Set<number>();
    for (const line of res.stdout.split(/\r?\n/)) {
      if (!/LISTENING/i.test(line)) {
        continue;
      }
      const parts = line.trim().split(/\s+/);
      // Proto  LocalAddress  ForeignAddress  State  PID
      if (parts.length < 5 || !parts[1].endsWith(`:${port}`)) {
        continue;
      }
      const pid = Number(parts[parts.length - 1]);
      if (Number.isFinite(pid) && pid > 0) {
        pids.add(pid);
      }
    }
    return [...pids];
  }
  if (process.platform === "darwin") {
    // macOS has no `ss`; lsof prints one PID per line with -t.
    const res = yield { command: "lsof", args: ["-nP", `-iTCP:${port}`, "-sTCP:LISTEN", "-t"], timeoutMs: 8000 };
    if (res.ok) {
      return uniquePids(res.stdout.split(/\s+/));
    }
    // `lsof -t` exits 1 with no output when nothing is listening — that is a
    // real "port is free", not a tooling failure.
    if (res.status === 1 && !res.stdout.trim()) {
      return [];
    }
    console.warn(`Llama AIO: could not determine what is listening on port ${port}: lsof failed`);
    return undefined;
  }
  const res = yield { command: "ss", args: ["-ltnp", `sport = :${port}`], timeoutMs: 8000 };
  if (!res.ok) {
    console.warn(`Llama AIO: could not determine what is listening on port ${port}: ss failed`);
    return undefined;
  }
  return uniquePids([...res.stdout.matchAll(/pid=(\d+)/g)].map((m) => m[1]));
}

/** Opaque handle from {@link ProcessManager.claimLaunch}; pass into start/reload. */
export type LaunchToken = { readonly id: number };
/**
 * Handle from {@link ProcessManager.reserveLaunch}: holds a start/reload's place
 * while it prepares (settings, llama.cpp updates, dialogs) before it claims a
 * {@link LaunchToken}. `cancelled` turns true when Stop runs in that time.
 */
export type LaunchReservation = { readonly id: number; readonly cancelled: boolean };

export const LAUNCH_IN_PROGRESS_MSG = "A server start/reload is already in progress.";

/** A start/reload was stopped by the user before the server became ready. */
export class LaunchCancelledError extends Error {
  constructor() {
    super("Server start cancelled.");
    this.name = "LaunchCancelledError";
  }
}

/** Why start/stop/reload refuse while connected to a remote server. */
export function remoteLifecycleMessage(action: string, label: string): string {
  return (
    `Llama AIO is connected to the remote server ${label}, so it cannot ${action} llama-server. ` +
    `Manage that server on its own machine, or switch the sidebar to “This machine”.`
  );
}

export class ProcessManager {
  /** In-flight start/reload — drives sidebar "Loading model…" until HTTP ready. */
  private boot:
    | {
        kind: "start" | "reload";
        message: string;
      }
    | undefined;

  /** Exclusive launch lock — prevents overlapping start/reload (and dual progress toasts). */
  private launchToken: LaunchToken | undefined;
  /** Set by {@link stop} while a launch is in flight; checked between start steps. */
  private launchCancelled = false;
  /** A start/reload still in its preflight, before {@link claimLaunch}. */
  private reservation: { id: number; kind: "start" | "reload"; cancelled: boolean } | undefined;
  /** Why the last launch failed. Kept until the next launch or Stop so status can say so. */
  private launchFailure: { modelPath: string; message: string } | undefined;
  private nextLaunchId = 1;
  /**
   * Child spawned by the launch in flight, recorded the moment spawn returns —
   * before any await and before the provisional lock exists — so a Stop that
   * lands in that window can still find and reap it.
   */
  private launchChildPid: number | undefined;

  /**
   * PIDs this ProcessManager spawned itself (launchers / servers). They are
   * trusted without a command-line check even when the OS hides it from us.
   */
  private readonly spawnedPids = new Set<number>();

  /**
   * Identity verdicts for lock-file PIDs, keyed by pid → lock.startedAt. A PID
   * cannot be reused while the process is alive, so a verdict stays valid
   * until the lock is rewritten for a new launch.
   */
  private readonly pidIdentity = new Map<number, { startedAt: string; ours: boolean }>();

  /** Last background port scan for a stale lock (see {@link scanForAdoption}). */
  private adoption: { startedAt: string; port: number; pid?: number; at: number } | undefined;
  private adoptionScan: Promise<void> | undefined;
  private loadedProbe: Promise<void> | undefined;

  /** Probe state of the remote server; only polls while the store is in remote mode. */
  readonly remote: RemoteServerMonitor;

  /**
   * Host-specific reason an external terminal cannot be shown (e.g. a
   * browser-hosted editor), checked before the core OS/display detection.
   */
  externalTerminalBlocked: () => string | undefined = () => undefined;

  /** Why the configured external terminal is replaced by background, if it is. */
  launchModeFallbackReason(): string | undefined {
    if (resolveLaunchMode(this.store.getConfig().get<string>("launchMode")) !== "externalTerminal") {
      return undefined;
    }
    return this.externalTerminalBlocked() || externalTerminalUnavailableReason();
  }

  /** Launch mode start will use: the setting, unless no terminal can be shown here. */
  effectiveLaunchMode(): LaunchMode {
    const configured = resolveLaunchMode(this.store.getConfig().get<string>("launchMode"));
    return configured === "externalTerminal" && this.launchModeFallbackReason() ? "background" : configured;
  }

  /**
   * Runs while no server is up, right before one starts: the moment to swap in
   * a new version of a model file, which Windows refuses while it is mapped.
   * Must not throw for a swap that has to wait.
   */
  beforeLaunch?: () => Promise<void>;

  constructor(private readonly store: SettingsStore) {
    this.remote = new RemoteServerMonitor(() => (this.store.isRemote() ? this.store.getEndpoint() : undefined));
  }

  /**
   * Model id to send to a remote server: what its monitor last saw, else the
   * id last recorded for this endpoint. Undefined in local mode, where
   * llama-server accepts any id.
   */
  remoteModelId(): string | undefined {
    if (!this.store.isRemote()) {
      return undefined;
    }
    return this.remote.current()?.modelId || this.store.getServerPreferences().lastRemoteModelId || undefined;
  }

  /**
   * Probe the remote server (no-op in local mode) and remember the model id it
   * serves, for frontends that have no other poller of {@link remote}.
   */
  async refreshRemote(force = false): Promise<void> {
    if (!this.store.isRemote()) {
      return;
    }
    const info = await this.remote.refresh(force).catch(() => undefined);
    if (info?.modelId) {
      // Scoped to the endpoint that answered: the configuration may have moved
      // to another remote while this probe was in flight.
      await this.store.setLastRemoteModelId(info.modelId, info.url).catch(() => undefined);
    }
  }

  /** Lifecycle calls refuse in remote mode: the server belongs to another machine. */
  private assertLocal(action: string): void {
    if (this.store.isRemote()) {
      throw new Error(remoteLifecycleMessage(action, this.store.getServerTarget().label));
    }
  }

  /**
   * True when `lock.pid` is (still) a llama-server — or a launcher we spawned —
   * rather than an unrelated process that inherited the number after a crash.
   * Result is cached per pid/launch so status polling stays cheap.
   */
  private lockPidIsOurs(lock: LockFile): boolean {
    if (!isPidAlive(lock.pid)) {
      this.spawnedPids.delete(lock.pid);
      return false;
    }
    if (this.spawnedPids.has(lock.pid)) {
      return true;
    }
    const cached = this.pidIdentity.get(lock.pid);
    if (cached && cached.startedAt === lock.startedAt) {
      return cached.ours;
    }
    const ours = isLlamaServerProcess(lock.pid);
    this.pidIdentity.set(lock.pid, { startedAt: lock.startedAt, ours });
    return ours;
  }

  private rememberSpawned(pid: number | undefined): void {
    if (pid && pid > 0) {
      this.spawnedPids.add(pid);
    }
  }

  /**
   * Claim exclusive start/reload before any awaits (confirm dialogs, withProgress).
   * Returns undefined if another launch is already in flight.
   */
  claimLaunch(kind: "start" | "reload", message?: string, reservation?: LaunchReservation): LaunchToken | undefined {
    if (this.launchToken) {
      return undefined;
    }
    if (this.reservation !== reservation) {
      // Another launch is preparing, or this reservation was already released.
      return undefined;
    }
    if (reservation) {
      this.reservation = undefined;
      if (reservation.cancelled) {
        return undefined;
      }
    }
    const token: LaunchToken = { id: this.nextLaunchId++ };
    this.launchToken = token;
    this.launchCancelled = false;
    this.launchFailure = undefined;
    this.beginBoot(
      kind,
      message || (kind === "reload" ? "Reloading llama-server…" : "Starting llama-server…")
    );
    return token;
  }

  /**
   * Reserve a start/reload before its first await. Returns undefined while
   * another launch is claimed or preparing. Pass the reservation to
   * {@link claimLaunch}, or {@link releaseReservation} when giving up.
   */
  reserveLaunch(kind: "start" | "reload" = "start"): LaunchReservation | undefined {
    if (this.launchToken || this.reservation) {
      return undefined;
    }
    this.launchFailure = undefined;
    this.reservation = { id: this.nextLaunchId++, kind, cancelled: false };
    return this.reservation;
  }

  releaseReservation(reservation: LaunchReservation | undefined): void {
    if (reservation && this.reservation === reservation) {
      this.reservation = undefined;
    }
  }

  /**
   * True while a start or reload holds the launch claim or is preparing one.
   * `except` ignores the caller's own reservation.
   */
  isLaunchClaimed(except?: LaunchReservation): boolean {
    return this.launchToken !== undefined || (this.reservation !== undefined && this.reservation !== except);
  }

  /** Release a claim when canceling before start/reload, or after they finish. */
  releaseLaunch(token: LaunchToken | undefined): void {
    if (!token || this.launchToken !== token) {
      return;
    }
    this.launchToken = undefined;
    this.endBoot();
  }

  private beginBoot(kind: "start" | "reload", message: string): void {
    this.boot = { kind, message };
  }

  private updateBootMessage(message: string): void {
    if (this.boot) {
      this.boot = { ...this.boot, message };
    }
  }

  private endBoot(): void {
    this.boot = undefined;
  }

  /** Message of the launch in flight, from its reservation on; undefined when there is none. */
  private launchMessage(): string | undefined {
    if (this.boot) return this.boot.message;
    if (!this.reservation) return undefined;
    if (this.reservation.cancelled) return "Stopping before the launch…";
    return this.reservation.kind === "reload" ? "Preparing to reload…" : "Preparing to start…";
  }

  private noteLaunchFailure(modelPath: string | undefined, error: unknown): void {
    // Cancelled by the user, or left to another window: not a failed start.
    if (error instanceof LaunchCancelledError || error instanceof LaunchLockHeldError) return;
    // Refused before the running server was touched: that server is still up.
    const lock = this.readLock();
    if (lock && this.lockPidIsOurs(lock)) return;
    const text = error instanceof Error ? error.message : String(error);
    this.launchFailure = {
      modelPath: (modelPath || this.store.getState().selectedModelPath || "").trim(),
      message: text.split("\n").map((line) => line.trim()).find(Boolean) || "Unknown error",
    };
  }

  /**
   * Ensure this call owns the launch lock. If `token` was claimed by the UI, verifies it;
   * otherwise claims a new one. Throws if another launch owns the lock.
   */
  private takeLaunch(kind: "start" | "reload", token?: LaunchToken): LaunchToken {
    if (token) {
      if (this.launchToken !== token) {
        throw new Error(LAUNCH_IN_PROGRESS_MSG);
      }
      this.beginBoot(
        kind,
        kind === "reload" ? "Reloading llama-server…" : "Starting llama-server…"
      );
      return token;
    }
    const claimed = this.claimLaunch(kind);
    if (!claimed) {
      throw new Error(LAUNCH_IN_PROGRESS_MSG);
    }
    return claimed;
  }

  getStatus(): ServerStatus {
    const target = this.store.getServerTarget();
    if (target.mode === "remote") {
      return this.remoteStatus(target.baseUrl, target.label);
    }
    const host = this.store.getHost();
    const port = this.store.getPort();
    const endpoint = target.baseUrl;
    const lock = this.readLock();
    // Covers the preflight too, or a Start waiting on a check would read as
    // stopped and hide the Stop button that cancels it. During the preflight of
    // a reload the old server still runs, so `running` depends on `boot` only.
    // A server another window is loading (or whose window was closed meanwhile)
    // is starting too: its lock exists before it can answer.
    const loading = !this.boot && !!lock?.loading;
    if (loading) void this.confirmLoaded(lock);
    const launching = this.launchMessage() ?? (loading && this.loadingLockAlive(lock) ? "Loading model…" : undefined);
    const ready = !this.boot && !loading;
    const bootFields = launching
      ? { starting: true as const, startMessage: launching }
      : { starting: false as const, startMessage: undefined };

    if (lock && this.lockPidIsOurs(lock)) {
      return {
        running: ready, // still booting = not yet "ready" for UI purposes
        pid: lock.pid,
        port: lock.port,
        host: lock.host,
        modelPath: lock.modelPath,
        endpoint: localEndpoint(lock.host, lock.port),
        ownedByThisExtension: true,
        message: ready ? `Running (pid ${lock.pid})` : launching || "Loading model…",
        // Don't show dirty while a reload/start is applying the new fingerprint.
        configDirty: ready && this.isConfigDirty(lock),
        ...bootFields,
      };
    }

    // Recover after external-terminal launchers exit (common on Windows `start` /
    // Windows Terminal) while llama-server still owns the port.
    if (lock) {
      // Only adopt a port occupant that is actually a llama-server; otherwise
      // an unrelated listener would be reported as our running server. The
      // scan runs in the background; until it lands the server reads as stopped.
      const scan = this.freshAdoption(lock);
      if (scan?.pid) {
        const pid = scan.pid;
        this.writeLock({ ...lock, pid });
        // The scan already checked this pid's command line.
        this.pidIdentity.set(pid, { startedAt: lock.startedAt, ours: true });
        return {
          running: ready,
          pid,
          port: lock.port,
          host: lock.host,
          modelPath: lock.modelPath,
          endpoint: localEndpoint(lock.host, lock.port),
          ownedByThisExtension: true,
          message: ready ? `Running (pid ${pid})` : launching || "Loading model…",
          configDirty: ready && this.isConfigDirty(lock),
          ...bootFields,
        };
      }
      if (!scan) {
        void this.scanForAdoption(lock);
      } else if (!this.boot && !activeLaunchLock()) {
        // Dead (or reused) pid and nothing of ours on the port: the lock is
        // stale. Drop it so status polling stops scanning the port — unless a
        // launch is still in flight here or in another window, whose
        // provisional lock this may be.
        this.clearLock();
      }
    }

    return {
      running: false,
      port,
      host,
      endpoint,
      ownedByThisExtension: false,
      message: launching || "Not running",
      configDirty: false,
      ...(!launching && this.launchFailure?.modelPath === (this.store.getState().selectedModelPath || "").trim()
        ? { failure: this.launchFailure.message }
        : {}),
      ...bootFields,
    };
  }

  private remoteStatus(endpoint: string, label: string): ServerStatus {
    const info = this.remote.current();
    let host = "";
    let port = 0;
    try {
      const u = new URL(endpoint);
      host = u.hostname;
      port = Number(u.port) || (u.protocol === "https:" ? 443 : 80);
    } catch {
      // keep empty
    }
    return {
      mode: "remote",
      running: remoteStateUsable(info?.state),
      port,
      host,
      endpoint,
      modelPath: info?.modelPath,
      ownedByThisExtension: false,
      message: `${remoteStateLabel(info?.state)} · ${label}`,
      configDirty: false,
      starting: false,
      startMessage: undefined,
      remote: info,
    };
  }

  /** Current model + load + launch fingerprint (CPU-normalized like start). */
  private currentConfigFingerprint(modelPath?: string, features?: LlamaServerFeatures): string {
    const state = this.store.getState();
    const model = (modelPath ?? state.selectedModelPath ?? "").trim();
    let loadSettings = state.loadSettings;
    if (this.isCpuBackend()) {
      loadSettings = normalizeLoadSettingsForCpuBackend(loadSettings);
    }
    const launchMode = this.effectiveLaunchMode();
    return serverConfigFingerprint(model, loadSettings, launchMode, features ? { features, caps: state.modelCapabilities } : undefined);
  }

  /**
   * Once per config: re-point the saved main GPU / tensor split from the
   * pre-fix GPU order, and the running server's recorded launch settings with
   * it, so a server already on those cards does not read as "changes not applied".
   */
  async migrateLegacyGpuOrder(gpus: GpuMemoryInfo[]): Promise<boolean> {
    if (!(await this.store.migrateLegacyGpuOrder(gpus))) {
      return false;
    }
    const lock = this.readLock();
    const remapped = lock?.loadSettings ? remapLegacyGpuOrder(lock.loadSettings, gpus) : undefined;
    if (lock?.loadSettings && remapped && this.lockPidIsOurs(lock)) {
      const loadSettings = { ...lock.loadSettings, ...remapped };
      const applied = lock.serverFeatures ? appliedCacheSettings(lock.args) : undefined;
      this.writeLock({
        ...lock,
        loadSettings,
        configFingerprint: lock.configFingerprint
          ? serverConfigFingerprint(lock.modelPath, { ...loadSettings, ...applied }, lock.launchMode)
          : undefined,
      });
    }
    return true;
  }

  /** What the running server was launched with, or undefined when none of ours is up. */
  getLaunchedConfig(): LaunchedConfig | undefined {
    const lock = this.readLock();
    if (!lock || !this.lockPidIsOurs(lock)) {
      return undefined;
    }
    return {
      modelPath: lock.modelPath,
      loadSettings: lock.loadSettings,
      profile: lock.profile,
      launchMode: lock.launchMode,
      startedAt: lock.startedAt,
      cacheSettings: appliedCacheSettings(lock.args),
      serverFeatures: lock.serverFeatures,
    };
  }

  /**
   * Send the sidebar's adapter strengths to the running server. Adapters load
   * at scale 1, so this runs after every start and whenever a strength or
   * on/off switch changes. It covers every adapter the server has loaded, also
   * while added or removed files wait for a reload. Throws when the server
   * does not take the strengths: the caller must not report them as applied.
   */
  applyLoraScales(initialize = false): Promise<void> {
    const update = this.loraUpdate.then(() => this.applyCurrentLoraScales(initialize));
    this.loraUpdate = update.catch(() => undefined);
    return update;
  }

  private loraUpdate = Promise.resolve();

  private async applyCurrentLoraScales(initialize: boolean): Promise<void> {
    if (this.store.isRemote()) return;
    const launched = this.getLaunchedConfig();
    const loaded = launched?.loadSettings?.loraAdapters || [];
    if (!launched || !loaded.length) return;
    const state = this.store.getState();
    const modelMatches = sameModelFile(state.selectedModelPath, launched.modelPath);
    if (!modelMatches && !initialize) return;
    const wanted = modelMatches ? state.loadSettings.loraAdapters : loaded;
    const url = joinServerUrl(this.store.getEndpoint(), "/lora-adapters");
    const server = await serverJson<Array<{ id: number; path?: string; scale?: number }>>(url, { timeoutMs: 5000 });
    const current = this.getLaunchedConfig();
    if (!current || current.startedAt !== launched.startedAt ||
        this.store.isRemote() || joinServerUrl(this.store.getEndpoint(), "/lora-adapters") !== url) return;
    const body = planLoraScales(loaded.map(a => a.path), wanted, server);
    await serverJson<unknown>(url, { method: "POST", body, timeoutMs: 5000 });

    // Keep the loaded file list, but remember the live strengths so Discard
    // can restore pending removals without reverting an already-applied edit.
    const lock = this.readLock();
    if (lock?.loadSettings && lock.startedAt === launched.startedAt &&
        lock.modelPath === launched.modelPath && this.lockPidIsOurs(lock)) {
      const loraAdapters = loaded.map(a => wanted.find(w => sameModelFile(w.path, a.path)) ?? a);
      this.writeLock({ ...lock, loadSettings: { ...lock.loadSettings, loraAdapters } });
    }
  }

  /**
   * Part of a successful start: a server that keeps disabled or scaled-down
   * adapters at full strength must not be reported as ready. Retries briefly,
   * then stops the server and fails the start.
   */
  private async applyLoraScalesOrStop(): Promise<void> {
    let last: unknown;
    for (let attempt = 0; attempt < 3; attempt++) {
      if (attempt) await sleep(500);
      try {
        await this.applyLoraScales(true);
        return;
      } catch (e) {
        last = e;
      }
    }
    await this.stopServer(true).catch(() => undefined);
    throw new Error(
      "llama-server started, but did not accept the LoRA adapter strengths, so it was stopped: " +
      `${last instanceof Error ? last.message : String(last)} Start again, or remove the adapters.`
    );
  }

  private isConfigDirty(lock: LockFile): boolean {
    return !this.lockMatchesDesired(lock);
  }

  /** True when the lock describes the server we would start now. */
  private lockMatchesDesired(lock: LockFile, modelPath?: string): boolean {
    if (lock.configFingerprint) {
      const features = this.lastProbedServerFeatures ?? lock.serverFeatures;
      const desired = this.currentConfigFingerprint(modelPath, features);
      if (lock.serverFeatures || !features) return lock.configFingerprint === desired;
      // Older locks fingerprinted the saved cache choices. Their args record
      // what actually launched. Keep other fingerprint values, e.g. PLE stamps.
      const applied = appliedCacheSettings(lock.args);
      if (!applied) return lock.configFingerprint === desired;
      try {
        return JSON.stringify({ ...JSON.parse(lock.configFingerprint), ...applied,
          moeCacheCpuPercent: applied.moeCacheCpuPercent || undefined }) === desired;
      } catch {
        return false;
      }
    }
    const selected = (modelPath ?? this.store.getState().selectedModelPath ?? "").trim();
    return sameModelFile(lock.modelPath, selected);
  }

  private canReuseRunningServer(
    modelPath: string,
    live: { nCtx: number; slots: number; modelPath?: string } | undefined
  ): boolean {
    const lock = this.readLock();
    if (lock?.configFingerprint) {
      return this.lockMatchesDesired(lock, modelPath);
    }
    // Pre-fingerprint lock or foreign occupant: slot size + model file only.
    if (!live) {
      return false;
    }
    const state = this.store.getState();
    const desiredSlot = this.store.getSlotContextSize(state.loadSettings);
    const modelMatches = !live.modelPath || sameModelFile(live.modelPath, modelPath);
    return (
      live.nCtx >= desiredSlot * 0.9 &&
      live.slots <= state.loadSettings.maxConcurrentPredictions &&
      modelMatches
    );
  }

  /**
   * True when the server answers and can take a chat request. Remote servers
   * without `/health` (some OpenAI-compatible servers) count when `/v1/models` answers.
   */
  async isHttpReady(endpoint?: string): Promise<boolean> {
    const remote = !endpoint && this.store.isRemote();
    const base = endpoint || this.store.getEndpoint();
    try {
      const health = await probeHealth(base, { timeoutMs: remote ? REMOTE_HEALTH_TIMEOUT_MS : 1500 });
      if (remote && health.status === 404) {
        const res = await serverRequest(joinServerUrl(base, "/v1/models"), { timeoutMs: REMOTE_HEALTH_TIMEOUT_MS });
        res.resume();
        return (res.statusCode || 500) < 400;
      }
      return remote ? health.status >= 200 && health.status < 300 : health.status < 500;
    } catch {
      return false;
    }
  }

  /** How the current backend setting should launch llama-server. */
  resolveLaunch(): LaunchPlan {
    const installer = new LlamaInstaller(this.store);
    const backend = installer.resolveActiveUiBackend();
    const usePath = backend === "path";
    const installed = usePath ? undefined : getLlamaServerBinary(installer.getActiveInstallDir());
    const env =
      installed && fs.existsSync(installed) ? envForInstalledBinary(installed, backend) : undefined;
    return resolveLaunchPlan({
      installedBinary: installed,
      usePath,
      env,
      runtime: backend === "sycl" ? "sycl" : backend === "rocm" ? "rocm" : undefined,
    });
  }

  private lastProbedServerFeatures?: LlamaServerFeatures;

  async getServerFeatures(): Promise<LlamaServerFeatures> {
    if (this.store.isRemote() || activeInstallLock()) return { ...NO_SERVER_FEATURES };
    try {
      const features = await probeLlamaServerFeatures(this.resolveLaunch());
      if (features.probed) this.lastProbedServerFeatures = features;
      return features;
    } catch { return { ...NO_SERVER_FEATURES }; }
  }

  getServerFeaturesSync(): LlamaServerFeatures {
    if (this.store.isRemote() || activeInstallLock()) return { ...NO_SERVER_FEATURES };
    try {
      const features = probeLlamaServerFeaturesSync(this.resolveLaunch());
      if (features.probed) this.lastProbedServerFeatures = features;
      return features;
    } catch { return { ...NO_SERVER_FEATURES }; }
  }

  /**
   * Command line the next start would run, for the sidebar “Copy command” button.
   * Does not launch anything and does not write the log.
   */
  describeCommandLine(): string {
    const launch = this.resolveLaunch();
    const state = this.store.getState();
    const model = (state.selectedModelPath || "").trim();
    if (!model) {
      throw new Error("No model selected. Choose a GGUF before copying the command line.");
    }
    if (isDflashDraftFile(model)) throw new Error(DFLASH_NEEDS_MODEL);
    let loadSettings = state.loadSettings;
    const caps = state.loadSettings.plePath
      ? readEffectiveModelCapabilities(model, state.loadSettings.plePath) : state.modelCapabilities;
    if (caps) {
      loadSettings = clampLoadSettingsToModel(loadSettings, caps);
    }
    if (this.isCpuBackend()) {
      loadSettings = normalizeLoadSettingsForCpuBackend(loadSettings);
    }
    const gpus = this.isCpuBackend() ? [] : detectGpus(false, launch.binary);
    const features = probeLlamaServerFeaturesSync(launch);
    const args = buildServerArgs(model, this.store.getHost(), this.store.getPort(), loadSettings, {
      gpus,
      requestSampling: state.requestSettings,
      caps,
      features,
    });
    return formatCommandDisplay([launch.command, ...launch.prefixArgs, ...args]);
  }

  /**
   * Log tail written by a launch that began at or after `sinceMs`, else "".
   * Each spawn rewrites the log with a `# llama-aio-vs start <ISO time>`
   * header; a launch that fails before spawning (missing model, invalid
   * settings) must not be diagnosed from the previous server's log.
   */
  readLaunchLogLines(sinceMs: number, maxLines = 80): string {
    const logPath = getLogPath();
    const startedAt = logStartedAt(readLogHead(logPath));
    if (startedAt === undefined || startedAt < sinceMs) return "";
    return readLogTail(logPath).split(/\r?\n/).filter((line) => line.length > 0).slice(-maxLines).join("\n");
  }

  /** Raw tail of the server log (unfiltered), for the Output channel after a failed start. */
  readRecentLogLines(maxLines = 20): string {
    const lines = readLogTail(getLogPath())
      .split(/\r?\n/)
      .filter((line) => line.length > 0);
    return lines.slice(-maxLines).join("\n");
  }

  resolveBinary(): string {
    try {
      return this.resolveLaunch().binary;
    } catch {
      const installer = new LlamaInstaller(this.store);
      if (installer.resolveActiveUiBackend() === "path") {
        return findLlamaServerOnPath() || "llama-server";
      }
      return getLlamaServerBinary(installer.getActiveInstallDir());
    }
  }

  private serverProcessAlive(): boolean {
    const lock = this.readLock();
    return !!lock && this.lockPidIsOurs(lock);
  }

  /** True when the active install / setting is a CPU-only binary (no GPU). */
  isCpuBackend(): boolean {
    return new LlamaInstaller(this.store).resolveActiveUiBackend() === "cpu";
  }

  async start(
    modelPath?: string,
    onProgress?: StartProgress,
    token?: LaunchToken
  ): Promise<ServerStatus> {
    this.assertLocal("start");
    const owned = this.takeLaunch("start", token);
    const report = (msg: string) => {
      this.updateBootMessage(msg);
      onProgress?.(msg);
    };
    let fileLock: LaunchLockHandle | undefined;
    try {
      fileLock = acquireLaunchLock("start");
      if (this.beforeLaunch && !this.serverProcessAlive() && !(await this.isHttpReady())) await this.beforeLaunch();
      const status = await this.startInner(modelPath, report);
      await this.applyLoraScalesOrStop();
      // Stop during the LoRA step has already stopped the server via its lock.
      this.throwIfCancelled();
      return status;
    } catch (e) {
      if (this.launchChildPid) {
        await this.reapLaunchChild();
      }
      this.noteLaunchFailure(modelPath, e);
      throw e;
    } finally {
      this.launchChildPid = undefined;
      fileLock?.release();
      this.releaseLaunch(owned);
    }
  }

  private async startInner(modelPath: string | undefined, report: StartProgress): Promise<ServerStatus> {
    const installing = activeInstallLock();
    if (installing) {
      throw new Error(
        "llama.cpp is being updated" +
          (installing.pid && installing.pid !== process.pid
            ? ` in another Llama AIO window (pid ${installing.pid})`
            : "") +
          ". Wait for that install to finish, then start the server."
      );
    }

    const state = this.store.getState();
    const model = (modelPath || state.selectedModelPath || "").trim();
    if (!model) {
      throw new Error("No model selected. Browse or select a local GGUF first.");
    }
    if (!fs.existsSync(model)) {
      throw new Error(`Model file not found: ${model}`);
    }
    // Older versions let one be selected as the model.
    if (isDflashDraftFile(model)) throw new Error(DFLASH_NEEDS_MODEL);
    const attachedCaps = await validatePleSelection(model, state, () => this.getServerFeatures());
    await validateLoraSelection(model, state, () => this.getServerFeatures());
    const templateProblem = chatTemplateFileProblem(state.loadSettings);
    if (templateProblem) {
      throw new Error(templateProblem);
    }

    // Reuse only when the live process matches the fingerprint we would start
    // with. Slot-ctx heuristics miss KV type, ngl, and speculative flags.
    if (await this.isHttpReady()) {
      const live = await this.fetchLiveSlotContext();
      if (this.canReuseRunningServer(model, live)) {
        const existing = this.getStatus();
        return {
          ...existing,
          running: true,
          starting: false,
          startMessage: undefined,
          modelPath: model,
          message: live
            ? `Reusing server on port ${this.store.getPort()} (${live.nCtx} ctx/slot, ${live.slots} slot(s))`
            : `Reusing server on port ${this.store.getPort()}`,
        };
      }
      report("Stopping previous server…");
      await this.stopServer(true);
      await sleep(400);
    }

    const lock = this.readLock();
    if (lock && this.lockPidIsOurs(lock)) {
      if (lock.configFingerprint && !this.lockMatchesDesired(lock, model)) {
        report("Stopping previous server…");
        await this.stopServer(true);
      } else {
        // Process alive but HTTP not ready yet — wait briefly, then re-check.
        report("Waiting for existing server…");
        let becameReady = false;
        for (let i = 0; i < 20; i++) {
          await sleep(250);
          if (await this.isHttpReady(localEndpoint(lock.host, lock.port))) {
            becameReady = true;
            break;
          }
        }
        if (becameReady) {
          const live = await this.fetchLiveSlotContext();
          if (this.canReuseRunningServer(model, live)) {
            return this.getStatus();
          }
        }
        report("Stopping previous server…");
        await this.stopServer(true);
      }
    } else if (lock) {
      this.clearLock();
    }

    this.throwIfCancelled();
    const launch = this.resolveLaunch();
    const binary = launch.binary;

    const host = this.store.getHost();
    const port = this.store.getPort();

    // Fail fast instead of waiting out the readiness timeout when something
    // that is not ours already holds the port.
    const blockers: number[] = [];
    for (const pid of (await this.queryPidsOnPort(port)) ?? []) {
      if (!(await isLlamaServerProcessAsync(pid))) {
        blockers.push(pid);
      }
    }
    if (blockers.length) {
      throw new Error(
        `Port ${port} is already in use by another process (pid ${blockers.join(", ")}). ` +
          `Close it, or change the port in ~/.llama-aio-vs/config.json.`
      );
    }

    let loadSettings = state.loadSettings;
    const profile = model === state.selectedModelPath ? this.store.getActiveProfile() : undefined;
    let caps = attachedCaps || state.modelCapabilities;
    try {
      caps = attachedCaps || (state.modelCapabilities?.path === model ? state.modelCapabilities : readModelCapabilities(model));
      loadSettings = clampLoadSettingsToModel(loadSettings, caps);
      if (!state.modelCapabilities || state.modelCapabilities.path !== model) {
        await this.store.setState({
          modelCapabilities: attachedCaps ? readModelCapabilities(model) : caps,
          modelMaxContext: caps.maxContextLength,
          loadSettings,
        });
      }
    } catch {
      // If metadata cannot be read, proceed with stored settings.
    }
    if (this.isCpuBackend()) {
      // CPU builds ignore -ngl / --n-cpu-moe; keep args honest so logs/estimate match reality.
      loadSettings = normalizeLoadSettingsForCpuBackend(loadSettings);
    }
    const gpus = this.isCpuBackend() ? [] : await detectGpusAsync(false, binary);
    if (await this.migrateLegacyGpuOrder(gpus)) {
      const migrated = this.store.getState().loadSettings;
      loadSettings = { ...loadSettings, mainGpu: migrated.mainGpu, tensorSplit: migrated.tensorSplit };
    }
    const features = await probeLlamaServerFeatures(launch);
    this.lastProbedServerFeatures = features;
    const args = buildServerArgs(model, host, port, loadSettings, {
      gpus,
      // Ship request sampling defaults as CLI flags so raw clients pointing at
      // the endpoint inherit them too (our frontends send per-request values).
      requestSampling: state.requestSettings,
      caps,
      features,
    });
    const launchMode = this.effectiveLaunchMode();
    const configFingerprint = serverConfigFingerprint(model, loadSettings, launchMode, { features, caps });

    // Last exit before anything is spawned: Stop may have landed during the awaits above.
    this.throwIfCancelled();
    ensureDirs(getLockDir(), path.dirname(getLogPath()));
    // Fresh log per start so failures are easy to read.
    const logPath = getLogPath();
    const spawnArgv = [...launch.prefixArgs, ...args];
    fs.writeFileSync(
      logPath,
      `# llama-aio-vs start ${new Date().toISOString()}\n` +
        `# mode=${launchMode} method=${launch.method}\n` +
        `# ${launch.command} ${spawnArgv.join(" ")}\n` +
        (launch.note ? `# note: ${launch.note}\n` : "") +
        performanceFeatureNotes(loadSettings, features, caps).map((note) => `# note: ${note}\n`).join(""),
      "utf8"
    );

    // The key travels in the environment, not argv: no `cmd.exe`, no lock file
    // or log line, and it still works for every llama.cpp build with --api-key.
    // Loopback is not an auth boundary, so every launch gets one.
    const childEnv = { ...launch.env, LLAMA_API_KEY: ensureLocalApiKey() };

    report(
      launch.method === "steam-run"
        ? `Starting llama-server via steam-run (${path.basename(model)})…`
        : launch.method === "path"
          ? `Starting llama-server from PATH (${path.basename(model)})…`
          : `Starting llama-server (${path.basename(model)})…`
    );
    let launcherPid: number | undefined;
    let launched: ReturnType<typeof captureChildError> | undefined;
    if (launchMode === "externalTerminal") {
      const child = spawnInExternalTerminal({
        binary,
        args,
        env: childEnv,
        logPath,
        command: launch.method === "direct" ? undefined : launch.command,
        prefixArgs: launch.method === "direct" ? undefined : launch.prefixArgs,
      });
      launched = child;
      this.launchChildPid = child.pid;
      await sleep(0);
      launcherPid = child.pid;
      const failed = childSpawnError(child);
      if (failed || !launcherPid) {
        throw new Error(
          failed
            ? `Failed to open external terminal for llama-server: ${failed.message}`
            : "Failed to open external terminal for llama-server."
        );
      }
      this.rememberSpawned(launcherPid);
    } else {
      const logFd = fs.openSync(logPath, "a");
      const child = captureChildError(
        spawn(launch.command, spawnArgv, {
          detached: true,
          stdio: ["ignore", logFd, logFd],
          windowsHide: true,
          cwd: path.dirname(binary),
          env: childEnv,
        })
      );
      launched = child;
      this.launchChildPid = child.pid;
      fs.closeSync(logFd);
      await sleep(0);
      launcherPid = child.pid;
      const failed = childSpawnError(child);
      if (failed || !launcherPid) {
        throw new Error(
          failed
            ? `Failed to spawn llama-server: ${failed.message}`
            : "Failed to spawn llama-server (no pid)."
        );
      }
      this.rememberSpawned(launcherPid);
      child.unref();
    }

    // Provisional lock (launcher pid). Updated to llama-server pid once the port is up.
    this.writeLock({
      pid: launcherPid,
      port,
      host,
      modelPath: model,
      startedAt: new Date().toISOString(),
      binary,
      args,
      launchMode,
      configFingerprint,
      loadSettings,
      profile,
      serverFeatures: features,
      loading: true,
    });

    // Wait for HTTP readiness. Log is tailed from the last offset; port scans
    // (`ss` / `netstat`) stay out of this loop — one lookup once /health answers.
    const maxWaitMs = 180_000; // large MoE models can take a while to mmap/load
    const startedAt = Date.now();
    let sawLoading = false;
    let lastProgressAt = 0;
    const logTail = new IncrementalLog(logPath);
    const headerBytes = fileSize(logPath);

    while (Date.now() - startedAt < maxWaitMs) {
      // Stop pressed while waiting: stop() already killed the process.
      this.throwIfCancelled();
      const failed = childSpawnError(launched);
      if (failed) {
        this.throwIfCancelled();
        await this.stopServer(true).catch(() => undefined);
        throw new Error(
          this.formatStartFailure(`Failed to spawn llama-server (${failed.message}).`)
        );
      }

      const log = await logTail.poll();
      if (log.sawLoading) {
        sawLoading = true;
      }
      if (log.fatal) {
        this.throwIfCancelled();
        await this.stopServer(true).catch(() => undefined);
        throw new Error(this.formatStartFailure("llama-server failed while loading.", log.fatal));
      }

      if (await this.isHttpReady()) {
        const serverPids = await this.findPidsOnPort(port);
        // Stop may have finished during the port lookup: never publish a
        // ready lock (or report running) for a server it already killed.
        this.throwIfCancelled();
        const pid = serverPids[0] || launcherPid;
        const finalLock: LockFile = {
          pid,
          port,
          host,
          modelPath: model,
          startedAt: new Date().toISOString(),
          binary,
          args,
          launchMode,
          configFingerprint,
          loadSettings,
          profile,
          serverFeatures: features,
        };
        this.writeLock(finalLock);
        // Ready: the lock owns the server from here on, not the launch.
        this.launchChildPid = undefined;
        // We just watched this pid answer on our port — no need to re-inspect it.
        this.pidIdentity.set(pid, { startedAt: finalLock.startedAt, ours: true });
        return {
          running: true,
          pid,
          port,
          host,
          modelPath: model,
          endpoint: localEndpoint(host, port),
          ownedByThisExtension: true,
          configDirty: false,
          message:
            launchMode === "externalTerminal"
              ? `Started in external terminal (pid ${pid}). Close that window to stop the server.`
              : `Started in background (pid ${pid})`,
        };
      }

      // External terminal that never ran llama-server: its output is tee'd to
      // the log, so a log that is still only our header after a few seconds
      // means no window opened. A slow model load still prints immediately.
      if (
        launchMode === "externalTerminal" &&
        Date.now() - startedAt > TERMINAL_NO_OUTPUT_MS &&
        fileSize(logPath) <= headerBytes
      ) {
        this.throwIfCancelled();
        await this.stopServer(true).catch(() => undefined);
        throw new TerminalLaunchError(
          `The external terminal did not start llama-server within ${Math.round(TERMINAL_NO_OUTPUT_MS / 1000)}s ` +
            "(no window opened, or it closed). Background mode runs llama-server without a terminal; logs stay available under ⋯ → Open log."
        );
      }

      if (launchMode === "background" && launcherPid && !isPidAlive(launcherPid)) {
        this.throwIfCancelled();
        await this.stopServer(true).catch(() => undefined);
        throw new Error(this.formatStartFailure("llama-server exited early."));
      }

      const elapsedSec = Math.floor((Date.now() - startedAt) / 1000);
      if (Date.now() - lastProgressAt > 2500) {
        lastProgressAt = Date.now();
        report(
          sawLoading
            ? `Loading model into memory… ${elapsedSec}s`
            : `Waiting for llama-server… ${elapsedSec}s`
        );
      }

      await sleep(400);
    }

    await this.stopServer(true).catch(() => undefined);
    throw new Error(
      this.formatStartFailure(
        `llama-server did not become ready within ${Math.round(maxWaitMs / 1000)}s.`
      )
    );
  }

  private formatStartFailure(prefix: string, fatalLine?: string): string {
    const logPath = getLogPath();
    const snippet = this.readLogSnippet(logPath, 20);
    const blob = `${fatalLine || ""}\n${snippet}`;
    let hint = "";
    if (/ErrorDeviceLost|VK_ERROR_DEVICE_LOST|vk::Queue::submit/i.test(blob)) {
      hint =
        "\n\nVulkan GPU lost while loading (common with large MoE + full offload on AMD).\n" +
        "Try in Llama AIO sidebar:\n" +
        "• Lower GPU Offload (e.g. 20–40) or raise CPU MoE layers\n" +
        "• Lower Context Length\n" +
        "• Turn off Try mmap()\n" +
        "• Use a smaller quant (Q4_K_M) or denser/smaller model\n" +
        "Then Reload.";
    } else if (/libsycl\.so|libze_loader/i.test(blob)) {
      hint = `\n\n${syclRuntimeMissingReason()}`;
    } else if (/libhipblas|libamdhip64|librocblas/i.test(blob)) {
      hint = `\n\n${rocmRuntimeMissingReason()}`;
    } else if (
      /UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY|can't allocate \d+ Bytes of memory on device|failed to allocate SYCL/i.test(
        blob
      )
    ) {
      hint =
        "\n\nSYCL ran out of GPU memory. Lower Context Length or GPU Offload, or use a smaller quant, then Reload.";
    } else if (/openvino/i.test(blob)) {
      hint =
        "\n\nInstalled build looks like OpenVINO — set backend to Vulkan (AMD) or CPU, then re-run Install / Upgrade llama.cpp.";
    } else if (blob.split("\n").some(line => describeLoraLoadError(line))) {
      hint = `\n\n${blob.split("\n").map(line => describeLoraLoadError(line)).find(Boolean)}`;
    } else if (/out of memory|insufficient memory/i.test(blob)) {
      hint =
        "\n\nOut of memory while loading. Lower Context Length / GPU Offload, or use a smaller quant.";
    } else if (
      (isNixOS() || (process.platform === "linux" && !hasUsableFhsDynamicLinker())) &&
      /no such file or directory|error while loading shared libraries|cannot open shared object file/i.test(
        blob
      )
    ) {
      hint = `\n\n${nixOsIncompatibilityHint()}`;
    }
    const fatal = fatalLine ? `\n\nDetected: ${fatalLine}` : "";
    return `${prefix}${fatal}${hint}\n\nLast log lines (${logPath}):\n${snippet || "(empty)"}`;
  }

  private readLogSnippet(logPath: string, maxLines = 18): string {
    try {
      const lines = readLogTail(logPath)
        .split(/\r?\n/)
        .filter((l) => l.trim().length > 0);
      // Prefer the abort / error lines over gdb noise.
      const interesting = lines.filter(
        (l) =>
          /error|abort|failed|cannot|GGML|OPENVINO|CUDA|Vulkan|loading model|srv/i.test(l) &&
          !/LWP |gdb|Debuginfod|Thread debugging|Inferior /i.test(l)
      );
      const picked = (interesting.length ? interesting : lines).slice(-maxLines);
      return picked.join("\n");
    } catch {
      return "";
    }
  }

  /**
   * Stop the server. A start/reload in flight in this window is cancelled:
   * it ends with {@link LaunchCancelledError} instead of "exited early".
   */
  async stop(force = false): Promise<void> {
    this.assertLocal("stop");
    if (this.launchToken) {
      this.launchCancelled = true;
    }
    if (this.reservation) {
      this.reservation.cancelled = true;
    }
    this.launchFailure = undefined;
    await this.stopServer(force);
  }

  /**
   * A launch that failed or was cancelled before the server became ready must
   * not leave its child running — Stop may have run before the child had a
   * lock or a listening socket to be found by.
   */
  private async reapLaunchChild(): Promise<void> {
    const pid = this.launchChildPid;
    this.launchChildPid = undefined;
    if (!pid) {
      return;
    }
    if (isPidAlive(pid)) {
      await stopProcessTree(pid, true).catch(() => undefined);
    }
    if (this.readLock()?.pid === pid) {
      this.clearLock();
    }
  }

  private throwIfCancelled(): void {
    if (this.launchCancelled) {
      throw new LaunchCancelledError();
    }
  }

  private async stopServer(force: boolean): Promise<void> {
    const lock = this.readLock();
    const port = lock?.port ?? this.store.getPort();
    const pids = new Set<number>();
    // Never signal a PID just because it is written in the lock file: after a
    // crash the OS may have handed that number to an unrelated process.
    if (lock?.pid && isPidAlive(lock.pid)) {
      if (this.lockPidIsOurs(lock)) {
        pids.add(lock.pid);
      } else {
        console.warn(
          `Llama AIO: lock pid ${lock.pid} is no longer llama-server (pid reused) — not killing it.`
        );
      }
    }
    // The launch in flight may have spawned its child before publishing any
    // lock or opening the port; that child is ours by construction.
    const launching = this.launchChildPid;
    if (launching && isPidAlive(launching)) {
      pids.add(launching);
    }
    // Also clean up stale llama-servers holding our port (missed locks, crashed
    // launchers). Anything else on the port belongs to another application and
    // is left running — the caller is told instead.
    const occupants = (await this.queryPidsOnPort(port)) ?? [];
    const foreign: number[] = [];
    for (const pid of occupants) {
      if (pids.has(pid) || (await isLlamaServerProcessAsync(pid))) {
        pids.add(pid);
      } else {
        foreign.push(pid);
      }
    }
    if (foreign.length) {
      console.warn(
        `Llama AIO: leaving non-llama process(es) ${foreign.join(", ")} on port ${port} alone.`
      );
    }
    for (const pid of pids) {
      await stopProcessTree(pid, force);
    }
    // Wait briefly for the port to free (Windows especially).
    for (let i = 0; i < 20; i++) {
      if (!(await this.findPidsOnPort(port)).length) {
        break;
      }
      await sleep(100);
    }
    this.clearLock();
  }

  /**
   * PIDs listening on `port`, or undefined when we could not find out (no
   * tooling, permission denied). Callers must treat undefined as "unknown"
   * rather than "nothing there" — the difference decides whether we kill.
   * Runs `ss` / `lsof` / `netstat` asynchronously: `netstat -ano` alone can
   * take seconds on Windows.
   */
  private queryPidsOnPort(port: number): Promise<number[] | undefined> {
    return runStepsAsync(pidsOnPortSteps(port));
  }

  /** Best-effort variant for callers that only need a list to iterate. */
  private async findPidsOnPort(port: number): Promise<number[]> {
    return (await this.queryPidsOnPort(port)) ?? [];
  }

  /**
   * Look for a llama-server holding a stale lock's port (the launcher exited,
   * the server lives on — Windows `start` / Windows Terminal). Runs in the
   * background so status polling never waits on a port scan.
   */
  private scanForAdoption(lock: LockFile): Promise<void> {
    if (!this.adoptionScan) {
      this.adoptionScan = (async () => {
        let pid: number | undefined;
        for (const candidate of await this.findPidsOnPort(lock.port)) {
          if (await isLlamaServerProcessAsync(candidate)) {
            pid = candidate;
            break;
          }
        }
        this.adoption = { startedAt: lock.startedAt, port: lock.port, pid, at: Date.now() };
      })().finally(() => {
        this.adoptionScan = undefined;
      });
    }
    return this.adoptionScan;
  }

  /** Is the server behind a `loading` lock there, or another window still busy launching it? */
  private loadingLockAlive(lock: LockFile): boolean {
    return this.lockPidIsOurs(lock) || !!this.freshAdoption(lock)?.pid || !!activeLaunchLock();
  }

  /**
   * Clear the `loading` mark once the server answers. The launching window does
   * that itself; this is for a server whose window was closed or reloaded while
   * the model loaded.
   */
  private confirmLoaded(lock: LockFile): Promise<void> {
    if (this.launchToken || activeLaunchLock()) return Promise.resolve();
    this.loadedProbe ??= (async () => {
      if (!(await this.isHttpReady(localEndpoint(lock.host, lock.port)))) return;
      const current = this.readLock();
      if (current?.loading && current.startedAt === lock.startedAt && !this.launchToken && !activeLaunchLock()) {
        this.writeLock({ ...current, loading: undefined });
      }
    })()
      .catch(() => undefined)
      .finally(() => {
        this.loadedProbe = undefined;
      });
    return this.loadedProbe;
  }

  /**
   * {@link getStatus} after any pending port scan for a stale lock finished.
   * Pollers use this; `getStatus` itself never shells out.
   */
  async refreshStatus(): Promise<ServerStatus> {
    if (!this.store.isRemote()) {
      const lock = this.readLock();
      if (lock && !this.lockPidIsOurs(lock) && !this.freshAdoption(lock)) {
        await this.scanForAdoption(lock);
      }
      if (lock?.loading && !this.boot) {
        await this.confirmLoaded(lock);
      }
    }
    return this.getStatus();
  }

  private freshAdoption(lock: LockFile) {
    const scan = this.adoption;
    return scan &&
      scan.startedAt === lock.startedAt &&
      scan.port === lock.port &&
      Date.now() - scan.at < ADOPTION_SCAN_TTL_MS
      ? scan
      : undefined;
  }

  private async fetchLiveSlotContext(): Promise<
    { nCtx: number; slots: number; modelPath?: string } | undefined
  > {
    try {
      const props = await serverJson<{
        default_generation_settings?: { n_ctx?: number };
        total_slots?: number;
        model_path?: string;
      }>(joinServerUrl(this.store.getEndpoint(), "/props"), { timeoutMs: 2000 });
      const nCtx = props.default_generation_settings?.n_ctx;
      if (!nCtx) {
        return undefined;
      }
      return {
        nCtx,
        slots: props.total_slots || 1,
        modelPath: props.model_path,
      };
    } catch {
      return undefined;
    }
  }

  async reload(onProgress?: StartProgress, token?: LaunchToken): Promise<ServerStatus> {
    this.assertLocal("reload");
    const owned = this.takeLaunch("reload", token);
    const report = (msg: string) => {
      this.updateBootMessage(msg);
      onProgress?.(msg);
    };
    let fileLock: LaunchLockHandle | undefined;
    try {
      fileLock = acquireLaunchLock("reload");
      const desired = this.store.getState();
      if (isDflashDraftFile(desired.selectedModelPath)) throw new Error(DFLASH_NEEDS_MODEL);
      await validatePleSelection(desired.selectedModelPath, desired, () => this.getServerFeatures());
      await validateLoraSelection(desired.selectedModelPath, desired, () => this.getServerFeatures());
      this.throwIfCancelled();
      report("Stopping server for reload…");
      await this.stopServer(true);
      await sleep(400);
      await this.beforeLaunch?.();
      // Keep boot active across inner start — don't nest beginBoot/endBoot via start().
      const status = await this.startInner(undefined, report);
      await this.applyLoraScalesOrStop();
      // Stop during the LoRA step has already stopped the server via its lock.
      this.throwIfCancelled();
      return status;
    } catch (e) {
      if (this.launchChildPid) {
        await this.reapLaunchChild();
      }
      this.noteLaunchFailure(undefined, e);
      throw e;
    } finally {
      this.launchChildPid = undefined;
      fileLock?.release();
      this.releaseLaunch(owned);
    }
  }

  private readLock(): LockFile | undefined {
    const p = getLockPath();
    try {
      if (!fs.existsSync(p)) {
        return undefined;
      }
      return JSON.parse(fs.readFileSync(p, "utf8")) as LockFile;
    } catch {
      return undefined;
    }
  }

  private writeLock(data: LockFile): void {
    ensureDirs(getLockDir());
    // Other windows poll this file; write it atomically so they never read a
    // half-written JSON document.
    const target = getLockPath();
    const tmp = `${target}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(data, null, 2), { encoding: "utf8", mode: 0o600 });
    try {
      fs.renameSync(tmp, target);
    } catch {
      fs.writeFileSync(target, JSON.stringify(data, null, 2), { encoding: "utf8", mode: 0o600 });
      try {
        fs.unlinkSync(tmp);
      } catch {
        // ignore
      }
    }
  }

  private clearLock(): void {
    try {
      fs.unlinkSync(getLockPath());
    } catch {
      // ignore
    }
  }
}
