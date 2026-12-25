import * as fs from "fs";
import * as path from "path";
import { GpuMemoryInfo } from "./gpuInfo";
import { parseTensorSplit } from "./gpuSplit";
import { diffLoadSettings, type SettingChange } from "./settingsDiff";
import {
  DEFAULT_CHAT_TEMPLATE,
  LlamaLoadSettings,
  normalizeLoadSettings,
  normalizeRequestSettings,
  RequestSettings,
  speculativeUsesDflash,
  speculativeUsesMtp,
  speculativeUsesNgram,
} from "./types";

/** The app's recommendation: always present, first in every list, never stored as a profile. */
export const AUTO_PROFILE = "auto";
export const AUTO_PROFILE_NAME = "Auto";
export const PROFILE_NAME_MAX = 40;
/** Replies whose median is shown as a profile's speed. */
const SPEED_SAMPLES = 5;
/** Remembered models without saved profiles; the least recently used go first. */
const REMEMBERED_MODELS_MAX = 60;

/** A GPU as it was when settings were saved. IDs differ between backends, names do not. */
export interface SavedCard {
  id: string;
  name: string;
}

export interface SavedSettings {
  load: LlamaLoadSettings;
  /** Chat Requests, when the settings bring their own. */
  request?: RequestSettings;
  /** All cards at save time, in llama.cpp order: `mainGpu` and `tensorSplit` count through them. */
  cards?: SavedCard[];
}

export interface SettingsProfile extends SavedSettings {
  id: string;
  name: string;
  /** Changes when the settings change, so a server started before that adds no speed. */
  rev: number;
  /** Generation speed (tok/s) of recent replies with exactly these settings. */
  speeds: number[];
}

export interface ProfileNotice {
  kind: "draft" | "mmproj" | "ple" | "lora" | "template" | "device";
  text: string;
}

/** What is remembered for one model file. */
export interface ModelMemory {
  active: string;
  /** What the active profile set when it was picked. Anything else is an unsaved edit. */
  base?: SavedSettings;
  /** Parts of the active profile that could not be used here. */
  notices: ProfileNotice[];
  /** Settings when another model was selected, unsaved edits included. */
  last?: SavedSettings;
  profiles: SettingsProfile[];
  auto: { load?: LlamaLoadSettings; rev: number; speeds: number[] };
  /** DFlash draft last used with this model; Auto recommends it again. */
  draft?: string;
  usedAt: number;
}

/** `profiles.json`, beside `config.json`. */
export interface ProfileData {
  /** Keyed by `path.resolve(modelPath)`. */
  models: Record<string, ModelMemory>;
  /** The general Chat Requests while a profile's own ones are in use. */
  generalRequest?: RequestSettings;
}

export function newModelMemory(): ModelMemory {
  return { active: AUTO_PROFILE, notices: [], profiles: [], auto: { rev: 0, speeds: [] }, usedAt: 0 };
}

export function modelMemoryKey(modelPath: string): string {
  return path.resolve(modelPath);
}

export function cleanProfileName(name: unknown): string {
  return String(name ?? "").replace(/\s+/g, " ").trim().slice(0, PROFILE_NAME_MAX).trim();
}

/** Why `name` cannot be used for this model, or undefined. `except` is the profile being renamed. */
export function profileNameProblem(name: string, profiles: readonly SettingsProfile[], except?: string): string | undefined {
  const wanted = cleanProfileName(name).toLowerCase();
  if (!wanted) return "Enter a name.";
  if (wanted === AUTO_PROFILE || profiles.some(p => p.id !== except && p.name.toLowerCase() === wanted)) {
    return "This name is already used for this model.";
  }
  return undefined;
}

export function toSavedCards(gpus: readonly GpuMemoryInfo[]): SavedCard[] {
  return gpus.map(g => ({ id: g.llamaDeviceId || "", name: (g.name || "").trim() }));
}

/** Current index of a saved card: same name, and the same one among equal cards. */
function currentIndex(saved: readonly SavedCard[], index: number, now: readonly SavedCard[]): number {
  const card = saved[index];
  if (!card) return -1;
  const nth = saved.slice(0, index).filter(c => c.name === card.name).length;
  const same = now.flatMap((c, i) => (c.name && c.name === card.name ? [i] : []));
  if (same[nth] !== undefined) return same[nth]!;
  // A driver update can rename a card. With the same IDs in place it is the same machine.
  return saved.length === now.length && saved.every((c, i) => c.id && c.id === now[i]!.id) ? index : -1;
}

const base = (file: string) => path.basename(file.replace(/\\/g, "/"));

/**
 * Saved settings as they can be used right now: files that are gone are left
 * out, device IDs follow the card's name, and an absent card falls back to
 * Auto. `now` is empty when the cards are unknown (CPU backend, no probe yet);
 * device settings then stay as saved.
 */
export function resolveSavedSettings(
  saved: SavedSettings,
  now: readonly SavedCard[]
): { load: LlamaLoadSettings; notices: ProfileNotice[] } {
  const load: LlamaLoadSettings = { ...saved.load };
  const notices: ProfileNotice[] = [];
  const gone = (file: string) => !!file && !fs.existsSync(file);
  if (gone(load.draftModelPath)) {
    if (speculativeUsesDflash(load.speculativeMode) || speculativeUsesMtp(load.speculativeMode)) notices.push({ kind: "draft", text: `Draft model ${base(load.draftModelPath)} was not found, so it is left out.` });
    load.draftModelPath = "";
  }
  if (gone(load.mmprojPath)) {
    notices.push({ kind: "mmproj", text: `Projector ${base(load.mmprojPath)} was not found, so it is left out.` });
    load.mmprojPath = "";
  }
  if (gone(load.plePath)) {
    notices.push({ kind: "ple", text: `PLE table ${base(load.plePath)} was not found, so it is left out.` });
    load.plePath = "";
  }
  const lost = load.loraAdapters.filter(a => gone(a.path));
  if (lost.length) {
    notices.push({ kind: "lora", text: `LoRA adapter ${lost.map(a => base(a.path)).join(", ")} was not found, so it is left out.` });
    load.loraAdapters = load.loraAdapters.filter(a => !lost.includes(a));
  }
  if (load.chatTemplateSource === "file" && gone(load.chatTemplateFile)) {
    notices.push({ kind: "template", text: `Chat template ${base(load.chatTemplateFile)} was not found. The model's own template is used.` });
    load.chatTemplateSource = DEFAULT_CHAT_TEMPLATE.source;
    load.chatTemplateName = DEFAULT_CHAT_TEMPLATE.name;
    load.chatTemplateFile = DEFAULT_CHAT_TEMPLATE.file;
    load.chatTemplateJinja = DEFAULT_CHAT_TEMPLATE.jinja;
  }

  const cards = saved.cards || [];
  if (!now.length || !cards.length || JSON.stringify(cards) === JSON.stringify(now)) return { load, notices };
  const missing = new Set<string>();
  const nameOf = (index: number) => cards[index]?.name || cards[index]?.id || `GPU ${index}`;
  for (const key of ["draftDevice", "mmprojDevice"] as const) {
    const index = load[key] ? cards.findIndex(c => c.id === load[key]) : -1;
    if (index < 0) continue; // Empty (Auto), "none" (CPU), or set by hand.
    const to = currentIndex(cards, index, now);
    if (to < 0) missing.add(nameOf(index));
    load[key] = to < 0 ? "" : now[to]!.id;
  }
  if (cards.length > 1) {
    const main = currentIndex(cards, load.mainGpu, now);
    const split = parseTensorSplit(load.tensorSplit);
    const targets = split.map((_, i) => currentIndex(cards, i, now));
    if (main < 0) missing.add(nameOf(load.mainGpu));
    load.mainGpu = Math.max(0, main);
    split.forEach((share, i) => { if (share > 0 && targets[i]! < 0) missing.add(nameOf(i)); });
    if (split.length) {
      load.tensorSplit = targets.some((to, i) => split[i]! > 0 && to < 0) ? ""
        : now.map((_, to) => split.reduce((sum, share, i) => sum + (targets[i] === to ? share : 0), 0)).join(",");
    }
  }
  if (missing.size) {
    notices.push({ kind: "device", text: `${[...missing].join(" and ")} is not in this computer. Its parts are placed automatically.` });
  }
  return { load: normalizeLoadSettings(load), notices };
}

const FILE_KEYS = ["draftModelPath", "mmprojPath", "plePath"] as const;
const TEMPLATE_KEYS = ["chatTemplateSource", "chatTemplateName", "chatTemplateFile", "chatTemplateJinja"] as const;

/** Settings to store on Update. A file that was only missing stays part of the profile. */
export function updatedProfileLoad(
  profile: SavedSettings,
  resolved: LlamaLoadSettings | undefined,
  current: LlamaLoadSettings
): LlamaLoadSettings {
  const next = { ...current };
  for (const key of FILE_KEYS) {
    if (resolved && !resolved[key] && !current[key] && profile.load[key]) next[key] = profile.load[key];
  }
  if (!resolved) return next;
  const leftOut = profile.load.loraAdapters.filter(saved =>
    ![...resolved.loraAdapters, ...current.loraAdapters].some(a => a.path === saved.path));
  if (leftOut.length) next.loraAdapters = [...current.loraAdapters, ...leftOut];
  if (TEMPLATE_KEYS.every(key => current[key] === resolved[key])) {
    Object.assign(next, Object.fromEntries(TEMPLATE_KEYS.map(key => [key, profile.load[key]])));
  }
  return next;
}

/** Accept what a notice reported: the part that could not be used leaves the profile. */
export function withoutMissing<T extends SavedSettings>(
  profile: T, resolved: LlamaLoadSettings, kind: ProfileNotice["kind"], cards: SavedCard[]
): T {
  const keys: Record<ProfileNotice["kind"], Array<keyof LlamaLoadSettings>> = {
    draft: ["draftModelPath"],
    mmproj: ["mmprojPath"],
    ple: ["plePath"],
    lora: ["loraAdapters"],
    template: [...TEMPLATE_KEYS],
    device: ["draftDevice", "mmprojDevice", "mainGpu", "tensorSplit"],
  };
  const load = { ...profile.load, ...Object.fromEntries(keys[kind].map(key => [key, resolved[key]])) };
  return { ...profile, load, ...(kind === "device" && cards.length ? { cards } : {}) };
}

/** Notices that still apply: a file chosen since then settles its notice. */
export function openNotices(notices: readonly ProfileNotice[], load: LlamaLoadSettings): ProfileNotice[] {
  return notices.filter(n => !(n.kind === "draft" ? load.draftModelPath || load.speculativeMode === "off"
    : n.kind === "mmproj" ? load.mmprojPath
      : n.kind === "ple" ? load.plePath
        : n.kind === "template" && load.chatTemplateSource !== DEFAULT_CHAT_TEMPLATE.source));
}

const REQUEST_LABELS: Record<keyof RequestSettings, string> = {
  temperature: "temperature",
  topP: "top-p",
  topK: "top-k",
  maxTokens: "max tokens",
  minP: "min-p",
  presencePenalty: "presence penalty",
  frequencyPenalty: "frequency penalty",
  repeatPenalty: "repeat penalty",
  overthinkingPenalty: "overthinking penalty",
  overthinkingPenaltyStrength: "overthinking strength",
};

export type ProfileChange = Pick<SettingChange, "label" | "from" | "to"> & {
  key: SettingChange["key"] | keyof RequestSettings;
};

/** What was edited since the profile was picked. `layers` is the model's layer count. */
export function profileChanges(from: SavedSettings, to: SavedSettings, layers = 0): ProfileChange[] {
  // The sidebar's slider writes "all layers" as the layer count, everything else as 99.
  const comparable = (load: LlamaLoadSettings) =>
    layers && load.gpuOffload >= layers ? { ...load, gpuOffload: 99 } : load;
  const a = comparable(from.load);
  const b = comparable(to.load);
  const out: ProfileChange[] = diffLoadSettings(a, b);
  if (!out.some(c => c.key === "loraAdapters") && JSON.stringify(a.loraAdapters) !== JSON.stringify(b.loraAdapters)) {
    out.push({ key: "loraAdapters", label: "LoRA strength", from: "saved", to: "changed" });
  }
  if (from.request && to.request) {
    for (const key of Object.keys(REQUEST_LABELS) as Array<keyof RequestSettings>) {
      const [x, y] = [from.request[key], to.request[key]];
      if (x === y) continue;
      const text = (v: unknown) => (typeof v === "boolean" ? (v ? "on" : "off") : String(v));
      out.push({ key, label: REQUEST_LABELS[key], from: text(x), to: text(y) });
    }
  }
  return out;
}

const shortContext = (n: number) => (n >= 1024 ? `${Math.round(n / 1024)}k` : String(n));

function usedCards(load: LlamaLoadSettings, cards: number): number {
  if (load.splitMode === "none") return 1;
  const split = parseTensorSplit(load.tensorSplit);
  return split.length > 1 ? split.filter(share => share > 0).length : cards;
}

function draftingLabel(load: LlamaLoadSettings): string {
  const mode = load.speculativeMode;
  const parts = [
    ...(speculativeUsesNgram(mode) ? ["n-gram"] : []),
    ...(speculativeUsesDflash(mode) ? ["DFlash"] : speculativeUsesMtp(mode) ? ["MTP"] : []),
  ];
  return parts.join(" + ") || "no drafting";
}

/** "96k · KV q8/q8 · both GPUs · DFlash" */
export function describeLoadSettings(load: LlamaLoadSettings, cards: number): string {
  const kv = (type: string) => type.replace(/_(0|k|e4m3)$/, "");
  const used = usedCards(load, cards);
  return [
    shortContext(load.contextLength),
    `KV ${kv(load.cacheTypeK)}/${kv(load.cacheTypeV)}`,
    ...(cards > 1 ? [used === 1 ? "1 GPU" : used === 2 && cards === 2 ? "both GPUs" : `${used} GPUs`] : []),
    draftingLabel(load),
  ].join(" · ");
}

/** A free name that says what is special about the current settings. */
export function suggestProfileName(
  current: LlamaLoadSettings,
  changes: readonly ProfileChange[],
  profiles: readonly SettingsProfile[],
  cards: number
): string {
  const changed = (...keys: ProfileChange["key"][]) => changes.some(c => keys.includes(c.key));
  const name = !changes.length || changed("contextLength") ? `${shortContext(current.contextLength)} context`
    : changed("splitMode", "tensorSplit") && cards > 1 ? (usedCards(current, cards) === 1 ? "One GPU" : cards === 2 ? "Both GPUs" : "All GPUs")
      : changed("speculativeMode") ? (current.speculativeMode === "off" ? "No drafting" : `With ${draftingLabel(current)}`)
        : "My settings";
  return freeProfileName(name, profiles);
}

export function freeProfileName(name: string, profiles: readonly SettingsProfile[]): string {
  let free = name;
  for (let i = 2; profileNameProblem(free, profiles); i++) free = `${name.slice(0, PROFILE_NAME_MAX - 4)} ${i}`;
  return free;
}

/** Median of the recent replies in tok/s; undefined when not measured. */
export function profileSpeed(speeds: readonly number[]): number | undefined {
  if (!speeds.length) return undefined;
  const sorted = [...speeds].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

export function withSpeed(speeds: readonly number[], tokPerSec: number): number[] {
  return [...speeds, Math.round(tokPerSec * 10) / 10].slice(-SPEED_SAMPLES);
}

type Raw = Record<string, unknown>;
const record = (value: unknown): Raw | undefined =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as Raw) : undefined;
const numbers = (value: unknown) =>
  Array.isArray(value) ? value.filter((n): n is number => typeof n === "number" && Number.isFinite(n) && n > 0).slice(-SPEED_SAMPLES) : [];
const count = (value: unknown) => (typeof value === "number" && Number.isFinite(value) ? value : 0);
const text = (value: unknown) => (typeof value === "string" ? value : "");

function normalizeSaved(value: unknown): SavedSettings | undefined {
  const raw = record(value);
  if (!raw || !record(raw.load)) return undefined;
  const cards = Array.isArray(raw.cards)
    ? raw.cards.flatMap(c => (record(c) ? [{ id: text((c as Raw).id), name: text((c as Raw).name) }] : [])) : [];
  return {
    load: normalizeLoadSettings(raw.load as Partial<LlamaLoadSettings>),
    ...(record(raw.request) ? { request: normalizeRequestSettings(raw.request as Partial<RequestSettings>) } : {}),
    ...(cards.length ? { cards } : {}),
  };
}

const NOTICE_KINDS: readonly string[] = ["draft", "mmproj", "ple", "lora", "template", "device"] satisfies ProfileNotice["kind"][];

function normalizeMemory(value: unknown): ModelMemory | undefined {
  const raw = record(value);
  if (!raw) return undefined;
  const profiles: SettingsProfile[] = [];
  for (const item of Array.isArray(raw.profiles) ? raw.profiles : []) {
    const saved = normalizeSaved(item);
    const id = text((item as Raw | null)?.id);
    const name = cleanProfileName((item as Raw | null)?.name);
    if (!saved || !id || id === AUTO_PROFILE || !name || profiles.some(p => p.id === id)) continue;
    profiles.push({ ...saved, id, name: freeProfileName(name, profiles), rev: count((item as Raw).rev), speeds: numbers((item as Raw).speeds) });
  }
  const auto = record(raw.auto);
  const known = profiles.some(p => p.id === raw.active);
  const own = normalizeSaved(raw.base);
  const last = normalizeSaved(raw.last);
  return {
    active: known ? text(raw.active) : AUTO_PROFILE,
    // The base of a profile that is gone says nothing about Auto.
    ...(own && (known || raw.active === AUTO_PROFILE) ? { base: own } : {}),
    notices: Array.isArray(raw.notices)
      ? raw.notices.filter((n): n is ProfileNotice => NOTICE_KINDS.includes(text(record(n)?.kind)) && !!text(record(n)?.text)) : [],
    ...(last ? { last } : {}),
    profiles,
    auto: {
      ...(record(auto?.load) ? { load: normalizeLoadSettings(auto!.load as Partial<LlamaLoadSettings>) } : {}),
      rev: count(auto?.rev),
      speeds: numbers(auto?.speeds),
    },
    ...(text(raw.draft) ? { draft: text(raw.draft) } : {}),
    usedAt: count(raw.usedAt),
  };
}

export function normalizeProfileData(value: unknown): ProfileData {
  const raw = record(value);
  const models: Record<string, ModelMemory> = {};
  for (const [key, entry] of Object.entries(record(raw?.models) || {})) {
    const memory = key.trim() ? normalizeMemory(entry) : undefined;
    if (memory) models[modelMemoryKey(key.trim())] = memory;
  }
  const bare = Object.entries(models).filter(([, m]) => !m.profiles.length).sort((a, b) => b[1].usedAt - a[1].usedAt);
  for (const [key] of bare.slice(REMEMBERED_MODELS_MAX)) delete models[key];
  return {
    models,
    ...(record(raw?.generalRequest)
      ? { generalRequest: normalizeRequestSettings(raw!.generalRequest as Partial<RequestSettings>) } : {}),
  };
}
