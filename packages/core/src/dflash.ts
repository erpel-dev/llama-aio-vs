import { isDflashDraftArchitecture, readModelCapabilities, type ModelCapabilities } from "./ggufMetadata";

export const DFLASH_NEEDS_MODEL =
  "This is a DFlash draft. It cannot run on its own. Select the model it was made for, then add it as the drafter.";

/** By its header: the file name decides nothing. */
export function isDflashDraftFile(filePath: string): boolean {
  try {
    return isDflashDraftArchitecture(readModelCapabilities(filePath).architecture);
  } catch {
    return false;
  }
}

// Common GGUF names include dflash-<target>, <target>-DFlash2 and DFlash/<target>.
const MARKER = /(?:^|[-_. ])dflash(?:[-_]?2)?(?=$|[-_. ])/i;

export function isDflashFileName(file: string): boolean {
  const parts = file.split(/[\\/]/);
  const base = parts.pop() || "";
  return /\.gguf$/i.test(base) && !/mmproj|imatrix|(?:^|[-_.])mtp[-_.]/i.test(base) &&
    (MARKER.test(base) || /^dflash(?:[-_]?2)?$/i.test(parts.at(-1) || ""));
}

/** Keep checkpoint version, parameter count and fine-tune. Only remove packaging. */
export function dflashModelName(value: string): string {
  return (value.split(/[\\/]/).pop() || "")
    .replace(/(?:[-_.]gguf)$/i, "")
    .replace(/-\d{5}-of-\d{5}$/, "")
    .replace(MARKER, "")
    // Meta stores the quant in parentheses in general.name, e.g. INT4 (Q4_K).
    .replace(/ +\((i?q\d+(?:_[a-z0-9]+)*)\)$/i, "-$1")
    .replace(/[-_. ]+(?:ud[-_])?(?:i?q\d+(?:_[a-z0-9]+)*|tq\d+(?:_\d+)?|bf16|f16|f32|nvfp4|mxfp4(?:_moe)?)(?:-mix)?$/i, "")
    .replace(/[-_. ]+int4$/i, "")
    .replace(/[-_ ]+/g, "-").replace(/^-|-$/g, "");
}

export function dflashTarget(model: Pick<ModelCapabilities, "name" | "path">): string {
  // A named GGUF can have been renamed locally. Prefer its checkpoint name.
  const named = dflashModelName(model.name || "");
  return /\d/.test(named) ? named : dflashModelName(model.path);
}

/**
 * Every checkpoint identity a draft may name: the metadata name and the file
 * name. `general.name` often omits the size or fine-tune ("Llama 3.1"), while
 * a local file may have been renamed. Either one matching is enough; the GGUF
 * header checks in validateDflashDraft guard against a wrong pairing.
 */
export function dflashTargets(model: Pick<ModelCapabilities, "name" | "path">): string[] {
  const out: string[] = [];
  for (const name of [dflashTarget(model), dflashModelName(model.path)]) {
    if (name && !out.some(n => n.toLowerCase() === name.toLowerCase())) out.push(name);
  }
  return out;
}

/** "exact": made for this checkpoint. "base": made for the checkpoint this fine-tune or quantization comes from. */
export type DflashFit = "exact" | "base";

/** A name that ends in its parameter count is a base checkpoint: Muse-Glimmer-1.5-30B, Qwen3-30B-A3B. */
const BASE_NAME = /-\d+(?:\.\d+)?[bm](?:-a\d+(?:\.\d+)?b)?$/;

function nameFit(targets: readonly string[], name: string): DflashFit | undefined {
  const wanted = name.toLowerCase();
  if (!wanted) return undefined;
  const names = targets.filter(Boolean).map(t => t.toLowerCase());
  if (names.includes(wanted)) return "exact";
  // …-30B also fits …-30B-GSQ-RCO and …-30B-Uncensored, but 30B is not 30B-A3B.
  return BASE_NAME.test(wanted) && names.some(t => t.startsWith(wanted + "-") && !/^a\d/.test(t.slice(wanted.length + 1)))
    ? "base" : undefined;
}

export function matchesDflashName(target: string | readonly string[], file: string): boolean {
  return isDflashFileName(file) && !!nameFit(typeof target === "string" ? [target] : target, dflashModelName(file));
}

/**
 * How a draft's own identity fits the model. The header's base model decides
 * when it is there, so a renamed draft still matches. Otherwise the file name,
 * the title or a "<model>-DFlash" folder may name the target.
 */
export function dflashFit(
  model: Pick<ModelCapabilities, "name" | "path" | "baseModelName">,
  draft: Pick<ModelCapabilities, "name" | "path" | "baseModelName">
): DflashFit | undefined {
  const targets = dflashTargets(model);
  const parent = model.baseModelName ? dflashModelName(model.baseModelName) : "";
  const fit = (name: string) => nameFit(targets, name) ?? (nameFit([parent], name) ? "base" : undefined);
  const file = isDflashFileName(draft.path) ? dflashModelName(draft.path) : "";
  if (draft.baseModelName) {
    const base = fit(dflashModelName(draft.baseModelName));
    return base && nameFit(targets, file) === "exact" ? "exact" : base;
  }
  const title = dflashModelName(draft.name || "").replace(/-(?:draft(?:er)?|assistant)$/i, "");
  // Downloads land in "<owner>__<repo>" or the Hub cache's "models--<owner>--<repo>/snapshots/<commit>".
  const folder = draft.path.split(/[\\/]/).slice(0, -1).reverse()
    .find((part, i) => i < 3 && MARKER.test(part) && !/^dflash(?:[-_]?2)?$/i.test(part)) || "";
  const fits = [file, title, dflashModelName(folder.replace(/^.*(?:__|--)/, ""))].map(fit);
  return fits.includes("exact") ? "exact" : fits.find(Boolean);
}

/** Why a draft cannot run with this model, whatever it is called. */
export function dflashShapeProblem(model: ModelCapabilities, draft: ModelCapabilities): string | undefined {
  if (draft.shardsFound !== draft.shardCount) return "The DFlash draft is missing shards.";
  if (model.embeddingLength && draft.embeddingLength && model.embeddingLength !== draft.embeddingLength) {
    return "The DFlash draft has a different embedding width.";
  }
  if (draft.dflashTargetLayers?.some(i => !Number.isInteger(i) || i < 0 || i >= model.blockCount)) {
    return "The DFlash draft requires layers missing from this model.";
  }
  return undefined;
}

/** Filename matches are candidates only. Check the actual downloaded GGUF before use. */
export function validateDflashDraft(model: ModelCapabilities, draft: ModelCapabilities): void {
  if (draft.architecture !== "dflash" || draft.path === model.path) {
    throw new Error("The selected GGUF is not a DFlash draft.");
  }
  const problem = dflashShapeProblem(model, draft);
  if (problem) throw new Error(problem);
  const fit = dflashFit(model, draft);
  if (!fit) throw new Error("The DFlash draft names a different target model.");
  // A shared base name is weaker evidence than the exact name, so the sizes must be known and agree.
  if (fit === "base" && !(model.embeddingLength && draft.embeddingLength)) {
    throw new Error("The DFlash draft names a different target model.");
  }
}

/** Whether a draft names this model and fits it. */
export function dflashMatches(model: ModelCapabilities, draft: ModelCapabilities): boolean {
  try {
    validateDflashDraft(model, draft);
    return true;
  } catch {
    return false;
  }
}
