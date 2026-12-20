import type { ModelCapabilities } from "./ggufMetadata";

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

export function matchesDflashName(target: string | readonly string[], file: string): boolean {
  const targets = (typeof target === "string" ? [target] : target).filter(Boolean).map(t => t.toLowerCase());
  return targets.length > 0 && isDflashFileName(file) && targets.includes(dflashModelName(file).toLowerCase());
}

/** Filename matches are candidates only. Check the actual downloaded GGUF before use. */
export function validateDflashDraft(model: ModelCapabilities, draft: ModelCapabilities): void {
  if (draft.architecture !== "dflash" || draft.path === model.path) {
    throw new Error("The selected GGUF is not a DFlash draft.");
  }
  if (draft.shardsFound !== draft.shardCount) throw new Error("The DFlash draft is missing shards.");
  const targets = dflashTargets(model);
  const base = draft.baseModelName ? dflashModelName(draft.baseModelName).toLowerCase() : "";
  if (!matchesDflashName(targets, draft.path) || (base && !targets.some(t => t.toLowerCase() === base))) {
    throw new Error("The DFlash draft names a different target model.");
  }
  if (model.embeddingLength && draft.embeddingLength && model.embeddingLength !== draft.embeddingLength) {
    throw new Error("The DFlash draft has a different embedding width.");
  }
  if (draft.dflashTargetLayers?.some(i => !Number.isInteger(i) || i < 0 || i >= model.blockCount)) {
    throw new Error("The DFlash draft requires layers missing from this model.");
  }
}
