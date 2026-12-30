/**
 * Minimum llama.cpp builds for GGUFs that older builds cannot load.
 *
 * An older build fails such a model with a loader error deep in the server log
 * ("unknown model architecture", "unknown pre-tokenizer type", a tensor shape
 * mismatch). The launcher checks the GGUF against this table first, and
 * {@link diagnoseModelLoadFailure} recognizes the same errors after a failed
 * start for models this table does not list yet.
 *
 * Each entry is the upstream release that first contains the support commit
 * (`git ls-remote --tags` points a `b####` tag at that commit). A model can be
 * identified by its architecture, its `tokenizer.ggml.pre`, or a metadata key:
 * Qwen4-35B-A3B reuses the older `qwen4exp` architecture and only its `qwen4`
 * pre-tokenizer is new; Apertus v1.5 keeps `apertus` and adds
 * `apertus.vocab_size_out`.
 */
export interface LlamaBuildRequirement {
  /** Human-readable model family. */
  model: string;
  /** First upstream release build (`b####` number) that loads it. */
  minBuild: number;
  /** Upstream pull request that added support. */
  pullRequest: number;
  architectures?: readonly string[];
  tokenizerPres?: readonly string[];
  /** Metadata keys whose presence marks the newer format. */
  metadataKeys?: readonly string[];
}

export const LLAMA_BUILD_REQUIREMENTS: readonly LlamaBuildRequirement[] = [
  { model: "GLM-5.4", minBuild: 13688, pullRequest: 35707, architectures: ["glm-loop"] },
  { model: "Quark", minBuild: 13559, pullRequest: 34041, architectures: ["quark"] },
  // Merged as 80ca635e, two commits after b13442. There is no b13443 or b13444
  // tag, so b13445 is the first release with it. Its pre-tokenizer `tekken-num3`
  // is older.
  { model: "Mistral 5 (NemoChonk)", minBuild: 13445, pullRequest: 35028, architectures: ["nemochonk"] },
  // Relic-Y2K GGUFs use this architecture too.
  { model: "Microsoft Aion Instruct", minBuild: 13433, pullRequest: 34205, architectures: ["aion"] },
  { model: "Cloudflare Clef-2", minBuild: 13298, pullRequest: 34533, architectures: ["clef2"] },
  // The 2026-12-10 rename: Bienenelfe-Mini GGUFs say `bienenelfe1`; older builds know only `kolibri1`.
  { model: "Aleph Alpha Bienenelfe", minBuild: 13172, pullRequest: 34301, architectures: ["bienenelfe1"] },
  { model: "Qwen4-35B-A3B", minBuild: 12969, pullRequest: 33626, tokenizerPres: ["qwen4"] },
  { model: "Amazon Ergo", minBuild: 12938, pullRequest: 33485, architectures: ["ergo"] },
  { model: "Cloudflare Clef-Omni", minBuild: 12920, pullRequest: 33354, architectures: ["clef-omni"] },
  { model: "Apertus v1.5", minBuild: 12898, pullRequest: 32880, metadataKeys: ["apertus.vocab_size_out"] },
  { model: "MiniCPM5 MoE", minBuild: 12847, pullRequest: 32644, architectures: ["minicpm5_moe"] },
  { model: "Raon-1 mini", minBuild: 12758, pullRequest: 32176, architectures: ["raon1"], tokenizerPres: ["raon"] },
  { model: "Tencent Hy4-flash", minBuild: 12755, pullRequest: 32960, architectures: ["hy_v4_flash"] },
  { model: "Kyutai Hibiki (Moshi)", minBuild: 12619, pullRequest: 32491, architectures: ["moshi"] },
  { model: "Inkling 2 Mini", minBuild: 12600, pullRequest: 32694, architectures: ["inkling2_loop"] },
  { model: "Domyn Edge 4B", minBuild: 12568, pullRequest: 32559, architectures: ["domynedge"], tokenizerPres: ["domyn-edge", "f2llmv2"] },
  // Inkling 2's pre-tokenizer (b12406 → 5c008e000). Meta's official Muse
  // Glimmer 1.5 GGUF uses it; third-party 1.5 GGUFs keep 1.0's `llama4`.
  { model: "Muse Glimmer 1.5 / Inkling 2 tokenizer", minBuild: 12406, pullRequest: 32217, tokenizerPres: ["inkling2"] },
  // The official Bienenelfe 1.1 GGUF still uses this name.
  { model: "Aleph Alpha Kolibri-1 / Bienenelfe 1.1", minBuild: 11709, pullRequest: 30673, architectures: ["kolibri1"] },
  // Merged as 62bf73d25; b10353 is the first release with it.
  { model: "Muse Glimmer", minBuild: 10353, pullRequest: 26841, architectures: ["muse-glimmer"] },
];

/** Metadata keys {@link readModelCapabilities} keeps for this table. */
export const LLAMA_BUILD_GUARD_KEYS: ReadonlySet<string> = new Set(
  LLAMA_BUILD_REQUIREMENTS.flatMap((r) => r.metadataKeys ?? [])
);

export interface ModelBuildIdentity {
  architecture?: string;
  tokenizerPre?: string;
  /** Present keys from {@link LLAMA_BUILD_GUARD_KEYS}. */
  guardKeys?: readonly string[];
}

/** The strictest requirement this GGUF matches, if any. */
export function modelBuildRequirement(model: ModelBuildIdentity | undefined): LlamaBuildRequirement | undefined {
  if (!model) return undefined;
  const arch = (model.architecture || "").toLowerCase();
  const pre = (model.tokenizerPre || "").toLowerCase();
  const keys = new Set(model.guardKeys ?? []);
  let best: LlamaBuildRequirement | undefined;
  for (const r of LLAMA_BUILD_REQUIREMENTS) {
    const hit = (!!arch && !!r.architectures?.includes(arch))
      || (!!pre && !!r.tokenizerPres?.includes(pre))
      || !!r.metadataKeys?.some((k) => keys.has(k));
    if (hit && (!best || r.minBuild > best.minBuild)) best = r;
  }
  return best;
}

/**
 * Upstream build number of an installed llama-server: from its release tag
 * (`b13002`) or `--version` output (`version: 1.1.1-dev (build 13002, commit
 * e339c7d31)` or the older `version: 13002 (e339c7d31)`). Undefined when
 * neither carries one, e.g. a local source build without git metadata.
 */
export function llamaBuildNumber(info: { tag?: string; binaryVersion?: string } | undefined): number | undefined {
  const tag = /^b(\d+)$/i.exec((info?.tag || "").trim());
  if (tag) return Number(tag[1]);
  const text = info?.binaryVersion || "";
  const build = /\bbuild[:\s]+(\d+)\b/i.exec(text) ?? /\bversion:\s*(\d+)\s*\(/i.exec(text);
  const n = build ? Number(build[1]) : NaN;
  return Number.isSafeInteger(n) && n > 0 ? n : undefined;
}

/**
 * `tag`: from the installed release's tag (reliable). `binary`: from
 * `llama-server --version`, which counts commits — a source build from a
 * shallow clone reports a far lower number than upstream.
 */
export type BuildNumberSource = "tag" | "binary";

export type ModelBuildSupport =
  | { status: "ok"; requirement?: LlamaBuildRequirement; installedBuild?: number }
  | { status: "too-old"; requirement: LlamaBuildRequirement; installedBuild: number; buildSource: BuildNumberSource }
  | { status: "unknown-build"; requirement: LlamaBuildRequirement };

/** Compare a GGUF's requirement with the installed build. */
export function checkModelBuildSupport(
  model: ModelBuildIdentity | undefined,
  installed: { tag?: string; binaryVersion?: string } | undefined
): ModelBuildSupport {
  const requirement = modelBuildRequirement(model);
  const installedBuild = llamaBuildNumber(installed);
  if (!requirement) return { status: "ok", installedBuild };
  if (installedBuild === undefined) return { status: "unknown-build", requirement };
  const buildSource: BuildNumberSource = /^b\d+$/i.test((installed?.tag || "").trim()) ? "tag" : "binary";
  return installedBuild >= requirement.minBuild
    ? { status: "ok", requirement, installedBuild }
    : { status: "too-old", requirement, installedBuild, buildSource };
}

export function describeBuildRequirement(support: Extract<ModelBuildSupport, { status: "too-old" | "unknown-build" }>): string {
  const r = support.requirement;
  const have = support.status === "unknown-build"
    ? "the installed build could not be identified"
    : support.buildSource === "tag"
      ? `the installed build is b${support.installedBuild}`
      : `the installed llama-server reports build ${support.installedBuild} (a source build from a shallow clone can report a lower number than upstream)`;
  return `${r.model} needs llama.cpp b${r.minBuild} or newer (ggml-org/llama.cpp#${r.pullRequest}); ${have}.`;
}

export interface ModelLoadDiagnosis {
  /** `definite`: the build does not know the model's format; `likely`: a tensor mismatch typical of an older build or a damaged/mismatched file. */
  confidence: "definite" | "likely";
  /** The loader line that matched, trimmed. */
  evidence: string;
  /** Plain-language explanation. */
  summary: string;
}

const LOAD_FAILURES: Array<{ re: RegExp; confidence: ModelLoadDiagnosis["confidence"]; summary: (m: RegExpExecArray) => string }> = [
  { re: /unknown model architecture: '([^']+)'/, confidence: "definite",
    summary: (m) => `This llama.cpp build does not know the model architecture "${m[1]}".` },
  { re: /unknown pre-tokenizer type: '([^']+)'/, confidence: "definite",
    summary: (m) => `This llama.cpp build does not know the model's tokenizer ("${m[1]}").` },
  { re: /unknown projector type: ?([\w.-]+)/, confidence: "definite",
    summary: (m) => `This llama.cpp build does not know the vision/audio projector type "${m[1]}".` },
  { re: /wrong number of tensors; expected (\d+), got (\d+)/, confidence: "likely",
    summary: (m) => `The model has ${m[1]} tensors, but this llama.cpp build expected ${m[2]}.` },
  { re: /missing tensor '([^']+)'/, confidence: "likely",
    summary: (m) => `This llama.cpp build expects a tensor the model does not have (${m[1]}).` },
  { re: /tensor '([^']+)' has wrong shape/, confidence: "likely",
    summary: (m) => `A model tensor (${m[1]}) has a different shape than this llama.cpp build expects.` },
];

/** Recognize llama.cpp loader errors that a newer build usually fixes. */
export function diagnoseModelLoadFailure(log: string): ModelLoadDiagnosis | undefined {
  for (const line of log.split(/\r?\n/)) {
    for (const f of LOAD_FAILURES) {
      const m = f.re.exec(line);
      if (m) return { confidence: f.confidence, evidence: line.trim().slice(0, 300), summary: f.summary(m) };
    }
  }
  return undefined;
}
