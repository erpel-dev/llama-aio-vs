/**
 * Hugging Face downloads for the sidebar library and the starter model.
 */
import * as vscode from "vscode";
import * as fs from "fs";
import * as path from "path";
import {
  attachDownloadedCompanion,
  companionGgufFiles,
  computeMemoryView,
  shortGpuName,
  type LlamaLoadSettings,
  type GpuMemoryInfo,
  dflashModelName,
  dflashTarget,
  dflashTargets,
  matchesDflashName,
  validateDflashDraft,
  readModelCapabilities,
  getModelsDir,
  hfSourceForModel,
  isFirstGgufPart,
  invalidateModelLibraryCache,
  downloadManager,
  downloadPickerFiles,
  huggingfaceModelPage,
  huggingfaceUrl,
  listedGgufOwner,
  listGgufFilesForReuse,
  listingBaseName,
  preferredMmprojFile,
  preferredMtpDraftFile,
  remoteShardPaths,
  resolveHfToken,
  STARTER_MODEL,
  HuggingFaceClient,
  type HfFileHit,
  type ModelCapabilities,
  type SettingsStore,
} from "@llama-aio/core";

export { HuggingFaceClient, STARTER_MODEL };

export interface DflashChoice {
  caps?: ModelCapabilities;
  path: string;
  size: number;
  /** Absent for an already validated local draft. */
  repo?: string;
}

/** Compare each replacement draft against the same full-context load as the Memory card. */
export function estimateDraftChoices(
  choices: DflashChoice[], model: ModelCapabilities, settings: LlamaLoadSettings, gpus: GpuMemoryInfo[], cpuOnly: boolean,
  supportsDraftDevice = false
) {
  type Fit = { bytes?: number; level: string; detail: string; alternative?: { device: string; label: string } };
  const evaluate = ({ caps, path }: DflashChoice, load: LlamaLoadSettings): Fit => {
    if (!caps?.fileSizeBytes || !caps.blockCount) return { level: "unknown", detail: "Draft geometry unavailable." };
    const { estimate, view } = computeMemoryView(model, {
      ...load, speculativeMode: "dflash", draftModelPath: path,
    }, gpus, { cpuOnly, draftCaps: caps });
    if (!estimate || !view) return { level: "unknown", detail: "Memory estimate unavailable." };
    const weights = estimate.draftGpuWeightsBytes || 0;
    const bytes = weights > 0 ? weights + (estimate.draftKvBytes || 0) : 0;
    const cards = view.devices.filter(d => d.kind !== "ram");
    const unknown = !cpuOnly && (!cards.length || cards.some(d => !d.capacityBytes) ||
      (load.draftDevice && load.draftDevice !== "none" && !gpus.some(g => g.llamaDeviceId === load.draftDevice)));
    return { bytes, level: unknown ? "unknown" : view.level,
      detail: unknown ? "GPU capacity or placement unavailable." : view.headline };
  };
  const rows = choices.map(choice => evaluate(choice, settings));
  // Prefer a fitting local draft, then the lowest VRAM cost. Tight loads
  // remain selectable but do not meet the Memory card's headroom target.
  const fits = choices.map((_, i) => i).filter(i => rows[i].level === "good");
  fits.sort((a, b) => Number(!!choices[a].repo) - Number(!!choices[b].repo) ||
    (rows[a].bytes ?? Infinity) - (rows[b].bytes ?? Infinity) || choices[a].size - choices[b].size);
  if (!cpuOnly && gpus.length === 2 && settings.splitMode === "none" && !settings.draftDevice) {
    const main = settings.mainGpu;
    const other = 1 - main;
    const device = gpus[other]?.llamaDeviceId;
    rows.forEach((row, i) => {
      if (row.level !== "spill" && row.level !== "tight") return;
      // Try moving just the draft before suggesting any change to the target.
      if (supportsDraftDevice && device && gpus[main]?.llamaDeviceId && settings.gpuOffload > 0 && row.bytes) {
        const pinned = evaluate(choices[i], { ...settings, draftDevice: device });
        if (pinned.level === "good" || (row.level === "spill" && pinned.level === "tight")) {
          const label = shortGpuName(gpus[other], other);
          row.alternative = { device, label };
          row.detail += ` With only the draft on ${label}, the main model stays on ${shortGpuName(gpus[main], main)}. ${pinned.detail}`;
          return;
        }
      }
      if (!fits.length && evaluate(choices[i], { ...settings, splitMode: "layer", tensorSplit: "" }).level === "good") {
        row.detail += " This draft fits with automatic layer splitting across both GPUs.";
      }
    });
  }
  return { rows, recommended: fits[0] ?? -1 };
}

/** Index once per listing. A repo can contain multiple checkpoints and split drafts. */
export function repoDflashDrafts(files: HfFileHit[]) {
  const paths = new Set(files.map(f => f.path));
  const drafts = companionGgufFiles(files).filter(f =>
    remoteShardPaths(f.path).every(part => paths.has(part))
  ).sort((a, b) => a.size - b.size);
  return (target: string | readonly string[]) => drafts.filter(f => matchesDflashName(target, f.path));
}

/** Search exact checkpoint identities, not just model family or embedding size. */
export async function discoverDflashDrafts(
  hf: HuggingFaceClient, store: SettingsStore, model: ModelCapabilities
): Promise<{ choices: DflashChoice[]; note: string }> {
  const target = dflashTarget(model);
  const targets = dflashTargets(model);
  const source = hfSourceForModel(getModelsDir(store.getConfig()), model.path)?.modelId;
  const local = new Set(hf.listLocalModels());
  const dir = path.dirname(model.path);
  for (const folder of [dir, path.join(dir, "dflash")]) {
    try {
      for (const name of fs.readdirSync(folder)) local.add(path.join(folder, name));
    } catch { /* Optional sibling folder. */ }
  }
  const choices: DflashChoice[] = [];
  for (const file of local) {
    if (!matchesDflashName(targets, file) || !isFirstGgufPart(file)) continue;
    try {
      const draft = readModelCapabilities(file);
      validateDflashDraft(model, draft);
      choices.push({ caps: draft, path: file, size: draft.fileSizeBytes || 0 });
    } catch { /* Wrong or incomplete GGUF. Manual browsing remains available. */ }
  }

  const repos = new Set<string>();
  const validRepo = (id: string) => /^[\w.-]+\/[\w.-]+$/.test(id) && !id.includes("..");
  if (source && validRepo(source)) repos.add(source);
  let incomplete = false;
  // Never send a local path or an arbitrary renamed file to Hub search:
  // the file name is searched only for a file downloaded from the Hub.
  const named = dflashModelName(model.name || "").toLowerCase();
  const queries = targets.filter(t => (source || t.toLowerCase() === named) &&
    /^[a-z0-9][a-z0-9.-]{2,100}$/i.test(t) && /\d/.test(t));
  if (queries.length) {
    const searches = await Promise.allSettled(queries.flatMap(t =>
      [hf.searchGgufModels(t, 20), hf.searchGgufModels(t + "-DFlash", 8)]));
    const wanted = targets.map(t => t.toLowerCase());
    for (const search of searches.reverse()) {
      if (search.status === "rejected") { incomplete = true; continue; }
      for (const { id } of search.value) {
        if (validRepo(id) && wanted.includes(dflashModelName(id).toLowerCase())) repos.add(id);
      }
    }
  }
  const listings = await Promise.allSettled([...repos].slice(0, 5).map(async repo => {
    const files = await hf.listGgufFiles(repo);
    return repoDflashDrafts(files)(targets)
      .filter(f => !choices.some(c => c.path === hf.localDestFor(repo, f.path)))
      .map(f => ({ repo, file: f }));
  }));
  const remote = listings.flatMap(result => {
    if (result.status === "fulfilled") return result.value;
    incomplete = true;
    return [];
  });
  // Bound header traffic even for large repositories. Unreadable headers
  // remain available with a file size, but cannot earn a recommendation.
  const candidates = remote.sort((a, b) => a.file.size - b.file.size).slice(0, 24);
  for (let i = 0; i < candidates.length; i += 4) {
    const batch = await Promise.all(candidates.slice(i, i + 4).map(async ({ repo, file }) => {
      const caps = await hf.probeDraft(file).catch(() => undefined);
      if (caps) {
        try { validateDflashDraft(model, caps); } catch { return; }
      }
      return { repo, path: file.path, size: file.size, caps };
    }));
    for (const choice of batch) if (choice) choices.push(choice);
  }
  const note = incomplete ? "Some Hugging Face listings were unavailable. Try again or choose a local GGUF."
    : choices.length ? "" : `No matching DFlash draft found for ${target}. You can choose a local GGUF.`;
  return { choices, note };
}

/** Download only the chosen draft. Re-list to validate ownership, sizes and digests on every part. */
export async function fetchDflashDraft(
  hf: HuggingFaceClient, store: SettingsStore, model: ModelCapabilities, choice: DflashChoice
): Promise<string | undefined> {
  if (!choice.repo) return choice.path;
  const { repo } = choice;
  const license = await hf.getModelLicense(repo);
  if (license.needsConfirm) {
    const ok = await vscode.window.showWarningMessage(
      `Download a DFlash draft from ${repo}?`, { modal: true, detail: license.summary }, "Download"
    );
    if (ok !== "Download") return;
  }
  const files = await hf.listGgufFiles(repo);
  const draft = listedGgufOwner(companionGgufFiles(files), choice.path);
  if (!draft || draft.size !== choice.size || !matchesDflashName(dflashTargets(model), draft.path) ||
      !remoteShardPaths(draft.path).every(part => files.some(f => f.path === part))) {
    throw new Error("The draft listing changed. Find drafts again.");
  }
  const dest = await enqueueHfParts(hf, store, repo, draft.path, files).done;
  invalidateModelLibraryCache();
  return dest;
}

function hfToken(store: SettingsStore): string | undefined {
  return resolveHfToken(store);
}

function enqueueHfFile(
  hf: HuggingFaceClient,
  store: SettingsStore,
  modelId: string,
  filePath: string,
  files?: HfFileHit[]
) {
  const meta = files?.find((f) => f.path === filePath);
  return downloadManager.enqueue({
    label: listingBaseName(filePath),
    dest: hf.localDestFor(modelId, filePath),
    url: meta?.url || huggingfaceUrl(`/${modelId}/resolve/main/${filePath}`),
    token: hfToken(store),
    expectedSize: meta?.size && meta.size > 0 ? meta.size : undefined,
    expectedSha256: meta?.sha256,
    gatedPageUrl: huggingfaceModelPage(modelId),
    modelId,
  });
}

type EnqueuedFile = ReturnType<typeof enqueueHfFile>;

/**
 * Queue every part of `filePath` — one job for a plain GGUF, one per shard for
 * a split one. `done` resolves to the first part's path once every part has
 * succeeded; when one fails the others pause (keeping their partials).
 */
function enqueueHfParts(
  hf: HuggingFaceClient,
  store: SettingsStore,
  modelId: string,
  filePath: string,
  files?: HfFileHit[]
): { label: string; jobs: EnqueuedFile[]; done: Promise<string> } {
  const parts = remoteShardPaths(filePath);
  const jobs = parts.map((part) => enqueueHfFile(hf, store, modelId, part, files));
  const done = Promise.all(jobs.map((j) => j.done)).then(
    (dests) => dests[0] || hf.localDestFor(modelId, parts[0]!),
    (e: unknown) => {
      for (const j of jobs) {
        downloadManager.pause(j.job.id);
      }
      throw e;
    }
  );
  done.catch(() => undefined);
  return { label: listingBaseName(parts[0]!), jobs, done };
}

async function enqueueModelAndCompanions(
  hf: HuggingFaceClient,
  store: SettingsStore,
  modelId: string,
  languagePath: string,
  files?: HfFileHit[],
  dflash?: HfFileHit
): Promise<string> {
  // Fetch the listing before queueing anything: its sizes and digests are what
  // stop a truncated or stale local file from being accepted as complete. If
  // it fails while a copy is on disk, say so rather than reuse it unchecked.
  const listing = files ?? (await listGgufFilesForReuse(hf, modelId, languagePath));
  const model = enqueueHfParts(hf, store, modelId, languagePath, listing);
  const extras: ReturnType<typeof enqueueHfParts>[] = [];
  const mm = listing ? preferredMmprojFile(listing) : undefined;
  if (mm) {
    extras.push(enqueueHfParts(hf, store, modelId, mm.path, listing));
  }
  const mtp = listing ? preferredMtpDraftFile(listing, languagePath) : undefined;
  if (mtp) {
    extras.push(enqueueHfParts(hf, store, modelId, mtp.path, listing));
  }
  if (dflash) {
    extras.push(enqueueHfParts(hf, store, modelId, dflash.path, listing));
  }
  // Companions are optional: a gated or missing mmproj / MTP file must not
  // throw away a finished language model.
  const companions = Promise.allSettled(extras.map((j) => j.done));
  let dest: string;
  try {
    dest = await model.done;
  } catch (e) {
    // One shard failed: the model cannot load, so stop spending bandwidth on
    // the rest. Pause keeps their partial files for a later resume.
    for (const j of [...model.jobs, ...extras.flatMap((x) => x.jobs)]) {
      downloadManager.pause(j.job.id);
    }
    throw e;
  }
  const failed = (await companions).flatMap((r, i) =>
    r.status === "rejected" ? [`${extras[i]!.label}: ${r.reason instanceof Error ? r.reason.message : String(r.reason)}`] : []
  );
  if (failed.length) {
    void vscode.window.showWarningMessage(
      `Model downloaded, but ${failed.length === 1 ? "a companion file" : `${failed.length} companion files`} failed: ${failed.join("; ")}`
    );
  }
  return dest;
}

/**
 * Download a GGUF chosen in the library, or resume one from any of its parts
 * (an interrupted `-00002-of-00002` maps to the model it belongs to).
 * Progress stays on the library rows.
 * Returns the language-model path, or undefined when the file was a companion.
 */
export async function downloadGgufSelection(
  hf: HuggingFaceClient,
  store: SettingsStore,
  modelId: string,
  filePath: string,
  includeDraft?: { path: string; size: number }
): Promise<string | undefined> {
  const files = await hf.listGgufFiles(modelId);
  const picker = downloadPickerFiles(files);
  const picked = listedGgufOwner(picker.files, filePath);
  if (picked && !picker.companionOnly) {
    // Resolve against the fresh listing, never a URL supplied by the panel.
    const draft = includeDraft && repoDflashDrafts(files)(dflashModelName(picked.path))
      .find(f => f.path === includeDraft.path && f.size === includeDraft.size);
    if (includeDraft && !draft) throw new Error("The matching DFlash draft changed. Reopen the repository and choose again.");
    return enqueueModelAndCompanions(hf, store, modelId, picked.path, files, draft);
  }
  // A projector / drafter: from a companion-only repo it is attached; one
  // resumed from a repo with language models is only completed on disk.
  const companion = picked || listedGgufOwner(companionGgufFiles(files), filePath);
  if (!companion) {
    throw new Error("That GGUF is no longer listed in the repo.");
  }
  // Attach only once every part is on disk.
  const dest = await enqueueHfParts(hf, store, modelId, companion.path, files).done;
  if (picker.companionOnly) {
    const role = await attachDownloadedCompanion(store, dest, companion.path, files);
    if (role === "dflash") {
      // A library download names no target model, so nothing was attached.
      void vscode.window.showInformationMessage(
        `Downloaded DFlash draft ${listingBaseName(dest)}. Select its target model, choose DFlash under Speculative decoding, then Find matching drafts to attach it.`
      );
    }
  }
  return undefined;
}

/**
 * One-click download of the curated starter GGUF via the HF resolve URL
 * (no browse/search). Reuses an existing local copy if present.
 */
export async function downloadStarterModel(
  hf: HuggingFaceClient,
  store: SettingsStore
): Promise<string | undefined> {
  const dest = await enqueueModelAndCompanions(
    hf,
    store,
    STARTER_MODEL.repoId,
    STARTER_MODEL.filePath
  );

  await store.applySelectedModel(dest, { attachMmproj: true });
  return dest;
}
