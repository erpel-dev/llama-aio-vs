/**
 * Hugging Face downloads for the sidebar library and the starter model.
 */
import * as vscode from "vscode";
import {
  attachDownloadedCompanion,
  companionGgufFiles,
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
  type SettingsStore,
} from "@llama-aio/core";

export { HuggingFaceClient, STARTER_MODEL };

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
  files?: HfFileHit[]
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
  filePath: string
): Promise<string | undefined> {
  const files = await hf.listGgufFiles(modelId);
  const picker = downloadPickerFiles(files);
  const picked = listedGgufOwner(picker.files, filePath);
  if (picked && !picker.companionOnly) {
    return enqueueModelAndCompanions(hf, store, modelId, picked.path, files);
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
    await attachDownloadedCompanion(store, dest, companion.path, files);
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
