import type { LlamaLoadSettings, RequestSettings, SettingsStore } from "@llama-aio/core";

/** Unsaved edits, kept while another profile is looked at. Key: model and profile. */
export type ParkedEdits = Map<string, { load: LlamaLoadSettings; request?: RequestSettings }>;

/**
 * Select a profile. ←→ passes through every profile on the way, so edits to
 * the one being left are parked and come back with it. Returns a status line.
 */
export async function switchProfile(
  store: SettingsStore,
  parked: ParkedEdits,
  id: string,
  cpuOnly: boolean
): Promise<string | undefined> {
  const from = store.getProfilesView();
  if (!from || from.active === id) {
    return undefined;
  }
  const result = await store.selectProfile(id, { cpuOnly });
  if (!result) {
    return "This profile no longer exists.";
  }
  const { model, load, request, generalRequest } = result.before;
  const key = (profile: string) => `${model}\n${profile}`;
  if (result.edited) {
    parked.set(key(from.active), { load, request: generalRequest ? request : undefined });
  } else {
    parked.delete(key(from.active));
  }
  const name = store.getProfilesView()?.activeName ?? "";
  const edits = parked.get(key(id));
  if (edits) {
    parked.delete(key(id));
    await store.updateLoadSettings(edits.load);
    if (edits.request && store.getProfilesView()?.items.find((p) => p.id === id)?.request) {
      await store.updateRequestSettings(edits.request);
    }
    return `Profile ${name}, with your unsaved edits. F12 reloads the server.`;
  }
  return result.edited
    ? `Profile ${name}. Unsaved edits to ${from.activeName} come back when you return to it.`
    : `Profile ${name}. F12 reloads the server.`;
}
