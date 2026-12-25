import { sameModelFile } from "./processIdentity";
import type { ProcessManager } from "./processManager";
import { normalizeLoadSettingsForCpuBackend } from "./serverArgs";
import type { SettingsStore } from "./settings";
import { diffLoadSettings } from "./settingsDiff";
import type { LlamaLoadSettings } from "./types";

/** Loaded adapters run at the strengths these settings ask for. Added and removed files are not looked at. */
export function loraStrengthsApplied(launched: Partial<LlamaLoadSettings> | undefined, wanted: LlamaLoadSettings): boolean {
  return (launched?.loraAdapters ?? []).every(live => {
    const want = wanted.loraAdapters.find(a => sameModelFile(a.path, live.path));
    return !want || (want.enabled === live.enabled && want.scale === live.scale);
  });
}

/**
 * Send adapter strengths that a profile change brought along, which needs no
 * reload. When the server does not take them, the saved strengths go back to
 * what it runs, so the profile shows as edited instead of as running. With
 * other changes pending they stay: the reload applies them.
 * Returns the error, if any.
 */
export async function applyProfileLora(
  store: Pick<SettingsStore, "getState" | "updateLoadSettings">,
  server: Pick<ProcessManager, "getLaunchedConfig" | "applyLoraScales" | "isCpuBackend">
): Promise<string | undefined> {
  const launched = server.getLaunchedConfig();
  const wanted = store.getState();
  if (!launched?.loadSettings || !sameModelFile(launched.modelPath, wanted.selectedModelPath) ||
      loraStrengthsApplied(launched.loadSettings, wanted.loadSettings)) return undefined;
  try {
    await server.applyLoraScales();
    return undefined;
  } catch (e) {
    const reason = e instanceof Error ? e.message : String(e);
    const state = store.getState();
    const live = server.getLaunchedConfig();
    const same = server.isCpuBackend() ? normalizeLoadSettingsForCpuBackend : (load: LlamaLoadSettings) => load;
    if (!live?.loadSettings || state.selectedModelPath !== wanted.selectedModelPath ||
        diffLoadSettings(same(live.loadSettings), same(state.loadSettings)).length) {
      return `The running server did not take the LoRA strengths. Reload applies them: ${reason}`;
    }
    await store.updateLoadSettings({ loraAdapters: state.loadSettings.loraAdapters.map(a => {
      const runs = live.loadSettings!.loraAdapters.find(l => sameModelFile(l.path, a.path));
      return runs ? { ...a, scale: runs.scale, enabled: runs.enabled } : a;
    }) });
    return `The running server did not take the LoRA strengths, so the old ones stay: ${reason}`;
  }
}
