/**
 * Placement buttons of the Model card: where the projector and a separate draft
 * model run (Auto, one GPU, or RAM), and whether drafting is on. Pure logic; the
 * settings stay in the Advanced controls that sidebar.ts reads and writes.
 */
import { clampMainGpu, effectiveTensorSplitShares, gpuFullLabel, gpuLabel, type SidebarGpu } from './gpuSplit';

/** "auto", "ram", or a llama.cpp device id such as "Vulkan1". */
export type Placement = string;

export interface PlaceButton {
  /** A placement, "off" / "on" for drafting, or "menu" for the folded GPU list. */
  value: string;
  label: string;
  title: string;
  /** "on" = chosen, "auto" = the card Auto currently uses. */
  state: '' | 'on' | 'auto';
}

/** Below this many GPUs every card gets its own button; from here on they fold into a menu. */
const FOLD_FROM = 3;

/** Short button labels: "RX 9070" → "9070"; "GPU 0", "GPU 1" when the names do not tell cards apart. */
export function cardLabels(gpus: SidebarGpu[]): string[] {
  const names = gpus.map((g, i) => gpuLabel(g, i).replace(/^(?:RX|RTX|GTX|Arc)\s+(?=\S)/i, ''));
  return new Set(names).size === names.length ? names : names.map((_, i) => 'GPU ' + i);
}

/** GPU indexes a draft on Auto uses: the main GPU, or every card the model is split across. */
export function draftAutoTargets(gpus: SidebarGpu[], splitMode: string, mainGpu: unknown, tensorSplit: string): number[] {
  const hits = effectiveTensorSplitShares(tensorSplit, gpus, splitMode, mainGpu)
    .map((share, i) => (share > 0 ? i : -1)).filter((i) => i >= 0);
  return hits.length ? hits : [clampMainGpu(mainGpu, gpus.length)];
}

export function projectorPlacement(onGpu: boolean, device: string, supported: boolean): Placement {
  if (!onGpu || (supported && device === 'none')) return 'ram';
  return (supported && device) || 'auto';
}

export function draftPlacement(gpuLayers: number, device: string, supported: boolean): Placement {
  if (!(gpuLayers > 0) || (supported && device === 'none')) return 'ram';
  return (supported && device) || 'auto';
}

/** Draft settings for a placement. Builds without --spec-draft-device can still keep the draft in RAM with 0 GPU layers. */
export function draftPlacementSettings(
  to: Placement,
  gpuLayers: number,
  device: string,
  supported: boolean
): { gpuLayers: number; device: string } {
  if (!supported) return { gpuLayers: to === 'ram' ? 0 : gpuLayers > 0 ? gpuLayers : 99, device };
  return { gpuLayers: gpuLayers > 0 ? gpuLayers : 99, device: to === 'ram' ? 'none' : to === 'auto' ? '' : to };
}

export function placementButtons(opts: {
  gpus: SidebarGpu[];
  /** Current placement, or '' when nothing is selected (drafting is off). */
  value: Placement;
  /** The llama.cpp build can place this model on a chosen device. */
  supported: boolean;
  autoTargets: number[];
  autoTitle: string;
}): PlaceButton[] {
  const { gpus, value, supported, autoTargets } = opts;
  const known = gpus.some((g) => g.llamaDeviceId === value);
  const pinned = !!value && value !== 'auto' && value !== 'ram';
  const ram: PlaceButton = { value: 'ram', label: 'RAM', title: 'System RAM. Frees VRAM, but runs on the CPU.', state: value === 'ram' ? 'on' : '' };
  // A saved device that is gone stays visible, because llama-server would refuse to start with it.
  const missing: PlaceButton[] = pinned && !known
    ? [{ value, label: value, title: value + ' is not available. Choose another device.', state: 'on' }] : [];

  if (!supported || gpus.length < 2 || !gpus.every((g) => g.llamaDeviceId)) {
    const title = !supported && gpus.length > 1 ? 'GPU. Update llama.cpp to choose a card.' : 'GPU';
    return [{ value: 'auto', label: 'GPU', title, state: value === 'auto' || (pinned && known) ? 'on' : '' }, ...missing, ram];
  }

  const labels = cardLabels(gpus);
  const auto: PlaceButton = { value: 'auto', label: 'Auto', title: opts.autoTitle, state: value === 'auto' ? 'on' : '' };
  const hit = (i: number) => value === 'auto' && autoTargets.includes(i);
  if (gpus.length < FOLD_FROM) {
    const cards = gpus.map((g, i): PlaceButton => ({
      value: g.llamaDeviceId!,
      label: labels[i],
      title: gpuFullLabel(g, i) + (hit(i) ? '. Used by Auto.' : ''),
      state: value === g.llamaDeviceId ? 'on' : hit(i) ? 'auto' : '',
    }));
    return [auto, ...cards, ...missing, ram];
  }
  const at = gpus.findIndex((g) => g.llamaDeviceId === value);
  const label = at >= 0 ? labels[at]
    : value !== 'auto' ? 'GPU'
      : autoTargets.length === 1 ? labels[autoTargets[0]] : 'Split';
  return [
    auto,
    { value: 'menu', label: label + ' ▾', title: 'Choose a GPU', state: at >= 0 ? 'on' : value === 'auto' ? 'auto' : '' },
    ...missing,
    ram,
  ];
}

/** Off first, then where the draft runs, or just On when there is nothing to place. */
export function draftingButtons(on: boolean, placement: PlaceButton[] | undefined): PlaceButton[] {
  return [
    { value: 'off', label: 'Off', title: 'No drafting. The method and placement are kept.', state: on ? '' : 'on' },
    ...(placement ?? [{ value: 'on', label: 'On', title: 'Turn drafting on', state: on ? 'on' as const : '' as const }]),
  ];
}

const MODE_LABELS: Record<string, string> = {
  mtp: 'MTP', dflash: 'DFlash', ngram: 'N-gram', 'ngram-mtp': 'N-gram + MTP', 'ngram-dflash': 'N-gram + DFlash',
};
export const draftModeLabel = (mode: string): string => MODE_LABELS[mode] || mode;
export const modeUsesDflash = (mode: string): boolean => mode === 'dflash' || mode === 'ngram-dflash';
export const modeUsesMtp = (mode: string): boolean => mode === 'mtp' || mode === 'ngram-mtp';

/** The method to turn back on: the last one used if this model can still run it, else the best one available, else ''. */
export function resumeDraftMode(last: string, has: { mtp: boolean; dflash: boolean }): string {
  if (MODE_LABELS[last] && (!modeUsesMtp(last) || has.mtp) && (!modeUsesDflash(last) || has.dflash)) return last;
  return has.dflash ? 'dflash' : has.mtp ? 'mtp' : '';
}
