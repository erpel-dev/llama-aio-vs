/**
 * Llama AIO sidebar webview. Bundled by esbuild to out/webview/sidebar.js and
 * loaded by SettingsViewProvider with a nonce CSP. Messages to the extension
 * are typed by ./protocol, so a renamed or misspelled message fails the build.
 */
import { $, vscode } from "./api";
import { normalizeServerUrl, originOf } from "@llama-aio/core/serverUrl";
import type { ProfileAction, ToWebviewMessage } from "./protocol";
import { escAttr, escText, fmtBytes, fmtEta, fmtNum, fmtParams, fmtRate, fmtServerRate, fmtTokK, fmtTokShort, fmtUptime, friendlyNetworkError, pickNum, promptEtaSeconds } from "./format";
import {
  clampMainGpu,
  denseFfnShareOf,
  gpuFullLabel,
  gpuLabel,
  isLegacyGpu0FirstSplit,
  mainWeightShareFromSplitLive,
  moeExpertShareOf,
  tensorSplitForMainShare,
  tensorSplitForTargetWeightShareLive,
  tensorSplitShares,
} from "./gpuSplit";
import {
  draftAutoTargets,
  draftingButtons,
  draftModeLabel,
  draftPlacement,
  draftPlacementSettings,
  modeUsesDflash,
  modeUsesMtp,
  placementButtons,
  projectorPlacement,
  resumeDraftMode,
  type PlaceButton,
} from "./devicePicker";
import { sparklineSvg } from "./perfChart";
import {
  lib,
  applyLibraryDraft,
  applyLibraryHfMessage,
  allLibraryGroups,
  closeLibraryMenu,
  findLibraryQuant,
  fitText,
  isLfm3AudioIdentity,
  onLibraryClick,
  openLibraryMenu,
  refreshLibrarySum,
  recheckDraftPanel,
  refreshDraftPanel,
  resetLibraryNavigation,
  renderLibraryDialog,
  renderLibraryFilters,
  renderLibraryJobs,
  renderLibraryList,
  renderLibraryPartials,
  selectLibraryPath,
  shortModelLabel,
  startLibrarySearch,
} from "./library";
import { applyUpdateMessage, checkForUpdates, onUpdateClick, onUpdateInput, renderUpdates, upd } from "./updates";



let memInputs = null;
let gpuInfos = [];
let mtpSidecarPath = '';
let backendOptionsCache = [];
let modelIsMoe = false;
let modelBlockCount = 128;
let cpuLogicalCores = 64;
let moeHintDefault = 'Number of layers to force experts onto CPU (--n-cpu-moe). Only applies to MoE models.';
let ffnHintDefault = 'Number of layers to force dense FFN weights onto CPU (--n-cpu-ffn). Only applies to dense (non-MoE) models.';
let suppressBackendChange = false;
let activeBackendId = '';
let serverRunning = false;
let foundServers = [];
let configDirty = false;
let serverStarting = false;
let lastEndpoint = '';
let lastPid;
let saveLoadTimer = null;
let updateCheck: { latestTag?: string; installedTag?: string; updateAvailable: boolean; checkFailed: boolean; pending: boolean; noMatchingBuild?: string } =
  { latestTag: undefined, installedTag: undefined, updateAvailable: false, checkFailed: false, pending: true };
let llamaInstall = null;
/** Settings the running server has not picked up yet ({ label, from, to }). */
let pendingChanges = [];
let lastPayload = null;
/**
 * True once applyState has filled the form. Before that every input is empty,
 * and reading it would persist minimum values for every setting.
 */
let formReady = false;
/** "sidebar" or "advanced" (the editor tab); both run this script. */
const VIEW = document.body.classList.contains('view-advanced') ? 'advanced' : 'sidebar';
/**
 * Load settings as last received from the host. Saves send only what this
 * page changed since then, so the sidebar and the Advanced tab can never
 * overwrite each other's edits with stale values.
 */
let appliedLoad: Record<string, any> = {};
/**
 * What the form showed after the last refresh or save. A control that differs
 * holds an edit that is not saved yet, which a refresh must not overwrite.
 */
let shownLoad: Record<string, any> = {};
let shownRequest: Record<string, any> = {};
/** Model and profile the form was filled for. Another one replaces every control, the focused one too. */
let shownFor = '';
let rebinding = false;
function changedKeys(cur: Record<string, any>, before: Record<string, any>) {
  return Object.fromEntries(Object.entries(cur).filter(([k, v]) => JSON.stringify(v) !== JSON.stringify(before[k])));
}
/** Settings a control writes, where that is not the one it is named after. */
const CONTROL_KEYS: Record<string, string[]> = {
  ropeBaseAuto: ['ropeFreqBase'], ropeScaleAuto: ['ropeFreqScale'], seedRandom: ['seed'],
  reasoningBudgetUnlimited: ['reasoningBudget'], mainGpu: ['mainGpu', 'tensorSplit'],
  cacheTypeK: ['cacheTypeK', 'cacheTypeV'], cacheTypeV: ['cacheTypeK', 'cacheTypeV'], kvTypesLinked: ['cacheTypeK', 'cacheTypeV'],
};
/** Send what is not saved yet, before an action that builds on it. */
function flushEdits() {
  clearTimeout(saveLoadTimer);
  clearTimeout(saveRequestTimer);
  saveLoadTimer = saveRequestTimer = null;
  if (!formReady) return;
  const changes = loadChanges();
  if (Object.keys(changes).length) vscode.postMessage({ type: 'saveLoad', payload: changes, silent: true });
  saveRequestNow();
}
function loadChanges() {
  const cur = readLoad();
  shownLoad = cur;
  const out = {};
  for (const k of Object.keys(cur)) {
    if (JSON.stringify(cur[k]) !== JSON.stringify(appliedLoad[k])) out[k] = cur[k];
  }
  appliedLoad = { ...appliedLoad, ...out };
  return out;
}
/** True once any request on the current target completed (perf history). */
let sawCompletedReply = false;
/** Whether the Get started checklist is showing (it then owns the next action). */
let setupVisible = false;
/** The test composer or its most recent result, kept until the user clicks Done. */
let testState = null;
let testDismissed = false;
let lastMemoryView = null;
let loadDefaults = {};
/** "Custom" GPU layers stays open while the user works with the slider. */
let nglCustomOpen = false;

let remoteMode = false;
let connectOpen = false;
let remoteInfo = null;
let remoteHint = '';
let nextRetryAt = 0;
let probeTimer = null;
let probeRequestId = 0;
let draftApiKeyOrigin: string | undefined;
let renderedServers = '';
let renderedLoraRows = '';
const submittedLoraEdits = new Set<number>();
let explicitConnectServers = null;
let connectScanRequestId = 0;


function setConnectOpen(open, prefill?) {
  connectOpen = !!open;
  if (!connectOpen) {
    explicitConnectServers = null;
    connectScanRequestId++;
  }
  document.body.classList.toggle('connect-open', connectOpen);
  const form = $('connectForm');
  if (form) form.classList.toggle('hidden', !connectOpen);
  if (connectOpen && prefill) {
    $('remoteUrlInput').value = prefill.url || '';
    $('remoteLabelInput').value = prefill.label || '';
  }
  if (!connectOpen || prefill) {
    clearDraftApiKey();
    $('remoteKeyHint').textContent = '';
  }
  const card = $('remoteModelCard');
  if (card) card.classList.toggle('hidden', !remoteMode || connectOpen);
  renderFoundServers();
  scheduleProbe();
}

function renderProbeList(info, error, label) {
  const list = $('probeList');
  if (!list) return;
  list.textContent = '';
  if (error) {
    const row = document.createElement('div');
    row.className = 'probe-row';
    row.textContent = error;
    list.appendChild(row);
    return;
  }
  if (label) {
    const status = document.createElement('strong');
    status.textContent = label;
    list.appendChild(status);
  }
  const probes = (info && info.probes) || [];
  probes.forEach(function (p) {
    const row = document.createElement('div');
    row.className = 'probe-row';
    const mark = document.createElement('span');
    mark.className = 'mark ' + (p.ok === true ? 'ok' : p.ok === false ? 'bad' : 'no');
    mark.textContent = p.ok === true ? '✓' : p.ok === false ? '✕' : '–';
    const grow = document.createElement('span');
    grow.className = 'grow';
    grow.textContent = p.detail || '';
    const pathEl = document.createElement('span');
    pathEl.className = 'path';
    pathEl.textContent = p.path || '';
    row.appendChild(mark);
    row.appendChild(grow);
    row.appendChild(pathEl);
    list.appendChild(row);
  });
}

function renderRemoteModel() {
  const card = $('remoteModelCard');
  if (!card) return;
  card.classList.toggle('hidden', !remoteMode || connectOpen);
  const info = remoteInfo || {};
  const name = info.modelId || (lastPayload && lastPayload.remoteUrl ? 'Waiting for the server…' : '—');
  const nameEl = $('remoteModelName');
  if (nameEl) {
    nameEl.textContent = name;
    // The header already names a reported model; the card adds its facts.
    nameEl.classList.toggle('hidden', !!info.modelId);
  }
  const sub = $('remoteModelSub');
  if (sub) {
    sub.textContent = info.state === 'auth' ? 'partial' : (lastPayload && lastPayload.remoteLabel) || '';
  }
  $('showRouterModels').checked = lastPayload?.showRouterModels === true;
  $('routerModelsHint').textContent = info.isLlamaRouter ? 'Models may load when used for chat.' : 'Applies to llama.cpp router connections.';
  const chips = $('remoteChips');
  if (chips) {
    chips.textContent = '';
    const bits = [];
    if (info.modelParams) bits.push(fmtParams(info.modelParams));
    if (info.modelSizeBytes) bits.push(fmtBytes(info.modelSizeBytes));
    if (info.trainedContext) bits.push('trained ' + fmtTokShort(info.trainedContext) + ' ctx');
    if (info.slotContext || info.servedContext) bits.push('served ' + fmtTokShort(info.slotContext || info.servedContext) + ' ctx');
    if (info.vision) bits.push('vision');
    bits.forEach(function (text) {
      const chip = document.createElement('span');
      chip.className = 'chip';
      chip.textContent = text;
      chips.appendChild(chip);
    });
  }
  const pathEl = $('remoteModelPath');
  if (pathEl) {
    // A remote path is long and only meaningful on that machine: show the
    // file name, keep the full path in the tooltip.
    const full = String(info.modelPath || '');
    const file = full.split(/[\\/]/).pop() || '';
    pathEl.textContent = file && file !== info.modelId ? file : '';
    pathEl.title = full ? 'On ' + ((lastPayload && lastPayload.remoteLabel) || 'the server') + ': ' + full : '';
  }
  const hint = $('remoteModelHint');
  if (hint) {
    if (info.isLlamaCpp === false && (info.state === 'ready' || info.state === 'limited')) {
      hint.textContent = info.vision
        ? 'This server is not llama.cpp, but it reads pictures. Chat and vision work; slots and the overthinking penalty stay off.'
        : 'This server is not llama.cpp. Chat works; slots, vision, and the overthinking penalty stay off.';
    } else if (info.state === 'auth') {
      hint.textContent = 'Slots, context, and vision need the API key (/props).';
    } else if (info.lastKnownModel) {
      hint.textContent = 'Last known model and context. Waiting for the server to report a loaded model.';
    } else if (info.state === 'no-model') {
      hint.textContent = 'Load a model in Strata to use chat.';
    } else if (info.state === 'unreachable') {
      hint.textContent = info.modelId ? 'Last model this server reported.' : '';
    } else if (lastPayload && lastPayload.remoteLabel) {
      hint.textContent = 'Context, GPU layers, and KV cache are set by whoever starts llama-server on ' + lastPayload.remoteLabel + '.';
    } else {
      hint.textContent = '';
    }
  }
}

function renderRemoteStatus() {
  const info = remoteInfo || {};
  const state = info.state || 'connecting';
  let kind = 'starting';
  let label = 'Connecting…';
  if (state === 'ready') { kind = 'ok'; label = 'Connected'; }
  else if (state === 'busy') { kind = 'ok'; label = 'Connected · busy'; }
  else if (state === 'limited') { kind = 'ok'; label = 'Connected · limited'; }
  else if (state === 'loading') { kind = 'starting'; label = 'Loading model'; }
  else if (state === 'no-model') { kind = 'starting'; label = 'No model loaded'; }
  else if (state === 'auth') { kind = 'dirty'; label = 'API key required'; }
  else if (state === 'unreachable') { kind = 'error'; label = 'Not reachable'; }
  setServerCardKind(kind);
  const line = $('statusLine');
  const dot = $('statusDot');
  const text = $('statusText');
  if (line) line.className = 'status-line ' + kind;
  if (dot) dot.className = 'dot ' + (state === 'loading' || state === 'connecting' ? 'starting' : kind);
  if (text) text.textContent = label;
  const meta = $('statusMeta');
  const endpoint = (info.url || (lastPayload && lastPayload.endpoint) || '');
  if (meta) {
    meta.innerHTML = '';
    const label = lastPayload && lastPayload.remoteLabel && lastPayload.remoteLabel !== endpoint ? String(lastPayload.remoteLabel) : '';
    if (endpoint) {
      const a = document.createElement('a');
      a.className = 'endpoint';
      a.href = endpoint;
      a.setAttribute('data-url', endpoint);
      // One short line: the user's name for the server (or host:port); the URL is the tooltip.
      let host = endpoint;
      try { host = new URL(endpoint).host; } catch (e) { /* keep the raw text */ }
      a.textContent = label || host;
      a.title = endpoint;
      a.addEventListener('click', function (e) {
        e.preventDefault();
        vscode.postMessage({ type: 'openExternal', url: endpoint });
      });
      meta.appendChild(a);
    }
    const bits = [];
    if (typeof info.rttMs === 'number') bits.push(info.rttMs + ' ms');
    else if (state === 'unreachable' && nextRetryAt) {
      const sec = Math.max(0, Math.round((nextRetryAt - Date.now()) / 1000));
      bits.push(sec ? 'next try in ' + sec + ' s' : 'retrying…');
    }
    if (bits.length) meta.appendChild(document.createTextNode((endpoint ? ' · ' : '') + bits.join(' · ')));
  }
  const modelEl = $('srvModel');
  if (modelEl) {
    modelEl.textContent = state === 'loading'
      ? 'Waiting for ' + ((lastPayload && lastPayload.remoteLabel) || 'the server') + '…'
      : (info.modelId || 'No model reported yet');
    modelEl.title = info.modelPath || '';
  }
  const sumEl = $('srvSummary');
  if (sumEl) {
    const bits = [];
    if (info.slotContext) bits.push(fmtTokShort(info.slotContext) + ' per slot');
    const slotsKnown = typeof info.slotsTotal === 'number' && info.slotsTotal > 0 && typeof info.slotsBusy === 'number';
    if (slotsKnown) bits.push(info.slotsBusy + '/' + info.slotsTotal + ' busy');
    else if (info.totalSlots) bits.push(info.totalSlots + (info.totalSlots === 1 ? ' slot' : ' slots'));
    if (info.requestsDeferred > 0) bits.push(info.requestsDeferred + ' queued');
    if (info.vision) bits.push('vision');
    if (state === 'auth') bits.push('model name from public /v1/models');
    if (state === 'limited') bits.push('OpenAI-compatible · not llama.cpp');
    sumEl.textContent = bits.join(' · ');
    sumEl.title = [
      info.slotContext ? fmtTokShort(info.slotContext) + ' context window per slot' : '',
      info.totalSlots ? info.totalSlots + ' slots' : '',
      info.buildInfo ? 'llama.cpp ' + String(info.buildInfo).split('-')[0] : '',
    ].filter(Boolean).join(' · ');
    sumEl.classList.toggle('hidden', !bits.length);
  }
  const perfEl = $('srvPerf');
  const hasSlots = typeof info.slotsTotal === 'number' && info.slotsTotal > 0 && typeof info.slotsBusy === 'number';
  const hasMetrics = typeof info.requestsProcessing === 'number'
    || typeof info.requestsDeferred === 'number'
    || typeof info.serverGenTokPerSec === 'number'
    || typeof info.serverPromptTokPerSec === 'number';
  const perfBits = [];
  if (hasSlots) perfBits.push(info.slotsBusy + '/' + info.slotsTotal + ' slots busy');
  else if (typeof info.requestsProcessing === 'number') perfBits.push(info.requestsProcessing + ' running');
  if (info.requestsDeferred > 0) perfBits.push(info.requestsDeferred + ' queued');
  if (perfEl) {
    // Slots and queue are on the summary line; only show this without /slots.
    const extra = hasSlots ? [] : perfBits;
    perfEl.textContent = extra.join(' · ');
    perfEl.classList.toggle('hidden', !extra.length);
  }
  const load = $('remoteLoad');
  if (load) load.classList.toggle('hidden', !(hasSlots || hasMetrics));
  const loadSum = $('remoteLoadSum');
  if (loadSum) {
    // Collapsed by default: the summary says what is inside.
    const gen = fmtServerRate(info.serverGenTokPerSec);
    loadSum.textContent = [hasSlots ? info.slotsBusy + '/' + info.slotsTotal + ' busy' : '', gen ? gen + ' tok/s' : '', 'all clients']
      .filter(Boolean).join(' · ');
  }
  const loadLabel = $('remoteLoadLabel');
  const loadCount = $('remoteLoadCount');
  const loadBar = $('remoteLoadBar');
  const loadFill = $('remoteLoadFill');
  if (loadLabel) {
    loadLabel.textContent = hasSlots ? 'Slots busy' : 'Requests running';
    if (loadLabel.parentElement) loadLabel.parentElement.classList.toggle('hidden', !(hasSlots || typeof info.requestsProcessing === 'number'));
  }
  if (hasSlots) {
    if (loadCount) loadCount.textContent = info.slotsBusy + ' / ' + info.slotsTotal;
    if (loadBar) {
      loadBar.classList.toggle('hidden', false);
      loadBar.classList.toggle('warn', info.slotsBusy >= info.slotsTotal);
    }
    if (loadFill) {
      const pct = Math.max(0, Math.min(100, (info.slotsBusy / info.slotsTotal) * 100));
      loadFill.style.width = pct + '%';
    }
  } else {
    if (loadCount) loadCount.textContent = typeof info.requestsProcessing === 'number' ? String(info.requestsProcessing) : '';
    if (loadBar) loadBar.classList.add('hidden');
  }
  const rates = $('remoteLoadRates');
  if (rates) {
    const bits = [];
    const gen = fmtServerRate(info.serverGenTokPerSec);
    const prompt = fmtServerRate(info.serverPromptTokPerSec);
    if (gen) bits.push('gen ' + gen + ' tok/s');
    if (prompt) bits.push('prompt ' + prompt + ' tok/s');
    if (info.requestsDeferred > 0) bits.push(info.requestsDeferred + ' waiting');
    rates.textContent = bits.length ? (gen || prompt ? 'Server-wide ' : '') + bits.join(' · ') : '';
  }
  const strip = $('remoteStrip');
  const actions = $('remoteActions');
  const primary = $('remotePrimaryBtn');
  const secondary = $('remoteSecondaryBtn');
  let stripText = '';
  let stripKind = '';
  let stripLead = '';
  if (state === 'auth') {
    stripKind = 'warn';
    stripText = (info.error && info.error.message) || 'The server rejected the request (401).';
    if (remoteHint) stripText += ' ' + remoteHint;
  } else if (state === 'loading') {
    stripKind = 'info';
    stripText = 'The server is up but still loading a model (/health 503). Copilot requests fail fast until it is ready.';
  } else if (state === 'unreachable') {
    stripKind = 'bad';
    stripText = ((info.error && info.error.message) || 'Not reachable.') + (remoteHint ? ' ' + remoteHint : '');
  } else if (state === 'limited') {
    stripKind = 'info';
    stripText = info.vision
      ? 'Chat and vision work. llama.cpp extras (slot inspection, overthinking penalty) stay off because /props did not answer.'
      : 'Chat works. llama.cpp extras (slot inspection, vision, overthinking penalty) are off because /props did not answer.';
  } else if (state === 'busy') {
    stripKind = 'warn';
    stripLead = 'Shared server.';
    const full = hasSlots && info.slotsBusy >= info.slotsTotal;
    stripText = full
      ? 'Other clients are using every slot. Your next request waits in the server\'s queue, so expect slower first tokens.'
      : 'Requests are waiting in the server\'s queue, so expect slower first tokens.';
  }
  if (strip) {
    strip.className = 'remote-strip' + (stripKind ? ' ' + stripKind : '') + (stripText ? '' : ' hidden');
    strip.textContent = '';
    if (stripText) {
      if (stripLead) {
        const lead = document.createElement('span');
        lead.className = 'lead';
        lead.textContent = stripLead + ' ';
        strip.appendChild(lead);
      }
      strip.appendChild(document.createTextNode(stripText));
    }
  }
  if (actions && primary && secondary) {
    const show = state === 'auth' || state === 'unreachable';
    actions.classList.toggle('hidden', !show);
    if (state === 'auth') {
      primary.textContent = 'Set API key…';
      primary.dataset.action = 'setApiKey';
      secondary.textContent = 'Edit connection';
      secondary.dataset.action = 'edit';
    } else if (state === 'unreachable') {
      primary.textContent = 'Retry now';
      primary.dataset.action = 'retry';
      secondary.textContent = 'Edit connection';
      secondary.dataset.action = 'edit';
    }
  }
  const hint = $('dirtyHint');
  if (hint) hint.classList.add('hidden');
  renderRemoteModel();
}

function applyRemoteChrome(payload) {
  const wasRemote = remoteMode;
  remoteMode = !!(payload && payload.serverMode === 'remote');
  document.body.classList.toggle('remote-mode', remoteMode);
  // Only a switch into remote mode closes the form (e.g. another window connected).
  // Periodic status pushes arrive while remote, and closing on those made the
  // "Edit connection" form vanish mid-edit.
  if (remoteMode && !wasRemote && connectOpen) setConnectOpen(false);
  if (typeof syncChatTemplateUi === 'function') syncChatTemplateUi();
  if (payload && payload.remote) remoteInfo = payload.remote;
  else if (!remoteMode) remoteInfo = null;
  remoteHint = (payload && payload.remoteHint) || '';
  nextRetryAt = (payload && payload.nextRetryAt) || 0;
  const card = $('remoteModelCard');
  if (card) card.classList.toggle('hidden', !remoteMode || connectOpen);
  if (remoteMode && !connectOpen) renderRemoteStatus();
  else if (!remoteMode) clearRemoteStatus();
}

/**
 * Only renderRemoteStatus fills the remote error strip, its Retry / Edit
 * buttons and the server-load fold, so leaving remote mode must empty them;
 * otherwise a "Connection refused" box outlives the switch to this machine.
 */
function clearRemoteStatus() {
  for (const id of ['remoteStrip', 'remoteActions', 'remoteLoad']) {
    const el = $(id);
    if (el) el.classList.add('hidden');
  }
  const strip = $('remoteStrip');
  if (strip) strip.textContent = '';
}

function setServerCardKind(kind) {
  const card = $('serverCard');
  if (!card) return;
  card.className = 'card server' + (kind && kind !== 'ok' ? ' ' + kind : '');
}

function listenHost(url) {
  try {
    return new URL(url).host;
  } catch (e) {
    return String(url || '');
  }
}

function renderFoundServers() {
  const automatic = !remoteMode && !serverRunning && !serverStarting;
  const explicit = connectOpen ? explicitConnectServers : null;
  const servers = (explicit ?? (automatic ? foundServers : [])).filter(srv => srv?.url);
  const status = $('connectScanStatus');
  status.textContent = explicit && !servers.length ? 'No local servers found.' : '';
  status.classList.toggle('hidden', !status.textContent);
  const box = $('foundServers');
  box.classList.toggle('hidden', !servers.length);
  const home = $(connectOpen ? 'connectServers' : 'foundServersHome');
  if (box.parentElement !== home) home.appendChild(box);

  // Keep focus and disclosure state when polling returns the same results.
  const key = JSON.stringify(servers.map(srv => [srv.name, srv.url]));
  if (key === renderedServers) return;
  renderedServers = key;
  const shown = $('foundServersList');
  const extra = $('foundServersExtra');
  const more = $('foundServersMore');
  shown.replaceChildren();
  extra.replaceChildren();
  const previewCount = 2;
  more.classList.toggle('hidden', servers.length <= previewCount);
  const remaining = servers.length - previewCount;
  $('foundServersMoreLabel').textContent = remaining > 0 ? remaining + ' more local server' + (remaining === 1 ? '' : 's') : '';
  servers.forEach(function (srv, i) {
    const row = document.createElement('div');
    row.className = 'found-server';
    const text = document.createElement('div');
    const name = document.createElement('strong');
    name.textContent = srv.name || 'llama-server';
    const address = document.createElement('div');
    address.className = 'found-address';
    address.textContent = listenHost(srv.url);
    text.append(name, address);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'secondary small';
    btn.textContent = 'Use';
    btn.setAttribute('aria-label', 'Use ' + name.textContent + ' at ' + address.textContent);
    btn.addEventListener('click', function () {
      openConnectForm({ url: srv.url, label: 'localhost' }, true);
      $('remoteUrlInput').focus();
    });
    row.append(text, btn);
    (i < previewCount ? shown : extra).appendChild(row);
  });
}

function renderStatusUi(opts) {
  if (remoteMode && !connectOpen) {
    renderRemoteStatus();
    renderFoundServers();
    return;
  }
  const ready = !!opts.ready;
  const dirty = !!opts.dirty;
  const starting = !!opts.starting;
  const endpoint = opts.endpoint || '';
  const pid = opts.pid;
  const message = String(opts.message || '');
  const failure = !ready && !starting ? String(opts.failure || '') : '';

  let kind = 'stopped';
  let label = 'Stopped';
  if (starting) {
    kind = 'starting';
    if (/Loading model/i.test(message)) {
      label = 'Loading model…';
    } else if (/Stopping/i.test(message)) {
      label = 'Stopping…';
    } else if (/Reload/i.test(message)) {
      label = 'Reloading…';
    } else {
      label = 'Starting…';
    }
  } else if (ready && dirty) {
    kind = 'dirty';
    label = 'Server ready';
  } else if (ready) {
    kind = 'ok';
    label = 'Server ready';
  } else if (failure) {
    kind = 'error';
    label = 'Start failed';
  }

  setServerCardKind(kind);
  const line = $('statusLine');
  const dot = $('statusDot');
  const text = $('statusText');
  const meta = $('statusMeta');
  if (line) line.className = 'status-line ' + kind;
  if (dot) dot.className = 'dot ' + kind;
  if (text) text.textContent = label;

  if (meta) {
    meta.innerHTML = '';
    if (starting) {
      meta.textContent = message || 'Waiting for HTTP ready…';
    } else if (ready && endpoint && isDefaultLocalEndpoint(endpoint)) {
      // Default 127.0.0.1:8742: endpoint and pid live in the header tooltip
      // and the ⋯ menu ("Open llama.cpp web UI"), not on the first line.
    } else if (ready && endpoint) {
      const a = document.createElement('a');
      a.className = 'endpoint';
      a.href = endpoint;
      a.setAttribute('data-url', endpoint);
      a.title = 'Open llama-server web UI';
      a.textContent = endpoint;
      a.addEventListener('click', (e) => {
        e.preventDefault();
        const url = a.getAttribute('data-url');
        if (url) vscode.postMessage({ type: 'openExternal', url: url });
      });
      meta.appendChild(a);
      if (pid) {
        const pidEl = document.createElement('span');
        pidEl.className = 'pid';
        pidEl.textContent = ' · pid ' + pid;
        meta.appendChild(pidEl);
      }
    } else if (failure) {
      meta.textContent = failure;
    } else if (endpoint && !ready) {
      meta.textContent = endpoint + ' · not running';
    } else {
      meta.textContent = 'No endpoint · not running';
    }
  }

  const hint = $('dirtyHint');
  // Hide dirty while loading — settings are being applied right now.
  if (hint) hint.classList.toggle('hidden', starting || !(ready && dirty));
  renderFoundServers();
}

/**
 * Get started checklist: runtime → model → start → first reply. Each step is
 * done / now / busy / error / next, and only the current step offers the
 * primary action. Remote mode and finished onboarding hide it.
 */
function setupSteps() {
  const p = lastPayload || {};
  const hasModel = !!(p.state && p.state.selectedModelPath);
  const build = p.build || {};
  // A server that is up proves a runtime, even one started outside Llama AIO.
  const runtimeOk = (!!p.binaryExists && build.binaryRunnable !== false) || serverRunning;
  const installing = llamaInstallRunning();
  const installFailed = !!(llamaInstall && llamaInstall.status === 'error');
  const jobs = (lib.downloads || []).filter(function (j) { return j && j.state !== 'error' && j.state !== 'gated'; });
  const modelJob = jobs.find(function (j) { return !/mmproj|mtp|draft/i.test(String(j.label || '')); }) || jobs[0];
  const resumable = ((lib.payload && lib.payload.partials) || []).some(function (x) { return x && x.resumable; });
  const tried = !!p.onboardingDone || sawCompletedReply;
  return { p, hasModel, build, runtimeOk, installing, installFailed, modelJob, resumable, tried };
}

function setupButton(action, label, primary = false) {
  return '<button type="button" class="' + (primary ? 'primary' : 'secondary') + ' small" data-setup="' + escAttr(action) + '">' + escText(label) + '</button>';
}

function renderSetup() {
  const box = $('setupBox');
  if (!box || !lastPayload) return;
  const st = setupSteps();
  const visible = !remoteMode && !connectOpen && (!st.runtimeOk || !st.hasModel || !st.tried || !!testState);
  setupVisible = visible;
  box.classList.toggle('hidden', !visible);
  document.body.classList.toggle('onboarding', visible && !(st.runtimeOk && st.hasModel));
  document.body.classList.toggle('awaiting-first-reply', visible && serverRunning && !st.tried);
  if (!visible) return;

  const starterLabel = box.dataset.starterLabel || 'starter';
  const starterSize = box.dataset.starterSize || '';
  const backendName = String((lastPayload.selectedUiBackend || st.build.activeBackend || 'cpu')).toUpperCase()
    .replace('VULKAN', 'Vulkan').replace('PATH', 'System PATH');
  const steps = {
    runtime: { state: 'next', detail: '' },
    model: { state: 'next', detail: '' },
    start: { state: 'next', detail: '' },
    try: { state: 'next', detail: '' },
  };
  // Runtime
  if (st.runtimeOk) {
    const bin = String(st.p.binary || '');
    const managed = !!st.build.tag && !/^(path|system)/i.test(String(st.build.activeBackend || ''));
    steps.runtime = {
      state: 'done',
      detail: managed
        ? 'llama.cpp ' + st.build.tag + ' · ' + backendName
        : 'Using ' + (bin ? bin.replace(/^.*[\\/]([^\\/]+[\\/][^\\/]+)$/, '…/$1') : 'llama-server from PATH'),
    };
  } else if (st.installing) {
    const pct = llamaInstall && llamaInstall.percent != null ? ' ' + Math.round(llamaInstall.percent) + '%' : '';
    steps.runtime = { state: 'busy', detail: 'Installing the ' + backendName + ' build…' + pct };
  } else if (st.installFailed) {
    steps.runtime = { state: 'error', detail: friendlyNetworkError(llamaInstall.error || llamaInstall.message, 'github') };
  } else if (st.build.binaryRunnable === false) {
    steps.runtime = { state: 'error', detail: 'The installed llama-server does not run on this system. Try another backend below.' };
  } else {
    steps.runtime = { state: 'now', detail: 'Runs models on this machine. ' + backendName + ' build picked for your hardware.' };
  }
  // Model
  if (st.hasModel) {
    steps.model = { state: 'done', detail: lastPayload.modelName || 'Model selected' };
  } else if (st.modelJob) {
    const j = st.modelJob;
    const pct = j.total > 0 ? Math.min(100, Math.round((j.received / j.total) * 100)) + '%' : '';
    steps.model = { state: j.state === 'paused' ? 'now' : 'busy', detail: (j.state === 'paused' ? 'Paused: ' : 'Downloading ') + (j.label || 'model') + (pct ? ' · ' + pct : '') + (j.etaSeconds ? ' · ' + fmtEta(j.etaSeconds) : '') };
  } else if (st.resumable) {
    steps.model = { state: 'now', detail: 'A download was interrupted. Resume it, or pick another model.' };
  } else {
    steps.model = { state: 'now', detail: 'Any GGUF works. The starter (' + starterLabel + ', ' + starterSize + ') runs on most machines.' };
  }
  // Start
  if (serverRunning) {
    steps.start = { state: 'done', detail: 'Running at ' + (lastEndpoint || lastPayload.endpoint || '') };
  } else if (serverStarting) {
    steps.start = { state: 'busy', detail: 'Loading the model…' };
  } else if (st.runtimeOk && st.hasModel) {
    steps.start = { state: 'now', detail: 'Starts llama-server with the settings below. You can change them any time.' };
  }
  // First reply
  const testing = !!(testState && testState.status === 'running');
  if (testing) {
    steps.try = { state: 'busy', detail: 'Waiting for the reply…' };
  } else if (testState?.status === 'done') {
    steps.try = { state: 'done', detail: 'The model answered.' };
  } else if (serverRunning && (testState || !st.tried)) {
    steps.try = { state: 'now', detail: 'Send a test message to check that the model answers.' };
  } else if (st.tried && !testState) {
    steps.try = { state: 'done', detail: '' };
  }

  const order = ['runtime', 'model', 'start', 'try'];
  const ids = { runtime: 'stepRuntime', model: 'stepModel', start: 'stepStart', try: 'stepTry' };
  // Only the step that owns the button reads as current; later open steps wait.
  const now = order.find(function (k) { return steps[k].state === 'now' || steps[k].state === 'error'; });
  for (const key of order) {
    if (key !== now && steps[key].state === 'now') steps[key].state = 'next';
  }
  let done = 0;
  for (const key of order) {
    const li = $(ids[key]);
    const step = steps[key];
    if (step.state === 'done') done++;
    li.className = 'setup-step ' + step.state;
    li.setAttribute('aria-current', step.state === 'now' ? 'step' : 'false');
    $(ids[key] + 'Detail').textContent = step.detail;
  }
  $('setupProgress').textContent = done + ' of 4 done';
  $('setupTitle').textContent = done === 3 && serverRunning ? 'Almost there' : 'Get started';

  // One primary action: the first step that needs the user. A busy runtime
  // install does not block choosing a model meanwhile.
  const primary = $('setupPrimaryBtn');
  const secondary = [];
  let action = '';
  let label = '';
  let disabled = false;
  if (testing) {
    action = 'cancelTest'; label = 'Cancel test';
    if (testState?.canFinishThinking) secondary.push(setupButton('finishTestThinking', 'Finish thinking'));
  } else if (now === 'runtime') {
    if (st.installFailed) {
      action = 'install'; label = 'Retry install';
      secondary.push(setupButton('installArchive', 'Install from archive…'), setupButton('backend', 'Other backends…'));
    } else {
      action = 'install'; label = 'Install llama.cpp (' + backendName + ')';
      secondary.push(setupButton('backend', 'Other backends…'));
    }
  } else if (now === 'model') {
    if (st.resumable && !st.modelJob) {
      action = 'resume'; label = 'Resume download';
    } else if (st.modelJob && st.modelJob.state === 'paused') {
      action = 'library'; label = 'Show download';
    } else {
      action = 'starter'; label = 'Download ' + starterLabel + ' (' + starterSize + ')';
    }
    secondary.push(setupButton('library', 'Browse / search…'), setupButton('openFile', 'Open GGUF…'));
  } else if (now === 'start') {
    action = 'start'; label = 'Start server';
  } else if (now === 'try') {
    action = 'test'; label = testState?.status === 'error' ? 'Try again' : 'Send test message';
    disabled = !$('setupTestInput').value.trim();
    secondary.push(lastPayload.copilotChatAvailable ? setupButton('openChat', 'Open Copilot Chat') : setupButton('webui', 'Open web UI'),
      setupButton('dismiss', 'Skip'));
  } else if (testState?.status === 'done') {
    // Answered: say where to use the model, then let the user close the list.
    if (lastPayload.copilotChatAvailable) { action = 'openChat'; label = 'Open Copilot Chat'; }
    else { action = 'webui'; label = 'Open llama.cpp web UI'; }
    if (serverRunning) secondary.push(setupButton('composeTest', 'Send another test'));
    secondary.push(setupButton('copyKey', 'Copy API key'), setupButton('copyEndpoint', 'Copy endpoint'), setupButton('dismiss', 'Done'));
  } else {
    // Everything that needs the user is busy (installing / downloading / loading).
    const busy = order.find(function (k) { return steps[k].state === 'busy'; });
    label = busy === 'runtime' ? 'Installing llama.cpp…' : busy === 'model' ? 'Downloading model…' : busy === 'start' ? 'Loading model…' : 'Working…';
    disabled = true;
  }
  primary.dataset.action = action;
  primary.textContent = label;
  primary.disabled = disabled;
  const secondaryHtml = secondary.join('');
  if ($('setupSecondary').innerHTML !== secondaryHtml) $('setupSecondary').innerHTML = secondaryHtml;
  renderSetupTest(action === 'test' || testing);
  const foot = $('setupFoot');
  if (foot) foot.classList.toggle('hidden', st.runtimeOk && st.hasModel);
}

/** Test box under the last Get started step: input, then the reply or the error. */
function renderSetupTest(showInput) {
  const input = $('setupTestInput');
  const reply = $('setupTestReply');
  const t = testState;
  const hasResult = t && t.status !== 'running' && t.status !== 'editing';
  $('setupTest').classList.toggle('hidden', !showInput && !hasResult);
  $('setupTestPrompt').classList.toggle('hidden', !showInput);
  input.disabled = t?.status === 'running';
  $('setupTestThinkingOption').classList.toggle('hidden', !showInput);
  $('setupTestThinking').disabled = t?.status === 'running';
  $('setupTestThinkingStatus').textContent = t?.thinkingStatus || '';
  $('setupTestThinkingStatus').classList.toggle('hidden', !t?.thinkingStatus);
  reply.classList.toggle('hidden', !hasResult);
  if (t?.status === 'done') {
    const duration = typeof t.ms === 'number' ? ' · ' + (t.ms / 1000).toFixed(1) + ' s' : '';
    reply.innerHTML = escText(t.text) + '<span class="ok">Reply received' + duration + '</span>';
  } else if (t?.status === 'cancelled') {
    reply.innerHTML = '<span class="muted">Test cancelled.</span>';
  } else if (t?.status === 'error') {
    reply.innerHTML = '<span class="err">' + escText(t.error || 'The test message failed.') + '</span>';
  } else {
    reply.textContent = '';
  }
}

function runSetupAction(action) {
  if (action === 'install') {
    const retry = !!(llamaInstall && llamaInstall.status === 'error');
    if (!noteInstallStarting(retry ? 'Retrying…' : undefined)) return;
    if (retry) vscode.postMessage({ type: 'retryLlamaInstall' });
    else vscode.postMessage({ type: 'installLlamaCpp', payload: ($('backendSelect') && $('backendSelect').value) || (lastPayload && lastPayload.selectedUiBackend) || 'cpu' });
  } else if (action === 'installArchive') {
    vscode.postMessage({ type: 'installLlamaCppFromArchive' });
  } else if (action === 'backend') {
    const fold = $('backendFold');
    if (fold) fold.open = true;
    const card = $('backendCard');
    if (card && card.scrollIntoView) card.scrollIntoView({ block: 'start', behavior: 'smooth' });
  } else if (action === 'starter') {
    vscode.postMessage({ type: 'downloadStarter' });
  } else if (action === 'resume') {
    vscode.postMessage({ type: 'resumePartialDownloads' });
  } else if (action === 'library') {
    const modelFold = $('modelFold');
    if (modelFold) modelFold.open = true;
    const fold = $('libraryFold');
    if (fold) fold.open = true;
    const filter = $('libraryFilter');
    if (filter) { filter.focus(); if (filter.scrollIntoView) filter.scrollIntoView({ block: 'center' }); }
  } else if (action === 'openFile') {
    vscode.postMessage({ type: 'openModelFile' });
  } else if (action === 'start') {
    launch('start');
  } else if (action === 'openChat') {
    vscode.postMessage({ type: 'openCopilotChat' });
  } else if (action === 'composeTest') {
    testState = { status: 'editing' };
    renderSetup();
    $('setupTestInput').focus();
  } else if (action === 'test') {
    if (testState?.status === 'running' || !serverRunning) return;
    const text = (($('setupTestInput') && $('setupTestInput').value) || '').trim();
    if (!text) return;
    testDismissed = false;
    testState = { status: 'running' };
    renderSetup();
    vscode.postMessage({ type: 'sendTest', text, ...($('setupTestThinking').checked ? { thinking: true } : {}) });
  } else if (action === 'finishTestThinking') {
    vscode.postMessage({ type: 'finishTestThinking' });
  } else if (action === 'cancelTest') {
    vscode.postMessage({ type: 'cancelTest' });
  } else if (action === 'webui') {
    vscode.postMessage({ type: 'openWebUi' });
  } else if (action === 'copyKey') {
    vscode.postMessage({ type: 'copyLocalApiKey' });
  } else if (action === 'copyEndpoint') {
    vscode.postMessage({ type: 'copyText', text: lastEndpoint || (lastPayload && lastPayload.endpoint) || '' });
  } else if (action === 'dismiss') {
    testDismissed = true;
    testState = null;
    sawCompletedReply = true;
    updatePrimaryAction();
    vscode.postMessage({ type: 'dismissSetup' });
  }
}

/**
 * The big button only appears when there is something to do: Start,
 * Loading…, or Reload to apply. A clean running server gets the small ⟳.
 */
function updatePrimaryAction() {
  const reloadIcon = $('reloadIconBtn');
  if (remoteMode) {
    const row = $('primaryRow');
    if (row) row.classList.add('hidden');
    const stop = $('stopBtn');
    if (stop) { stop.disabled = true; stop.classList.add('hidden'); }
    const webUi = $('openWebUiBtn');
    if (webUi) webUi.disabled = false;
    if (reloadIcon) {
      reloadIcon.classList.toggle('hidden', connectOpen);
      reloadIcon.title = 'Re-probe the remote server';
      reloadIcon.setAttribute('aria-label', 'Re-probe the remote server');
    }
    return;
  }
  if (reloadIcon) {
    reloadIcon.title = 'Reload llama-server (restart with the same settings)';
    reloadIcon.setAttribute('aria-label', 'Reload server');
  }
  const primary = $('primaryBtn');
  const stop = $('stopBtn');
  const row = $('primaryRow');
  if (!primary || !stop) return;
  stop.disabled = !serverRunning && !serverStarting;
  const webUi = $('openWebUiBtn');
  if (webUi) webUi.disabled = !serverRunning;
  primary.classList.remove('warn-primary');
  primary.classList.add('primary');
  let showRow = true;
  if (serverStarting) {
    primary.disabled = true;
    primary.textContent = 'Loading…';
    primary.dataset.action = '';
  } else if (!serverRunning) {
    primary.disabled = false;
    primary.textContent = 'Start';
    primary.dataset.action = 'start';
  } else if (configDirty) {
    // The slim pending bar (Reload / Discard) replaces the big button.
    showRow = false;
    primary.dataset.action = 'reload';
  } else {
    showRow = false;
    primary.dataset.action = 'reload';
  }
  renderSetup();
  // The checklist carries the single next action; no competing Start button.
  if (row) row.classList.toggle('hidden', !showRow || setupVisible);
  stop.classList.toggle('hidden', !serverRunning && !serverStarting);
  const discard = $('discardBtn');
  if (discard) discard.classList.toggle('hidden', !pendingChanges.length);
  if (reloadIcon) reloadIcon.classList.toggle('hidden', !(serverRunning && !serverStarting && !configDirty));
  renderDirtyList();
  refreshPendingMarks();
  applyLayout();
}

/** Slim "N changes not applied" bar; the diff opens on click. */
function renderDirtyList() {
  const list = $('dirtyList');
  const count = $('dirtyCount');
  if (!list) return;
  const n = pendingChanges.length;
  if (count) count.textContent = n ? n + ' change' + (n === 1 ? '' : 's') + ' not applied' : 'Settings changed, not applied';
  list.innerHTML = n
    ? pendingChanges.map((c) => '<div class="pending-row"><span>' + escText(c.label) +
        // Switching models drops a projector that does not belong to the new one.
        (c.key === 'mmprojPath' && c.to === 'none' ? ' <span class="muted">(none found for this model)</span>' : '') +
        '</span><span class="mono">' + escText(c.from) + ' → ' + escText(c.to) + '</span></div>').join('')
    : '<div class="hint" style="margin:0">Load settings or launch mode changed.</div>';
}

/**
 * Field ids that edit a load setting under a different name (sliders,
 * "auto" checkboxes). Same pairs as ADV_ALIAS plus the first-level sliders.
 */
const PENDING_ALIAS = {
  contextLengthRange: 'contextLength', gpuOffloadRange: 'gpuOffload', tensorSplitRange: 'tensorSplit',
  reasoningBudgetUnlimited: 'reasoningBudget', ropeBaseAuto: 'ropeFreqBase', ropeScaleAuto: 'ropeFreqScale',
  seedRandom: 'seed', cpuThreadsRange: 'cpuThreads', ngramSizeNRange: 'ngramSizeN',
};

/**
 * Amber dot + "was X" on every load field that differs from what the running
 * server uses. (Differences from the *defaults* use the muted dot instead.)
 */
function refreshPendingMarks() {
  const card = $('memCard');
  if (!card) return;
  const byKey = {};
  if (serverRunning && configDirty) {
    for (const c of pendingChanges) if (c && c.key) byKey[c.key] = c;
  }
  for (const row of card.querySelectorAll('.row, .toggle')) {
    let hit = null;
    for (const el of row.querySelectorAll('input[id], select[id]')) {
      const key = PENDING_ALIAS[el.id] || el.id;
      if (byKey[key]) { hit = byKey[key]; break; }
    }
    // A nested row (spec groups) marks itself, not its parent.
    if (hit && row.querySelector('.row') && !row.matches('.toggle')) hit = null;
    row.classList.toggle('pending', !!hit);
    const marker = row.querySelector(':scope > .label > .name') || row.querySelector(':scope > span:first-child');
    if (!marker) continue;
    let was = marker.nextElementSibling && marker.nextElementSibling.classList.contains('was')
      ? marker.nextElementSibling
      : null;
    if (hit) {
      if (!was) {
        was = document.createElement('span');
        was.className = 'was';
        marker.after(was);
      }
      was.textContent = 'was ' + hit.from;
    } else if (was) {
      was.remove();
    }
  }
}




function isDefaultLocalEndpoint(endpoint) {
  return /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\]):8742\/?$/i.test(String(endpoint || ''));
}

/**
 * Card order follows what the user is doing (CSS `order` per body class):
 * running → live performance right under the header; stopped → setup first,
 * Performance last; remote → the remote cards.
 */
function applyLayout() {
  const layout = remoteMode ? 'remote' : (serverRunning && !serverStarting ? 'running' : 'stopped');
  for (const name of ['running', 'stopped', 'remote']) {
    document.body.classList.toggle('layout-' + name, layout === name);
  }
  const live = $('srvLive');
  if (live) live.classList.toggle('hidden', layout !== 'running' || connectOpen);
}

const PROFILE_VIA = {
  name: 'matched by model name',
  architecture: 'matched by GGUF architecture only',
  excluded: 'draft / projector / base variant: no chat modes',
  unverified: 'variant without verified modes',
  generic: 'no curated modes matched',
};
const PROFILE_FIELD = { alias: 'server alias', path: 'model path', checkpoint: 'served checkpoint', name: 'model name', id: 'model id', aliases: 'alias list' };

/** Name the exact thing that matched: file name, GGUF metadata, or a server identity. */
function profileRecognition(info) {
  if (info.via === 'name' && info.identityField) return 'matched by ' + (PROFILE_FIELD[info.identityField] || info.identityField);
  if (info.via === 'name' && info.nameSource === 'metadata') return 'matched by GGUF model name (general.name), not the file name';
  if (info.via === 'name') return 'matched by file name';
  return (PROFILE_VIA[info.via] || info.via) + (info.identityField ? ' (' + (PROFILE_FIELD[info.identityField] || info.identityField) + ')' : '');
}

/**
 * Profile line under the model name: which curated profile the request path
 * uses (or an explicit generic fallback), the profile default, and the mode
 * this extension sent last on this target. Details expand on demand.
 */
function renderProfile(p) {
  const line = $('profileLine');
  if (!line) return;
  const info = p && p.profile;
  const show = !!info && (serverRunning || remoteMode);
  line.classList.toggle('hidden', !show);
  if (!show) {
    $('profileDetails').classList.add('hidden');
    $('profileChip').setAttribute('aria-expanded', 'false');
    return;
  }
  // Perf patches arrive between state pushes; they carry the freshest sent mode.
  if (lastPerf && 'modelMode' in lastPerf) info.lastMode = lastPerf.modelMode || '';
  const chip = $('profileChip');
  const generic = !info.family;
  chip.textContent = generic ? 'Generic defaults' : info.family + ' modes';
  chip.classList.toggle('generic', generic);
  chip.title = generic ? 'No curated modes: Chat Requests sampling applies' : 'Curated sampling and reasoning modes';
  const mode = $('profileMode');
  const bits = [];
  if (info.lastMode) bits.push('last sent: ' + info.lastMode);
  else if (info.defaultMode) bits.push('default: ' + info.defaultMode);
  mode.textContent = bits.join(' · ');
  const rows = [
    ['Advertised', info.advertised || '—'],
    ['Recognition', profileRecognition(info)],
  ];
  if (!generic) {
    rows.push(['Default mode', info.defaultMode || '—']);
    rows.push(['Last sent', info.lastMode ? info.lastMode : 'no request yet on this server']);
    if (info.modes && info.modes.length) rows.push(['Modes', info.modes.join(', ')]);
  } else {
    rows.push(['Sampling', 'Chat Requests settings (temperature, top-p/k, max tokens)']);
  }
  if (info.serverLevels && info.serverLevels.length) rows.push(['Reasoning levels', info.serverLevels.join(', ') + ' (advertised by the server)']);
  if (info.pendingModel) rows.push(['Pending', info.pendingModel + ' after Reload']);
  const details = $('profileDetails');
  details.innerHTML = rows.map(function (r) {
    return '<div class="profile-row"><span class="muted">' + escText(r[0]) + '</span><span>' + escText(r[1]) + '</span></div>';
  }).join('') + '<div class="hint" style="margin:4px 0 0">Copilot can pick another mode per request; “last sent” is what Llama AIO applied.</div>';
}

/**
 * Header: what is running and how it is doing. Settings details (window,
 * layers, backend, uptime, endpoint) are in the tooltip; the cards below own them.
 */
function renderHeader() {
  applyLayout();
  renderProfile(lastPayload);
  if (remoteMode) {
    if (!connectOpen) renderRemoteStatus();
    return;
  }
  const p = lastPayload;
  const modelEl = $('srvModel');
  if (!p || !modelEl) return;
  const hasModel = !!(p.state && p.state.selectedModelPath);
  // While a different model is selected but not loaded yet, the header keeps
  // naming what the server actually runs; the Model card shows the selection.
  const modelPending = serverRunning && pendingChanges.some(function (c) { return c.key === 'model'; });
  const name = hasModel ? (p.modelName || 'model') : 'No model selected';
  const running = serverRunning && p.runningProfile;
  // Without saved profiles there is only Auto, which needs no mention.
  const ran = running && (running.id !== 'auto' || (p.profiles?.items.length || 0) > 1)
    ? ' <span class="q">· running ' + escText(running.name + (running.edited ? ' (edited)' : '')) + '</span>' : '';
  modelEl.innerHTML = modelTitleHtml(modelPending ? pendingModelChange().from || name : name) + ran;
  // Describe the running server; pending edits are listed in the pending bar.
  const L = (serverRunning && p.launchedSettings) || (p.state && p.state.loadSettings) || {};
  const caps = p.capabilities || {};
  const blocks = caps.blockCount || 0;
  const tip = [];
  if (p.modelNameRaw) tip.push('general.name: ' + p.modelNameRaw);
  if (serverRunning && lastEndpoint) tip.push(lastEndpoint + (lastPid ? ' · pid ' + lastPid : ''));
  if (serverRunning && p.startedAt) tip.push(fmtUptime(p.startedAt));
  if (hasModel) {
    tip.push('Context window ' + fmtTokShort(L.contextLength) + (caps.maxContextLength ? ' (model max ' + fmtTokShort(caps.maxContextLength) + ')' : ''));
    if (p.cpuOnly) {
      tip.push('CPU backend');
    } else {
      const ngl = L.gpuOffload >= 99 || (blocks && L.gpuOffload >= blocks) ? blocks : L.gpuOffload;
      const mainIdx = clampMainGpu(L.mainGpu, (gpuInfos || []).length || 1);
      const mainG = gpuInfos && gpuInfos[mainIdx];
      const where = (gpuInfos || []).length >= 2 && L.splitMode !== 'none'
        ? gpuInfos.map((g, i) => gpuLabel(g, i)).join(' + ')
        : (mainG ? gpuLabel(mainG, mainIdx) : 'GPU');
      tip.push((blocks ? ngl + '/' + blocks : ngl) + ' layers on ' + where);
    }
    if (L.speculativeMode && L.speculativeMode !== 'off') tip.push('Speculative: ' + specAcceptLabel(L.speculativeMode));
    const backend = (backendOptionsCache.find((o) => o.id === activeBackendId) || {});
    if (backend.label) tip.push('llama.cpp ' + backend.label + (backend.installedTag ? ' ' + backend.installedTag : ''));
  }
  if (lastMemoryView && lastMemoryView.devices && lastMemoryView.devices.length) {
    const d = lastMemoryView.devices[0];
    if (d.capacityBytes) tip.push('Estimate ' + fmtBytes(d.usedBytes) + ' / ' + fmtBytes(d.capacityBytes) + ' ' + (d.kind === 'ram' ? 'RAM' : d.label));
  }
  modelEl.title = tip.join('\n');
  renderModelStatus();
  renderProfiles();
}

/** "Name · QUANT" with the quant dimmed. */
function modelTitleHtml(name) {
  const i = String(name).lastIndexOf(' · ');
  if (i <= 0) return escText(name);
  return escText(name.slice(0, i)) + ' <span class="q">· ' + escText(name.slice(i + 3)) + '</span>';
}

/** What the Model card's rows changed since the server started, in the words the rows use. */
function pendingAttachments(): string[] {
  const has = (...keys: string[]) => pendingChanges.some(c => keys.includes(c.key));
  const active = (id: string) => document.querySelector('#' + id + ' .seg-btn.active')?.textContent || '';
  const out = pendingChanges.filter(c => ['loraAdapters', 'mmprojPath', 'plePath'].includes(c.key)).map(c => c.label);
  if ($('mmprojAttach').dataset.path && active('mmprojSeg') &&
      (has('mmprojOffloadToGpu') || (has('mmprojDevice') && $('mmprojOffloadToGpu').checked))) {
    out.push('projector → ' + active('mmprojSeg'));
  }
  const mode = $('speculativeMode').value;
  if (has('speculativeMode') || (mode !== 'off' && has('draftModelPath', 'draftDevice', 'draftGpuOffload'))) {
    out.push('drafting → ' + (mode === 'off' ? 'Off' : draftModeLabel(mode) + (draftIsPlaced(mode) ? ' on ' + active('draftSeg') : '')));
  }
  return out;
}

/** The selected profile, once this model has saved ones: "Agent (edited)". */
function profileLabel(): string {
  const v = lastPayload?.profiles;
  return v && v.items.length > 1 ? v.activeName + (v.changes.length ? ' (edited)' : '') : '';
}

/** Reload prompt when the server runs another profile, or older settings of this saved one. */
function pendingProfile(): string {
  const v = lastPayload?.profiles;
  if (!v || !pendingChanges.length) return '';
  const running = lastPayload.runningProfile;
  if (v.active === 'auto' && (!running || running.id === 'auto')) return '';
  return 'Reload to apply ' + v.activeName + (v.changes.length ? ' (edited)' : '') +
    ' · ' + pendingChanges.length + (pendingChanges.length === 1 ? ' change' : ' changes');
}

/** Model card: running / not loaded pill, reload prompt, and the collapsed summary line. */
function renderModelStatus() {
  const p = lastPayload;
  if (!p) return;
  const hasModel = !!(p.state && p.state.selectedModelPath);
  const modelPending = (serverRunning || serverStarting) && pendingChanges.some(c => c.key === 'model');
  // The header names the running model and shows its state; the Model card
  // only speaks up when its selection differs from what the server runs.
  let cls = '';
  let text = '';
  if (hasModel && modelPending) { cls = 'pending'; text = 'not loaded'; }
  const hero = document.querySelector<HTMLElement>('#modelCard .model-hero');
  if (hero) hero.classList.toggle('hidden', hasModel && !modelPending);
  ['modelStatus', 'modelClosedStatus'].forEach(function (id) {
    const el = $(id);
    if (!el) return;
    el.className = 'model-status' + (cls ? ' ' + cls : '') + (text ? '' : ' hidden');
    el.textContent = text;
    el.title = modelPending ? (serverStarting ? 'The server is loading ' : 'The server is still running ') +
      (pendingModelChange().from || 'another model') + '.' : '';
  });
  const attachments = serverRunning && !serverStarting ? pendingAttachments() : [];
  const profileText = serverRunning && !serverStarting && !modelPending ? pendingProfile() : '';
  const bar = $('modelReloadBar');
  if (bar) {
    bar.classList.toggle('hidden', !modelPending && !profileText && !attachments.length);
    const discard = $('modelDiscardBtn');
    discard.dataset.scope = modelPending ? 'model' : profileText ? 'profile' : 'attachments';
    discard.classList.toggle('hidden', modelPending ? serverStarting : !profileText && !attachments.length);
    discard.title = modelPending ? 'Go back to the running model and its settings'
      : profileText ? 'Go back to the settings the server runs' : 'Go back to what the server runs. Other pending settings are kept.';
    $('modelReloadBtn').disabled = serverStarting;
    const t = $('modelReloadText');
    if (t && modelPending) {
      const model = '<b>' + escText(pendingModelChange().from || 'another model') + '</b>';
      const prompt = serverStarting ? 'Server is loading ' + model + '. Reload when it is ready to switch to your selection.'
        : 'Server runs ' + model + '. Reload to run ' + (profileLabel() ? 'your selection with <b>' + escText(profileLabel()) + '</b>.' : 'your selection.');
      if (t.innerHTML !== prompt) t.innerHTML = prompt;
    } else if (t) {
      const prompt = profileText || (attachments.length ? 'Reload to apply · ' + attachments.join(' · ') : '');
      if (t.textContent !== prompt) t.textContent = prompt;
    }
  }
  const closedReload = $('modelClosedReload');
  if (closedReload) {
    closedReload.classList.toggle('hidden', !modelPending);
    closedReload.disabled = serverStarting;
  }

  const line = $('modelClosedLine');
  if (!line) return;
  line.classList.toggle('has-model', hasModel);
  const sel = p.state && p.state.selectedModelPath;
  const found = sel ? findLibraryQuant(sel) : null;
  const bits = [];
  if (found && found.quant.sizeLabel) bits.push(found.quant.sizeLabel);
  const L = (p.state && p.state.loadSettings) || {};
  if (L.mmprojPath) bits.push(isLfm3AudioIdentity(sel) || isLfm3AudioIdentity(L.mmprojPath) ? 'audio projector' : 'vision');
  if (L.chatTemplateSource === 'builtin' && L.chatTemplateName) bits.push('template ' + L.chatTemplateName);
  else if (L.chatTemplateSource === 'file') bits.push('template file');
  else if (L.chatTemplateJinja === false) bits.push('jinja off');
  const caps = p.capabilities || {};
  if (caps.nextnPredictLayers > 0 || p.mtpSidecarPath) bits.push('MTP');
  else if (L.speculativeMode && L.speculativeMode !== 'off') bits.push(String(L.speculativeMode));
  const fit = sel ? lib.fits[sel] : '';
  if (fit) bits.push(fitText(fit));
  $('modelClosedMeta').textContent = bits.join(' · ');
  const barEl = $('modelClosedBar');
  if (barEl) {
    const ratio = sel ? lib.ratios[sel] : undefined;
    barEl.classList.toggle('hidden', typeof ratio !== 'number');
    if (typeof ratio === 'number') {
      barEl.className = 'fit-bar' + (fit ? ' ' + fit : '');
      barEl.title = fitText(fit) + ' · ~' + Math.round(ratio * 100) + '% of ' + (lib.budgetLabel || 'memory');
      barEl.firstElementChild.style.width = Math.max(2, Math.min(100, Math.round(ratio * 100))) + '%';
    }
  }
}
function pendingModelChange() {
  const change = pendingChanges.find(function (c) { return c.key === 'model'; });
  if (!change) return {};
  const running = allLibraryGroups().reduce(function (hit, g) {
    return hit || ((g.quants || []).find(function (q) { return q.loaded; }) ? { group: g, quant: g.quants.find(function (q) { return q.loaded; }) } : null);
  }, null);
  return { from: running ? shortModelLabel(running) : change.from, to: change.to };
}

function markDirtyIfRunning() {
  // Optimistic dirty UI while running — confirmed via silent save + statusPatch.
  if (!serverRunning) return;
  configDirty = true;
  updatePrimaryAction();
  const hint = $('dirtyHint');
  if (hint) hint.classList.remove('hidden');
  setServerCardKind('dirty');
  const line = $('statusLine');
  const dot = $('statusDot');
  if (line) line.className = 'status-line dirty';
  if (dot) dot.className = 'dot dirty';
}

function scheduleSaveLoad() {
  if (!formReady) return;
  if (saveLoadTimer) clearTimeout(saveLoadTimer);
  highlightPreset();
  markDirtyIfRunning();
  refreshAdvancedMarks();
  saveLoadTimer = setTimeout(() => {
    const changes = loadChanges();
    // The library shows which draft is in use, so it needs the answer to a changed method.
    if (Object.keys(changes).length) vscode.postMessage({ type: 'saveLoad', payload: changes, silent: !('speculativeMode' in changes) });
  }, 280);
}

function updateBackendUi() {
  updateBackendControls();
  renderBackendLine();
}

function llamaInstallRunning() {
  return !!(llamaInstall && llamaInstall.status === 'running');
}
function noteInstallStarting(message) {
  if (llamaInstallRunning()) return false;
  llamaInstall = { status: 'running', phase: 'resolve', message: message || 'Starting…' };
  renderLlamaInstall();
  return true;
}
function renderLlamaInstall() {
  const root = $('llamaInstallBox');
  if (!root) return;
  const job = llamaInstall;
  if (!job || job.status === 'idle' || job.status === 'done') {
    root.classList.add('hidden');
    root.innerHTML = '';
    return;
  }
  root.classList.remove('hidden');
  if (job.status === 'error' || job.status === 'cancelled') {
    const installed = (updateCheck && updateCheck.installedTag) || '';
    const title = job.status === 'cancelled' ? 'Install cancelled' : 'Download failed';
    const detail = job.status === 'cancelled'
      ? ('The previous build is unchanged' + (installed ? (' (' + installed + ')') : '') + '.')
      : friendlyNetworkError(job.error || job.message || 'Install failed', 'github');
    let html = '<div class="install-err">' + escText(title) + '</div>';
    html += '<div class="hint" title="' + escAttr(String(job.error || job.message || '')) + '">' + escText(detail) + '</div>';
    html += '<div class="lib-job-meta"><span></span><span class="lib-actions" style="padding:0">';
    if (job.status === 'error') {
      html += '<button type="button" class="secondary small" data-act="install-retry">Retry</button>';
      html += '<button type="button" class="secondary small" data-act="install-archive">From archive…</button>';
    }
    html += '<button type="button" class="secondary small" data-act="install-dismiss">Dismiss</button>';
    html += '</span></div>';
    root.innerHTML = html;
    return;
  }
  const phase = job.phase || 'resolve';
  const stepIndex = phase === 'download' ? 1 : (phase === 'extract' || phase === 'replace' ? 2 : 0);
  const steps = [
    {
      label: 'Resolve release',
      detail: stepIndex > 0 ? (job.releaseTag || 'Done') : 'Asking GitHub…',
    },
    {
      label: 'Download archive',
      detail: phase === 'download'
        ? (job.assetName || 'Downloading…')
        : (stepIndex > 1 ? (job.assetName || 'Done') : 'Waiting'),
    },
    {
      label: 'Extract and replace',
      detail: stepIndex < 2
        ? 'Server stays up until here'
        : (job.message || 'Replacing binaries…'),
    },
  ];
  let html = '';
  steps.forEach(function (step, index) {
    const state = index < stepIndex ? 'done' : (index === stepIndex ? 'now' : 'next');
    html += '<div class="install-step ' + state + '"><span>' + escText(step.label) + '</span><span>' + escText(step.detail) + '</span></div>';
  });
  if (phase === 'download' && job.percent != null && job.total > 0) {
    const pct = Math.max(0, Math.min(100, Math.round(job.percent)));
    html += '<div class="lib-bar"><span style="width:' + pct + '%"></span></div>';
    const bits = [];
    if (job.fileCount > 1) bits.push((job.fileIndex || 1) + ' of ' + job.fileCount);
    if (job.total) bits.push(fmtBytes(job.received || 0) + ' / ' + fmtBytes(job.total));
    if (job.bytesPerSec) bits.push(fmtBytes(job.bytesPerSec) + '/s');
    if (job.etaSeconds) bits.push(fmtEta(job.etaSeconds));
    html += '<div class="lib-job-meta"><span>' + escText(bits.join(' · ')) + '</span>';
  } else if (phase === 'download') {
    html += '<div class="lib-bar"><span class="indeterminate" style="width:35%"></span></div>';
    const received = job.received ? (fmtBytes(job.received) + ' received') : (job.message || 'Downloading…');
    html += '<div class="lib-job-meta"><span>' + escText(received) + '</span>';
  } else {
    html += '<div class="lib-bar"><span class="indeterminate" style="width:35%"></span></div>';
    html += '<div class="lib-job-meta"><span>' + escText(job.message || '') + '</span>';
  }
  if (phase === 'resolve' || phase === 'download') {
    html += '<span class="lib-actions" style="padding:0"><button type="button" class="secondary small" data-act="install-cancel">Cancel</button></span>';
  }
  html += '</div>';
  root.innerHTML = html;
}
function applyInstallLock() {
  const running = llamaInstallRunning();
  const installBtn = $('installLlamaBtn');
  const hint = $('backendHint');
  const sel = $('backendSelect');
  ['reinstallLlamaBtn', 'installByTagBtn', 'installArchiveBtn', 'checkUpdatesBtn'].forEach(function (id) {
    const el = $(id);
    if (el) el.disabled = running;
  });
  if (sel) sel.disabled = running;
  if (running && installBtn) {
    installBtn.disabled = true;
    installBtn.classList.add('hidden');
  }
  const boxVisible = !!(llamaInstall && llamaInstall.status && llamaInstall.status !== 'idle' && llamaInstall.status !== 'done');
  if (hint && boxVisible) hint.classList.add('hidden');
}
function updateBackendControls() {
  const sel = $('backendSelect');
  const installBtn = $('installLlamaBtn');
  const hint = $('backendHint');
  const reinstallBtn = $('reinstallLlamaBtn');
  if (!sel || !installBtn || !hint) return;
  try {
  syncSplitSeg();
  const selectedOpt = backendOptionsCache.find((o) => o.id === sel.value);
  const anyInstalled = backendOptionsCache.some((o) => o.installed);
  const installedTag = (selectedOpt && selectedOpt.installedTag) || updateCheck.installedTag;
  const latestTag = updateCheck.latestTag;
  const selectedIsActive = !!(selectedOpt && selectedOpt.active);
  const isPathBackend = sel.value === 'path';

  if (reinstallBtn) {
    reinstallBtn.classList.toggle(
      'hidden',
      isPathBackend || !(selectedOpt && selectedOpt.installed && selectedIsActive)
    );
    reinstallBtn.textContent = installedTag
      ? ('Reinstall ' + installedTag)
      : 'Reinstall current release';
  }

  if (isPathBackend) {
    if (selectedOpt && selectedOpt.installed) {
      hint.textContent =
        'Using llama-server from PATH' +
        (selectedOpt.installedTag ? (' (' + selectedOpt.installedTag + ')') : '') +
        '. Managed by your system package manager.';
    } else {
      hint.textContent =
        (selectedOpt && selectedOpt.reason) ||
        'llama-server not found on PATH. Install a system package (e.g. nixpkgs llama-cpp).';
    }
    installBtn.classList.add('hidden');
    installBtn.disabled = true;
    return;
  }

  if (selectedOpt && selectedOpt.reason && !selectedOpt.available) {
    hint.textContent = selectedOpt.reason;
    installBtn.classList.add('hidden');
    installBtn.disabled = true;
    return;
  }

  if (selectedOpt && !selectedOpt.installed) {
    // Start falls back to llama-server on PATH; say so instead of "not installed" alone.
    const fallback = lastPayload && lastPayload.binaryExists ? String(lastPayload.binary || '') : '';
    hint.textContent = fallback
      ? 'Using llama-server from PATH (' + fallback.replace(/^.*[\\/]([^\\/]+[\\/][^\\/]+)$/, '…/$1') + '). Install the ' + (selectedOpt.label || selectedOpt.id) + ' build to let Llama AIO manage updates.'
      : 'Not installed — selecting this backend will download it.';
    installBtn.textContent = 'Install ' + (selectedOpt.label || selectedOpt.id);
    installBtn.disabled = false;
    installBtn.classList.remove('hidden');
    installBtn.dataset.action = 'install';
    return;
  }

  if (!selectedOpt) {
    hint.textContent = anyInstalled ? '' : 'No llama.cpp backend installed yet.';
    installBtn.textContent = 'Install llama.cpp';
    installBtn.disabled = false;
    installBtn.classList.toggle('hidden', !!anyInstalled);
    installBtn.dataset.action = 'install';
    return;
  }

  // Installed backend selected
  if (!selectedIsActive) {
    hint.textContent = 'Switching applies immediately. Restart the server if it is running.';
    installBtn.classList.add('hidden');
    return;
  }

  if (updateCheck.pending) {
    hint.textContent = (installedTag ? (installedTag + ' · ') : '') + 'Checking for updates…';
    installBtn.classList.add('hidden');
    return;
  }

  if (updateCheck.checkFailed) {
    hint.textContent = (installedTag ? (installedTag + ' · ') : '') +
      (updateCheck.noMatchingBuild || 'Could not check for updates.');
    installBtn.textContent = updateCheck.noMatchingBuild ? 'Check again' : 'Check for updates';
    installBtn.disabled = false;
    installBtn.classList.remove('hidden');
    installBtn.dataset.action = 'check';
    return;
  }

  if (updateCheck.updateAvailable && latestTag) {
    hint.textContent = '';
    installBtn.textContent = 'Upgrade to ' + latestTag;
    installBtn.disabled = false;
    installBtn.classList.remove('hidden');
    installBtn.dataset.action = 'upgrade';
    return;
  }

  hint.textContent = '';
  installBtn.classList.add('hidden');
  installBtn.dataset.action = '';
  } finally {
    applyInstallLock();
  }
}

/** "Vulkan · b11163" once, plus the alternatives as a summary of the fold. */
function renderBackendLine() {
  const line = $('backendLine');
  const sum = $('backendSum');
  const active = backendOptionsCache.find((o) => o.id === activeBackendId) || backendOptionsCache.find((o) => o.active);
  if (line) {
    const tag = (active && active.installedTag) || updateCheck.installedTag || '';
    const upToDate = !updateCheck.pending && !updateCheck.checkFailed && !updateCheck.updateAvailable && tag;
    const pathFallback = !!(active && !active.installed && lastPayload && lastPayload.binaryExists);
    line.textContent = pathFallback
      ? 'llama-server on PATH'
      : active
        ? active.label + (tag ? ' · ' + tag : '') + (upToDate ? ' · ✓ latest' : '')
        : 'not installed';
  }
  if (sum) {
    sum.textContent = backendOptionsCache
      .filter((o) => o.available && o.id !== 'path')
      .map((o) => o.label + (o.id === activeBackendId ? ' ✓' : ''))
      .join(' · ');
  }
  const hint = $('backendHint');
  if (hint) hint.classList.toggle('hidden', !hint.textContent);
}









function liveLayersOnGpu(L?) {
  const nLayers = Math.max(1, (memInputs && memInputs.blockCount) || 1);
  const ngl = L && Number.isFinite(Number(L.gpuOffload)) ? Number(L.gpuOffload) : Number($('gpuOffload') && $('gpuOffload').value);
  if (!Number.isFinite(ngl) || ngl >= 99) return nLayers;
  return Math.min(nLayers, Math.max(0, Math.round(ngl)));
}

function liveMassOpts(L?) {
  const nCpuMoe = L && Number.isFinite(Number(L.nCpuMoe)) ? Number(L.nCpuMoe) : Number($('nCpuMoe') && $('nCpuMoe').value) || 0;
  const nCpuFfn = L && Number.isFinite(Number(L.nCpuFfn)) ? Number(L.nCpuFfn) : Number($('nCpuFfn') && $('nCpuFfn').value) || 0;
  return {
    isMoe: !!(memInputs && memInputs.isMoe),
    nCpuMoe: nCpuMoe,
    moeExpertShare: memInputs ? moeExpertShareOf(memInputs) : 0,
    nCpuFfn: nCpuFfn,
    denseFfnShare: memInputs ? denseFfnShareOf(memInputs) : 0,
  };
}





function readMainGpuIndex() {
  const n = (gpuInfos && gpuInfos.length) || 1;
  return clampMainGpu(($('mainGpu') && $('mainGpu').value) || 0, n);
}

function readTensorSplitFromUi() {
  const n = (gpuInfos && gpuInfos.length) || 1;
  if (n < 2) return '';
  const raw = $('tensorSplitRange') && $('tensorSplitRange').value;
  const pct = Number(raw);
  const share = (Number.isFinite(pct) ? pct : 50) / 100;
  const splitMode = ($('splitMode') && $('splitMode').value) || 'layer';
  const nLayers = Math.max(1, (memInputs && memInputs.blockCount) || 1);
  return tensorSplitForTargetWeightShareLive(
    share,
    readMainGpuIndex(),
    n,
    nLayers,
    liveLayersOnGpu(),
    splitMode,
    liveMassOpts(),
    gpuInfos
  );
}

function syncTensorSplitPctLabel() {
  const range = $('tensorSplitRange');
  const lbl = $('tensorSplitPct');
  const hint = $('tensorSplitHint');
  if (!range || !lbl) return;
  if ($('splitMode') && $('splitMode').value === 'none') {
    lbl.textContent = '100%';
    if (hint) hint.textContent = '';
    return;
  }
  lbl.textContent = String(range.value) + '%';
  if (hint) {
    const n = (gpuInfos && gpuInfos.length) || 1;
    const emitted = n >= 2 ? readTensorSplitFromUi() : '';
    hint.textContent = emitted ? ('GPU-resident weights · --tensor-split ' + emitted) : '';
  }
}

function syncTensorSplitEnabled() {
  const ts = $('tensorSplitRange');
  const none = $('splitMode') && $('splitMode').value === 'none';
  const cpu = cpuOnlyLive();
  if (ts) ts.disabled = cpu || none;
  // Weight share means nothing with split None — hide it instead of greying it out.
  const details = $('splitDetails');
  if (details) details.classList.toggle('hidden', !!(cpu || none));
  syncSplitSeg();
  syncTensorSplitPctLabel();
  renderOffloadSum();
}

function syncSplitSeg() {
  const mode = ($('splitMode') && $('splitMode').value) || 'layer';
  const backendSel = $('backendSelect');
  const sycl = (backendSel && backendSel.value === 'sycl') || activeBackendId === 'sycl';
  document.querySelectorAll<HTMLElement>('#splitSeg .seg-btn').forEach((b) => {
    b.classList.toggle('hidden', b.dataset.split === 'row' && sycl);
    b.classList.toggle('active', b.dataset.split === mode);
  });
  const rowOpt = document.querySelector<HTMLOptionElement>('#splitMode option[value="row"]');
  if (rowOpt) rowOpt.disabled = !!sycl;
}

/** One-line state of the Multi-GPU & CPU offload fold, visible while collapsed. */
function renderOffloadSum() {
  const el = $('offloadSum');
  if (!el) return;
  const bits = [];
  const n = (gpuInfos && gpuInfos.length) || 0;
  const mode = ($('splitMode') && $('splitMode').value) || 'layer';
  if (cpuOnlyLive()) {
    bits.push('CPU backend');
  } else if (n >= 2) {
    const main = clampMainGpu(readMainGpuIndex(), n);
    bits.push(mode === 'none'
      ? gpuLabel(gpuInfos[main], main) + ' only'
      : 'split ' + mode + ' · main ' + gpuLabel(gpuInfos[main], main) + ' ' + (($('tensorSplitPct') && $('tensorSplitPct').textContent) || ''));
  } else if (n === 1) {
    bits.push(gpuLabel(gpuInfos[0], 0));
  }
  if (modelIsMoe) bits.push('CPU MoE ' + (Number($('nCpuMoe').value) || 0));
  else bits.push('CPU FFN ' + (Number($('nCpuFfn').value) || 0));
  el.textContent = bits.join(' · ');
}

/** GPU layers: "All" hides the slider; "Custom" shows it. */
function syncNglMode() {
  const blocks = Math.max(1, modelBlockCount || 1);
  const ngl = Number($('gpuOffload').value);
  const all = !nglCustomOpen && (ngl >= blocks || ngl >= 99);
  $('nglAll').classList.toggle('active', all);
  $('nglAll').textContent = 'All (' + blocks + ')';
  $('nglCustom').classList.toggle('active', !all);
  $('nglCustomRow').classList.toggle('hidden', all);
}

function fillMainGpuSelect(selected) {
  const sel = $('mainGpu');
  if (!sel || fieldFocused('mainGpu')) return;
  const gpus = gpuInfos || [];
  const n = Math.max(gpus.length, 1);
  const want = clampMainGpu(selected, n);
  sel.innerHTML = '';
  for (let i = 0; i < n; i++) {
    const opt = document.createElement('option');
    opt.value = String(i);
    const g = gpus[i];
    opt.textContent = g
      ? (gpuLabel(g, i) + (g.totalBytes ? ' · ' + fmtBytes(g.totalBytes) : ''))
      : ('GPU ' + i);
    sel.appendChild(opt);
  }
  sel.value = String(want);
}

function cpuOnlyLive() {
  const sel = $('backendSelect');
  return !!(sel && sel.value === 'cpu');
}









function specAcceptLabel(mode) {
  if (!mode) return 'draft';
  if (mode === 'dflash') return 'DFlash';
  if (mode === 'ngram-dflash') return 'N-gram+DFlash';
  if (mode === 'ngram') return 'N-gram';
  if (mode === 'ngram-mtp') return 'N-gram+MTP';
  return 'MTP';
}

/**
 * "This chat": how much of the context window the last request used, by
 * part. Drawn in the header strip and in the Performance card from the same
 * data; the denominator is always the server's context window per slot.
 */
function renderContextStack(perf) {
  const breakdown = perf && perf.contextBreakdown;
  const ctxPct = typeof perf?.contextPct === 'number' ? perf.contextPct : undefined;
  const ctxLevel = perf?.contextLevel || 'ok';
  const promptTokens = typeof perf?.promptTokens === 'number' ? perf.promptTokens : undefined;
  const contextLimit = typeof perf?.contextLimit === 'number' ? perf.contextLimit : undefined;
  const approx = perf?.contextEstimated ? '≈' : '';
  const measured = typeof promptTokens === 'number' && typeof contextLimit === 'number' && typeof ctxPct === 'number';
  const subText = measured
    ? approx + fmtTokK(promptTokens) + ' of ' + fmtTokK(contextLimit) + ' window · ' + Math.round(ctxPct) + '%' +
      (ctxLevel === 'critical' ? ' · nearly full' : ctxLevel === 'warn' ? ' · running low' : '')
    : 'send a chat to measure';
  const aria = measured
    ? "This chat uses " + approx + fmtTokK(promptTokens) + ' of the ' + fmtTokK(contextLimit) + '-token context window'
    : 'This chat: not measured yet';
  const color = ctxLevel === 'critical' ? '#f85149' : ctxLevel === 'warn' ? '#d29922' : '';

  const scale = Math.max(1, (breakdown && breakdown.limitTokens) || contextLimit || 1);
  const used = breakdown && Array.isArray(breakdown.segments)
    ? breakdown.segments.filter((seg) => seg && seg.key !== 'free' && seg.tokens > 0)
    : [];
  const draw = (stackId, labelId, subId) => {
    const stack = $(stackId);
    const label = $(labelId);
    const sub = $(subId);
    if (!stack || !sub) return;
    stack.className = 'ctx-stack' + (stack.classList.contains('thin') ? ' thin' : '') +
      (ctxLevel === 'warn' || ctxLevel === 'critical' ? ' ' + ctxLevel : '');
    if (label) label.style.color = color;
    sub.textContent = subText;
    stack.setAttribute('aria-label', aria);
    stack.innerHTML = '';
    for (const seg of used) {
      const el = document.createElement('span');
      el.className = 'seg-' + seg.key;
      el.style.width = Math.max(0.4, (seg.tokens / scale) * 100) + '%';
      const pct = Math.round((seg.tokens / scale) * 1000) / 10;
      el.title = seg.label + ': ≈' + Number(seg.tokens).toLocaleString() + ' tok (' + pct + '% of the window)';
      stack.appendChild(el);
    }
  };
  draw('ctxStack', 'ctxLabel', 'ctxSub');
  draw('liveChatStack', 'liveChatLabel', 'liveChatSub');

  // Largest first, with counts, so "tools + results eat ⅔" is readable without hovering.
  const legend = $('ctxLegend');
  if (legend) {
    legend.textContent = '';
    const sorted = used.slice().sort((x, y) => y.tokens - x.tokens);
    const full = sorted.map((seg) => (seg.label || seg.key) + ' ' + fmtTokK(seg.tokens)).join(' · ');
    legend.title = full;
    legend.setAttribute('aria-label', full ? 'Context breakdown: ' + full : 'Context breakdown');
    for (const seg of sorted) {
      const span = document.createElement('span');
      const swatch = document.createElement('i');
      swatch.className = 'seg-' + seg.key;
      span.appendChild(swatch);
      span.appendChild(document.createTextNode((seg.label || seg.key) + ' ' + fmtTokK(seg.tokens)));
      legend.appendChild(span);
    }
    syncLegendClip(legend);
  }
}

/**
 * The legend keeps one line. When entries are cut off it becomes focusable,
 * and hover or focus opens the full list over the cards below.
 */
function syncLegendClip(legend: HTMLElement) {
  // Against the fixed one-line slot, not the legend's own height, which grows
  // while it is open on hover or focus.
  const slot = legend.parentElement;
  const clipped = !!slot && slot.clientHeight > 0 && legend.scrollHeight > slot.clientHeight + 1;
  legend.classList.toggle('clipped', clipped);
  if (clipped) legend.tabIndex = 0;
  else legend.removeAttribute('tabindex');
}
// Also when it first becomes visible (it is measured as 0 while hidden) or the sidebar width changes.
if (typeof ResizeObserver === 'function' && $('ctxLegend')) {
  new ResizeObserver(function () { syncLegendClip($('ctxLegend')); }).observe($('ctxLegend'));
}

/** Last perf payload, re-rendered each second while a request waits. */
let lastPerf = null;
let lastPerfLines = [];
let perfTicker = null;

/**
 * The Performance status line always has the same three rows (head, bar, prompt
 * size), whatever the request state, so the sidebar below it never jumps when a
 * request starts, progresses or ends. Long heads are cut with an ellipsis; the
 * full text is on hover.
 */
function statusSlotHtml(headHtml, headTitle, barHtml, sizeHtml) {
  return '<div class="stage-line">' +
    '<div class="stage-head" title="' + escAttr(headTitle || '') + '">' + (headHtml || '&nbsp;') + '</div>' +
    (barHtml || '<div class="stage-bar idle" aria-hidden="true"><span></span></div>') +
    (sizeHtml || '<div class="muted stage-size">&nbsp;</div>') +
    '</div>';
}

/** "Prompt 58k of 108k window · 16k kept for the reply", or '' when unknown. */
function promptSizeHtml(p) {
  if (!(typeof p.promptTokens === 'number' && typeof p.contextLimit === 'number' && p.contextLimit > 0)) return '';
  const reserve = typeof p.replyReserve === 'number' && p.replyReserve > 0 ? p.replyReserve : 0;
  const text = 'Prompt ' + (p.contextEstimated ? '≈' : '') + fmtTokK(p.promptTokens) + ' of ' + fmtTokK(p.contextLimit) + ' window' +
    (reserve ? ' · ' + fmtTokK(reserve) + ' kept for the reply' : '');
  return '<div class="muted stage-size" title="' + escAttr(text + ' · ' + (p.contextEstimated ? 'Client estimate until the server counts the prompt' : 'Counted by the server')) + '">' +
    escText(text) + '</div>';
}

/**
 * In-flight request line: the observed stage, elapsed time, and server-measured
 * prompt progress when the server reports it (indeterminate otherwise).
 */
function requestStageHtml(p) {
  const elapsed = p.startedAt ? Math.max(0, Math.floor((Date.now() - p.startedAt) / 1000)) : 0;
  const secs = elapsed >= 60 ? Math.floor(elapsed / 60) + ' min ' + (elapsed % 60) + ' s' : elapsed + ' s';
  const pp = p.promptProgress;
  let head = '';
  let full = '';
  let bar = '';
  if (p.stage === 'prompt' && pp && pp.total > 0) {
    const pct = Math.min(100, Math.floor((pp.processed / pp.total) * 100));
    const fresh = Math.max(0, pp.processed - pp.cache);
    const left = promptEtaSeconds(pp);
    // llama.cpp reports once per batch, so a long prompt sits at its cached
    // share until the first batch finishes. Say when the next number comes.
    const L = lastPayload && !remoteMode ? (lastPayload.launchedSettings || (lastPayload.state && lastPayload.state.loadSettings) || {}) : {};
    const batch = Number(L.evalBatchSize) || 0;
    const firstBatch = fresh === 0 && pp.total - pp.cache > 0;
    // Most useful first, so a narrow sidebar cuts the least useful parts.
    head = 'Processing prompt · ' + pct + '%' +
      (left > 0 && pct < 100 ? ' · ~' + left + ' s left' : '') + ' · ' + secs +
      (pp.cache > 0 ? ' · ' + fmtTokK(pp.cache) + ' from cache' : '') +
      ' · ' + fmtNum(pp.processed) + ' / ' + fmtNum(pp.total) + ' tok';
    full = head + (firstBatch ? ' · the server reports after each ' + (batch ? fmtNum(Math.min(batch, pp.total - pp.cache)) + '-token ' : '') + 'batch' : '');
    bar = '<div class="stage-bar" role="progressbar" aria-label="Prompt processing" aria-valuemin="0" aria-valuemax="100" aria-valuenow="' + pct + '"><span style="width:' + pct + '%"></span></div>';
  } else {
    head = (p.progressRequested ? 'Waiting for the server' : 'Waiting for the first token') + ' · ' + secs;
    full = head + (!p.progressRequested && elapsed >= 3 ? ' · this server does not report prompt progress' : '');
    bar = elapsed >= 1 ? '<div class="stage-bar indeterminate" role="progressbar" aria-label="Waiting for the server"><span></span></div>' : '';
  }
  return statusSlotHtml('<span class="ok">● ' + escText(head) + '</span>', full, bar, promptSizeHtml(p));
}

function syncPerfTicker(p) {
  const waiting = !!(p && p.generating && p.stage !== 'generating');
  if (waiting && !perfTicker) {
    perfTicker = setInterval(function () { if (lastPerf) renderPerfStats(lastPerf, lastPerfLines); }, 1000);
  } else if (!waiting && perfTicker) {
    clearInterval(perfTicker);
    perfTicker = null;
  }
}

function renderPerfStats(perf, perfLines) {
  lastPerf = perf;
  lastPerfLines = perfLines;
  syncPerfTicker(perf);
  if (lastPayload && lastPayload.profile) renderProfile(lastPayload);
  const metricsEl = $('perfMetrics');
  const tableEl = $('perfHistoryTable');
  const p = perf || {};
  const ended = p.outcome === 'cancelled' || p.outcome === 'failed';
  // Tiles still show the previous completed call while a request runs, or after
  // one was cancelled/failed before llama.cpp sent its timings: dim them.
  const stale = !!((p.generating || ended) && p.showingPreviousCall);
  const rows = Array.isArray(p.history) ? p.history.filter(function (h) { return h && typeof h === 'object'; }) : [];
  if (rows.some(function (h) { return !h.outcome || h.outcome === 'completed'; }) && !sawCompletedReply) {
    sawCompletedReply = true;
    renderSetup();
  }
  // Fallbacks only ever come from a completed call; never mix one request's
  // token count with another's duration.
  const last = rows.find(function (h) { return !h.outcome || h.outcome === 'completed'; }) || {};

  if (tableEl) {
    if (!rows.length) {
      tableEl.innerHTML = '<div class="muted" style="padding:6px 8px">No completed calls yet</div>';
    } else {
      const body = rows.map(function (h, i) {
        const when = h.finishedAt ? new Date(h.finishedAt).toLocaleTimeString() : '';
        const genH = fmtRate(h.genTokPerSec);
        const promptH = fmtRate(h.promptTokPerSec);
        const reuse = typeof h.cacheHitPct === 'number' ? h.cacheHitPct.toFixed(0) + '%' : '—';
        if (h.outcome === 'cancelled' || h.outcome === 'failed') {
          const dur = typeof h.durationMs === 'number' ? ' after ' + (h.durationMs / 1000).toFixed(1) + ' s' : '';
          return '<tr class="muted"><td>' + (i === 0 ? when + ' <span class="muted">latest</span>' : when) +
            '</td><td colspan="3">' + h.outcome + dur + '</td></tr>';
        }
        return '<tr><td>' + (i === 0 ? when + ' <span class="muted">latest</span>' : when) +
          '</td><td>' + (genH || '—') +
          '</td><td>' + (promptH || '—') +
          '</td><td>' + reuse + '</td></tr>';
      }).join('');
      tableEl.innerHTML = '<table><thead><tr><th>Call</th><th>Gen</th><th>Prompt</th><th>Reuse</th></tr></thead><tbody>' +
        body + '</tbody></table>';
    }
  }

  const cacheHitPct = pickNum(p.cacheHitPct, last.cacheHitPct);
  // Same request for count and duration: the live one when it has started,
  // else the last completed call (e.g. history restored without a live call).
  const own = !!p.startedAt;
  const completionTokens = own ? p.completionTokens : last.completionTokens;
  const draftAcceptancePct = pickNum(p.draftAcceptancePct, last.draftAcceptancePct);
  const durationMs = own
    ? (!p.generating && p.finishedAt ? p.finishedAt - p.startedAt : undefined)
    : last.durationMs;
  const genNow = p.generating ? p.genTokPerSec : pickNum(p.genTokPerSec, last.genTokPerSec);
  const promptNow = pickNum(p.promptTokPerSec, last.promptTokPerSec);

  // Oldest first for the sparklines; each tile scales its own series.
  const chrono = rows.filter(function (h) { return !h.outcome || h.outcome === 'completed'; }).reverse();
  const genSeries = chrono.map((h) => h.genTokPerSec);
  const promptSeries = chrono.map((h) => h.promptTokPerSec);
  const reuseSeries = chrono.map((h) => h.cacheHitPct);
  const setSpark = (id, values, color) => {
    const el = $(id);
    if (el) el.innerHTML = sparklineSvg(values, color);
  };
  setSpark('kpiGenSpark', genSeries, '#58a6ff');
  setSpark('kpiPromptSpark', promptSeries, '#d29922');
  setSpark('kpiReuseSpark', reuseSeries, '#3fb950');
  setSpark('liveGenSpark', genSeries, '#58a6ff');
  setSpark('livePromptSpark', promptSeries, '#d29922');
  setSpark('liveReuseSpark', reuseSeries, '#3fb950');

  const setKpi = (id, text, muted) => {
    const el = $(id);
    if (!el) return;
    el.textContent = text;
    el.classList.toggle('muted', !!muted);
    // Dimmed = carried over from the previous reply; say so on hover, not in a line.
    el.title = muted ? 'From the previous reply; updates when this request finishes' : '';
  };
  setKpi('kpiGen', fmtRate(genNow) || '—', stale);
  setKpi('kpiPrompt', fmtRate(promptNow) || '—', stale);
  setKpi('kpiReuse', typeof cacheHitPct === 'number' ? Math.round(cacheHitPct) + '%' : '—', stale);
  // Header strip: the same three numbers, shown while a local server runs.
  setKpi('liveGen', fmtRate(genNow) || '—', stale);
  setKpi('livePrompt', fmtRate(promptNow) || '—', stale);
  setKpi('liveReuse', typeof cacheHitPct === 'number' ? Math.round(cacheHitPct) + '%' : '—', stale);
  const specOn = p.speculativeMode
    ? p.speculativeMode !== 'off'
    : typeof draftAcceptancePct === 'number';
  setKpi('kpiSpec', specOn && typeof draftAcceptancePct === 'number' ? Math.round(draftAcceptancePct) + '%' : (specOn ? '—' : 'off'), stale);
  const specLabel = $('kpiSpecLabel');
  if (specLabel) specLabel.textContent = specOn ? specAcceptLabel(p.speculativeMode) + ' accept' : 'speculative';
  // With the header strip showing gen / prompt / reuse, the card keeps only
  // what the strip lacks: the draft acceptance as one line.
  const specLine = $('perfSpecLine');
  if (specLine) {
    // Shown whenever speculative decoding is on, with "—" until measured, so
    // the line does not appear and vanish between requests.
    const acc = typeof draftAcceptancePct === 'number' ? Math.round(draftAcceptancePct) + '%' : '—';
    specLine.innerHTML = specOn
      ? '<span class="muted">' + escText(specAcceptLabel(p.speculativeMode)) + ' accept</span> ' + acc
      : '';
    specLine.classList.toggle('hidden', !specOn);
  }
  const windowEl = $('perfWindow');
  if (windowEl) {
    const base = rows.length ? 'last ' + rows.length + ' request' + (rows.length === 1 ? '' : 's') : '';
    windowEl.textContent = remoteMode
      ? (base ? base + ' · incl. network' : 'this window · incl. network')
      : base;
  }
  const histSum = $('perfHistSum');
  if (histSum) histSum.textContent = rows.length ? rows.length + ' request' + (rows.length === 1 ? '' : 's') : 'per-request table';

  let status = '';
  if (p.generating) {
    const hasTokens = typeof p.completionTokens === 'number' && p.completionTokens > 0;
    if (hasTokens || p.stage === 'generating') {
      const live = hasTokens && !stale ? fmtRate(p.genTokPerSec) : '';
      const text = 'Generating…' + (live ? ' ' + live + ' tok/s' : '');
      status = statusSlotHtml('<span class="ok">● ' + escText(text) + '</span>', text, '', promptSizeHtml(p));
    } else {
      status = requestStageHtml(p);
    }
  }
  if (!p.generating && ended) {
    const dur = typeof durationMs === 'number' && durationMs > 0 ? ' after ' + (durationMs / 1000).toFixed(1) + ' s' : '';
    const out = typeof completionTokens === 'number' && completionTokens > 0
      ? ' · ' + fmtNum(completionTokens) + ' tok received'
      : ' · no output';
    const text = 'Last request ' + (p.outcome === 'failed' ? 'failed' : 'cancelled') + dur + out +
      (p.showingPreviousCall ? '. Rates above are from the previous reply.' : '');
    status = statusSlotHtml('<span class="muted">' + escText(text) + '</span>', text, '', promptSizeHtml(p));
  } else if (!p.generating && typeof completionTokens === 'number') {
    const dur = typeof durationMs === 'number' && durationMs > 0
      ? ' in ' + (durationMs / 1000).toFixed(1) + ' s'
      : '';
    const think = own && p.thinking ? ' incl. thinking' : '';
    const text = 'Last reply: ' + fmtNum(completionTokens) + ' tok' + think + dur;
    status = statusSlotHtml('<span class="muted">' + escText(text) + '</span>',
      text + (think ? ' · llama.cpp counts reasoning and answer tokens together' : ''), '', own ? promptSizeHtml(p) : '');
  }
  // Nothing measured yet on this server: one sentence instead of four "—"
  // tiles, an empty bar and an empty history.
  const empty = !rows.length && !p.generating && !p.startedAt;
  document.body.classList.toggle('perf-empty', empty);
  if (metricsEl) {
    // The empty sentence shows once per server; every later state keeps the slot's height.
    metricsEl.innerHTML = status || (rows.length ? statusSlotHtml('', '', '', '')
      : '<span class="muted">No requests yet. Speed, prompt reuse and context use appear after the first reply' + (remoteMode ? ' (measured from this window, network included).' : '.') + '</span>');
    metricsEl.title = Array.isArray(perfLines) ? perfLines.join('\n') : '';
  }
}

/** A curated mode owns sampling: show its defaults instead of inert inputs. */
function renderModeOverrideHint(mode) {
  const strip = $('modeStrip');
  if (!strip) return;
  // A sampling-free profile only switches the template: keep the user's sampling editable.
  document.querySelectorAll<HTMLElement>('#copilotCard .samp-free').forEach((el) => el.classList.toggle('hidden', !!mode && !mode.samplingFree));
  if (!mode) {
    strip.classList.add('hidden');
    strip.title = '';
    return;
  }
  strip.classList.remove('hidden');
  $('modeStripName').textContent = mode.defaultMode;
  const values = $('modeStripValues');
  values.textContent = '';
  if (mode.samplingFree) {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.textContent = 'your sampling';
    values.appendChild(chip);
    strip.title =
      mode.familyLabel + ' model detected — the Model Mode picker in Copilot Chat or the Copilot SDK harness switches thinking per request. "' +
      mode.defaultMode + '" is the default. No sampler is published for this model, so requests use the Sampling settings below.';
    return;
  }
  for (const text of ['T ' + mode.temperature, 'p ' + mode.topP, 'k ' + mode.topK]) {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.textContent = text;
    values.appendChild(chip);
  }
  strip.title =
    mode.familyLabel + ' model detected — the Model Mode picker in Copilot Chat or the Copilot SDK harness selects the sampling preset per request. "' +
    mode.defaultMode + '" is the default and sends temperature ' + mode.temperature + ', top_p ' + mode.topP +
    ', top_k ' + mode.topK + '. The preset also supplies min-p and repetition, presence, and frequency penalties. Max tokens and the overthinking penalty still apply.';
}

function syncMmprojOffloadUi(cpuOnly) {
  const el = $('mmprojOffloadToGpu');
  if (!el) return;
  const row = $('mmprojAttach');
  const projPath = (row && (row.dataset.path || '').trim()) || '';
  el.disabled = !!cpuOnly || !projPath;
  syncPlacementUi();
}

const placementSupported = (feature: 'mmprojDevice' | 'draftDevice') => !!lastPayload?.serverFeatures?.[feature];
const draftPath = (): string => $('draftModelPathHint').dataset.path || '';
const hasDflashDraft = () => !!draftPath() && draftPath() !== mtpSidecarPath && !isMtpDraftName(draftPath());
const hasBakedMtp = () => !!(memInputs && memInputs.nextnPredictLayers > 0);
/** A separate draft GGUF can be placed; built-in MTP layers and n-gram lookup cannot. */
const draftIsPlaced = (mode: string) => modeUsesDflash(mode) ? hasDflashDraft()
  : modeUsesMtp(mode) && (isMtpDraftName(draftPath()) || (!hasBakedMtp() && sidecarMtpAvailable()));
/** Drafting method last used per model, so Off can be undone. */
const draftModeUsed: { model: string; mode: string } = { model: '', mode: '' };
const resumeMode = () => resumeDraftMode(
  draftModeUsed.model === (lastPayload?.state?.selectedModelPath || '') ? draftModeUsed.mode : '',
  { mtp: hasBakedMtp() || sidecarMtpAvailable(), dflash: hasDflashDraft() });

/** Update the buttons in place; rebuilding them would drop keyboard focus on every status poll. */
function renderPlaceButtons(id: string, buttons: PlaceButton[]) {
  const seg = $(id);
  if (Array.from(seg.children as HTMLCollectionOf<HTMLElement>, b => b.dataset.place).join('|') !== buttons.map(b => b.value).join('|')) {
    seg.textContent = '';
    for (const b of buttons) {
      const el = document.createElement('button');
      el.type = 'button';
      el.dataset.place = b.value;
      seg.appendChild(el);
    }
  }
  buttons.forEach((b, i) => {
    const el = seg.children[i] as HTMLElement;
    el.className = 'seg-btn' + (b.state === 'on' ? ' active' : b.state === 'auto' ? ' auto-hit' : '');
    el.setAttribute('aria-pressed', String(b.state === 'on'));
    if (b.value === 'menu') el.setAttribute('aria-haspopup', 'true');
    el.textContent = b.label;
    el.title = b.title;
  });
  seg.parentElement.classList.toggle('cards', buttons.some(b => b.value === 'auto' && b.label === 'Auto'));
}

/** Projector and Drafting rows of the Model card, from the Advanced controls that hold the settings. */
function syncPlacementUi() {
  if (!lastPayload) return;
  const gpus = gpuInfos || [];
  const mainGpu = readMainGpuIndex();
  renderPlaceButtons('mmprojSeg', placementButtons({
    gpus,
    value: projectorPlacement($('mmprojOffloadToGpu').checked, $('mmprojDevice').value, placementSupported('mmprojDevice')),
    supported: placementSupported('mmprojDevice'),
    autoTargets: [mainGpu],
    autoTitle: 'Auto: runs on the main GPU',
  }));

  const model = lastPayload.state?.selectedModelPath || '';
  const current = $('speculativeMode').value || 'off';
  const on = current !== 'off';
  if (on && (draftModeUsed.model !== model || draftModeUsed.mode !== current)) {
    draftModeUsed.model = model;
    draftModeUsed.mode = current;
    saveUiState();
  }
  const mode = on ? current : resumeMode();
  $('draftAttach').classList.toggle('hidden', !model || !mode);
  $('draftAttach').classList.toggle('off', !on);
  $('addDraftBtn').classList.toggle('hidden', !model || !!mode);
  if (!mode) return;
  const placed = draftIsPlaced(mode);
  $('draftMethodName').textContent = draftModeLabel(mode) + (placed ? ''
    : modeUsesDflash(mode) ? ' · no draft model'
      : modeUsesMtp(mode) ? ' · runs with the model' : ' · no draft model needed');
  $('draftMethodBtn').title = (placed ? (modeUsesDflash(mode) ? draftPath() : mtpSidecarPath || draftPath()) + '\n' : '') + 'Choose the drafting method or draft model';
  const supported = placementSupported('draftDevice');
  renderPlaceButtons('draftSeg', draftingButtons(on, placed && !cpuOnlyLive() ? placementButtons({
    gpus,
    value: on ? draftPlacement(Number($('draftGpuOffload').value), $('draftDevice').value, supported) : '',
    supported,
    autoTargets: draftAutoTargets(gpus, $('splitMode').value || 'layer', mainGpu, readTensorSplitFromUi()),
    autoTitle: 'Auto: runs wherever the main model runs',
  }) : undefined));
}

/** After a placement button changed the Advanced controls. */
function placementChanged() {
  scheduleSaveLoad();
  refreshMemoryLive();
  syncPerformanceFeatureUi();
}
function placeProjector(to: string) {
  const offload = $('mmprojOffloadToGpu');
  if (offload.disabled) return;
  offload.checked = to !== 'ram';
  if (to !== 'ram' && placementSupported('mmprojDevice')) $('mmprojDevice').value = to === 'auto' ? '' : to;
  placementChanged();
}
function placeDraft(to: string) {
  if (to === 'off') return setDraftMode('off');
  const wasOff = $('speculativeMode').value === 'off';
  if (wasOff) setDraftMode(resumeMode() || 'off');
  if (to !== 'on') {
    const next = draftPlacementSettings(to, Number($('draftGpuOffload').value), $('draftDevice').value, placementSupported('draftDevice'));
    $('draftGpuOffload').value = String(next.gpuLayers);
    $('draftDevice').value = next.device;
  }
  placementChanged();
  if (wasOff) flushLoad();
}
function setDraftMode(mode: string) {
  $('speculativeMode').value = mode;
  speculativeModeChanged();
  placementChanged();
}
/** Save pending edits now, and read back what the host made of them (it may attach an MTP sidecar). */
function flushLoad() {
  if (saveLoadTimer) clearTimeout(saveLoadTimer);
  saveLoadTimer = null;
  const changes = loadChanges();
  if (Object.keys(changes).length) vscode.postMessage({ type: 'saveLoad', payload: changes });
}

type PlaceMenuItem = { label: string; detail?: string; active?: boolean; pick: () => void };
let placeMenuOpener: HTMLElement | null = null;
function closePlaceMenus(refocus = false) {
  for (const id of ['mmprojMenu', 'draftMenu', 'cfgProfileMenu']) $(id).classList.add('hidden');
  if (placeMenuOpener) {
    placeMenuOpener.setAttribute('aria-expanded', 'false');
    if (refocus) placeMenuOpener.focus();
  }
  placeMenuOpener = null;
}
function togglePlaceMenu(id: 'mmprojMenu' | 'draftMenu' | 'cfgProfileMenu', opener: HTMLElement, items: PlaceMenuItem[]) {
  const reopen = placeMenuOpener !== opener;
  closePlaceMenus();
  if (!reopen) return;
  const menu = $(id);
  menu.textContent = '';
  for (const item of items) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'menu-item' + (item.active ? ' active' : '');
    b.setAttribute('aria-pressed', String(!!item.active));
    for (const [cls, text] of [['', item.label], ['sub', item.detail || '']]) {
      const span = document.createElement('span');
      span.className = cls;
      span.textContent = text;
      b.appendChild(span);
    }
    b.title = item.detail || '';
    b.addEventListener('click', () => { closePlaceMenus(true); item.pick(); });
    menu.appendChild(b);
  }
  menu.classList.remove('hidden');
  opener.setAttribute('aria-expanded', 'true');
  placeMenuOpener = opener;
}
// ---- Settings profiles of the selected model ----

/** Name form in the profile box: closed, saving a new profile, or renaming the active one. */
let profileForm: { kind: 'new' | 'rename'; model: string } | null = null;
/** Chip that was clicked, until the host answers: picking may have to look for GPUs first. */
let profilePick = '';

/** Send a profile action together with edits that are not saved yet, so they arrive in order. */
function profileAction(type: ProfileAction['type'], extra: Record<string, unknown> = {}) {
  clearTimeout(saveLoadTimer);
  clearTimeout(saveRequestTimer);
  saveLoadTimer = saveRequestTimer = null;
  vscode.postMessage({ type, model: lastPayload.profiles.model, ...extra, ...(formReady ? { payload: loadChanges(), request: requestChanges() } : {}) } as ProfileAction);
}
function pickProfile(id: string) {
  profileForm = null;
  profilePick = id;
  renderProfiles();
  profileAction('pickProfile', { id });
}
function openProfileForm(kind: 'new' | 'rename', name: string) {
  const v = lastPayload?.profiles;
  if (!v) return;
  profileForm = { kind, model: v.model };
  $('cfgProfileName').value = name;
  $('cfgProfileRequest').checked = true;
  renderProfiles();
  $('cfgProfileName').focus();
  $('cfgProfileName').select();
}
function closeProfileForm() {
  profileForm = null;
  renderProfiles();
}
function profileNameTaken(): string {
  const v = lastPayload.profiles;
  const name = $('cfgProfileName').value.replace(/\s+/g, ' ').trim().toLowerCase();
  return v.items.some(i => i.name.toLowerCase() === name && !(profileForm?.kind === 'rename' && i.id === v.active))
    ? 'This name is already used for this model.' : '';
}
function commitProfileForm() {
  const name = $('cfgProfileName').value.trim();
  if (!profileForm || !name || profileNameTaken()) return;
  const rename = profileForm.kind === 'rename';
  profileForm = null;
  if (rename) profileAction('renameProfile', { id: lastPayload.profiles.active, name });
  else profileAction('saveProfile', { name, includeRequest: $('cfgProfileRequest').checked });
  renderProfiles();
}
function profileMenuItems(): PlaceMenuItem[] {
  const v = lastPayload.profiles;
  const names = v.items.map(i => i.name.toLowerCase());
  let copy = v.activeName.slice(0, 33) + ' copy';
  for (let i = 2; names.includes(copy.toLowerCase()); i++) copy = v.activeName.slice(0, 31) + ' copy ' + i;
  return [
    { label: 'Rename…', pick: () => openProfileForm('rename', v.activeName) },
    { label: 'Duplicate…', pick: () => openProfileForm('new', copy) },
    { label: 'Delete', pick: () => profileAction('deleteProfile', { id: v.active }) },
  ];
}
const speedText = (speed?: number) => speed ? (speed < 10 ? speed.toFixed(1) : Math.round(speed)) + ' tok/s' : 'not measured';

function renderProfiles() {
  const v = lastPayload?.profiles;
  $('cfgProfile').classList.toggle('hidden', !v || remoteMode);
  if (!v || remoteMode) return;
  if (profileForm && profileForm.model !== v.model) profileForm = null;
  const shown = profilePick || v.active;
  const own = v.active !== 'auto';
  const edited = !profilePick && v.changes.length > 0;
  const item = v.items.find(i => i.id === shown) || v.items[0];
  const spill = !profilePick && lastMemoryView?.level === 'spill';

  const chips = $('cfgProfileChips');
  const want = [...v.items.map(i => i.id), 'more', 'add'];
  if (Array.from(chips.children as HTMLCollectionOf<HTMLElement>, c => c.dataset.profile).join('|') !== want.join('|')) {
    chips.textContent = '';
    for (const id of want) {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.profile = id;
      chips.appendChild(b);
    }
  }
  const part = (cls: string, text = '', title = '') => {
    const span = document.createElement('span');
    span.className = cls;
    span.textContent = text;
    span.title = title;
    return span;
  };
  v.items.forEach((i, n) => {
    const b = chips.children[n] as HTMLElement;
    const on = i.id === shown;
    b.className = 'chip' + (on ? ' active' : '');
    b.setAttribute('aria-pressed', String(on));
    if (on && own && !profilePick) b.setAttribute('aria-haspopup', 'true');
    else b.removeAttribute('aria-haspopup');
    const parts = [part('', i.name)];
    if (on && spill) parts.push(part('cfg-warn', '⚠', 'Does not fit'));
    if (on && edited) parts.push(part('cfg-dot', '', 'Edited'));
    if (on && own && !profilePick) parts.push(part('', '▾'));
    b.replaceChildren(...parts);
    b.title = (i.detail ? i.detail + ' · ' : '') + speedText(i.speed);
  });
  const more = chips.children[v.items.length] as HTMLElement;
  more.className = 'chip gone';
  more.setAttribute('aria-haspopup', 'true');
  const add = chips.lastElementChild as HTMLElement;
  add.className = 'chip add';
  add.replaceChildren(part('', v.items.length > 1 ? '+' : '+ Save as profile'));
  add.title = 'Save the current settings as a profile for this model';
  add.setAttribute('aria-label', add.title);

  const form = !!profileForm;
  $('cfgProfileInfo').classList.toggle('hidden', form || edited || !item.detail);
  $('cfgProfileDetail').textContent = (item.id === 'auto' ? 'Recommended: ' : '') + item.detail;
  $('cfgProfileSpeed').textContent = speedText(item.speed);
  $('cfgProfileSpeed').title = 'Median generation speed of recent replies with exactly these settings';

  $('cfgProfileEdited').classList.toggle('hidden', form || !edited);
  if (edited) {
    const files = ['draftModelPath', 'mmprojPath', 'plePath', 'chatTemplateFile', 'loraAdapters'];
    const text = v.changes.map(c => c.label + ' ' + (files.includes(c.key) ? '' : c.from + ' ') + '→ ' + c.to);
    $('cfgProfileDiff').textContent = 'Edited: ' + text.slice(0, 3).join(', ') + (text.length > 3 ? ', +' + (text.length - 3) + ' more' : '');
    $('cfgProfileDiff').title = text.join('\n');
    $('cfgProfileUpdate').textContent = 'Update ' + v.activeName;
    $('cfgProfileUpdate').classList.toggle('hidden', !own);
    $('cfgProfileSave').textContent = own ? 'Save as new…' : 'Save as profile…';
    $('cfgProfileSave').className = (own ? 'secondary' : 'primary') + ' small';
  }

  $('cfgProfileForm').classList.toggle('hidden', !form);
  if (form) {
    const taken = profileNameTaken();
    $('cfgProfileProblem').textContent = taken;
    $('cfgProfileProblem').classList.toggle('hidden', !taken);
    $('cfgProfileRequestRow').classList.toggle('hidden', profileForm.kind === 'rename');
    const R = readRequest();
    $('cfgProfileRequestText').textContent = 'Include Chat Requests (temperature ' + R.temperature + ', top-p ' + R.topP + ', …)';
    $('cfgProfileCommit').textContent = profileForm.kind === 'rename' ? 'Rename' : 'Save';
    $('cfgProfileCommit').disabled = !!taken || !$('cfgProfileName').value.trim();
  }

  $('cfgProfileFit').classList.toggle('hidden', !spill);
  if (spill) {
    $('cfgProfileFitText').textContent = '⚠ ' + lastMemoryView.headline;
    const fix = (lastMemoryView.fixes || [])[0];
    $('cfgProfileFitBtn').classList.toggle('hidden', !fix);
    $('cfgProfileFitBtn').title = fix ? fix.label + ' → ' + fix.detail : '';
  }

  const picks = { draft: 'pickDraftModel', mmproj: 'pickMmproj', ple: 'pickPle', lora: 'pickLora', template: 'pickChatTemplate' };
  $('cfgProfileNotices').replaceChildren(...(profilePick ? [] : v.notices).map(n => {
    const line = document.createElement('div');
    line.className = 'cfg-line cfg-missing';
    const acts = part('cfg-acts');
    const act = (label: string, go: () => void) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'link-btn';
      b.textContent = label;
      b.addEventListener('click', go);
      acts.appendChild(b);
    };
    if (picks[n.kind]) act('Choose file…', () => { flushLoad(); vscode.postMessage({ type: picks[n.kind] }); });
    act('Remove from profile', () => profileAction('forgetMissing', { kind: n.kind }));
    line.replaceChildren(part('', n.text), acts);
    return line;
  }));

  $('cfgProfileNote').classList.toggle('hidden', form || !v.note || !!profilePick);
  $('cfgProfileNoteText').textContent = v.note?.text || '';
  $('cfgProfileUndo').textContent = v.note?.action || '';
  fitProfileChips();
}

/**
 * At most two lines of chips. The first ones, the active one and "+" keep their
 * place; the rest moves into "+N more".
 */
function fitProfileChips() {
  const chips = $('cfgProfileChips');
  const all = Array.from(chips.children as HTMLCollectionOf<HTMLElement>);
  const more = all.find(b => b.dataset.profile === 'more');
  const own = all.filter(b => b.dataset.profile !== 'more' && b.dataset.profile !== 'add');
  if (!more || !chips.offsetWidth) return;
  for (const b of own) b.classList.remove('gone');
  more.classList.add('gone');
  const lines = () => new Set(all.filter(b => !b.classList.contains('gone')).map(b => b.offsetTop)).size;
  for (let i = own.length - 1; i > 0 && lines() > 2; i--) {
    if (own[i].classList.contains('active')) continue;
    own[i].classList.add('gone');
    more.classList.remove('gone');
    more.textContent = '+' + own.filter(b => b.classList.contains('gone')).length + ' more ▾';
  }
}
if (typeof ResizeObserver === 'function') new ResizeObserver(fitProfileChips).observe($('cfgProfileChips'));

$('cfgProfileChips').addEventListener('click', function (e) {
  const b = e.target.closest ? e.target.closest('[data-profile]') : null;
  const v = lastPayload?.profiles;
  if (!b || !v) return;
  const id = b.dataset.profile;
  if (id === 'add') { closePlaceMenus(); return openProfileForm('new', v.suggestion); }
  if (id === 'more') {
    const gone = Array.from(b.parentElement.querySelectorAll('.chip.gone') as NodeListOf<HTMLElement>, c => c.dataset.profile);
    return togglePlaceMenu('cfgProfileMenu', b, v.items.filter(i => gone.includes(i.id))
      .map(i => ({ label: i.name, detail: i.detail + ' · ' + speedText(i.speed), pick: () => pickProfile(i.id) })));
  }
  if (id !== v.active) { closePlaceMenus(); return pickProfile(id); }
  if (id !== 'auto') togglePlaceMenu('cfgProfileMenu', b, profileMenuItems());
});
$('cfgProfileUpdate').addEventListener('click', () => profileAction('updateProfile'));
$('cfgProfileSave').addEventListener('click', () => openProfileForm('new', lastPayload.profiles.suggestion));
$('cfgProfileRevert').addEventListener('click', () => profileAction('revertProfile'));
$('cfgProfileUndo').addEventListener('click', () => profileAction('undoProfile'));
$('cfgProfileFitBtn').addEventListener('click', () => {
  const fix = (lastMemoryView?.fixes || [])[0];
  if (fix) applyLoadPatch(fix.patch);
});
$('cfgProfileName').addEventListener('input', renderProfiles);
$('cfgProfileName').addEventListener('keydown', function (e) {
  if (e.key === 'Enter') commitProfileForm();
  else if (e.key === 'Escape') closeProfileForm();
});
$('cfgProfileCommit').addEventListener('click', commitProfileForm);
$('cfgProfileCancel').addEventListener('click', closeProfileForm);

function gpuMenuItems(value: string, place: (to: string) => void): PlaceMenuItem[] {
  return (gpuInfos || []).map((g, i) => {
    // Estimate for cards the current settings use; what the driver reports for idle ones.
    const used = (lastMemoryView?.devices || []).find(d => d.gpuIndex === i)?.usedBytes ?? g.usedBytes ?? 0;
    const free = g.totalBytes - used;
    return {
      label: gpuLabel(g, i),
      detail: free > 0 ? '~' + fmtBytes(free) + ' free' : 'full',
      active: g.llamaDeviceId === value,
      pick: () => place(g.llamaDeviceId),
    };
  });
}
function draftMethodItems(): PlaceMenuItem[] {
  const current = $('speculativeMode').value;
  const mtp = hasBakedMtp() || sidecarMtpAvailable();
  const dflash = hasDflashDraft();
  const mtpDetail = hasBakedMtp() ? 'built into this model' : 'separate draft model';
  const pickDraft = () => { flushLoad(); vscode.postMessage({ type: 'pickDraftModel' }); };
  const use = (mode: string) => () => { setDraftMode(mode); flushLoad(); };
  const item = (mode: string, detail: string, pick = use(mode)): PlaceMenuItem =>
    ({ label: draftModeLabel(mode), detail, active: current === mode, pick });
  return [
    ...(mtp ? [item('mtp', mtpDetail)] : []),
    // Without a draft model DFlash cannot run, so its entry asks for one.
    dflash ? item('dflash', baseFileName(draftPath())) : item('dflash', 'choose a draft model…', pickDraft),
    item('ngram', 'no draft model needed'),
    ...(mtp ? [item('ngram-mtp', mtpDetail)] : []),
    ...(dflash ? [item('ngram-dflash', baseFileName(draftPath()))] : []),
    { label: 'Choose draft GGUF…', pick: pickDraft },
    { label: 'Find matching drafts…', detail: 'in Advanced settings', pick: () => {
      if (!modeUsesDflash(current)) setDraftMode(current.startsWith('ngram') ? 'ngram-dflash' : 'dflash');
      flushLoad();
      vscode.postMessage({ type: 'openAdvanced' });
    } },
  ];
}

function applyCpuOnlyUi(cpuOnly) {
  // GPU-only controls are hidden (not just dimmed) on CPU; values stay saved.
  document.body.classList.toggle('cpu-only', !!cpuOnly);
  $('gpuOffload').disabled = cpuOnly;
  $('gpuOffloadRange').disabled = cpuOnly;
  $('offloadKvCacheToGpu').disabled = cpuOnly;
  syncMmprojOffloadUi(cpuOnly);
  $('gpuOffloadHint').textContent = cpuOnly
    ? 'CPU backend — GPU layers are ignored; everything runs in system RAM.'
    : '';
  $('gpuOffloadHint').classList.toggle('hidden', !cpuOnly);
  $('nglAll').disabled = cpuOnly;
  $('nglCustom').disabled = cpuOnly;
  $('gpuOffloadRow').style.opacity = cpuOnly ? '0.55' : '1';
  syncNglMode();

  // --n-cpu-moe only splits experts GPU↔CPU; meaningless when everything is already on CPU.
  $('nCpuMoe').disabled = cpuOnly;
  $('nCpuMoeRange').disabled = cpuOnly;
  const showMoe = modelIsMoe && !cpuOnly;
  $('moeFields').classList.toggle('hidden', !showMoe);
  if (modelIsMoe) {
    $('moeHint').textContent = cpuOnly
      ? 'CPU backend — experts already run in system RAM; CPU MoE layers (--n-cpu-moe) does not apply.'
      : moeHintDefault;
  }
  // --n-cpu-ffn is the dense counterpart: hidden for MoE models (experts use
  // --n-cpu-moe) and on the CPU backend.
  $('nCpuFfn').disabled = cpuOnly;
  $('nCpuFfnRange').disabled = cpuOnly;
  $('ffnFields').classList.toggle('hidden', modelIsMoe || cpuOnly);
  if (!modelIsMoe) {
    $('ffnHint').textContent = cpuOnly
      ? 'CPU backend — weights already run in system RAM; CPU FFN layers (--n-cpu-ffn) does not apply.'
      : ffnHintDefault;
  }
  $('moeRow').classList.toggle('hidden', cpuOnly);

  const dual = $('dualGpuRow');
  if (dual) {
    const showDual = !cpuOnly && gpuInfos && gpuInfos.length >= 2;
    dual.classList.toggle('hidden', !showDual);
    const sm = $('splitMode');
    const mg = $('mainGpu');
    if (sm) sm.disabled = cpuOnly;
    if (mg) mg.disabled = cpuOnly;
    syncTensorSplitEnabled();
    const hint = $('dualGpuHint');
    if (hint && showDual) {
      hint.textContent = splitModeIsNone()
        ? 'Every GPU layer stays on the Main GPU; the other cards stay free.'
        : 'Pick the faster card as Main GPU, then give it more of the weights.';
      hint.title = gpuInfos.map((g, i) => gpuFullLabel(g, i) + ' · ' + fmtBytes(g.totalBytes)).join('\n');
    }
  }
  renderOffloadSum();
}

function splitModeIsNone() {
  return !!( $('splitMode') && $('splitMode').value === 'none' );
}

function applyDualGpuUi(L) {
  fillMainGpuSelect(L.mainGpu ?? 0);
  const n = (gpuInfos && gpuInfos.length) || 0;
  if (n < 2) {
    syncTensorSplitPctLabel();
    return false;
  }
  let split = L.tensorSplit || '';
  if (isLegacyGpu0FirstSplit(split) && clampMainGpu(L.mainGpu ?? 0, n) > 0) {
    const shares = tensorSplitShares(split, gpuInfos);
    split = tensorSplitForMainShare(Math.max.apply(null, shares), L.mainGpu ?? 0, n);
  }
  const nLayers = Math.max(1, (memInputs && memInputs.blockCount) || 1);
  const share = mainWeightShareFromSplitLive(
    split,
    L.mainGpu ?? 0,
    gpuInfos,
    L.splitMode,
    liveMassOpts(L),
    nLayers,
    liveLayersOnGpu(L)
  );
  const pct = Math.min(90, Math.max(10, Math.round(share * 100)));
  const range = $('tensorSplitRange');
  if (range && !fieldFocused('tensorSplitRange')) range.value = String(pct);
  syncTensorSplitEnabled();
  return isLegacyGpu0FirstSplit(L.tensorSplit) && clampMainGpu(L.mainGpu ?? 0, n) > 0;
}

// Memory: the extension runs core's estimator on the form values and sends
// back a verdict. The webview has no estimator of its own.
let estimateSeq = 0;
let renderedSeq = 0;
let estimateTimer = null;
function requestEstimate() {
  if (estimateTimer) clearTimeout(estimateTimer);
  estimateTimer = setTimeout(() => {
    estimateTimer = null;
    estimateSeq += 1;
    vscode.postMessage({ type: 'estimate', seq: estimateSeq, draftRequestId: draftChoices.length ? draftRequestId : undefined, payload: readLoad(), cpuOnly: cpuOnlyLive() });
  }, 90);
}
function refreshMemoryLive() { requestEstimate(); }
function scheduleLiveMemory() { requestEstimate(); }

const SEG_LABEL = { weights: 'Weights', expertCache: 'Expert cache', vision: 'Projector', draft: 'Spec', kv: 'KV', overhead: 'Overhead' };

function memBar(device, targetFree) {
  const bar = document.createElement('div');
  bar.className = 'mem-stack';
  const scale = Math.max(device.capacityBytes || 0, device.usedBytes || 0) || 1;
  for (const seg of device.segments || []) {
    if (!(seg.bytes > 0)) continue;
    const el = document.createElement('span');
    el.className = 'seg-' + seg.key;
    el.style.width = Math.max(0.5, (seg.bytes / scale) * 100) + '%';
    el.title = seg.label + ': ~' + fmtBytes(seg.bytes);
    bar.appendChild(el);
  }
  if (device.kind !== 'ram' && device.capacityBytes > targetFree && targetFree > 0) {
    const mark = document.createElement('i');
    mark.className = 'target';
    mark.style.left = (((device.capacityBytes - targetFree) / scale) * 100) + '%';
    mark.title = 'Target: keep ' + fmtBytes(targetFree) + ' free';
    bar.appendChild(mark);
  }
  return bar;
}

function renderMemoryView(view) {
  const verdict = $('memVerdict');
  const devicesEl = $('memDevices');
  const legend = $('memLegend');
  const fixes = $('memFixes');
  devicesEl.textContent = '';
  fixes.textContent = '';
  legend.textContent = '';
  $('memNotes').textContent = '';
  $('memLines').textContent = '';
  if (!view) {
    lastMemoryView = null;
    verdict.className = 'verdict unknown';
    verdict.textContent = lastPayload?.pleTable?.problem ? 'Fix or clear the PLE attachment to estimate memory.'
      : lastPayload?.pleTable?.missing ? 'Attach a PLE table to estimate memory.'
      : lastPayload?.state?.selectedModelPath ? 'Memory estimate unavailable for this model.'
      : 'Select a model to estimate VRAM / RAM use.';
    legend.classList.add('hidden');
    fixes.classList.add('hidden');
    $('memFootnote').textContent = '';
    renderHeader();
    return;
  }
  lastMemoryView = view;
  verdict.className = 'verdict ' + view.level;
  const icon = view.level === 'good' ? '✓ ' : view.level === 'spill' ? '✕ ' : view.level === 'tight' ? '⚠ ' : '';
  verdict.textContent = icon + view.headline;

  const totals = {};
  for (const d of view.devices || []) {
    const row = document.createElement('div');
    row.className = 'mem-dev';
    const head = document.createElement('div');
    head.className = 'mem-chart-title';
    const name = document.createElement('span');
    name.textContent = d.label + (d.capacityBytes && d.kind !== 'ram' ? ' · ' + fmtBytes(d.capacityBytes) : '');
    name.title = d.fullLabel;
    const sub = document.createElement('span');
    sub.className = 'sub' + (d.level === 'spill' ? ' over' : d.level === 'tight' ? ' warn' : '');
    let text = '~' + fmtBytes(d.usedBytes) + (d.capacityBytes ? ' / ' + fmtBytes(d.capacityBytes) : '');
    if (serverRunning && d.kind !== 'ram' && d.liveUsedBytes > 0) {
      text += ' · live ' + fmtBytes(d.liveUsedBytes);
    }
    sub.textContent = text;
    sub.title = 'Estimate at full context' + (d.liveUsedBytes > 0 ? '. Live = what the driver reports now.' : '');
    head.appendChild(name);
    head.appendChild(sub);
    row.appendChild(head);
    row.appendChild(memBar(d, view.targetFreeBytes));
    devicesEl.appendChild(row);
    for (const s of d.segments || []) {
      if (s.bytes > 0) totals[s.key] = (totals[s.key] || 0) + s.bytes;
    }
  }
  for (const key of ['weights', 'expertCache', 'vision', 'draft', 'kv', 'overhead']) {
    if (!totals[key]) continue;
    const span = document.createElement('span');
    const swatch = document.createElement('i');
    swatch.className = 'seg-' + key;
    span.appendChild(swatch);
    span.appendChild(document.createTextNode(SEG_LABEL[key] + ' ' + fmtBytes(totals[key])));
    legend.appendChild(span);
  }
  legend.classList.toggle('hidden', !Object.keys(totals).length);
  $('memFootnote').textContent = view.footnote || '';

  const fixList = Array.isArray(view.fixes) ? view.fixes : [];
  fixes.classList.toggle('hidden', !fixList.length);
  if (fixList.length) {
    const lead = document.createElement('span');
    lead.className = 'hint';
    lead.textContent = view.level === 'spill' ? 'Make it fit:' : 'Get to ' + fmtBytes(view.targetFreeBytes) + ' free:';
    fixes.appendChild(lead);
    for (const f of fixList) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip fix ' + f.level;
      b.textContent = f.label + ' → ' + f.detail;
      b.title = 'Apply ' + Object.entries(f.patch).map(([k, v]) => k + ' = ' + (v === '' ? 'auto' : v)).join(', ');
      b.addEventListener('click', () => applyLoadPatch(f.patch));
      fixes.appendChild(b);
    }
  }
  for (const [targetId, list] of [['memNotes', view.notes], ['memLines', view.lines]]) {
    const el = $(targetId);
    for (const line of list || []) {
      const div = document.createElement('div');
      div.textContent = String(line);
      el.appendChild(div);
    }
  }
  renderHeader();
}

/** Apply a set of load settings in one round-trip (fix chips, "fit" preset). */
function applyLoadPatch(patch, opts?) {
  if (saveLoadTimer) {
    clearTimeout(saveLoadTimer);
    saveLoadTimer = null;
  }
  markDirtyIfRunning();
  vscode.postMessage({
    type: 'applyLoadPatch',
    payload: Object.assign({}, loadChanges(), patch),
    fitContext: !!(opts && opts.fitContext),
    cpuOnly: cpuOnlyLive(),
  });
}

/**
 * Keep the number input in sync with a range. align (context length) uses
 * step=1 on the range so the thumb tracks the pointer on a 256k-wide axis;
 * the saved value still snaps. Writing range.value during input fights
 * native dragging in Chromium.
 */
function bindRange(numId, rangeId, align?) {
  const num = $(numId);
  const range = $(rangeId);
  if (!num || !range) return;
  function snap(v) {
    const min = Number(range.min);
    const max = Number(range.max);
    let n = Number(v);
    if (!Number.isFinite(n)) n = Number.isFinite(min) ? min : 0;
    if (align > 0) n = Math.round(n / align) * align;
    if (Number.isFinite(min)) n = Math.max(min, n);
    if (Number.isFinite(max) && max >= min) n = Math.min(max, n);
    return n;
  }
  num.addEventListener('input', () => {
    range.value = String(snap(num.value));
    scheduleLiveMemory();
  });
  range.addEventListener('input', () => {
    num.value = String(snap(range.value));
    scheduleLiveMemory();
  });
  if (align > 0) {
    range.addEventListener('change', () => {
      const n = snap(range.value);
      num.value = String(n);
      range.value = String(n);
    });
  }
}
// Context: logarithmic slider (0–1000) that snaps to the common sizes; the
// number box keeps any exact value.
const CTX_SNAPS = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
let ctxMin = 2048;
let ctxMax = 131072;
function ctxToSlider(ctx) {
  const c = Math.min(ctxMax, Math.max(ctxMin, Number(ctx) || ctxMin));
  return Math.round((1000 * Math.log(c / ctxMin)) / Math.log(ctxMax / ctxMin));
}
function sliderToCtx(v) {
  const raw = ctxMin * Math.pow(ctxMax / ctxMin, Number(v) / 1000);
  for (const s of CTX_SNAPS.concat([ctxMax])) {
    if (s <= ctxMax && Math.abs(raw - s) / s < 0.06) return s;
  }
  return Math.max(ctxMin, Math.min(ctxMax, Math.round(raw / 256) * 256));
}
function syncCtxK() {
  const el = $('ctxK');
  if (el) el.textContent = '≈' + fmtTokShort(Number($('contextLength').value));
}
function setContextField(ctx) {
  if (!fieldFocused('contextLength')) setField('contextLength', ctx);
  if (!fieldFocused('contextLengthRange')) $('contextLengthRange').value = String(ctxToSlider(ctx));
  syncCtxK();
}
function renderCtxTicks() {
  const ticks = $('ctxTicks');
  if (!ticks) return;
  ticks.textContent = '';
  const marks = CTX_SNAPS.filter((s) => s >= ctxMin && s < ctxMax * 0.97).concat([ctxMax]);
  for (const s of marks) {
    const t = document.createElement('span');
    t.textContent = fmtTokShort(s);
    t.style.left = (ctxToSlider(s) / 10) + '%';
    ticks.appendChild(t);
  }
}
(function bindContext() {
  const num = $('contextLength');
  const range = $('contextLengthRange');
  num.addEventListener('input', () => {
    range.value = String(ctxToSlider(num.value));
    syncCtxK();
    scheduleLiveMemory();
  });
  range.addEventListener('input', () => {
    num.value = String(sliderToCtx(range.value));
    syncCtxK();
    scheduleLiveMemory();
  });
})();
bindRange('gpuOffload', 'gpuOffloadRange');
bindRange('cpuThreads', 'cpuThreadsRange');
bindRange('nCpuMoe', 'nCpuMoeRange');
bindRange('nCpuFfn', 'nCpuFfnRange');
bindRange('ngramSizeN', 'ngramSizeNRange');
const tsRange = $('tensorSplitRange');
if (tsRange) tsRange.addEventListener('input', syncTensorSplitPctLabel);
$('offloadKvCacheToGpu').addEventListener('change', refreshMemoryLive);
$('evalBatchSize').addEventListener('input', refreshMemoryLive);
$('physicalBatchSize').addEventListener('input', refreshMemoryLive);

/** Higher = more precise. Used to flag lopsided K/V pairs; < 2 = quantized. */
const KV_PRECISION_RANK = {
  q4_0: 0,
  iq4_nl: 0.5,
  q4_1: 0.6,
  q5_0: 0.7,
  q5_1: 0.8,
  f8_e4m3: 1,
  q8_0: 1,
  bf16: 2,
  f16: 2,
  f32: 3,
};

/** llama.cpp can only run a quantized V cache on the Flash Attention path. */
function syncFlashAttentionWarning() {
  const hint = $('kvFlashAttnHint');
  if (!hint) return;
  const vQuantized = KV_PRECISION_RANK[$('cacheTypeV').value] < 2;
  hint.classList.toggle('hidden', !(vQuantized && $('flashAttention').value === 'off'));
}

function syncFp8CacheUi(f) {
  const k = $('cacheTypeK');
  const v = $('cacheTypeV');
  const linked = $('kvTypesLinked').checked;
  k.querySelector('option[value="f8_e4m3"]').disabled = !f.fp8CacheK || (linked && !f.fp8CacheV);
  v.querySelector('option[value="f8_e4m3"]').disabled = !f.fp8CacheV;
  const usesFp8 = k.value === 'f8_e4m3' || v.value === 'f8_e4m3';
  const unavailable = (k.value === 'f8_e4m3' && !f.fp8CacheK) || (v.value === 'f8_e4m3' && !f.fp8CacheV);
  $('fp8CacheHint').classList.toggle('hidden', !usesFp8);
  $('fp8CacheHint').textContent = unavailable ? 'FP8 is unavailable on this build. The unsupported cache uses q8_0.'
    : 'FP8 uses about half the memory of f16. Runtime support depends on the backend and model.';
}

/** Mirror K onto V while linked; warn when V is kept more precise than K. */
function syncKvLink(propagate) {
  const link = $('kvTypesLinked');
  const k = $('cacheTypeK');
  const v = $('cacheTypeV');
  const hint = $('kvMismatchHint');
  if (!link || !k || !v) return;
  const linked = !!link.checked;
  if (linked && propagate !== false) {
    v.value = k.value;
  }
  v.disabled = linked;
  if (hint) {
    const lopsided = KV_PRECISION_RANK[v.value] > KV_PRECISION_RANK[k.value];
    hint.classList.toggle('hidden', linked || !lopsided);
  }
  syncFlashAttentionWarning();
  syncFp8CacheUi(lastPayload?.serverFeatures || {});
}

$('cacheTypeK').addEventListener('change', () => {
  syncKvLink(true);
  refreshMemoryLive();
  scheduleSaveLoad();
});
$('cacheTypeV').addEventListener('change', () => {
  syncKvLink(false);
  refreshMemoryLive();
});
$('kvTypesLinked').addEventListener('change', () => {
  syncKvLink(true);
  refreshMemoryLive();
  scheduleSaveLoad();
});
$('flashAttention').addEventListener('change', syncFlashAttentionWarning);

// 'fit' = largest context that still fits the detected VRAM (core fittingContextLength).
const LOAD_PRESETS: Record<string, any> = {
  agent: { contextLength: 65536, cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', slots: 1 },
  context: { contextLength: 'fit', cacheTypeK: 'q8_0', cacheTypeV: 'q4_0', slots: 1 },
  quality: { contextLength: 65536, cacheTypeK: 'f16', cacheTypeV: 'q8_0', slots: 1 },
};

function currentPresetId() {
  const k = $('cacheTypeK').value;
  const v = $('cacheTypeV').value;
  if (Number($('maxConcurrentPredictions').value) !== 1) return '';
  const ctx = Number($('contextLength').value);
  const maxCtx = ctxMax;
  for (const [id, p] of Object.entries(LOAD_PRESETS)) {
    if (p.cacheTypeK !== k || p.cacheTypeV !== v) continue;
    // 'fit' depends on live VRAM, so any context counts as a match once the
    // distinctive K/V pair lines up.
    if (p.contextLength === 'fit' || ctx === Math.min(p.contextLength, maxCtx)) return id;
  }
  return '';
}

/** Highlight the matching preset, or "Custom" with what the mix is. */
function highlightPreset() {
  const active = currentPresetId();
  document.querySelectorAll<HTMLElement>('#presetChips .chip[data-preset]').forEach((chip) => {
    chip.classList.toggle('active', chip.dataset.preset === active);
  });
  const custom = $('presetCustom');
  if (custom) custom.classList.toggle('active', !active);
  const hint = $('presetHint');
  if (hint) {
    const k = $('cacheTypeK').value;
    const v = $('kvTypesLinked').checked ? k : $('cacheTypeV').value;
    const slots = Number($('maxConcurrentPredictions').value) || 1;
    const mix = fmtTokShort(Number($('contextLength').value)) + ' window · KV ' + k + '/' + v + ' · ' + slots + ' slot' + (slots === 1 ? '' : 's');
    hint.textContent = active
      ? mix + '. Presets set context, KV cache types and slots together.'
      : 'Custom: ' + mix + '.';
  }
}

function applyPreset(id) {
  const p = LOAD_PRESETS[id];
  if (!p) return;
  $('maxConcurrentPredictions').value = p.slots;
  $('cacheTypeK').value = p.cacheTypeK;
  $('cacheTypeV').value = p.cacheTypeV;
  $('kvTypesLinked').checked = p.cacheTypeK === p.cacheTypeV;
  syncKvLink(false);
  syncFlashAttentionWarning();
  if (p.contextLength === 'fit') {
    // The extension searches with core's estimator and pushes the result.
    applyLoadPatch({ cacheTypeK: p.cacheTypeK, cacheTypeV: p.cacheTypeV, maxConcurrentPredictions: p.slots }, { fitContext: true });
    return;
  }
  setContextField(Math.min(p.contextLength, ctxMax));
  highlightPreset();
  refreshMemoryLive();
  scheduleSaveLoad();
}

document.querySelectorAll<HTMLElement>('#presetChips .chip[data-preset]').forEach((chip) => {
  chip.addEventListener('click', () => applyPreset(chip.dataset.preset));
});

// Persist load edits so dirty tracking / reload uses the form values.
const loadFieldIds = [
  'contextLength', 'contextLengthRange', 'gpuOffload', 'gpuOffloadRange',
  'cpuThreads', 'cpuThreadsRange', 'evalBatchSize', 'physicalBatchSize',
  'maxConcurrentPredictions', 'nCpuMoe', 'nCpuMoeRange', 'nCpuFfn', 'nCpuFfnRange', 'offloadKvCacheToGpu',
  'mmprojOffloadToGpu', 'mmprojDevice', 'draftDevice', 'cacheRamMiB',
  'cacheTypeK', 'cacheTypeV',
  'keepModelInMemory', 'tryMmap', 'lazyMode', 'unifiedKvCache', 'flashAttention',
  'contextCheckpoints', 'cacheReuse',
  'reasoningFormat', 'reasoningBudgetUnlimited', 'reasoningBudget',
  'chatTemplateName', 'chatTemplateJinja',
  'ropeBaseAuto', 'ropeFreqBase', 'ropeScaleAuto', 'ropeFreqScale',
  'seedRandom', 'seed', 'speculativeMode', 'maxDraftTokens', 'minDraftTokens',
  'draftProbability', 'dflashProbability', 'draftGpuOffload', 'draftSampling', 'draftBatchSize', 'moeCacheMiB', 'moeCacheCpuPercent',
  'ngramVariant', 'ngramSizeN', 'ngramSizeNRange', 'ngramSizeM', 'ngramMinHits',
  'tensorSplitRange', 'splitMode', 'mainGpu'
];
for (const id of loadFieldIds) {
  const el = $(id);
  if (!el) continue;
  el.addEventListener('change', () => { scheduleSaveLoad(); refreshMemoryLive(); syncPerformanceFeatureUi(); });
  el.addEventListener('input', () => { scheduleSaveLoad(); scheduleLiveMemory(); syncTensorSplitPctLabel(); syncPerformanceFeatureUi(); });
}

// Advanced: mark values that differ from Llama AIO defaults, filter by label or flag.
const ADV_KEYS = new Set([
  'cpuThreads', 'evalBatchSize', 'physicalBatchSize', 'maxConcurrentPredictions', 'flashAttention',
  'offloadKvCacheToGpu', 'cacheTypeK', 'cacheTypeV', 'keepModelInMemory', 'tryMmap', 'lazyMode',
  'unifiedKvCache', 'contextCheckpoints', 'cacheReuse', 'cacheRamMiB', 'mmprojDevice', 'draftDevice', 'reasoningFormat', 'reasoningBudget',
  'chatTemplateSource', 'chatTemplateName', 'chatTemplateFile', 'chatTemplateJinja',
  'ropeFreqBase', 'ropeFreqScale', 'seed', 'speculativeMode', 'ngramVariant', 'ngramSizeN',
  'ngramSizeM', 'ngramMinHits', 'maxDraftTokens', 'minDraftTokens', 'draftProbability', 'dflashProbability', 'draftGpuOffload', 'draftSampling', 'draftBatchSize',
  'overthinkingPenalty', 'overthinkingPenaltyStrength',
]);
const ADV_ALIAS = {
  reasoningBudgetUnlimited: 'reasoningBudget', ropeBaseAuto: 'ropeFreqBase', ropeScaleAuto: 'ropeFreqScale',
  seedRandom: 'seed', cpuThreadsRange: 'cpuThreads', ngramSizeNRange: 'ngramSizeN',
};
function advRowKey(row) {
  for (const el of row.querySelectorAll('input[id], select[id]')) {
    const key = ADV_ALIAS[el.id] || el.id;
    if (ADV_KEYS.has(key)) return key;
  }
  return '';
}
function refreshAdvancedMarks() {
  const unified = $('unifiedKvCache').checked;
  const slots = Math.max(1, Number($('maxConcurrentPredictions').value) || 1);
  const context = Math.max(512, Number($('contextLength').value) || 512);
  $('slotContextBadge').textContent = unified ? 'Shared KV' : 'Splits context';
  $('slotContextHint').textContent = unified
    ? 'Use 1 for a single chat. With unified KV, current llama.cpp builds let a slot use the full context window while all slots share the cache. Older builds may divide context; the server’s reported limit takes precedence.'
    : 'Use 1 for a single chat. Without unified KV, context is divided across slots: ' + context.toLocaleString() + ' / ' + slots + ' ≈ ' + Math.floor(context / slots).toLocaleString() + ' tokens per request.';
  const body = $('advancedBody');
  if (!body) return;
  const L = { ...readRequest(), ...readLoad() };
  const query = String(($('advFilter') && $('advFilter').value) || '').trim().toLowerCase();
  const changedOnly = !!($('advChangedOnly') && $('advChangedOnly').checked);
  const filtering = !!query || changedOnly;
  let changedCount = 0;
  const rows = [...body.querySelectorAll('.row, .toggle')];
  for (const row of rows) {
    const key = advRowKey(row);
    const changed = !!key && key in loadDefaults && JSON.stringify(L[key]) !== JSON.stringify(loadDefaults[key]);
    row.classList.toggle('changed', changed);
    // Settings hidden for this mode (e.g. n-gram variant with MTP) do not count.
    if (changed && !row.closest('.hidden')) changedCount++;
    const flags = [...row.querySelectorAll('[data-flag]')].map((n) => n.getAttribute('data-flag')).join(' ');
    const text = (row.textContent + ' ' + flags).toLowerCase();
    const visible = (!query || text.includes(query)) && (!changedOnly || changed);
    row.classList.toggle('filtered-out', filtering && !visible);
  }
  // Hide sub-headings (and spec groups) that have nothing left to show.
  for (const title of body.querySelectorAll('.subgroup-title, .spec-group-title')) {
    let n = title.nextElementSibling;
    let any = false;
    while (n && !n.classList.contains('subgroup-title')) {
      if (n.matches('.row, .toggle, .spec-group') && !n.classList.contains('hidden')) {
        const inner = n.matches('.spec-group') ? [...n.querySelectorAll('.row')] : [n];
        if (inner.some((r) => !r.classList.contains('filtered-out') && !r.classList.contains('hidden'))) any = true;
      }
      n = n.nextElementSibling;
    }
    title.classList.toggle('filtered-out', filtering && !any);
  }
  for (const hint of body.querySelectorAll(':scope > .hint')) hint.classList.toggle('filtered-out', filtering);
  const sum = $('advSum');
  const sumText = changedCount ? changedCount + ' differ from defaults' : 'threads, batch, KV, RoPE, speculative';
  if (sum) sum.textContent = sumText;
  const openSum = $('advOpenSum');
  if (openSum) openSum.textContent = sumText;
}
if ($('advFilter')) $('advFilter').addEventListener('input', refreshAdvancedMarks);
if ($('advChangedOnly')) $('advChangedOnly').addEventListener('change', refreshAdvancedMarks);

// Remember open sections and scroll position while the view is hidden (G-15).
const savedUi = vscode.getState() || {};
let scrollRestored = false;
function saveUiState() {
  const folds = [...document.querySelectorAll<HTMLDetailsElement>('details[id]')].filter((d) => d.id !== 'srvMenu');
  const open = folds.filter((d) => d.open).map((d) => d.id);
  // Folds that start open are remembered by being closed instead.
  const closed = folds.filter((d) => !d.open && d.hasAttribute('data-default-open')).map((d) => d.id);
  vscode.setState({ open: open, closed: closed, scrollY: window.scrollY, librarySort: lib.sort, hfSort: lib.hfSort, draftMode: { ...draftModeUsed } });
}
if (savedUi.draftMode) Object.assign(draftModeUsed, savedUi.draftMode);
for (const id of Array.isArray(savedUi.open) ? savedUi.open : []) {
  const d = $(id);
  if (d && d.tagName === 'DETAILS') d.open = true;
}
for (const id of Array.isArray(savedUi.closed) ? savedUi.closed : []) {
  const d = $(id);
  if (d && d.tagName === 'DETAILS' && d.hasAttribute('data-default-open')) d.open = false;
}
if (savedUi.librarySort === 'name' || savedUi.librarySort === 'size' || savedUi.librarySort === 'recent') {
  lib.sort = savedUi.librarySort;
}
if (savedUi.hfSort === 'likes' || savedUi.hfSort === 'lastModified') lib.hfSort = savedUi.hfSort;
document.querySelectorAll<HTMLDetailsElement>('details[id]').forEach((d) => d.addEventListener('toggle', saveUiState));
let scrollSaveTimer = null;
window.addEventListener('scroll', () => {
  if (scrollSaveTimer) clearTimeout(scrollSaveTimer);
  scrollSaveTimer = setTimeout(saveUiState, 200);
});

// Request defaults apply to the next chat call (no server reload). Persist on edit.
let saveRequestTimer = null;
/** Request settings as last received from the host. Like appliedLoad, so the sidebar and the Advanced tab save only their own edits. */
let appliedRequest = {};
function requestChanges() {
  const cur = readRequest();
  shownRequest = cur;
  const changes = {};
  for (const k of Object.keys(cur)) {
    if (JSON.stringify(cur[k]) !== JSON.stringify(appliedRequest[k])) changes[k] = cur[k];
  }
  appliedRequest = { ...appliedRequest, ...changes };
  return changes;
}
function saveRequestNow() {
  const changes = requestChanges();
  if (Object.keys(changes).length) vscode.postMessage({ type: 'saveRequest', payload: changes });
}
function scheduleSaveRequest() {
  if (!formReady) return;
  refreshAdvancedMarks();
  if (saveRequestTimer) clearTimeout(saveRequestTimer);
  saveRequestTimer = setTimeout(() => {
    saveRequestNow();
  }, 250);
}
function syncOverthinkingStrength() {
  const box = $('overthinkingPenalty');
  const strength = $('overthinkingPenaltyStrength');
  const on = !!(box && box.checked);
  const strengthText = (strength && strength.value) || '2';
  document.querySelectorAll<HTMLElement>('#otStrengthSeg .seg-btn').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.v) === Number(strengthText));
  });
  const limitedRemote = remoteMode && remoteInfo && remoteInfo.isLlamaCpp === false;
  if (box) box.disabled = limitedRemote;
  $('overthinkingStrengthRow').classList.toggle('locked', !on || limitedRemote);
  const hint = $('overthinkingHint');
  if (hint) {
    hint.textContent = limitedRemote
      ? 'Off for this server. It is not llama.cpp, so token ids are not looked up.'
      : on
        ? 'On. The next chat message subtracts ' + strengthText + ' from Wait, maybe, But and similar words. No server reload.'
        : 'Off. Strength is remembered, but chat requests do not send it.';
  }
}
for (const id of ['temperature', 'topP', 'topK', 'minP', 'repeatPenalty', 'presencePenalty', 'frequencyPenalty', 'maxTokens']) {
  const el = $(id);
  if (!el) continue;
  el.addEventListener('change', scheduleSaveRequest);
  el.addEventListener('input', scheduleSaveRequest);
}
const overthinkingBox = $('overthinkingPenalty');
if (overthinkingBox) {
  overthinkingBox.addEventListener('change', () => {
    syncOverthinkingStrength();
    scheduleSaveRequest();
  });
}
document.querySelectorAll<HTMLElement>('#otStrengthSeg .seg-btn').forEach((b) => {
  b.addEventListener('click', () => {
    const strength = $('overthinkingPenaltyStrength');
    if (!strength || strength.value === b.dataset.v) return;
    strength.value = b.dataset.v;
    syncOverthinkingStrength();
    scheduleSaveRequest();
  });
});
// Header buttons sit inside <summary>; keep a click on them (or on a disabled one) from folding the card.
const copilotDebugBtns = $('copilotDebugBtns');
if (copilotDebugBtns) copilotDebugBtns.addEventListener('click', (e) => e.preventDefault());

/** The slider ends at the model's layer count. That means "all", however it was saved, and is no change. */
function readGpuLayers(): number {
  const layers = Number($('gpuOffload').value);
  const blocks = lastPayload?.capabilities?.blockCount || 0;
  if (!blocks || layers < blocks) return layers;
  return appliedLoad.gpuOffload >= blocks ? appliedLoad.gpuOffload : 99;
}

function readLoad() {
  const ropeBaseAuto = $('ropeBaseAuto').checked;
  const ropeScaleAuto = $('ropeScaleAuto').checked;
  const seedRandom = $('seedRandom').checked;
  const reasoningUnlimited = $('reasoningBudgetUnlimited').checked;
  const modeSel = $('speculativeMode');
  const mtpOpt = $('specMtpOption');
  let speculativeMode = modeSel ? modeSel.value : 'off';
  // Never persist MTP when the option is unavailable for this GGUF.
  if ((speculativeMode === 'mtp' || speculativeMode === 'ngram-mtp') && mtpOpt && (mtpOpt.disabled || mtpOpt.hidden)) {
    speculativeMode = speculativeMode === 'ngram-mtp' ? 'ngram' : 'off';
    if (modeSel) modeSel.value = speculativeMode;
  }
  return {
    contextLength: Number($('contextLength').value),
    gpuOffload: readGpuLayers(),
    cpuThreads: Number($('cpuThreads').value),
    evalBatchSize: Number($('evalBatchSize').value),
    physicalBatchSize: Number($('physicalBatchSize').value),
    maxConcurrentPredictions: Number($('maxConcurrentPredictions').value),
    nCpuMoe: Number($('nCpuMoe').value),
    moeCacheMiB: Number($('moeCacheMiB').value),
    moeCacheCpuPercent: Number($('moeCacheCpuPercent').value),
    nCpuFfn: Number($('nCpuFfn').value),
    offloadKvCacheToGpu: $('offloadKvCacheToGpu').checked,
    mmprojOffloadToGpu: $('mmprojOffloadToGpu') ? $('mmprojOffloadToGpu').checked : true,
    cacheTypeK: $('cacheTypeK').value || 'q8_0',
    cacheTypeV: ($('kvTypesLinked').checked ? $('cacheTypeK').value : $('cacheTypeV').value) || 'q8_0',
    keepModelInMemory: $('keepModelInMemory').checked,
    tryMmap: $('tryMmap').checked,
    lazyMode: $('lazyMode') ? $('lazyMode').value || 'auto' : 'auto',
    unifiedKvCache: $('unifiedKvCache').checked,
    flashAttention: $('flashAttention').value || 'auto',
    contextCheckpoints: Number($('contextCheckpoints').value),
    cacheReuse: Number($('cacheReuse').value),
    cacheRamMiB: $('cacheRamMiB').value.trim() === '' ? null : Number($('cacheRamMiB').value),
    mmprojDevice: $('mmprojDevice').value || '',
    draftDevice: $('draftDevice').value || '',
    reasoningFormat: $('reasoningFormat').value || 'deepseek-legacy',
    reasoningBudget: reasoningUnlimited ? -1 : Number($('reasoningBudget').value),
    chatTemplateSource: ($('chatTemplateSource') && $('chatTemplateSource').value) || 'model',
    chatTemplateName: ($('chatTemplateName') && $('chatTemplateName').value) || '',
    chatTemplateFile: ($('chatTemplateFile') && $('chatTemplateFile').value) || '',
    chatTemplateJinja: (($('chatTemplateSource') && $('chatTemplateSource').value) || 'model') === 'model'
      ? !!($('chatTemplateJinja') && $('chatTemplateJinja').checked)
      : true,
    ropeFreqBase: ropeBaseAuto ? null : Number($('ropeFreqBase').value),
    ropeFreqScale: ropeScaleAuto ? null : Number($('ropeFreqScale').value),
    seed: seedRandom ? null : Number($('seed').value),
    speculativeMode,
    maxDraftTokens: Number($('maxDraftTokens').value),
    minDraftTokens: Number($('minDraftTokens').value),
    draftProbability: Number($('draftProbability').value),
    dflashProbability: Number($('dflashProbability').value),
    draftSampling: $('draftSampling').value || 'auto',
    draftBatchSize: Number($('draftBatchSize').value),
    ngramVariant: ($('ngramVariant') && $('ngramVariant').value) || 'simple',
    ngramSizeN: Number(($('ngramSizeN') && $('ngramSizeN').value) || 12),
    ngramSizeM: Number(($('ngramSizeM') && $('ngramSizeM').value) || 48),
    ngramMinHits: Number(($('ngramMinHits') && $('ngramMinHits').value) || 1),
    draftGpuOffload: Number(($('draftGpuOffload') && $('draftGpuOffload').value) || 99),
    tensorSplit: readTensorSplitFromUi(),
    splitMode: ($('splitMode') && $('splitMode').value) || 'layer',
    mainGpu: readMainGpuIndex(),
    // draftModelPath is owned by pick/clear handlers only. Never include it in
    // form autosave/reload payloads — an empty hint used to wipe a just-picked path.
  };
}

function setDraftModelHint(draftPath) {
  const hint = $('draftModelPathHint');
  if (!hint) return;
  const p = (draftPath || '').trim();
  hint.dataset.path = p;
  if (!p) {
    hint.textContent = 'No draft model selected.';
    return;
  }
  const base = p.split(/[/\\]/).pop() || p;
  hint.textContent = base + '  ·  ' + p;
}

function setMmprojHint(mmprojPath) {
  const row = $('mmprojAttach');
  if (!row) return;
  const p = (mmprojPath || '').trim();
  row.dataset.path = p;
  row.classList.toggle('hidden', !p);
  const attach = $('attachMmprojBtn');
  const hasModel = !!(lastPayload && lastPayload.state && lastPayload.state.selectedModelPath);
  if (attach) attach.classList.toggle('hidden', !!p || !hasModel);
  const name = $('mmprojName');
  if (name) {
    const base = p ? (p.split(/[/\\]/).pop() || p).replace(/\.gguf$/i, '') : '';
    const inputs = lastPayload && lastPayload.memInputs;
    const sameFile = !!(lastPayload && lastPayload.state && lastPayload.state.loadSettings.mmprojPath === p);
    const size = p && sameFile && inputs && inputs.mmprojFileSizeBytes ? fmtBytes(inputs.mmprojFileSizeBytes) : '';
    name.textContent = base.replace(/^mmproj[-_.]?(?=.)/i, '');
    $('pickMmprojBtn').title = p ? p + (size ? ' · ' + size : '') + '\nClick to choose another projector. Reload the server to apply changes. Input support depends on the projector and client.' : '';
  }
  syncMmprojOffloadUi(cpuOnlyLive());
}

function readRequest() {
  return {
    temperature: Number($('temperature').value),
    topP: Number($('topP').value),
    topK: Number($('topK').value),
    maxTokens: Number($('maxTokens').value),
    minP: $('minP') ? Number($('minP').value) : 0,
    repeatPenalty: $('repeatPenalty') ? Number($('repeatPenalty').value) : 1,
    presencePenalty: $('presencePenalty') ? Number($('presencePenalty').value) : 0,
    frequencyPenalty: $('frequencyPenalty') ? Number($('frequencyPenalty').value) : 0,
    overthinkingPenalty: !!($('overthinkingPenalty') && $('overthinkingPenalty').checked),
    overthinkingPenaltyStrength: $('overthinkingPenaltyStrength') ? Number($('overthinkingPenaltyStrength').value) : 2,
  };
}

function applyCapabilities(caps) {
  const maxCtx = (caps && caps.maxContextLength) ? caps.maxContextLength : 131072;
  const blocks = (caps && caps.blockCount) ? caps.blockCount : 128;
  const isMoe = !!(caps && caps.isMoe);
  modelIsMoe = isMoe;
  modelBlockCount = Math.max(1, blocks);

  $('contextLength').max = String(maxCtx);
  ctxMax = Math.max(512, maxCtx);
  ctxMin = Math.min(2048, ctxMax);
  renderCtxTicks();
  // Slider max = actual layer count (legacy 99/"all" is shown as all layers).
  $('gpuOffload').max = String(modelBlockCount);
  $('gpuOffloadRange').max = String(modelBlockCount);
  $('nCpuMoe').max = String(modelBlockCount);
  $('nCpuMoeRange').max = String(modelBlockCount);
  $('nCpuFfn').max = String(modelBlockCount);
  $('nCpuFfnRange').max = String(modelBlockCount);

  // Visibility finalized in applyCpuOnlyUi (also hides on CPU backend).
  if (caps) {
    $('ctxHint').textContent = 'Model max ' + fmtTokShort(maxCtx) + ' (' + Number(maxCtx).toLocaleString() + ' tokens). Per slot, for prompt + reply.';
    $('moeHint').textContent = isMoe
      ? ('MoE model' + (caps.expertCount ? (' · ' + caps.expertCount + ' experts') : '') +
         (caps.expertUsedCount ? (' · ' + caps.expertUsedCount + ' used/token') : '') +
         '. Layers to force experts onto CPU (0–' + blocks + ').')
      : 'Not a MoE model — this setting is hidden.';
    if (isMoe) {
      moeHintDefault = $('moeHint').textContent;
    }
    $('ffnHint').textContent = isMoe
      ? 'MoE model — expert weights are handled by CPU MoE layers (--n-cpu-moe).'
      : ('Dense model. Layers to force dense FFN weights onto CPU (0–' + blocks + ').');
    if (!isMoe) {
      ffnHintDefault = $('ffnHint').textContent;
    }
    const capBits = [
      [(caps.architecture || '?') + ' · ' + (isMoe ? ('MoE ' + (caps.expertCount || '?') + ' experts') : 'dense'), ''],
      [fmtTokShort(maxCtx) + ' max', 'Model max context: ' + Number(maxCtx).toLocaleString() + ' tokens · ' + blocks + ' layers'],
    ];
    if (caps.fullAttentionInterval > 1) capBits.push(['full attn every ' + caps.fullAttentionInterval, 'Hybrid attention: one full-attention layer every ' + caps.fullAttentionInterval + ' layers']);
    if (caps.pleShare > 0) capBits.push(['PLE ~' + Math.round(caps.pleShare * 100) + '%', 'Per-layer embeddings share of the weights']);
    if (caps.nextnPredictLayers > 0) capBits.push(['MTP ✓', 'Multi-token prediction layers baked into the GGUF', 'ok']);
    else if (mtpSidecarPath) capBits.push(['MTP sidecar', 'MTP sidecar: ' + String(mtpSidecarPath).split(/[/\\]/).pop(), 'ok']);
    const loadForTemplate = (lastPayload && lastPayload.state && lastPayload.state.loadSettings) || {};
    if (loadForTemplate.chatTemplateSource === 'builtin' && loadForTemplate.chatTemplateName) {
      capBits.push(['template: ' + loadForTemplate.chatTemplateName, 'Overrides the GGUF chat template with a built-in llama.cpp template', 'override']);
    } else if (loadForTemplate.chatTemplateSource === 'file' && loadForTemplate.chatTemplateFile) {
      const base = String(loadForTemplate.chatTemplateFile).split(/[/\\]/).pop();
      capBits.push(['template: ' + base, loadForTemplate.chatTemplateFile, 'override']);
    } else if (loadForTemplate.chatTemplateJinja === false) {
      capBits.push(['jinja off', 'llama-server is started with --no-jinja', 'override']);
    }
    const modelCaps = $('modelCaps');
    modelCaps.classList.remove('hidden');
    modelCaps.innerHTML = capBits.map(function (b) {
      return '<span class="cap-chip' + (b[2] ? ' ' + b[2] : '') + '"' + (b[1] ? ' title="' + escAttr(b[1]) + '"' : '') + '>' + escText(b[0]) + '</span>';
    }).join('');
    modelCaps.title = '';
    applySpecUi(!!(caps.nextnPredictLayers > 0), sidecarMtpAvailable());
  } else {
    $('modelCaps').classList.add('hidden');
    $('ctxHint').textContent = 'Tokens per slot for prompt + reply';
    applySpecUi(false, sidecarMtpAvailable());
  }
}

function isMtpDraftName(p) {
  const n = String(p || '').split(/[/\\]/).pop() || '';
  return /^mtp[-_]/i.test(n) || /-mtp\.gguf$/i.test(n);
}

function sidecarMtpAvailable() {
  const hint = $('draftModelPathHint');
  const fromHint = hint && hint.dataset ? hint.dataset.path : '';
  return !!(mtpSidecarPath || isMtpDraftName(fromHint));
}

/** Show MTP and/or DFlash controls based on mode + target capabilities. */
function applySpecUi(bakedMtp, sidecarMtp) {
  const mtpCapable = !!(bakedMtp || sidecarMtp);
  const modeSel = $('speculativeMode');
  const mtpOpt = $('specMtpOption');
  const hint = $('specHint');
  const ngramMtpOpt = $('specNgramMtpOption');
  if (mtpOpt) {
    mtpOpt.disabled = !mtpCapable;
    mtpOpt.hidden = !mtpCapable;
  }
  if (ngramMtpOpt) {
    ngramMtpOpt.disabled = !mtpCapable;
    ngramMtpOpt.hidden = !mtpCapable;
  }
  if (modeSel) {
    if (!mtpCapable && modeSel.value === 'mtp') {
      modeSel.value = 'off';
    } else if (!mtpCapable && modeSel.value === 'ngram-mtp') {
      modeSel.value = 'ngram';
    }
  }
  const mode = modeSel ? modeSel.value : 'off';
  const isMtp = mode === 'mtp' || mode === 'ngram-mtp';
  const isDflash = mode === 'dflash' || mode === 'ngram-dflash';
  const isNgram = mode === 'ngram' || mode === 'ngram-mtp' || mode === 'ngram-dflash';
  const showMtpKnobs = isMtp && mtpCapable;
  const showDraftKnobs = isMtp || isDflash;
  for (const id of ['specDraftSamplingRow', 'specDraftBatchRow']) {
    const row = $(id);
    if (row) row.classList.toggle('hidden', !showDraftKnobs);
  }
  const showDraftPicker = isDflash || (isMtp && sidecarMtp && !bakedMtp);
  $('dflashDiscovery').classList.toggle('hidden', !isDflash || remoteMode);
  if (draftSearchModel !== lastPayload?.state?.selectedModelPath || !isDflash || remoteMode) {
    resetDraftSearch();
  }
  const ngramGroup = $('specNgramGroup');
  if (ngramGroup) ngramGroup.classList.toggle('hidden', !isNgram);
  const neuralGroup = $('specNeuralGroup');
  if (neuralGroup) neuralGroup.classList.toggle('hidden', !showDraftKnobs);
  const neuralHead = $('specNeuralHeading');
  if (neuralHead) neuralHead.textContent = isMtp ? 'MTP' : 'DFlash';
  const maxName = $('specDraftMaxName');
  if (maxName) maxName.textContent = isMtp ? 'MTP max draft tokens' : 'DFlash max draft tokens';
  const minName = $('specDraftMinName');
  if (minName) minName.textContent = 'MTP min draft tokens';
  const modelName = $('specDraftModelName');
  if (modelName) modelName.textContent = isMtp ? 'MTP draft model' : 'DFlash draft model';
  const nglName = $('specDraftNglName');
  if (nglName) nglName.textContent = isMtp ? 'MTP GPU offload' : 'DFlash GPU offload';

  for (const id of ['maxDraftTokens']) {
    const el = $(id);
    if (el) el.disabled = !showDraftKnobs;
  }
  for (const id of ['minDraftTokens']) {
    const el = $(id);
    if (el) el.disabled = !showMtpKnobs;
  }
  for (const id of ['draftProbability']) {
    const el = $(id);
    if (el) el.disabled = !showMtpKnobs;
  }
  $('dflashProbability').disabled = !isDflash;
  $('specDflashPRow').classList.toggle('hidden', !isDflash);
  for (const id of ['specDraftMaxRow']) {
    const row = $(id);
    if (row) {
      row.style.opacity = showDraftKnobs ? '1' : '0.55';
      row.classList.toggle('hidden', !showDraftKnobs);
    }
  }
  for (const id of ['specDraftMinRow', 'specDraftPRow']) {
    const row = $(id);
    if (row) {
      row.style.opacity = showMtpKnobs ? '1' : '0.55';
      row.classList.toggle('hidden', !showMtpKnobs);
    }
  }
  for (const id of ['specDraftModelRow', 'specDraftNglRow']) {
    const row = $(id);
    if (row) row.classList.toggle('hidden', !showDraftPicker);
  }
  // N-gram knobs stay visible in stacked modes (ngram-mtp / ngram-dflash) too.
  const ngramVariant = $('ngramVariant') ? $('ngramVariant').value : 'simple';
  for (const id of ['specNgramVariantRow', 'specNgramSizeRow', 'specNgramDraftRow']) {
    const row = $(id);
    if (row) row.classList.toggle('hidden', !isNgram);
  }
  const hitsRow = $('specNgramHitsRow');
  if (hitsRow) hitsRow.classList.toggle('hidden', !isNgram || ngramVariant === 'mod');

  const kindHint = $('draftModelKindHint');
  if (kindHint) {
    kindHint.textContent = isMtp
      ? 'Gemma 4 MTP is a sibling mtp-*.gguf (architecture gemma4-assistant), passed as --model-draft with --spec-type draft-mtp. llama.cpp ≥ 2026-06-07.'
      : 'Find DFlash and DFlash-2 drafts in your library and on Hugging Face, or choose a GGUF manually.';
  }
  const nglHint = $('draftNglHint');
  if (nglHint) {
    nglHint.textContent = isMtp
      ? '99 usually means all MTP draft layers (--spec-draft-ngl). Sidecar MTP can use the same KV cache types as the main model.'
      : '99 usually means all draft layers. DFlash draft KV cache is forced to f16 (quantized draft KV collapses acceptance).';
  }

  if (hint) {
    if (mode === 'ngram-mtp') {
      hint.textContent =
        'Stacks --spec-type ngram-<variant> with draft-mtp. N-gram drafts from prompt repeats; MTP fills the rest. Needs an MTP-capable GGUF (or sidecar mtp-*.gguf).';
    } else if (mode === 'ngram-dflash') {
      hint.textContent =
        'Stacks --spec-type ngram-<variant> with draft-dflash. N-gram is a cheap lookup; DFlash drafts when there is no n-gram hit. Needs a DFlash draft GGUF.';
    } else if (isNgram) {
      hint.textContent =
        'N-gram passes --spec-type ngram-<variant> with lookup/draft sizes. Drafts come from n-grams in the prompt itself — great for code (edits repeat the prompt) and the only speculative mode that needs no draft model.';
    } else if (isDflash) {
      hint.textContent =
        'DFlash passes --spec-type draft-dflash -md <draft> --spec-draft-ngl … with draft KV forced to f16 and --fit off (llama.cpp auto-fit breaks DFlash). Flash Attention On is recommended.';
    } else if (sidecarMtp && !bakedMtp) {
      hint.textContent =
        'A sibling mtp-*.gguf was found. Mode MTP passes --spec-type draft-mtp --model-draft <mtp> and --fit off (llama.cpp auto-fit breaks Gemma 4 MTP). Needs llama.cpp ≥ 2026-06-07.';
    } else if (bakedMtp) {
      hint.textContent =
        'This model reports MTP next-n layers. Mode MTP passes --spec-type draft-mtp.';
    } else {
      hint.textContent =
        'This GGUF has no MTP / nextn_predict_layers and no sibling mtp-*.gguf — MTP is unavailable. Use DFlash with a separate draft GGUF, N-gram (no draft model), or an MTP-tagged main model.';
    }
  }
  syncPerformanceFeatureUi();
}

/** Preserve saved values while clearly marking settings the active binary cannot apply. */
function fillRuntimeDeviceSelect(id, selected, allowCpu) {
  const el = $(id);
  if (!el || fieldFocused(id)) return;
  el.textContent = '';
  const add = (value, label) => { const opt = document.createElement('option'); opt.value = value; opt.textContent = label; el.appendChild(opt); };
  add('', 'Auto (follow main model)');
  if (allowCpu) add('none', 'CPU');
  for (const gpu of (lastPayload?.gpus || [])) {
    if (gpu.llamaDeviceId) add(gpu.llamaDeviceId, (gpu.shortName || gpu.name) + ' · ' + gpu.llamaDeviceId);
  }
  if (selected && !Array.from(el.options as HTMLOptionsCollection).some(o => o.value === selected)) add(selected, selected + ' (unavailable)');
  el.value = selected;
}

function syncPerformanceFeatureUi() {
  const p = lastPayload || {};
  const f = p.serverFeatures || {};
  const remote = p.serverMode === 'remote';
  const ple = p.pleTable || {};
  const plePath = ple.path || '';
  const pleRow = $('pleAttach');
  if (pleRow) {
    pleRow.classList.toggle('hidden', !ple.supported && !plePath);
    $('pleName').textContent = plePath ? plePath.replace(/\\/g, '/').split('/').pop() : ple.missing ? 'Not attached' : 'Built-in';
    $('pleName').title = plePath;
    $('pickPleBtn').disabled = remote || !f.externalPle;
    $('clearPleBtn').classList.toggle('hidden', !plePath);
    $('clearPleBtn').disabled = remote;
    $('pleHint').textContent = remote ? 'The remote server controls PLE tables.'
      : ple.problem ? ple.problem
      : ple.missing ? 'This backbone needs an external PLE table. Choose a PLE-only GGUF from the same checkpoint.'
      : !f.externalPle ? 'Update llama.cpp to b12233 or a compatible build to attach an external PLE table.'
      : (plePath ? fmtBytes(ple.bytes) + ' · Reload to apply. ' : '') + 'Use a PLE-only GGUF from the same checkpoint; matching dimensions do not verify its origin.';
  }
  renderLora(p, f, remote);
  const suffix = remote ? 'The remote server controls this setting.'
    : f.probed ? 'Inactive on this llama.cpp build. Update llama.cpp to use it.'
      : 'Inactive until support is verified. Install or select a runnable llama.cpp build.';
  const hasProjector = !!($('mmprojAttach')?.dataset.path || '').trim();
  const spec = $('speculativeMode').value;
  const separateDraft = ['dflash', 'ngram-dflash'].includes(spec) ||
    (!!p.state?.loadSettings?.draftModelPath && ['mtp', 'ngram-mtp'].includes(spec));
  for (const [id, feature, applicable, text] of [
    ['cacheRamMiB', 'cacheRam', true, 'Blank = server default · 0 = off · -1 = unlimited. Cache grows on demand.'],
    ['mmprojDevice', 'mmprojDevice', hasProjector && !cpuOnlyLive() && $('mmprojOffloadToGpu').checked, 'Applies to the projector only; RAM mode overrides this selection.'],
    ['draftDevice', 'draftDevice', separateDraft && !cpuOnlyLive() && Number($('draftGpuOffload').value) > 0, 'Applies to a separate draft model; embedded MTP heads follow the target.'],
  ]) {
    const el = $(id); if (el) el.disabled = remote || !f[feature] || !applicable;
    const hint = $(id === 'cacheRamMiB' ? 'cacheRamHint' : id + 'Hint');
    if (hint) hint.textContent = remote || !f[feature] ? suffix : text;
  }
  const cache = $('moeCacheMiB');
  const cacheHint = $('moeCacheHint');
  const layers = Number($('nCpuMoe').value) || 0;
  const ngl = Number($('gpuOffload').value) || 0;
  const blocks = modelBlockCount || 0;
  const split = $('splitMode').value || 'layer';
  const eligible = modelIsMoe && !cpuOnlyLive() && ngl > 0 &&
    layers > Math.max(0, blocks - (ngl >= 99 ? blocks : ngl)) && split !== 'tensor';
  if (cache) cache.disabled = remote || !f.moeCache || !eligible;
  const cpuShare = $('moeCacheCpuPercent');
  const shareSupported = f.moeCache && f.moeCacheCpuShare && eligible && Number(cache?.value) > 0;
  if (cpuShare) cpuShare.disabled = remote || !shareSupported;
  const cpuShareHint = $('moeCacheCpuHint');
  if (cpuShareHint) cpuShareHint.textContent = shareSupported
    ? '0 = upload all misses to GPU. Higher values compute more misses on CPU once the cache fills.'
    : 'Requires an active GPU expert cache and a compatible llama.cpp build.';
  syncFp8CacheUi(f);
  if (cacheHint) cacheHint.textContent = remote ? suffix : !f.moeCache
    ? 'Inactive: requires a compatible llama.cpp GPU build with a usable GPU device.' : !eligible
    ? 'Inactive: requires CPU MoE experts in GPU-assigned layers; Tensor split is unsupported.'
    : '0 = off. On Vulkan this measured slower than giving the same VRAM to fewer CPU MoE layers; prefer lowering CPU MoE first.';
  for (const [id, feature, hintId, help] of [
    ['draftSampling', 'draftSampling', 'draftSamplingHint', 'Auto: probabilistic when supported. Plain DFlash drafts stay greedy; DFlash2 drafts need llama.cpp b11834.'],
    ['draftBatchSize', 'draftUbatch', 'draftBatchHint', '0 = inherit the main physical batch size. Smaller can save draft VRAM.'],
  ]) {
    const el = $(id);
    if (el) el.disabled = remote || !f[feature];
    const hint = $(hintId);
    if (hint) hint.textContent = remote || !f[feature] ? suffix : help;
  }
  syncPlacementUi();
  renderModelStatus();
}

function fieldFocused(id) {
  const el = $(id);
  return !!(el && !rebinding && document.activeElement === el);
}
/** Leave the control the user is editing alone. Background pushes must not revert it. */
function setField(id, value) {
  const el = $(id);
  if (!el || fieldFocused(id)) return;
  const next = value == null ? '' : String(value);
  if (el.value !== next) el.value = next;
}
function setPair(id, rangeId, value) {
  if (fieldFocused(id) || fieldFocused(rangeId)) return;
  setField(id, value);
  setField(rangeId, value);
}
function setChecked(id, on) {
  const el = $(id);
  if (!el || fieldFocused(id)) return;
  el.checked = !!on;
}
function setDisabled(id, disabled) {
  const el = $(id);
  if (!el || fieldFocused(id)) return;
  el.disabled = !!disabled;
}

function applyState(payload) {
  const s = payload.state;
  const filledFor = JSON.stringify([s.selectedModelPath, payload.profiles?.active]);
  const sameForm = formReady && filledFor === shownFor;
  const loadEdits = sameForm ? changedKeys(readLoad(), shownLoad) : {};
  const requestEdits = sameForm ? changedKeys(readRequest(), shownRequest) : {};
  const L = { ...s.loadSettings, ...loadEdits };
  const R = { ...s.requestSettings, ...requestEdits };
  rebinding = formReady && !sameForm;
  shownFor = filledFor;
  const status = payload.status;
  const hasModel = !!(s.selectedModelPath);
  const caps = payload.capabilities;
  mtpSidecarPath = payload.mtpSidecarPath || '';
  lastPayload = payload;
  profilePick = '';
  applyRemoteChrome(payload);
  pendingChanges = Array.isArray(payload.changes) ? payload.changes : [];
  loadDefaults = { ...payload.requestDefaults, ...payload.defaults };
  gpuInfos = Array.isArray(payload.gpus) ? payload.gpus : [];

  applyCapabilities(caps);

  const cores = Math.max(1, Number(payload.cpuCount) || cpuLogicalCores);
  cpuLogicalCores = cores;
  $('cpuThreads').max = String(cores);
  $('cpuThreadsRange').max = String(cores);
  const cpuHint = $('cpuThreadsHint');
  if (cpuHint) {
    cpuHint.textContent = 'llama.cpp -t. Range 1–' + cores + ' (logical CPU cores).';
  }

  const build = payload.build || {};
  const generating = !!(payload.perf && payload.perf.generating);
  // The host knows whether a launch is in progress; an answering server does not end it.
  const starting = !!status.starting;
  const ready = !starting && !!(status.httpReady || status.running || generating);
  const endpoint = payload.endpoint || status.endpoint || lastEndpoint;
  const startMessage = status.startMessage || status.message || '';
  lastEndpoint = endpoint;
  if (status.pid) lastPid = status.pid;

  serverStarting = starting;
  serverRunning = ready;
  configDirty = starting ? false : !!status.configDirty;
  if (Array.isArray(payload.localServers)) foundServers = payload.localServers;
  renderStatusUi({
    ready,
    dirty: configDirty,
    starting,
    endpoint,
    pid: status.pid,
    failure: status.failure,
    message: starting ? startMessage : (status.message || ''),
  });
  const lm = $('launchMode');
  if (lm) {
    // No desktop terminal here: start uses Background, the saved choice stays.
    const forced = String(payload.launchModeFallback || '');
    const ext = lm.querySelector('option[value="externalTerminal"]');
    if (ext) ext.textContent = forced ? 'External terminal (not available here)' : 'External terminal (logs visible)';
    lm.title = forced ? 'Using Background: ' + forced + '. Logs: ⋯ → Open log.' : 'How llama-server is started';
  }
  if (lm && payload.launchMode && document.activeElement !== lm) {
    lm.value = payload.launchMode === 'background' || payload.launchModeFallback ? 'background' : 'externalTerminal';
  }
  updatePrimaryAction();

  const perfLines = Array.isArray(payload.perfLines) ? payload.perfLines : ['No generation yet'];
  const perf = payload.perf || {};
  renderContextStack(perf);
  renderPerfStats(perf, perfLines);
  const viewCtx = $('viewContextBtn');
  if (viewCtx) {
    viewCtx.disabled = !payload.hasLastContext;
    viewCtx.title = payload.hasLastContext
      ? 'Open the last Copilot → llama.cpp request (messages + tools) in an editor'
      : 'Send a Copilot Chat message first';
  }
  const viewResp = $('viewResponseBtn');
  if (viewResp) {
    viewResp.disabled = !payload.hasLastResponse;
    viewResp.title = payload.hasLastResponse
      ? 'Open the last llama.cpp → Copilot response stream in an editor'
      : 'Send a Copilot Chat message first';
  }

  setChecked('promptReplacementsEnabled', !!payload.promptReplacementsEnabled);
  setChecked('wikipediaLookupEnabled', !!payload.wikipediaLookupEnabled);
  setChecked('duplicateToolCallGuardEnabled', !!payload.duplicateToolCallGuardEnabled);
  setChecked('autoUpdateLlamaCpp', !!payload.autoUpdateLlamaCpp);
  setChecked('checkModelUpdates', payload.checkModelUpdates !== false);
  const prStats = $('replacementStats');
  if (prStats) {
    const pr = perf.promptReplacements;
    const hist = Array.isArray(perf.history) ? perf.history : [];
    const sessionSaved = hist.reduce(function (sum, h) {
      return sum + (typeof h.tokensSaved === 'number' ? h.tokensSaved : 0);
    }, 0);
    const sessionTitle = sessionSaved > 0
      ? 'Session: ≈' + Number(sessionSaved).toLocaleString() + ' tok across ' + hist.length + ' call' + (hist.length === 1 ? '' : 's')
      : '';
    if (!payload.promptReplacementsEnabled) {
      prStats.textContent = sessionSaved > 0 ? '−' + fmtTokK(sessionSaved) + ' session' : 'off';
      prStats.title = 'Prompt replacements are off' + (sessionTitle ? '. ' + sessionTitle : '');
    } else if (!pr) {
      prStats.textContent = sessionSaved > 0 ? '−' + fmtTokK(sessionSaved) + ' session' : '—';
      prStats.title = (sessionTitle ? sessionTitle + '. ' : '') + 'Send a chat to measure';
    } else if (!pr.enabled) {
      prStats.textContent = 'off last call';
      prStats.title = (sessionTitle ? sessionTitle + '. ' : '') + 'Last call: replacements were off';
    } else if (pr.tokensSaved > 0) {
      prStats.textContent = '−' + fmtTokK(pr.tokensSaved) + ' last call';
      prStats.title = (sessionTitle ? sessionTitle + '. ' : '') +
        'Last call: saved ≈' + Number(pr.tokensSaved).toLocaleString() +
        ' tokens (' + pr.pctSaved + '% of request)';
    } else {
      prStats.textContent = sessionSaved > 0 ? '−' + fmtTokK(sessionSaved) + ' session' : 'no match';
      prStats.title = (sessionTitle ? sessionTitle + '. ' : '') +
        'Last call: no matching boilerplate (' +
        Number(pr.tokensBefore || 0).toLocaleString() + ' tok request)';
    }
  }

  const binaryDetail = $('llamaBinaryDetail');
  if (binaryDetail) {
    if (build.binaryRunnable === false) {
      binaryDetail.textContent =
        'Binary present but not runnable on this OS' +
        (build.nixOs ? ' (NixOS / missing FHS linker)' : '') +
        (build.binaryRunError ? (': ' + String(build.binaryRunError).slice(0, 120)) : '.');
    } else if (build.activeBackend === 'path' && build.pathBinary) {
      binaryDetail.textContent = build.binaryVersionDetail || ('PATH: ' + build.pathBinary);
    } else if (build.binaryVersionDetail || build.binaryVersion) {
      // "version: 11163" only repeats the installed tag b11163 shown above.
      const detail = String(build.binaryVersionDetail || build.binaryVersion);
      const tagNum = String(build.tag || '').replace(/\D/g, '');
      const versionNum = (/^version:\s*(\d+)/i.exec(detail) || [])[1] || '';
      binaryDetail.textContent = tagNum && versionNum === tagNum && !/\(|·/.test(detail) ? '' : detail;
    } else if (build.tag && payload.binaryExists) {
      binaryDetail.textContent = 'Installed release ' + build.tag;
    } else if (payload.binaryExists) {
      binaryDetail.textContent = 'Binary installed (version string unavailable).';
    } else {
      binaryDetail.textContent = 'No binary for this backend yet.';
    }
  }
  if (build.activeBackend === 'path') {
    $('llamaAssetDetail').textContent = build.pathBinary
      ? ('PATH binary: ' + build.pathBinary)
      : 'No llama-server on PATH.';
  } else {
    $('llamaAssetDetail').textContent = build.asset
      ? ('Asset: ' + build.asset + (build.configuredBackend ? (' · setting: ' + build.configuredBackend) : ''))
      : 'No archive recorded for this backend yet.';
  }

  updateCheck = payload.updateCheck || {
    latestTag: undefined,
    installedTag: build.tag,
    updateAvailable: false,
    checkFailed: false,
    pending: true,
  };

  const sel = $('backendSelect');
  const options = Array.isArray(payload.backendOptions) ? payload.backendOptions : [];
  backendOptionsCache = options;
  activeBackendId = payload.selectedUiBackend || (options.find((o) => o.active) || {}).id || '';
  const prev = sel.value;
  const backendFocused = document.activeElement === sel;
  suppressBackendChange = true;
  if (!backendFocused) {
    sel.innerHTML = '';
    for (const opt of options) {
      const o = document.createElement('option');
      o.value = opt.id;
      let text = opt.label;
      if (!opt.available) {
        text += ' (unavailable)';
      } else if (opt.id === 'path') {
        text += opt.installed
          ? (opt.installedTag ? (' · ' + opt.installedTag) : ' · found')
          : ' · not on PATH';
        if (opt.active) text += ' ●';
      } else if (opt.installed) {
        text += opt.installedTag
          ? (' · installed ' + opt.installedTag)
          : ' · installed';
        if (opt.active) text += ' ●';
      } else {
        text += ' · not installed';
      }
      o.textContent = text;
      // PATH stays selectable even when missing so the user can switch to it
      // and see the install hint; download backends disable when unavailable.
      o.disabled = opt.id === 'path' ? false : !opt.available;
      if (opt.reason && (opt.id === 'path' ? !opt.installed : !opt.available)) {
        o.title = opt.reason;
      } else if (opt.id === 'path' && opt.installed && opt.installedTag) {
        o.title = 'llama-server on PATH';
      } else if (opt.installed && opt.installedTag) {
        o.title = 'Cached locally: ' + opt.installedTag;
      }
      sel.appendChild(o);
    }
    const want = activeBackendId || prev || 'vulkan';
    if ([...sel.options].some((o) => o.value === want && !o.disabled)) {
      sel.value = want;
    } else {
      const first = [...sel.options].find((o) => !o.disabled);
      if (first) sel.value = first.value;
    }
  }
  suppressBackendChange = false;
  updateBackendUi();

  const localCount = payload.localModelCount || 0;
  document.body.classList.toggle('no-model', !hasModel);
  renderSetup();
  const titleHtml = modelTitleHtml(hasModel ? (payload.modelName || 'model') : 'No model selected');
  $('modelTitle').innerHTML = titleHtml;
  $('modelClosedName').innerHTML = hasModel ? titleHtml : 'No model selected';
  $('modelTitle').title = hasModel
    ? [s.selectedModelPath, payload.modelNameRaw ? 'general.name: ' + payload.modelNameRaw : ''].filter(Boolean).join('\n')
    : '';
  const libSum = $('librarySum');
  if (libSum) {
    // Not `lib`: that name is the library card's shared state (./library).
    const libPayload = payload.library;
    const visible = libPayload && Array.isArray(libPayload.groups)
      ? libPayload.groups.reduce(function (n, g) { return n + ((g.quants && g.quants.length) || 0); }, 0)
      : localCount;
    const hidden = libPayload && Array.isArray(libPayload.hiddenGroups)
      ? libPayload.hiddenGroups.reduce(function (n, g) { return n + ((g.quants && g.quants.length) || 0); }, 0)
      : 0;
    lib.countLabel = visible + ' GGUF' + (hidden ? ' · ' + hidden + ' hidden' : '');
    refreshLibrarySum();
  }
  function folderLink(label, dir, title) {
    return '<a class="folder-link" href="#" data-path="' + escAttr(dir) + '" title="' +
      escAttr(title || dir) + '">' + escText(label) + '</a>';
  }
  function bindFolderLinks(root) {
    root.querySelectorAll('a.folder-link, a.model-path-link').forEach((link) => {
      link.addEventListener('click', (e) => {
        e.preventDefault();
        const filePath = link.getAttribute('data-path');
        if (filePath) vscode.postMessage({ type: 'revealInOs', path: filePath });
      });
    });
  }

  // The path lives in the title tooltip and the row menu; the line only guides first-time users.
  $('modelPath').textContent = hasModel ? '' : 'Open the library to pick a model, or search Hugging Face.';
  $('modelPath').classList.toggle('hidden', hasModel);

  const modelsDir = payload.modelsDir || '';
  const sourceDirs = (Array.isArray(payload.localSourceDirs) ? payload.localSourceDirs : [])
    .filter((src) => src.source !== 'Llama AIO');
  const shortDir = modelsDir.replace(/^(\/home\/[^/]+|\/Users\/[^/]+)(?=\/)/, '~');
  $('modelsDirMeta').innerHTML =
    'Saves to ' +
    (modelsDir ? folderLink(shortDir, modelsDir, 'Open downloads folder: ' + modelsDir) : '—') +
    (sourceDirs.length
      ? ' · also scans ' + sourceDirs.map((src) => folderLink(src.source, src.dir, 'Open ' + src.source + ' folder')).join(', ')
      : ' · also scans LM Studio, Unsloth, HF cache');
  $('modelsDirMeta').title = 'Downloads go to ' + (modelsDir || '—') + '. The library also scans LM Studio, Unsloth, the Hugging Face cache and extra model folders.';
  bindFolderLinks($('modelsDirMeta'));
  lib.payload = payload.library || { groups: [], hiddenGroups: [], partials: [], partialSizeLabel: '', serverStarting: false };
  refreshDraftPanel(payload.state?.loadSettings || {});
  if (lib.selected && !findLibraryQuant(lib.selected)) lib.selected = '';
  if (!lib.selected) {
    const groups = allLibraryGroups();
    for (let i = 0; i < groups.length && !lib.selected; i++) {
      const quants = groups[i].quants || [];
      for (let j = 0; j < quants.length; j++) {
        if (quants[j].current) lib.selected = quants[j].path;
      }
    }
  }
  renderLibraryList();
  renderLibraryPartials();
  renderLibraryDialog();

  const maxCtx = (caps && caps.maxContextLength) ? caps.maxContextLength : 131072;
  const blocks = (caps && caps.blockCount) ? caps.blockCount : 128;
  const ctx = Math.min(L.contextLength, maxCtx);
  // Normalize legacy 99/"all" sentinel to the model's layer count for the slider.
  const ngl =
    L.gpuOffload <= 0 ? 0 : L.gpuOffload >= 99 || L.gpuOffload >= blocks ? blocks : Math.min(L.gpuOffload, blocks);
  const moe = (caps && !caps.isMoe) ? 0 : Math.min(L.nCpuMoe, blocks);
  const ffn = (caps && caps.isMoe) ? 0 : Math.min(L.nCpuFfn ?? 0, blocks);
  const threads = Math.min(Math.max(1, L.cpuThreads || 1), cpuLogicalCores);

  setContextField(ctx);
  setPair('gpuOffload', 'gpuOffloadRange', ngl);
  setPair('cpuThreads', 'cpuThreadsRange', threads);
  setField('evalBatchSize', L.evalBatchSize);
  setField('physicalBatchSize', L.physicalBatchSize);
  setField('maxConcurrentPredictions', L.maxConcurrentPredictions);
  setPair('nCpuMoe', 'nCpuMoeRange', moe);
  setField('moeCacheMiB', L.moeCacheMiB ?? 0);
  setField('moeCacheCpuPercent', L.moeCacheCpuPercent ?? 0);
  setPair('nCpuFfn', 'nCpuFfnRange', ffn);
  setChecked('offloadKvCacheToGpu', !!L.offloadKvCacheToGpu);
  setChecked('mmprojOffloadToGpu', L.mmprojOffloadToGpu !== false);
  if (!fieldFocused('cacheTypeK') && !fieldFocused('cacheTypeV') && !fieldFocused('kvTypesLinked')) {
    setField('cacheTypeK', L.cacheTypeK || 'q8_0');
    setField('cacheTypeV', L.cacheTypeV || 'q8_0');
    setChecked('kvTypesLinked', (L.cacheTypeK || 'q8_0') === (L.cacheTypeV || 'q8_0'));
    syncKvLink(false);
  }
  setChecked('keepModelInMemory', !!L.keepModelInMemory);
  if (payload.isWindows) {
    const label = $('keepModelLabel');
    if (label) label.textContent = 'Keep Model in Memory (mmap on Windows)';
    const hint = $('keepModelHint');
    if (hint) hint.style.display = 'block';
  }
  setChecked('tryMmap', !!L.tryMmap);
  setField('lazyMode', L.lazyMode || 'auto');
  setChecked('unifiedKvCache', !!L.unifiedKvCache);
  setField('flashAttention', L.flashAttention || 'auto');
  setField('contextCheckpoints', L.contextCheckpoints);
  setField('cacheReuse', L.cacheReuse ?? 0);
  setField('reasoningFormat', L.reasoningFormat || 'deepseek-legacy');
  if (!fieldFocused('chatTemplateSource')) setField('chatTemplateSource', L.chatTemplateSource || 'model');
  if (!fieldFocused('chatTemplateName')) setField('chatTemplateName', L.chatTemplateName || 'chatml');
  if (!fieldFocused('chatTemplateFile')) setField('chatTemplateFile', L.chatTemplateFile || '');
  if (!fieldFocused('chatTemplateJinja')) setChecked('chatTemplateJinja', L.chatTemplateJinja !== false);
  syncChatTemplateUi();
  const budget = L.reasoningBudget ?? -1;
  const budgetFocused = fieldFocused('reasoningBudget') || fieldFocused('reasoningBudgetUnlimited');
  if (!budgetFocused) {
    setChecked('reasoningBudgetUnlimited', budget < 0);
    setField('reasoningBudget', budget < 0 ? 2048 : budget);
    setDisabled('reasoningBudget', budget < 0);
  }
  const ropeBaseFocused = fieldFocused('ropeFreqBase') || fieldFocused('ropeBaseAuto');
  if (!ropeBaseFocused) {
    setChecked('ropeBaseAuto', L.ropeFreqBase == null);
    setField('ropeFreqBase', L.ropeFreqBase ?? 10000);
    setDisabled('ropeFreqBase', L.ropeFreqBase == null);
  }
  const ropeScaleFocused = fieldFocused('ropeFreqScale') || fieldFocused('ropeScaleAuto');
  if (!ropeScaleFocused) {
    setChecked('ropeScaleAuto', L.ropeFreqScale == null);
    setField('ropeFreqScale', L.ropeFreqScale ?? 1);
    setDisabled('ropeFreqScale', L.ropeFreqScale == null);
  }
  const seedFocused = fieldFocused('seed') || fieldFocused('seedRandom');
  if (!seedFocused) {
    setChecked('seedRandom', L.seed == null);
    setField('seed', L.seed ?? 0);
    setDisabled('seed', L.seed == null);
  }
  setField('speculativeMode', L.speculativeMode || 'off');
  setField('maxDraftTokens', L.maxDraftTokens);
  setField('minDraftTokens', L.minDraftTokens);
  setField('draftProbability', L.draftProbability);
  setField('dflashProbability', L.dflashProbability);
  setField('draftSampling', L.draftSampling || 'auto');
  setField('draftBatchSize', L.draftBatchSize ?? 0);
  setField('cacheRamMiB', L.cacheRamMiB ?? '');
  fillRuntimeDeviceSelect('mmprojDevice', L.mmprojDevice || '', false);
  fillRuntimeDeviceSelect('draftDevice', L.draftDevice || '', true);
  setField('ngramVariant', L.ngramVariant || 'simple');
  if (!fieldFocused('ngramSizeN') && !fieldFocused('ngramSizeNRange')) {
    setField('ngramSizeN', L.ngramSizeN ?? 12);
    setField('ngramSizeNRange', Math.min(64, L.ngramSizeN ?? 12));
  }
  setField('ngramSizeM', L.ngramSizeM ?? 48);
  setField('ngramMinHits', L.ngramMinHits ?? 1);
  setField('draftGpuOffload', L.draftGpuOffload ?? 99);
  setField('splitMode', L.splitMode || 'layer');
  setDraftModelHint(L.draftModelPath || '');
  setMmprojHint(L.mmprojPath || '');
  applySpecUi(!!(caps && caps.nextnPredictLayers > 0), sidecarMtpAvailable());
  setField('temperature', R.temperature);
  setField('topP', R.topP);
  setField('topK', R.topK);
  setField('maxTokens', R.maxTokens);
  setField('minP', R.minP ?? 0);
  setField('repeatPenalty', R.repeatPenalty ?? 1);
  setField('presencePenalty', R.presencePenalty ?? 0);
  setField('frequencyPenalty', R.frequencyPenalty ?? 0);
  setChecked('overthinkingPenalty', !!R.overthinkingPenalty);
  setField('overthinkingPenaltyStrength', R.overthinkingPenaltyStrength ?? 2);
  syncOverthinkingStrength();
  renderModeOverrideHint(payload.modeSampling);
  syncFlashAttentionWarning();

  highlightPreset();

  memInputs = payload.memInputs || null;
  appliedLoad = { ...s.loadSettings };
  appliedRequest = { ...s.requestSettings };
  // The focused control kept its value. Unless it was edited, that is no change to send later.
  const focused = (sameForm && (document.activeElement as HTMLElement | null)?.id) || '';
  const focusedKeys = focused ? CONTROL_KEYS[focused] ?? [focused.replace(/Range$/, '')] : [];
  if (focused) {
    const [load, request] = [readLoad(), readRequest()];
    for (const key of focusedKeys) {
      if (key in load && !(key in loadEdits)) appliedLoad[key] = load[key];
      if (key in request && !(key in requestEdits)) appliedRequest[key] = request[key];
    }
  }
  formReady = true;
  const splitDirty = applyDualGpuUi(L);
  applyCpuOnlyUi(!!payload.cpuOnly || payload.selectedUiBackend === 'cpu');
  syncPerformanceFeatureUi();
  // Core already estimated the saved settings; newer live requests still win.
  renderedSeq = estimateSeq;
  renderMemoryView(payload.memoryView || null);
  renderCopilotSummary(payload);
  renderNoCopilotHint(payload);
  refreshAdvancedMarks();
  updatePrimaryAction();
  renderHeader();
  if (splitDirty) scheduleSaveLoad();
  if (splitDirty || draftChoices.length) requestEstimate();
  rebinding = false;
  shownLoad = { ...readLoad(), ...Object.fromEntries(Object.keys(loadEdits).map(k => [k, s.loadSettings[k]])) };
  shownRequest = { ...readRequest(), ...Object.fromEntries(Object.keys(requestEdits).map(k => [k, s.requestSettings[k]])) };
  // Save them, even if an action stopped the timer. A control still being typed in saves itself.
  const save = (edits: object) => Object.keys(edits).length > 0 && !focusedKeys.some(k => k in edits);
  if (save(loadEdits)) scheduleSaveLoad();
  if (save(requestEdits)) scheduleSaveRequest();
  if (!scrollRestored) {
    scrollRestored = true;
    if (savedUi.scrollY > 0) window.scrollTo(0, savedUi.scrollY);
  }
}

function renderNoCopilotHint(payload) {
  const el = $('noCopilotHint');
  if (!el) return;
  el.classList.toggle('hidden', payload.copilotChatAvailable !== false);
  const ep = $('noCopilotEndpoint');
  if (ep) ep.textContent = payload.endpoint || '';
}

function renderCopilotSummary(payload) {
  const el = $('copilotSum');
  if (!el) return;
  const R = (payload.state && payload.state.requestSettings) || {};
  const bits = [];
  if (payload.modeSampling) bits.push(payload.modeSampling.familyLabel + ' modes');
  else if (typeof R.temperature === 'number') bits.push('temp ' + R.temperature);
  if (typeof R.maxTokens === 'number' && R.maxTokens > 0) {
    bits.push((R.maxTokens % 1024 === 0 ? R.maxTokens / 1024 + 'k' : fmtTokK(R.maxTokens)) + ' max');
  }
  bits.push('replacements ' + (payload.promptReplacementsEnabled ? 'on' : 'off'));
  if (payload.wikipediaLookupEnabled) bits.push('wiki on');
  if (payload.duplicateToolCallGuardEnabled) bits.push('dup-guard on');
  if (R.overthinkingPenalty) bits.push('overthink −' + (R.overthinkingPenaltyStrength ?? 2));
  el.textContent = bits.join(' · ');
}

$('ropeBaseAuto').addEventListener('change', () => {
  $('ropeFreqBase').disabled = $('ropeBaseAuto').checked;
});
$('ropeScaleAuto').addEventListener('change', () => {
  $('ropeFreqScale').disabled = $('ropeScaleAuto').checked;
});
$('seedRandom').addEventListener('change', () => {
  $('seed').disabled = $('seedRandom').checked;
});
function syncChatTemplateUi() {
  const sourceEl = $('chatTemplateSource');
  const source = (sourceEl && sourceEl.value) || 'model';
  const nameRow = $('chatTemplateNameRow');
  const fileRow = $('chatTemplateFileRow');
  const jinjaRow = $('chatTemplateJinjaRow');
  if (nameRow) nameRow.classList.toggle('hidden', source !== 'builtin');
  if (fileRow) fileRow.classList.toggle('hidden', source !== 'file');
  if (jinjaRow) jinjaRow.classList.toggle('hidden', source !== 'model');
  const hint = $('chatTemplateHint');
  if (hint) {
    hint.textContent = source === 'model'
      ? 'Uses the Jinja template embedded in the GGUF. llama-server’s Jinja engine is already on.'
      : 'Overrides the template stored in this GGUF. Tool calls follow the chosen template. Thinking modes still send chat_template_kwargs; a template that does not read those keys ignores the mode picker.';
  }
  const file = ($('chatTemplateFile') && $('chatTemplateFile').value) || '';
  const nameEl = $('chatTemplateFileName');
  const problem = (lastPayload && lastPayload.chatTemplateProblem) || '';
  if (nameEl) {
    if (!file) {
      nameEl.textContent = 'No template file selected.';
      nameEl.classList.add('missing');
      nameEl.title = '';
    } else {
      nameEl.textContent = file.split(/[/\\]/).pop() || file;
      nameEl.classList.toggle('missing', !!problem);
      nameEl.title = file;
    }
  }
  const problemEl = $('chatTemplateProblem');
  if (problemEl) {
    problemEl.textContent = problem;
    problemEl.classList.toggle('hidden', !problem || source !== 'file');
  }
  const remoteHint = $('chatTemplateRemoteHint');
  if (remoteHint) remoteHint.classList.toggle('hidden', !remoteMode);
  ['chatTemplateSource', 'chatTemplateName', 'chatTemplateJinja', 'pickChatTemplateBtn', 'clearChatTemplateBtn'].forEach(function (id) {
    const el = $(id);
    if (el) el.disabled = !!remoteMode;
  });
  ['chatTemplateSourceRow', 'chatTemplateNameRow', 'chatTemplateFileRow', 'chatTemplateJinjaRow'].forEach(function (id) {
    const el = $(id);
    if (el) el.classList.toggle('locked', !!remoteMode);
  });
}
const chatTemplateSourceEl = $('chatTemplateSource');
if (chatTemplateSourceEl) {
  chatTemplateSourceEl.addEventListener('change', () => {
    if (remoteMode) return;
    if (chatTemplateSourceEl.value === 'file' && !String(($('chatTemplateFile') && $('chatTemplateFile').value) || '').trim()) {
      vscode.postMessage({ type: 'pickChatTemplate' });
      return;
    }
    syncChatTemplateUi();
    scheduleSaveLoad();
    refreshAdvancedMarks();
  });
}
const pickChatTemplateBtn = $('pickChatTemplateBtn');
if (pickChatTemplateBtn) {
  pickChatTemplateBtn.addEventListener('click', () => {
    if (remoteMode) return;
    vscode.postMessage({ type: 'pickChatTemplate' });
  });
}
const clearChatTemplateBtn = $('clearChatTemplateBtn');
if (clearChatTemplateBtn) {
  clearChatTemplateBtn.addEventListener('click', () => {
    if (remoteMode) return;
    if ($('chatTemplateSource')) $('chatTemplateSource').value = 'model';
    if ($('chatTemplateFile')) $('chatTemplateFile').value = '';
    if ($('chatTemplateJinja')) $('chatTemplateJinja').checked = true;
    syncChatTemplateUi();
    scheduleSaveLoad();
    refreshAdvancedMarks();
  });
}
const modelCapsEl = $('modelCaps');
if (modelCapsEl) {
  modelCapsEl.addEventListener('click', (e) => {
    const chip = e.target && e.target.closest ? e.target.closest('.cap-chip.override') : null;
    if (!chip) return;
    const fold = $('advancedFold');
    if (fold) fold.open = true;
    const row = $('chatTemplateSourceRow');
    if (row && row.scrollIntoView) row.scrollIntoView({ block: 'nearest' });
  });
}

$('reasoningBudgetUnlimited').addEventListener('change', () => {
  $('reasoningBudget').disabled = $('reasoningBudgetUnlimited').checked;
});
function recommendedMaxDraftTokens(mode, current, assistantMtp) {
  const mtpDefault = assistantMtp ? 4 : 2;
  const n = Number(current) || 0;
  const dflash = mode === 'dflash' || mode === 'ngram-dflash';
  const mtp = mode === 'mtp' || mode === 'ngram-mtp';
  if (dflash) return n <= 4 ? 15 : n;
  if (mtp) {
    if (n <= 0 || n >= 8) return mtpDefault;
    if (assistantMtp && n === 2) return 4;
    return n;
  }
  return n;
}
function recommendedNgramSizes(variant, n, m) {
  const simpleDefault = n === 12 && m === 48;
  const modDefault = n === 24 && m === 64;
  if (variant === 'mod') return simpleDefault ? { n: 24, m: 64 } : { n: n, m: m };
  return modDefault ? { n: 12, m: 48 } : { n: n, m: m };
}
type DraftChoices = Extract<ToWebviewMessage, { type: 'dflashChoices' }>['choices'];
let draftSearchModel = '';
let draftRequestId = 0;
let draftChoices: DraftChoices = [];
type DraftFits = Extract<ToWebviewMessage, { type: 'memoryEstimate' }>['drafts'];
let draftFits: DraftFits;
let draftPicked = false;
function draftStatus(note: string, busy = false) {
  $('dflashStatus').textContent = note;
  for (const id of ['findDflashBtn', 'useDflashBtn', 'moveDraftBtn', 'dflashChoices']) $(id).disabled = busy;
}
function resetDraftSearch() {
  draftRequestId++;
  draftChoices = [];
  draftPicked = false;
  draftFits = undefined;
  $('dflashFit').textContent = '';
  $('moveDraftBtn').classList.add('hidden');
  draftSearchModel = '';
  $('dflashChoices').classList.add('hidden');
  $('useDflashBtn').classList.add('hidden');
  $('dflashSource').textContent = '';
  draftStatus('');
}
function findDflash() {
  resetDraftSearch();
  draftSearchModel = lastPayload?.state?.selectedModelPath || '';
  if (!draftSearchModel || remoteMode) return draftStatus('Select a local model first.');
  draftStatus('Searching your library and Hugging Face…', true);
  vscode.postMessage({ type: 'findDflash', model: draftSearchModel, requestId: draftRequestId });
}
/** The quant token of a GGUF name (Q4_K_M, UD-IQ3_XXS, BF16), or '' when none is present. */
function draftQuantLabel(name: string): string {
  const stem = name.replace(/(?:-\d{5}-of-\d{5})?\.gguf$/i, '');
  const hits = stem.match(/(?:^|[-_.])((?:UD-)?I?Q\d+(?:_[A-Z0-9]+)*|TQ\d+(?:_\d+)?|BF16|F16|F32|MXFP4|NVFP4)(?=$|[-_.])/gi);
  return hits ? hits[hits.length - 1].replace(/^[-_.]/, '') : '';
}
function renderDraftFits(fits: DraftFits) {
  draftFits = fits;
  const sel = $('dflashChoices');
  const previous = sel.value;
  sel.textContent = '';
  draftChoices.forEach((choice, i) => {
    const option = document.createElement('option');
    option.value = String(i);
    const quant = draftQuantLabel(choice.name);
    const row = fits?.rows[i];
    const vram = row?.bytes === undefined ? 'VRAM ?' : '~' + fmtBytes(row.bytes) + ' VRAM';
    const fit = fits?.recommended === i ? 'Recommended' : row?.level === 'good' ? 'Fits' :
      row?.level === 'spill' ? 'Over budget' : row?.level === 'tight' ? 'Tight' : '';
    option.textContent = [quant, vram, fit, choice.source.split('/')[0]].filter(Boolean).join(' · ');
    option.title = choice.name;
    sel.appendChild(option);
  });
  sel.value = draftPicked ? previous : String(Math.max(0, fits?.recommended ?? 0));
  selectedDflash();
}
function selectedDflash() {
  const choice = draftChoices[Number($('dflashChoices').value)];
  if (!choice) return;
  $('dflashSource').textContent = choice.source + ' · ' + choice.name + ' · ' + fmtBytes(choice.size) + ' on disk' +
    (choice.madeFor ? ' · Made for ' + choice.madeFor + ', so it may predict this variant less well.' : '');
  $('dflashSource').title = choice.folder || '';
  const fit = draftFits?.rows[Number($('dflashChoices').value)];
  $('moveDraftBtn').classList.toggle('hidden', !fit?.alternative);
  if (fit?.alternative) $('moveDraftBtn').textContent = 'Run draft on ' + fit.alternative.label;
  $('dflashFit').textContent = fit ? (draftFits?.recommended === -1 && !fit.alternative ? 'No confirmed fit with reserve. ' : '') +
    'Main model + draft · ' + fit.detail : 'Estimating VRAM…';
  $('useDflashBtn').textContent = choice.local ? 'Use draft' : 'Download & use';
  return choice;
}
$('moveDraftBtn').addEventListener('click', () => {
  const alt = draftFits?.rows[Number($('dflashChoices').value)]?.alternative;
  const device = $('draftDevice');
  if (!alt || device.disabled || device.value || readLoad().splitMode !== 'none') return;
  device.value = alt.device;
  if (device.value !== alt.device) return;
  $('moveDraftBtn').classList.add('hidden');
  scheduleSaveLoad();
  refreshMemoryLive();
});
$('findDflashBtn').addEventListener('click', findDflash);
$('dflashChoices').addEventListener('change', () => { draftPicked = true; selectedDflash(); });
$('useDflashBtn').addEventListener('click', () => {
  const choice = selectedDflash();
  if (!choice) return;
  draftPicked = true;
  if (saveLoadTimer) {
    clearTimeout(saveLoadTimer);
    saveLoadTimer = null;
  }
  draftStatus(choice.local ? 'Checking draft…' : 'Downloading draft… See Downloads for progress.', true);
  vscode.postMessage({ type: 'useDflash', requestId: draftRequestId, model: draftSearchModel,
    index: Number($('dflashChoices').value), payload: loadChanges() });
});
/** Settings that follow the drafting method. */
function speculativeModeChanged() {
  const maxEl = $('maxDraftTokens');
  if (maxEl) {
    maxEl.value = String(recommendedMaxDraftTokens(
      $('speculativeMode').value,
      Number(maxEl.value),
      !!lastPayload?.mtpAssistant
    ));
  }
  applySpecUi(!!(memInputs && memInputs.nextnPredictLayers > 0), sidecarMtpAvailable());
}
const speculativeModeEl = $('speculativeMode');
if (speculativeModeEl) {
  speculativeModeEl.addEventListener('change', () => {
    speculativeModeChanged();
    if (['dflash', 'ngram-dflash'].includes(speculativeModeEl.value) && !draftSearchModel) findDflash();
  });
}
const ngramVariantEl = $('ngramVariant');
if (ngramVariantEl) {
  ngramVariantEl.addEventListener('change', () => {
    const nEl = $('ngramSizeN');
    const mEl = $('ngramSizeM');
    const rangeEl = $('ngramSizeNRange');
    if (nEl && mEl) {
      const next = recommendedNgramSizes(ngramVariantEl.value, Number(nEl.value), Number(mEl.value));
      nEl.value = String(next.n);
      mEl.value = String(next.m);
      if (rangeEl) rangeEl.value = String(Math.min(64, next.n));
    }
    applySpecUi(!!(memInputs && memInputs.nextnPredictLayers > 0), sidecarMtpAvailable());
  });
}
const pickDraftBtn = $('pickDraftModelBtn');
if (pickDraftBtn) {
  pickDraftBtn.addEventListener('click', () => {
    flushEdits();
    vscode.postMessage({ type: 'pickDraftModel' });
  });
}
const clearDraftBtn = $('clearDraftModelBtn');
if (clearDraftBtn) {
  clearDraftBtn.addEventListener('click', () => {
    flushEdits();
    setDraftModelHint('');
    vscode.postMessage({ type: 'clearDraftModel' });
  });
}
function baseFileName(p) {
  return String(p || '').replace(/\\/g, '/').split('/').pop();
}

/** LoRA adapter rows, plus what the model file says about adapters and lineage of its own. */
function renderLora(p, f, remote) {
  const lora = p.lora || {};
  const adapters = lora.adapters || [];
  const row = $('loraAttach');
  const hasModel = !!(p.state && p.state.selectedModelPath);
  row.classList.toggle('hidden', remote || !hasModel);
  const running = !!(p.status && p.status.running);
  const removals = running ? lora.pendingRemovals || [] : [];
  const active = adapters.filter(a => a.enabled && a.loaded && a.scale > 0).length +
    removals.filter(a => a.scale > 0).length;
  const waiting = adapters.filter(a => !a.loaded).length;
  $('loraSum').textContent = !adapters.length && !removals.length ? 'None'
    : !running ? adapters.filter(a => a.enabled).length + ' of ' + adapters.length + ' on'
    : active + ' active' + (waiting ? ' · ' + waiting + ' after reload' : '') +
      (removals.length ? ' · ' + removals.length + ' pending removal' : '');
  $('pickLoraBtn').disabled = remote || !f.lora;
  const editableRows = adapters.map((a, i) => {
    const name = baseFileName(a.path);
    const state = !running ? '' : a.loaded ? (a.enabled && a.scale > 0 ? 'Active on server' : 'Off on server') : 'Queued for reload';
    const notes = [];
    if (a.message) notes.push('<div class="lora-note warn">' + escText(a.message) + '</div>');
    if (a.activated) notes.push('<div class="lora-note">Activated adapter: it only takes effect after its trigger phrase appears in the prompt.</div>');
    return '<div class="lora-item">' +
      '<input type="checkbox" data-lora-toggle="' + i + '" aria-label="Use ' + escAttr(name) + '"' + (a.enabled ? ' checked' : '') + '>' +
      '<span class="lora-name" title="' + escAttr(a.path) + '">' + escText(name) + '</span>' +
      '<button class="secondary small" type="button" data-act="lora-remove" data-lora="' + i + '" aria-label="Remove ' + escAttr(name) + '">Remove</button>' +
      '<div class="lora-note">' + escText([a.bytes ? fmtBytes(a.bytes) : '', state].filter(Boolean).join(' · ')) + '</div>' +
      '<label class="lora-strength">Strength<input type="range" min="0" max="2" step="0.05" value="' + a.scale + '" data-lora-scale="' + i + '" aria-label="Strength of ' + escAttr(name) + '"' + (a.enabled ? '' : ' disabled') + '><output>' + Number(a.scale).toFixed(2) + '</output></label>' +
      notes.join('') + '</div>';
  }).join('');
  const removedRows = removals.map(a =>
    '<div class="lora-item"><span class="lora-removed-name" title="' + escAttr(a.path) + '">' +
    escText(baseFileName(a.path)) + '</span><div class="lora-note">' +
    escText((a.scale > 0 ? 'Active at ' + Number(a.scale).toFixed(2) : 'Off on server') +
      ' · Removed on reload') + '</div></div>'
  ).join('');
  const rows = editableRows + removedRows;
  if (rows !== renderedLoraRows) {
    $('loraList').innerHTML = rows;
    renderedLoraRows = rows;
  } else {
    // A rejected edit can return the same server state while the controls
    // still hold the user's submitted values. Reconcile without replacing focus.
    for (const i of submittedLoraEdits) {
      const adapter = adapters[i];
      const slider = document.querySelector<HTMLInputElement>('#loraList [data-lora-scale="' + i + '"]');
      const toggle = document.querySelector<HTMLInputElement>('#loraList [data-lora-toggle="' + i + '"]');
      if (!adapter || !slider || !toggle) continue;
      slider.value = String(adapter.scale);
      slider.parentElement.querySelector('output').textContent = Number(adapter.scale).toFixed(2);
      toggle.checked = adapter.enabled;
    }
  }
  submittedLoraEdits.clear();
  $('loraHint').textContent = !f.lora ? (f.probed ? 'This llama.cpp build has no --lora option. Update llama.cpp to use LoRA adapters.' : 'Available once a runnable llama.cpp build is installed.')
    : removals.length ? 'Pending removals stay loaded until reload.'
    : !adapters.length ? 'Add a LoRA adapter (GGUF) trained on this model.'
    : waiting && running ? 'Strength and on/off apply now for loaded adapters. Queued adapters take effect on reload.'
    : running ? 'Strength and on/off apply to the running server at once.'
    : '';
  const lineage = [];
  if (lora.builtIn) {
    lineage.push(lora.builtIn.count + ' built-in adapter' + (lora.builtIn.count === 1 ? '' : 's') +
      (lora.builtIn.rank ? ' · rank ' + lora.builtIn.rank : '') + ' · part of this model file, switched by control tokens');
  }
  if (lora.lineage) {
    lineage.push('Based on ' + lora.lineage.baseModelName + (lora.lineage.finetune ? ' (' + lora.lineage.finetune + ')' : '') +
      ', according to the file. Whether a LoRA was merged in cannot be detected.');
  }
  $('modelLineage').textContent = lineage.join(' · ');
  $('modelLineage').classList.toggle('hidden', !lineage.length);
}

const loraList = $('loraList');
if (loraList) {
  const adapterAt = (i) => ((lastPayload && lastPayload.lora && lastPayload.lora.adapters) || [])[Number(i)];
  loraList.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-act]');
    if (!btn) return;
    const a = adapterAt(btn.dataset.lora);
    if (a && btn.dataset.act === 'lora-remove') vscode.postMessage({ type: 'removeLora', path: a.path });
  });
  // Show the number while dragging; send once on release so the server gets one request.
  loraList.addEventListener('input', (e) => {
    const t = e.target;
    if (t.dataset.loraScale !== undefined) t.parentElement.querySelector('output').textContent = Number(t.value).toFixed(2);
  });
  loraList.addEventListener('change', (e) => {
    const t = e.target;
    if (t.dataset.loraScale !== undefined) {
      const a = adapterAt(t.dataset.loraScale);
      if (a) {
        submittedLoraEdits.add(Number(t.dataset.loraScale));
        vscode.postMessage({ type: 'setLora', path: a.path, scale: Number(t.value) });
      }
    } else if (t.dataset.loraToggle !== undefined) {
      const a = adapterAt(t.dataset.loraToggle);
      if (a) {
        submittedLoraEdits.add(Number(t.dataset.loraToggle));
        vscode.postMessage({ type: 'setLora', path: a.path, enabled: t.checked });
      }
    }
  });
}
const pickLoraBtn = $('pickLoraBtn');
if (pickLoraBtn) pickLoraBtn.addEventListener('click', () => {
  flushEdits();
  vscode.postMessage({ type: 'pickLora' });
});
const pickMmprojBtn = $('pickMmprojBtn');
const pickPleBtn = $('pickPleBtn');
if (pickPleBtn) pickPleBtn.addEventListener('click', () => {
  flushEdits();
  vscode.postMessage({ type: 'pickPle' });
});
const clearPleBtn = $('clearPleBtn');
if (clearPleBtn) clearPleBtn.addEventListener('click', () => {
  flushEdits();
  vscode.postMessage({ type: 'clearPle' });
});
if (pickMmprojBtn) {
  pickMmprojBtn.addEventListener('click', () => {
    flushEdits();
    vscode.postMessage({ type: 'pickMmproj' });
  });
}
const clearMmprojBtn = $('clearMmprojBtn');
if (clearMmprojBtn) {
  clearMmprojBtn.addEventListener('click', () => {
    flushEdits();
    setMmprojHint('');
    vscode.postMessage({ type: 'clearMmproj' });
  });
}

const viewContextBtn = $('viewContextBtn');
if (viewContextBtn) {
  viewContextBtn.addEventListener('click', () => vscode.postMessage({ type: 'viewLastCall' }));
}
const viewResponseBtn = $('viewResponseBtn');
if (viewResponseBtn) {
  viewResponseBtn.addEventListener('click', () => vscode.postMessage({ type: 'viewLastResponse' }));
}
const resetAdvancedBtn = $('resetAdvancedBtn');
if (resetAdvancedBtn) {
  resetAdvancedBtn.addEventListener('click', () => { flushEdits(); vscode.postMessage({ type: 'resetAdvancedLoad' }); });
}
const resetRequestBtn = $('resetRequestBtn');
if (resetRequestBtn) {
  resetRequestBtn.addEventListener('click', () => { flushEdits(); vscode.postMessage({ type: 'resetRequestDefaults' }); });
}
const prToggle = $('promptReplacementsEnabled');
if (prToggle) {
  prToggle.addEventListener('change', () => {
    vscode.postMessage({
      type: 'setPromptReplacementsEnabled',
      payload: { enabled: !!prToggle.checked },
    });
  });
}
const wikiToggle = $('wikipediaLookupEnabled');
if (wikiToggle) {
  wikiToggle.addEventListener('change', () => {
    vscode.postMessage({
      type: 'setWikipediaLookupEnabled',
      payload: { enabled: !!wikiToggle.checked },
    });
  });
}
const autoUpdateToggle = $('autoUpdateLlamaCpp');
if (autoUpdateToggle) {
  autoUpdateToggle.addEventListener('change', () => {
    vscode.postMessage({
      type: 'setAutoUpdateLlamaCpp',
      payload: { enabled: !!autoUpdateToggle.checked },
    });
  });
}
const modelUpdatesToggle = $('checkModelUpdates');
if (modelUpdatesToggle) {
  modelUpdatesToggle.addEventListener('change', () => {
    vscode.postMessage({ type: 'setCheckModelUpdates', payload: { enabled: !!modelUpdatesToggle.checked } });
  });
}
const dupToggle = $('duplicateToolCallGuardEnabled');
if (dupToggle) {
  dupToggle.addEventListener('change', () => {
    vscode.postMessage({
      type: 'setDuplicateToolCallGuardEnabled',
      payload: { enabled: !!dupToggle.checked },
    });
  });
}
$('setupPrimaryBtn').addEventListener('click', () => runSetupAction($('setupPrimaryBtn').dataset.action || ''));
$('setupTestInput').addEventListener('input', () => {
  const button = $('setupPrimaryBtn');
  if (button.dataset.action === 'test') button.disabled = !$('setupTestInput').value.trim();
});
$('setupSecondary').addEventListener('click', (e) => {
  const btn = e.target.closest ? e.target.closest('button[data-setup]') : null;
  if (btn) runSetupAction(btn.getAttribute('data-setup') || '');
});
$('setupConnectLink').addEventListener('click', (e) => {
  e.preventDefault();
  openConnectForm({ url: '', label: '' });
});
$('openFileBtn').addEventListener('click', () => vscode.postMessage({ type: 'openModelFile' }));
$('libraryRefreshBtn').addEventListener('click', () => {
  $('libraryRefreshBtn').disabled = true;
  vscode.postMessage({ type: 'refreshLibrary' });
});
$('installLlamaBtn').addEventListener('click', () => {
  const action = $('installLlamaBtn').dataset.action;
  if (action === 'check') {
    vscode.postMessage({ type: 'checkUpdates' });
    return;
  }
  vscode.postMessage({ type: 'installLlamaCpp', payload: $('backendSelect').value });
});
const checkUpdatesBtn = $('checkUpdatesBtn');
if (checkUpdatesBtn) {
  checkUpdatesBtn.addEventListener('click', () => vscode.postMessage({ type: 'checkUpdates' }));
}
const reinstallLlamaBtn = $('reinstallLlamaBtn');
if (reinstallLlamaBtn) {
  reinstallLlamaBtn.addEventListener('click', () => vscode.postMessage({ type: 'reinstallLlamaCpp' }));
}
$('installByTagBtn').addEventListener('click', () => vscode.postMessage({ type: 'installLlamaCppByTag' }));
$('installArchiveBtn').addEventListener('click', () => vscode.postMessage({ type: 'installLlamaCppFromArchive' }));
const releasesLink = $('releasesLink');
if (releasesLink) {
  releasesLink.addEventListener('click', (e) => {
    e.preventDefault();
    vscode.postMessage({ type: 'openExternal', url: 'https://github.com/ggml-org/llama.cpp/releases' });
  });
}
$('backendSelect').addEventListener('change', () => {
  if (suppressBackendChange) return;
  updateBackendUi();
  applyCpuOnlyUi($('backendSelect').value === 'cpu');
  refreshMemoryLive();
  const next = $('backendSelect').value;
  if (!next || next === activeBackendId) return;
  const opt = backendOptionsCache.find((o) => o.id === next);
  // PATH stays selectable when missing so the user can switch and see the hint.
  if (opt && !opt.available && next !== 'path') return;
  vscode.postMessage({ type: 'switchBackend', payload: next });
});

function launch(action: string) {
  if (action !== 'reload' && action !== 'start') return;
  serverStarting = true;
  updatePrimaryAction();
  renderStatusUi({
    ready: false,
    dirty: false,
    starting: true,
    endpoint: '',
    message: '',
  });
  if (!formReady) {
    // The host starts with the saved settings; never send an unfilled form.
    vscode.postMessage({ type: action });
    return;
  }
  vscode.postMessage({ type: action, payload: loadChanges() });
  saveRequestNow();
}
$('primaryBtn').addEventListener('click', () => launch($('primaryBtn').dataset.action));
$('reloadIconBtn').addEventListener('click', () => {
  if (remoteMode) {
    vscode.postMessage({ type: 'refreshRemote' });
    return;
  }
  launch('reload');
});
function discardPendingChanges() {
  // The edits go into the store first: Discard then replaces all of it, or the form would keep them.
  flushEdits();
  vscode.postMessage({ type: 'discardChanges' });
}
$('discardBtn').addEventListener('click', discardPendingChanges);
$('modelDiscardBtn').addEventListener('click', () => {
  if ($('modelDiscardBtn').dataset.scope !== 'attachments') return discardPendingChanges();
  clearTimeout(saveLoadTimer);
  saveLoadTimer = null;
  vscode.postMessage({ type: 'discardAttachments', payload: formReady ? loadChanges() : undefined });
});
$('dirtyReloadBtn').addEventListener('click', () => launch('reload'));
$('dirtyToggle').addEventListener('click', () => {
  const list = $('dirtyList');
  const toggle = $('dirtyToggle');
  const open = list.classList.contains('hidden');
  list.classList.toggle('hidden', !open);
  toggle.setAttribute('aria-expanded', String(open));
  toggle.classList.toggle('open', open);
});
$('stopBtn').addEventListener('click', () => vscode.postMessage({ type: 'stop' }));
for (const id of ['openAdvancedBtn', 'openRemoteAdvancedBtn']) {
  $(id).addEventListener('click', () => vscode.postMessage({ type: 'openAdvanced' }));
}
if (VIEW === 'advanced') {
  // The tab is the Advanced section: always open, focus the search.
  const fold = $('advancedFold');
  if (fold) fold.open = true;
  setTimeout(() => { const f = $('advFilter'); if (f) f.focus(); }, 0);
}
$('profileChip').addEventListener('click', () => {
  const details = $('profileDetails');
  const open = details.classList.contains('hidden');
  details.classList.toggle('hidden', !open);
  $('profileChip').setAttribute('aria-expanded', String(open));
});
const closeMenu = () => {
  const menu = $('srvMenu');
  if (menu) menu.open = false;
};
$('openLogBtn').addEventListener('click', () => { closeMenu(); vscode.postMessage({ type: 'openLog' }); });
$('copyCmdBtn').addEventListener('click', () => { closeMenu(); vscode.postMessage({ type: 'copyCommandLine' }); });
$('openWebUiBtn').addEventListener('click', () => {
  closeMenu();
  vscode.postMessage({ type: 'openWebUi' });
});
$('copyKeyBtn').addEventListener('click', () => { closeMenu(); vscode.postMessage({ type: 'copyLocalApiKey' }); });
function clearScheduledProbe() {
  clearTimeout(probeTimer);
  probeRequestId++;
  $('probeList').replaceChildren();
}

function currentRemoteOrigin(url: string): string | undefined {
  try {
    return originOf(normalizeServerUrl(url));
  } catch {
    return undefined;
  }
}

function clearDraftApiKey() {
  $('remoteKeyInput').value = '';
  draftApiKeyOrigin = undefined;
}

function draftCredential(origin: string | undefined) {
  const apiKey = origin && draftApiKeyOrigin === origin ? $('remoteKeyInput').value : '';
  return apiKey ? { apiKey, keyOrigin: origin } : { apiKey: '' };
}

function scheduleProbe(url = $('remoteUrlInput').value.trim(), origin = currentRemoteOrigin(url)) {
  clearScheduledProbe();
  if (!connectOpen) return;
  $('remoteKeyInput').disabled = !origin;
  if (draftApiKeyOrigin && draftApiKeyOrigin !== origin) {
    clearDraftApiKey();
    $('remoteKeyHint').textContent = 'Server address changed. Re-enter the API key if needed.';
  }
  if (url.length < 4) return;
  const credential = draftCredential(origin);
  const requestId = probeRequestId;
  probeTimer = setTimeout(function () {
    vscode.postMessage({
      type: 'testRemote',
      requestId,
      url,
      ...credential,
    });
  }, 600);
}
function openConnectForm(prefill?, replace = false) {
  if (connectOpen && !replace) return;
  const payload = lastPayload || {};
  setConnectOpen(true, prefill || {
    url: payload.remoteUrl || payload.endpoint || '',
    label: payload.serverMode === 'remote' ? (payload.remoteLabel || '') : '',
  });
}
$('connectRemoteBtn').addEventListener('click', () => { closeMenu(); openConnectForm({ url: '', label: '' }); });
$('editConnectionBtn').addEventListener('click', () => { closeMenu(); openConnectForm(); });
$('copyDiagBtn').addEventListener('click', () => { closeMenu(); vscode.postMessage({ type: 'copyDiagnostics' }); });
$('setApiKeyBtn').addEventListener('click', () => { closeMenu(); vscode.postMessage({ type: 'setApiKey' }); });
$('forgetApiKeyBtn').addEventListener('click', () => { closeMenu(); vscode.postMessage({ type: 'forgetApiKey' }); });
$('switchLocalBtn').addEventListener('click', () => { closeMenu(); vscode.postMessage({ type: 'switchToLocal' }); });
$('connectCancelBtn').addEventListener('click', () => setConnectOpen(false));
$('showRouterModels').addEventListener('change', () => vscode.postMessage({ type: 'setShowRouterModels', enabled: $('showRouterModels').checked }));
$('extraPortsBtn').addEventListener('click', () =>
  vscode.postMessage({ type: 'extraServerPorts', requestId: ++connectScanRequestId }));
$('connectBtn').addEventListener('click', () => {
  const url = $('remoteUrlInput').value;
  vscode.postMessage({
    type: 'connectRemote', url,
    label: $('remoteLabelInput').value,
    ...draftCredential(currentRemoteOrigin(url)),
  });
});
$('remoteUrlInput').addEventListener('input', () => scheduleProbe());
$('remoteKeyInput').addEventListener('input', () => {
  const url = $('remoteUrlInput').value.trim();
  const origin = currentRemoteOrigin(url);
  draftApiKeyOrigin = $('remoteKeyInput').value ? origin : undefined;
  $('remoteKeyHint').textContent = '';
  scheduleProbe(url, origin);
});
$('remotePrimaryBtn').addEventListener('click', () => {
  const action = $('remotePrimaryBtn').dataset.action;
  if (action === 'setApiKey') vscode.postMessage({ type: 'setApiKey' });
  else vscode.postMessage({ type: 'refreshRemote' });
});
$('remoteSecondaryBtn').addEventListener('click', () => openConnectForm());
document.addEventListener('click', (e) => {
  const menu = $('srvMenu');
  if (menu && menu.open && !menu.contains(e.target)) menu.open = false;
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeMenu();
});

$('nglAll').addEventListener('click', () => {
  nglCustomOpen = false;
  const blocks = Math.max(1, modelBlockCount || 1);
  $('gpuOffload').value = String(blocks);
  $('gpuOffloadRange').value = String(blocks);
  syncNglMode();
  scheduleSaveLoad();
  refreshMemoryLive();
});
$('nglCustom').addEventListener('click', () => {
  nglCustomOpen = true;
  syncNglMode();
  $('gpuOffloadRange').focus();
});
document.querySelectorAll<HTMLElement>('#splitSeg .seg-btn').forEach((b) => {
  b.addEventListener('click', () => {
    const sel = $('splitMode');
    if (!sel || sel.disabled || sel.value === b.dataset.split) return;
    sel.value = b.dataset.split;
    sel.dispatchEvent(new Event('change'));
    applyCpuOnlyUi(cpuOnlyLive());
  });
});
$('launchMode').addEventListener('change', () => {
  const mode = $('launchMode').value === 'background' ? 'background' : 'externalTerminal';
  if (serverRunning) {
    configDirty = true;
    updatePrimaryAction();
    const hint = $('dirtyHint');
    if (hint) hint.classList.remove('hidden');
    setServerCardKind('dirty');
    const line = $('statusLine');
    const dot = $('statusDot');
    if (line) line.className = 'status-line dirty';
    if (dot) dot.className = 'dot dirty';
  }
  vscode.postMessage({ type: 'setLaunchMode', payload: mode });
});

$('libraryFilter').addEventListener('input', function () {
  resetLibraryNavigation();
  renderLibraryList();
});
$('libraryFilter').addEventListener('keydown', function (e) {
  if (e.key === 'Enter') startLibrarySearch();
});
$('libraryFilters').addEventListener('click', function (e) {
  const chip = e.target.closest ? e.target.closest('[data-lib-filter]') : null;
  if (!chip) return;
  lib.filterMode = chip.getAttribute('data-lib-filter') || 'all';
  lib.page = 0;
  lib.menuPath = '';
  renderLibraryList();
  renderLibraryDialog();
});
$('hfSort').value = lib.hfSort;
$('hfSort').addEventListener('change', function () {
  lib.hfSort = $('hfSort').value;
  saveUiState();
  startLibrarySearch();
});
$('librarySort').value = lib.sort;
$('librarySort').addEventListener('change', function () {
  lib.sort = $('librarySort').value || 'recent';
  lib.page = 0;
  renderLibraryList();
  saveUiState();
});
$('libraryList').addEventListener('keydown', function (e) {
  const row = e.target.classList && e.target.classList.contains('lib-quant') ? e.target : null;
  if (!row) return;
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    selectLibraryPath(row.getAttribute('data-path') || '');
  } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    const rows = [...document.querySelectorAll<HTMLElement>('#libraryList .lib-quant')];
    const next = rows[rows.indexOf(row) + (e.key === 'ArrowDown' ? 1 : -1)];
    if (next) next.focus();
  }
});
$('libraryList').addEventListener('contextmenu', function (e) {
  const row = e.target.closest ? e.target.closest('.lib-quant') : null;
  if (!row) return;
  e.preventDefault();
  lib.menuPath = '';
  openLibraryMenu(row.getAttribute('data-path') || '');
});
document.addEventListener('click', function (e) {
  const target = e.target as Element | null;
  if (lib.menuPath && !(target && target.closest && target.closest('.lib-menu'))) closeLibraryMenu();
});
document.addEventListener('keydown', function (e) {
  if (e.key === 'Escape') closeLibraryMenu();
});
$('libraryQuick').addEventListener('click', function (e) {
  const chip = e.target.closest ? e.target.closest('[data-quick-path]') : null;
  if (chip) selectLibraryPath(chip.getAttribute('data-quick-path') || '');
});
$('libraryFold').addEventListener('toggle', refreshLibrarySum);
document.querySelectorAll<HTMLElement>('[data-model-reload]').forEach(function (b) {
  b.addEventListener('click', function (e) {
    e.stopPropagation();
    launch('reload');
  });
});
for (const [segId, menuId, deviceId, place] of [
  ['mmprojSeg', 'mmprojMenu', 'mmprojDevice', placeProjector],
  ['draftSeg', 'draftMenu', 'draftDevice', placeDraft],
] as const) {
  $(segId).addEventListener('click', function (e) {
    const b = e.target.closest ? e.target.closest('.seg-btn') : null;
    if (!b) return;
    if (b.dataset.place === 'menu') return togglePlaceMenu(menuId, b, gpuMenuItems(b.classList.contains('active') ? $(deviceId).value : '', place));
    closePlaceMenus();
    if (!b.classList.contains('active')) place(b.dataset.place);
  });
}
for (const id of ['draftMethodBtn', 'addDraftBtn']) {
  $(id).addEventListener('click', () => togglePlaceMenu('draftMenu', $(id), draftMethodItems()));
}
document.addEventListener('click', function (e) {
  const target = e.target as Element | null;
  if (placeMenuOpener && !placeMenuOpener.contains(target) && !target?.closest?.('.place-menu')) closePlaceMenus();
});
document.addEventListener('keydown', function (e) {
  if (e.key === 'Escape' && placeMenuOpener) closePlaceMenus(true);
});
$('attachMmprojBtn').addEventListener('click', () => vscode.postMessage({ type: 'pickMmproj' }));
$('libraryList').addEventListener('click', e => {
  if (e.target.closest?.('[data-act="draft-use"]')) flushEdits();
  onLibraryClick(e);
});
$('libraryJobs').addEventListener('click', onLibraryClick);
for (const id of ['modelUpdateNotice', 'libraryUpdates']) {
  $(id).addEventListener('click', function (e) {
    const b = e.target.closest ? e.target.closest('[data-act]') : null;
    if (b) onUpdateClick(b);
  });
  $(id).addEventListener('input', (e) => onUpdateInput(e.target));
}
$('libraryUpdates').addEventListener('keydown', function (e) {
  if (e.key === 'Enter' && e.target.id === 'updRepoInput') e.target.parentElement.querySelector('button').click();
});
$('modelUpdatesCheckBtn').addEventListener('click', checkForUpdates);
$('modelUpdatesResultsBtn').addEventListener('click', () => {
  upd.results = !upd.results;
  renderUpdates();
});
$('libraryPartials').addEventListener('click', function (e) {
  const btn = e.target.closest ? e.target.closest('[data-act]') : null;
  if (btn && btn.getAttribute('data-act') === 'clean-partials') {
    vscode.postMessage({ type: 'cleanPartialDownloads' });
  } else if (btn && btn.getAttribute('data-act') === 'resume-partials') {
    vscode.postMessage({ type: 'resumePartialDownloads' });
  }
});
$('llamaInstallBox').addEventListener('click', function (e) {
  const btn = e.target.closest ? e.target.closest('[data-act]') : null;
  if (!btn) return;
  const act = btn.getAttribute('data-act');
  if (act === 'install-cancel') {
    vscode.postMessage({ type: 'cancelLlamaInstall' });
  } else if (act === 'install-retry') {
    noteInstallStarting('Retrying…');
    vscode.postMessage({ type: 'retryLlamaInstall' });
  } else if (act === 'install-archive') {
    vscode.postMessage({ type: 'installLlamaCppFromArchive' });
  } else if (act === 'install-dismiss') {
    vscode.postMessage({ type: 'dismissLlamaInstall' });
    llamaInstall = null;
    renderLlamaInstall();
    renderSetup();
  }
});
$('libraryDialog').addEventListener('change', function (e) {
  const input = e.target;
  if (!input || !input.getAttribute) return;
  const companion = input.getAttribute('data-companion');
  if (!companion) return;
  lib.dialogChecks[companion] = !!input.checked;
});
$('libraryDialog').addEventListener('click', function (e) {
  const btn = e.target.closest ? e.target.closest('[data-act]') : null;
  if (!btn) return;
  const act = btn.getAttribute('data-act');
  if (act === 'cancel-remove') {
    lib.dialogPath = '';
    lib.dialogChecks = {};
    renderLibraryDialog();
    return;
  }
  if (act !== 'confirm-remove') return;
  const found = findLibraryQuant(lib.dialogPath);
  if (!found) return;
  const companions = [];
  (found.group.companions || []).forEach(function (c) {
    const checked = Object.prototype.hasOwnProperty.call(lib.dialogChecks, c.path) ? lib.dialogChecks[c.path] : !c.shared;
    if (checked) companions.push(c.path);
  });
  const filePath = lib.dialogPath;
  // Exactly what the dialog listed: the host asks again if the folder changed.
  const shards = Array.isArray(found.quant.shardPaths) && found.quant.shardPaths.length ? found.quant.shardPaths : [filePath];
  lib.dialogPath = '';
  lib.dialogChecks = {};
  renderLibraryDialog();
  vscode.postMessage({ type: 'removeLibraryQuant', path: filePath, companionPaths: companions, confirmedPaths: shards.concat(companions) });
});

const finishChatThinking = $('finishChatThinking');
finishChatThinking.addEventListener('click', () => {
  const requestId = finishChatThinking.dataset.requestId;
  if (requestId !== undefined) vscode.postMessage({ type: 'finishChatThinking', requestId: Number(requestId) });
});

function renderChatThinking(control: Extract<ToWebviewMessage, { type: 'chatThinking' }>['control']) {
  $('chatThinking').classList.toggle('hidden', !control || VIEW !== 'sidebar');
  if (!control) {
    delete finishChatThinking.dataset.requestId;
    return;
  }
  const statuses = {
    ready: 'Copilot reply is thinking',
    requesting: 'Requesting a final answer…',
    requested: 'Waiting for the final answer…',
    retry: 'Could not finish thinking. The reply is still running.',
    unavailable: 'This llama.cpp build cannot finish thinking on request. The reply is still running.',
  };
  $('chatThinkingModel').textContent = control.model;
  $('chatThinkingStatus').textContent = statuses[control.status];
  finishChatThinking.dataset.requestId = String(control.requestId);
  finishChatThinking.disabled = control.status !== 'ready' && control.status !== 'retry';
  finishChatThinking.classList.toggle('hidden', control.status === 'unavailable');
}

window.addEventListener('message', (event: MessageEvent<ToWebviewMessage>) => {
  const msg = event.data;
  if (msg.type === 'chatThinking') renderChatThinking(msg.control);
  if (msg.type === 'libraryRefreshComplete') {
    $('libraryRefreshBtn').disabled = false;
    recheckDraftPanel();
  }
  if (msg.type === 'testResult' && !testDismissed) {
    testState = { ...msg };
    if (msg.status === 'done') sawCompletedReply = true;
    renderSetup();
  }
  if (msg.type === 'advancedPanel') {
    const b = $('openAdvancedBtn');
    if (b) b.textContent = msg.open ? 'Show editor tab' : 'Open in editor';
  }
  if (msg.type === 'state') applyState(msg.payload);
  if (msg.type === 'openConnect') {
    openConnectForm(lastPayload && lastPayload.serverMode === 'remote' ? undefined : { url: '', label: '' });
  }
  if (msg.type === 'remoteProbe' && connectOpen && msg.requestId === probeRequestId) renderProbeList(msg.payload, msg.error || '', msg.label);
  if (msg.type === 'connectScan' && connectOpen && msg.requestId === connectScanRequestId) {
    explicitConnectServers = msg.servers;
    renderFoundServers();
  }
  if (msg.type === 'remoteConnected') setConnectOpen(false);
  if (msg.type === 'libraryFits') {
    lib.fits = msg.fits || {};
    lib.ratios = msg.ratios || {};
    const draftsChanged = JSON.stringify(lib.drafts) !== JSON.stringify(msg.drafts || {});
    lib.drafts = msg.drafts || {};
    lib.budgetLabel = msg.budgetLabel || '';
    // Search results name the drafts among the files that are in the library.
    if (lib.hfMode === 'local' || (lib.hfMode === 'search' && draftsChanged)) renderLibraryList();
    else renderLibraryFilters();
    renderModelStatus();
  }
  if (msg.type === 'libraryDraft') applyLibraryDraft(msg);
  if (msg.type === 'libraryDownloads') {
    lib.downloads = msg.jobs || [];
    renderLibraryJobs();
    renderSetup();
  }
  if (msg.type === 'modelUpdates' || msg.type === 'modelUpdateDetails' || msg.type === 'modelUpdateSources') applyUpdateMessage(msg);
  if (msg.type === 'libraryHfResults' || msg.type === 'libraryHfFiles' || msg.type === 'libraryHfError') {
    applyLibraryHfMessage(msg);
  }
  if (msg.type === 'focusLibrary') {
    const modelFold = $('modelFold');
    if (modelFold) modelFold.open = true;
    const fold = $('libraryFold');
    if (fold) fold.open = true;
    const filter = $('libraryFilter');
    if (msg.query && filter) filter.value = msg.query;
    if (msg.search && msg.query) startLibrarySearch();
    else {
      resetLibraryNavigation();
      renderLibraryList();
    }
    if (msg.filter && filter) filter.focus();
    if (msg.downloads) {
      const row = document.querySelector('.lib-job');
      if (row && row.scrollIntoView) row.scrollIntoView({ block: 'nearest' });
    }
  }
  if (msg.type === 'memoryEstimate') {
    // Drop replies to superseded requests (typing or dragging fires many).
    if (typeof msg.seq === 'number' && msg.seq >= renderedSeq && msg.seq === estimateSeq) {
      renderedSeq = msg.seq;
      if (msg.drafts && msg.draftRequestId === draftRequestId) renderDraftFits(msg.drafts);
      renderMemoryView(msg.view || null);
    }
  }
  if (msg.type === 'updateCheck' && msg.payload) {
    updateCheck = msg.payload;
    updateBackendUi();
  }
  if (msg.type === 'llamaInstall') {
    llamaInstall = msg.payload || null;
    renderLlamaInstall();
    applyInstallLock();
    renderSetup();
  }
  if (msg.type === 'perfPatch' && msg.payload) {
    const perf = msg.payload.perf || {};
    renderContextStack(perf);
    renderPerfStats(perf, msg.payload.perfLines || []);
    const viewCtx = $('viewContextBtn');
    if (viewCtx) {
      viewCtx.disabled = !msg.payload.hasLastContext;
    }
    const viewResp = $('viewResponseBtn');
    if (viewResp) {
      viewResp.disabled = !msg.payload.hasLastResponse;
    }
  }
  if (msg.type === 'dflashChoices' && msg.model === draftSearchModel && msg.requestId === draftRequestId) {
    draftChoices = msg.choices;
    const sel = $('dflashChoices');
    renderDraftFits(undefined);
    if (draftChoices.length) requestEstimate();
    sel.classList.toggle('hidden', !draftChoices.length);
    $('useDflashBtn').classList.toggle('hidden', !draftChoices.length);
    selectedDflash();
    draftStatus(msg.note);
  }
  if (msg.type === 'dflashDone' && msg.requestId === draftRequestId) draftStatus(msg.note);
  if (msg.type === 'draftModelSelected') {
    setDraftModelHint(msg.path || '');
    if (isMtpDraftName(msg.path)) {
      mtpSidecarPath = mtpSidecarPath || msg.path;
    }
    applySpecUi(!!(memInputs && memInputs.nextnPredictLayers > 0), sidecarMtpAvailable());
    refreshMemoryLive();
  }
  if (msg.type === 'mmprojSelected') {
    setMmprojHint(msg.path || '');
    refreshMemoryLive();
  }
  if (msg.type === 'bootProgress' && msg.payload) {
    serverStarting = true;
    serverRunning = false;
    configDirty = false;
    updatePrimaryAction();
    renderStatusUi({
      ready: false,
      dirty: false,
      starting: true,
      endpoint: '',
      message: msg.payload.message || 'Starting…',
    });
  }
  if (msg.type === 'statusPatch' && msg.payload) {
    const p = msg.payload;
    if (p.serverMode) {
      if (lastPayload) {
        lastPayload.serverMode = p.serverMode;
        lastPayload.remote = p.remote;
        lastPayload.remoteLabel = p.remoteLabel;
        lastPayload.showRouterModels = p.showRouterModels;
        lastPayload.remoteHint = p.remoteHint;
        lastPayload.nextRetryAt = p.nextRetryAt;
        lastPayload.endpoint = p.endpoint || lastPayload.endpoint;
      }
      applyRemoteChrome(p);
    }
    const starting = !!p.starting;
    const ready = !starting && !!(p.running || p.httpReady);
    if (p.endpoint) lastEndpoint = p.endpoint;
    if (p.pid) lastPid = p.pid;
    serverStarting = starting;
    serverRunning = ready;
    configDirty = starting ? false : !!p.configDirty;
    if (Array.isArray(p.localServers)) foundServers = p.localServers;
    pendingChanges = Array.isArray(p.changes) ? p.changes : [];
    if (lastPayload && 'profiles' in p) {
      lastPayload.profiles = p.profiles;
      lastPayload.runningProfile = p.runningProfile;
    }
    updatePrimaryAction();
    renderStatusUi({
      ready,
      dirty: configDirty,
      starting,
      failure: p.failure,
      endpoint: lastEndpoint,
      pid: lastPid,
      message: starting ? (p.startMessage || p.message || 'Starting…') : (p.message || ''),
    });
    renderHeader();
    if (p.perf || Array.isArray(p.perfLines)) {
      renderPerfStats(p.perf || {}, p.perfLines || []);
    }
  }
});

vscode.postMessage({ type: 'ready' });
