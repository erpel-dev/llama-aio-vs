/**
 * Model library card: local GGUF groups, fit badges, Hugging Face search and
 * download jobs. State lives in `lib` so the main script's message handler
 * can update it; rendering and clicks live here.
 */
import { $, vscode } from "./api";
import { escAttr, escText, fmtBytes, fmtCount, fmtDay, fmtEta, friendlyNetworkError } from "./format";
import type { HfSearchSort, ToWebviewMessage } from "./protocol";
import { onUpdateClick, updatePaths, updateTag } from "./updates";

const LIBRARY_PAGE_SIZE = 50;

type HfResults = Extract<ToWebviewMessage, { type: 'libraryHfResults' }>;
type HfRepo = HfResults['repos'][number];

const EXTERNAL_ICON = '<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.3" aria-hidden="true"><path d="M9 2.5h4.5V7M13.5 2.5l-6 6M12 9.5v3.2a.8.8 0 0 1-.8.8H3.3a.8.8 0 0 1-.8-.8V4.8a.8.8 0 0 1 .8-.8h3.2"/></svg>';

/** Library card state. Assigned by the state / libraryX messages in sidebar.ts. */
export const lib = {
  payload: <any>{ groups: [], hiddenGroups: [], partials: [], partialSizeLabel: '', serverStarting: false },
  selected: '',
  dialogPath: '',
  dialogChecks: {} as any,
  fits: {} as any,
  hfMode: 'local',
  hfBusy: false,
  hfError: '',
  hfRepos: [] as HfRepo[],
  hfSort: 'downloads' as HfSearchSort,
  /** The search has results after the ones in hfRepos. */
  hfMore: false,
  hfMoreBusy: false,
  /** Results received so far, including repeats that are not shown twice. */
  hfOffset: 0,
  /** The current search on the Hugging Face website. */
  hfPageUrl: '',
  hfFiles: null as any,
  hfRequest: 0,
  hfFitFilter: "all",
  page: 0,
  downloads: [] as any,
  countLabel: '',
  ratios: {} as any,
  drafts: {} as any,
  budgetLabel: '',
  filterMode: 'all',
  sort: 'recent',
  menuPath: '',
  /** DFlash draft whose panel is open, and what the host said about it. */
  draftPath: '',
  draftInfo: null as Extract<ToWebviewMessage, { type: 'libraryDraft' }> | null,
  draftRequest: 0,
  /** Model and drafter the answer was for. */
  draftKey: '',
};

/** Invalidates outstanding HF replies, including when returning to local results. */
export function resetLibraryNavigation(mode = 'local') {
  lib.hfRequest++;
  lib.hfMode = mode;
  lib.hfBusy = false;
  lib.hfMoreBusy = false;
  lib.hfError = '';
  lib.hfFiles = null;
  lib.hfFitFilter = 'all';
  lib.page = 0;
}

function requestLibraryFiles(modelId: string) {
  resetLibraryNavigation('files');
  lib.hfBusy = true;
  lib.hfFiles = { modelId, files: [] };
  renderLibraryList();
  vscode.postMessage({ type: 'listLibraryHfFiles', modelId, requestId: lib.hfRequest });
}

/** Accept only replies belonging to the current navigation, even when the
 * user repeats the same query or visits the same repo again. */
export function applyLibraryHfMessage(msg: Extract<ToWebviewMessage, { type: 'libraryHfResults' | 'libraryHfFiles' | 'libraryHfError' }>): boolean {
  if (msg.requestId !== lib.hfRequest) return false;
  let firstNew = '';
  if (msg.type === 'libraryHfFiles') {
    if (lib.hfMode !== 'files' || msg.modelId !== lib.hfFiles?.modelId) return false;
    lib.hfFiles = msg;
  } else {
    const raw = (($('libraryFilter') && $('libraryFilter').value) || '').trim().toLowerCase();
    if (msg.query && msg.query.toLowerCase() !== raw) return false;
    if (msg.type === 'libraryHfResults') {
      if (lib.hfMode !== 'search') return false;
      // The order can shift between two requests, so a later page may repeat a repo.
      const shown = msg.offset ? lib.hfRepos : [];
      const added = msg.repos.filter(repo => !shown.some(other => other.id === repo.id));
      lib.hfRepos = shown.concat(added);
      lib.hfOffset = msg.offset + msg.repos.length;
      lib.hfMore = msg.more;
      lib.hfPageUrl = msg.pageUrl;
      if (msg.offset) firstNew = added[0]?.id || '';
    }
  }
  lib.hfBusy = false;
  lib.hfMoreBusy = false;
  lib.hfError = msg.type === 'libraryHfError' ? msg.message || 'Search failed.' : '';
  // Continue at the first new row, unless the user has moved on from "Show more".
  const onShowMore = document.activeElement?.getAttribute('data-act') === 'hf-more';
  renderLibraryList();
  if (firstNew && onShowMore) {
    [...document.querySelectorAll<HTMLElement>('[data-act="hf-repo"]')]
      .find(row => row.getAttribute('data-repo') === firstNew)?.focus({ preventScroll: true });
  }
  return true;
}

type HubFile = { repo: string; file: string; path: string; label: string };

/** Complete local files by the repository they came from (lower case). */
function hubFilesByRepo(): Map<string, HubFile[]> {
  const out = new Map<string, HubFile[]>();
  for (const file of (lib.payload.hubFiles || []) as HubFile[]) {
    const id = file.repo.toLowerCase();
    const list = out.get(id);
    if (list) list.push(file);
    else out.set(id, [file]);
  }
  return out;
}

/** Names what is there: a repo of which only the projector is here is not a downloaded model. */
function inLibraryHtml(files: HubFile[] | undefined): string {
  if (!files) return '';
  const labels = [...new Set(files.map(f => lib.drafts[f.path] ? 'draft' : f.label))];
  const text = labels.slice(0, 3).join(', ') + (labels.length > 3 ? ' +' + (labels.length - 3) : '');
  return '<span class="lib-own" title="' + escAttr([...new Set(files.map(f => f.file))].join('\n')) + '">✓ In library · ' + escText(text) + '</span>';
}

/** Hub tags name DFlash on full models too, so only the repository's own name counts. */
export function isDraftRepoName(repoId: string): boolean {
  return /(^|[-_.])dflash\d*([-_.]|$)/i.test(repoId.slice(repoId.indexOf('/') + 1));
}

function repoFacts(repo: HfRepo, license: boolean): string {
  // A narrow sidebar breaks the line between facts, not inside "30 Dec".
  const whole = (text: string) => text.replace(/\s/g, '\u00a0');
  return escText([
    repo.id.slice(0, Math.max(0, repo.id.indexOf('/'))),
    repo.downloads ? whole(fmtCount(repo.downloads)) : '',
    repo.likes ? whole('♥ ' + repo.likes.toLocaleString()) : '',
    whole(fmtDay(repo.updated)),
    license ? repo.badge : '',
  ].filter(Boolean).join(' · '));
}

function hfNavHtml(back: string, right = ''): string {
  return '<div class="lib-nav"><button type="button" class="link-btn" data-act="hf-back">‹ ' + back + '</button>' + right + '</div>';
}

function hfLinkHtml(url: string, text: string): string {
  return '<button type="button" class="link-btn lib-ext" data-act="hf-open" data-url="' + escAttr(url) + '">' + text + EXTERNAL_ICON + '</button>';
}

export function libraryStats() {
  const stats = { total: 0, fits: 0, drafts: 0, vision: 0, hidden: 0 };
  (lib.payload.groups || []).forEach(function (g) {
    const vision = groupHasVision(g);
    (g.quants || []).forEach(function (q) {
      stats.total++;
      if (lib.fits[q.path] === 'fits') stats.fits++;
      if (lib.drafts[q.path]) stats.drafts++;
      if (vision) stats.vision++;
    });
  });
  (lib.payload.hiddenGroups || []).forEach(function (g) { stats.hidden += (g.quants || []).length; });
  return stats;
}

export function refreshLibrarySum() {
  const el = $('librarySum');
  if (!el) return;
  const n = lib.downloads.length;
  const dl = n ? (n + ' downloading') : '';
  const fold = $('libraryFold');
  if (fold?.open && lib.hfMode !== 'local') {
    el.textContent = dl ? 'Hugging Face · ' + dl : 'Hugging Face';
    return;
  }
  let label = lib.countLabel;
  if (fold && !fold.open && lib.countLabel) {
    const st = libraryStats();
    const bits = [st.total + ' GGUF'];
    if (Object.keys(lib.fits).length) bits.push(st.fits + ' fit');
    if (st.drafts) bits.push(st.drafts + ' draft' + (st.drafts === 1 ? '' : 's'));
    const updates = updatePaths().length;
    if (updates) bits.push(updates + ' update' + (updates === 1 ? '' : 's'));
    label = bits.join(' · ');
  } else if (lib.budgetLabel && lib.countLabel) {
    label = lib.countLabel + ' · ' + lib.budgetLabel;
  }
  el.textContent = dl && label ? dl + ' · ' + label : (dl || label || '—');
}

export function isLfm3AudioIdentity(value) {
  return /\blfm3[-_ ]audio[-_ ]2b\b/i.test(value || '');
}

export function groupHasVision(g) {
  if (isLfm3AudioIdentity(g.title) || (g.quants || []).some(function (q) { return isLfm3AudioIdentity(q.path); })) return false;
  return (g.companions || []).some(function (c) {
    // LFM3 Audio's projector is audio-only; its presence does not imply vision.
    return c.role === 'mmproj' && !isLfm3AudioIdentity(c.path || c.name);
  });
}

export function allLibraryGroups() {
  const groups = (lib.payload.groups || []).map(function (g) {
    return Object.assign({ hidden: false }, g);
  });
  (lib.payload.hiddenGroups || []).forEach(function (g) {
    groups.push(Object.assign({ hidden: true }, g));
  });
  return groups;
}

export function findLibraryQuant(filePath) {
  const groups = allLibraryGroups();
  for (let i = 0; i < groups.length; i++) {
    const quants = groups[i].quants || [];
    for (let j = 0; j < quants.length; j++) {
      if (quants[j].path === filePath) return { group: groups[i], quant: quants[j] };
    }
  }
  return null;
}

export function fitText(fit) {
  return fit === 'wont-fit' ? 'will not fit' : fit === 'tight' ? 'tight (under 1.5 GiB left)' : fit === 'fits' ? 'fits' : '';
}

export function fitBarHtml(filePath) {
  const fit = lib.fits[filePath] || '';
  const ratio = lib.ratios[filePath];
  const pct = typeof ratio === 'number' ? Math.max(2, Math.min(100, Math.round(ratio * 100))) : 0;
  const tip = fit ? fitText(fit) + (typeof ratio === 'number' ? ' · ~' + Math.round(ratio * 100) + '% of ' + (lib.budgetLabel || 'memory') : '') : 'Estimating…';
  return '<span class="fit-bar ' + fit + '" title="' + escAttr(tip) + '"><i style="width:' + pct + '%"></i></span>';
}

export function librarySortKey(g) {
  if (lib.sort === 'name') return g.title.toLowerCase() + ' ' + (g.detail || '').toLowerCase();
  if (lib.sort === 'size') return Math.min.apply(null, (g.quants || []).map(function (q) { return q.sizeBytes || 0; }).concat([Infinity]));
  const recent = lib.payload.recent || [];
  let best = recent.length + 1;
  (g.quants || []).forEach(function (q) {
    const i = recent.indexOf(q.path);
    if (i !== -1 && i < best) best = i;
  });
  return best;
}

export function sortLibraryGroups(groups) {
  return groups
    .map(function (g, i) { return { g: g, i: i, k: librarySortKey(g) }; })
    .sort(function (a, b) {
      if (a.k < b.k) return -1;
      if (a.k > b.k) return 1;
      return a.i - b.i;
    })
    .map(function (x) { return x.g; });
}

export function passesLibraryFilter(g, quant) {
  if (lib.filterMode === 'hidden') return g.hidden;
  if (g.hidden) return false;
  if (lib.filterMode === 'fits') return lib.fits[quant.path] === 'fits';
  if (lib.filterMode === 'draft') return !!lib.drafts[quant.path];
  if (lib.filterMode === 'vision') return groupHasVision(g);
  if (lib.filterMode === 'updates') return updatePaths().includes(quant.path);
  return true;
}

export function renderLibraryFilters() {
  const root = $('libraryFilters');
  if (!root) return;
  const browsingHf = lib.hfMode !== 'local';
  root.hidden = browsingHf;
  $('librarySort').hidden = browsingHf;
  $('hfSort').hidden = lib.hfMode !== 'search';
  $('libraryRefreshBtn').hidden = browsingHf;
  if (browsingHf) return;
  const st = libraryStats();
  // Projectors and drafters have updates too, but no row of their own.
  const updates = updatePaths().filter(p => findLibraryQuant(p)).length;
  if (lib.filterMode === 'hidden' && !st.hidden) lib.filterMode = 'all';
  const items: Array<[string, string, number]> = [
    ['all', 'All', st.total],
    ['fits', 'Fits', st.fits],
    ['draft', 'Drafts', st.drafts],
    ['vision', 'Vision', st.vision],
    ['updates', 'Updates', updates],
    ['hidden', 'Hidden', st.hidden],
  ];
  root.innerHTML = items
    .filter(function (it) { return it[0] === 'all' || it[0] === 'fits' || it[2] > 0; })
    .map(function (it) {
      return '<button type="button" class="chip' + (lib.filterMode === it[0] ? ' active' : '') + '" data-lib-filter="' + it[0] + '">' +
        it[1] + '<span class="n">' + it[2] + '</span></button>';
    }).join('');
}

export function shortModelLabel(found) {
  return found.group.title + ' · ' + found.quant.label;
}

export function renderLibraryQuick() {
  const root = $('libraryQuick');
  if (!root) return;
  const picks = (lib.payload.recent || [])
    .map(function (p) { return findLibraryQuant(p); })
    .filter(function (f) { return f && !f.group.hidden && !lib.drafts[f.quant.path]; })
    .slice(0, 3);
  if (picks.length < 2) {
    root.classList.add('hidden');
    root.innerHTML = '';
    return;
  }
  root.classList.remove('hidden');
  root.innerHTML = '<span class="qlabel">Recent</span>' + picks.map(function (f) {
    return '<button type="button" class="chip' + (f.quant.current ? ' active' : '') + '" data-quick-path="' + escAttr(f.quant.path) + '" title="' + escAttr(f.quant.path) + '">' +
      (f.quant.loaded ? '<span class="lib-dot live"></span>' : '') + escText(shortModelLabel(f)) + '</button>';
  }).join('');
}

export function renderLibraryJobs() {
  const root = $('libraryJobs');
  if (!root) return;
  if (!lib.downloads.length) {
    root.innerHTML = '';
    return;
  }
  let html = '';
  lib.downloads.forEach(function (job) {
    const pct = job.total > 0 ? Math.min(100, Math.round((job.received / job.total) * 100)) : (job.state === 'verifying' ? 100 : 8);
    const right = job.state === 'paused' ? 'paused' : job.state === 'gated' ? 'gated' : job.state === 'error' ? 'error' : pct + '%';
    html += '<div class="lib-job">';
    html += '<div class="lib-job-top"><span>' + escText(job.label) + '</span><span class="lib-meta">' + escText(right) + '</span></div>';
    if (job.state !== 'gated' && job.state !== 'error') {
      html += '<div class="lib-bar' + (job.state === 'paused' ? ' paused' : '') + '"><span style="width:' + pct + '%"></span></div>';
    }
    if (job.updates) html += '<div class="hint">Your current file is replaced only after the download passes its checksum.</div>';
    html += '<div class="lib-job-meta"><span>';
    if (job.state === 'running' || job.state === 'verifying' || job.state === 'queued') {
      const bits = [];
      if (job.bytesPerSec) bits.push(fmtBytes(job.bytesPerSec) + '/s');
      if (job.etaSeconds) bits.push(fmtEta(job.etaSeconds));
      if (job.total) bits.push(fmtBytes(job.received) + ' / ' + fmtBytes(job.total));
      html += escText(bits.join(' · ') || job.state);
    } else if (job.state === 'paused') {
      html += escText('Resumable' + (job.total ? ' · ' + fmtBytes(job.received) + ' / ' + fmtBytes(job.total) : ''));
    } else if (job.state === 'gated') {
      html += escText(job.error || 'Accept the license on Hugging Face, then set a token.');
    } else {
      html += escText(job.error || job.state);
    }
    html += '</span><span class="lib-actions" style="padding:0">';
    if (job.state === 'running' || job.state === 'queued' || job.state === 'verifying') {
      // Verifying is the last moment of a finished transfer: nothing is left to pause.
      if (job.state !== 'verifying') html += '<button type="button" class="secondary small" data-act="dl-pause" data-job="' + escAttr(job.id) + '">Pause</button>';
      html += '<button type="button" class="secondary small" data-act="dl-cancel" data-job="' + escAttr(job.id) + '">Cancel</button>';
    } else if (job.state === 'paused') {
      html += '<button type="button" class="secondary small" data-act="dl-resume" data-job="' + escAttr(job.id) + '">Resume</button>';
      html += '<button type="button" class="secondary small" data-act="dl-cancel" data-job="' + escAttr(job.id) + '">Cancel</button>';
    } else if (job.state === 'gated') {
      if (job.pageUrl) html += '<button type="button" class="secondary small" data-act="dl-page" data-url="' + escAttr(job.pageUrl) + '">Open page</button>';
      html += '<button type="button" class="secondary small" data-act="dl-token">Set token</button>';
    }
    if (job.state === 'gated' || job.state === 'error') {
      html += '<button type="button" class="secondary small" data-act="dl-retry" data-job="' + escAttr(job.id) + '">Retry</button>';
      html += '<button type="button" class="secondary small" data-act="dl-cancel" data-job="' + escAttr(job.id) + '">Dismiss</button>';
    }
    html += '</span></div></div>';
  });
  root.innerHTML = html;
  refreshLibrarySum();
}

/** Tells one control of the list from the others, across renders. */
function focusKey(el: Element): string {
  return ['data-act', 'data-path', 'data-menu-path', 'data-fold', 'data-repo', 'data-url', 'data-file', 'data-draft', 'data-fit']
    .flatMap(name => el.hasAttribute(name) ? [name + '=' + el.getAttribute(name)] : []).join('\n');
}

export function renderLibraryList() {
  const root = $('libraryList');
  if (!root) return;
  renderLibraryJobs();
  const raw = (($('libraryFilter') && $('libraryFilter').value) || '').trim();
  const q = raw.toLowerCase();
  // Reset before filtering, so unhiding the last hidden model renders All
  // immediately instead of briefly rendering an empty Hidden view.
  if (lib.filterMode === 'hidden' && !libraryStats().hidden) lib.filterMode = 'all';
  if (lib.filterMode === 'updates' && !updatePaths().some(p => findLibraryQuant(p))) lib.filterMode = 'all';
  const openFolds = new Set([...document.querySelectorAll('#libraryList details[open] > [data-fold]')].map(el => el.getAttribute('data-fold')));
  let html = '';
  if (lib.hfBusy) {
    html += '<div class="hint">' + (lib.hfMode === 'files' ? 'Listing GGUF files…' : 'Searching Hugging Face…') + '</div>';
  }
  const errorHtml = !lib.hfError ? '' : '<div class="hint error-hint" title="' + escAttr(lib.hfError) + '">' + escText(friendlyNetworkError(lib.hfError, 'huggingface')) + '</div>';
  // A failed "Show more" is reported beside that button instead.
  const moreFailed = lib.hfMode === 'search' && lib.hfRepos.length > 0;
  if (lib.hfMode === 'files') html = hfNavHtml('Search results') + html;
  else if (lib.hfMode === 'search') html = hfNavHtml('Local models', lib.hfPageUrl ? hfLinkHtml(lib.hfPageUrl, 'All results on Hugging Face') : '') + html;
  if (!moreFailed) html += errorHtml;
  if (lib.hfMode === 'license' && lib.hfFiles && lib.hfFiles.license) {
    const lic = lib.hfFiles.license;
    html += '<div class="lib-job"><div class="lib-job-top"><span>' + escText(lic.id) + '</span></div>';
    html += '<div class="hint">' + escText(lic.summary || 'Review this license before downloading.') + ' This is not legal advice.</div>';
    html += '<div class="lib-actions">';
    if (lic.licenseUrl) html += '<button type="button" class="secondary small" data-act="hf-license-view" data-url="' + escAttr(lic.licenseUrl) + '">View license</button>';
    html += '<button type="button" class="secondary small" data-act="hf-back">Cancel</button>';
    html += '<button type="button" class="secondary small" data-act="hf-license-ok" data-repo="' + escAttr(lic.id) + '">Download anyway</button>';
    html += '</div></div>';
  } else if (lib.hfMode === 'files' && lib.hfFiles) {
    const repo = lib.hfRepos.find(item => item.id === lib.hfFiles.modelId);
    html += '<div class="lib-repo"><b>' + escText(lib.hfFiles.modelId.split('/').pop()) + '</b>';
    if (repo) html += '<span class="lib-detail">' + repoFacts(repo, true) + '</span>' + hfLinkHtml(repo.url, 'Open on Hugging Face');
    html += '</div>';
    const owned = new Set((hubFilesByRepo().get(lib.hfFiles.modelId.toLowerCase()) || []).map(f => f.file));
    const ownedMark = '<span class="lib-own">✓ In library</span>';
    if (lib.hfFiles.companionHint) {
      html += '<div class="hint">Also fetches ' + escText(lib.hfFiles.companionHint) + '</div>';
    }
    const { companionOnly, capacityLabel, usesRam } = lib.hfFiles;
    type HfFile = Extract<ToWebviewMessage, { type: 'libraryHfFiles' }>['files'][number];
    const hfFiles: HfFile[] = lib.hfFiles.files || [];
    const likely = hfFiles.filter(file => file.fit === 'fits' || file.fit === 'tight');
    const unknown = hfFiles.filter(file => !file.fit);
    if (!companionOnly && hfFiles.length) {
      html += '<div class="lib-memory"><strong>' + escText(capacityLabel || 'Available memory unknown') + '</strong>' +
        '<div>' + (usesRam ? 'System RAM is a capacity limit. Free RAM and GPU fit are unknown.' :
          'Estimate from file size and a small runtime allowance. Context and offload settings affect fit.') + '</div></div>';
      const categories = [
        { key: 'all', label: 'All', count: hfFiles.length },
        { key: 'likely', label: usesRam ? 'Within RAM capacity' : 'Likely fits', count: likely.length },
        { key: 'unknown', label: 'Fit unknown', count: unknown.length },
      ];
      html += '<div class="lib-filters" role="group" aria-label="Filter by estimated fit">' +
        categories.filter(c => c.key === 'all' || c.count > 0).map(c =>
          '<button type="button" class="chip' + (lib.hfFitFilter === c.key ? ' active' : '') +
          '" data-act="hf-fit-filter" data-fit="' + c.key + '" aria-pressed="' + (lib.hfFitFilter === c.key) +
          '">' + c.label + '<span class="n">' + c.count + '</span></button>').join('') + '</div>';
    }
    const shown = lib.hfFitFilter === 'likely' ? likely : lib.hfFitFilter === 'unknown' ? unknown : hfFiles;
    const fitText = usesRam
      ? { fits: 'Within RAM capacity', tight: 'Near RAM capacity', 'wont-fit': 'Exceeds RAM capacity' }
      : { fits: 'Likely fits', tight: 'Tight on memory', 'wont-fit': 'Exceeds free memory' };
    shown.forEach(function (file) {
      html += '<div class="lib-file"><span class="grow"><b>' + escText(file.label) + '</b>';
      if (file.detail) html += '<span class="lib-detail">' + escText(file.detail) + '</span>';
      if (file.fit) {
        html += '<span class="lib-fit ' + file.fit + '">' + fitText[file.fit] + ' · needs ≈ ' + escText(file.needLabel || '') + '</span>';
        if (file.pleNote) html += '<span class="lib-detail">' + escText(file.pleNote) + '</span>';
      } else if (!companionOnly) {
        html += '<span class="lib-fit unknown">Fit unknown</span>';
      }
      const download = (path: string, label: string, draft?: { path: string; size: number }) =>
        '<button type="button" class="secondary small" data-act="hf-download" data-model="' + escAttr(lib.hfFiles.modelId) +
        '" data-file="' + escAttr(path) + '"' + (draft ? ' data-draft="' + escAttr(draft.path) + '" data-size="' + draft.size + '"' : '') +
        '>' + label + '</button>';
      html += '</span>' + (owned.has(file.path) ? ownedMark : download(file.path, 'Download')) + '</div>';
      if (file.drafts?.length) {
        const first = file.drafts[0];
        const fold = lib.hfFiles.modelId + '/' + file.path;
        html += '<details class="lib-dflash"' + (openFolds.has(fold) ? ' open' : '') + '><summary data-fold="' + escAttr(fold) + '">Optional DFlash draft · ' +
          (file.drafts.length > 1 ? file.drafts.length + ' choices from ' : '') + fmtBytes(first.size) + '</summary>' +
          '<div class="hint">Both choices download only. To use a draft, choose DFlash under Speculative decoding. The benchmarked Glimmer 1.5 setup turns it on by itself.</div>';
        for (const draft of file.drafts) {
          html += '<div class="lib-detail">' + escText(draft.path) + ' · ' + fmtBytes(draft.size) + '</div>' +
            '<div class="lib-actions">' + (owned.has(draft.path) ? ownedMark :
            (owned.has(file.path) ? '' : download(file.path, 'Model + draft', draft)) +
            download(draft.path, 'Draft only')) + '</div>';
        }
        html += '</details>';
      }
    });
  } else if (lib.hfMode === 'search') {
    if (!lib.hfRepos.length && !lib.hfBusy && !lib.hfError) html += '<div class="hint">No GGUF repos for “' + escText(raw) + '”.</div>';
    const inLibrary = hubFilesByRepo();
    if (lib.hfRepos.length) html += '<div class="lib-list">';
    lib.hfRepos.forEach(function (repo) {
      const open = 'Open ' + repo.id + ' on Hugging Face';
      html += '<div class="lib-hit"><button type="button" class="lib-hit-main" data-act="hf-repo" data-repo="' + escAttr(repo.id) + '" title="' + escAttr(repo.id) + '">';
      html += '<b>' + escText(repo.id.slice(repo.id.indexOf('/') + 1)) + '</b><span class="lib-detail">';
      if (isDraftRepoName(repo.id)) html += '<span class="lib-tag draft" title="Named as a DFlash draft: it speeds up a matching main model and does not run on its own">draft</span> ';
      // A permissive license needs no decision; the repository page still names it.
      html += repoFacts(repo, repo.needsConfirm) + '</span>' + inLibraryHtml(inLibrary.get(repo.id.toLowerCase())) + '</button>';
      html += '<button type="button" class="lib-hit-open" data-act="hf-open" data-url="' + escAttr(repo.url) + '" title="' + escAttr(open) + '" aria-label="' + escAttr(open) + '">' + EXTERNAL_ICON + '</button></div>';
    });
    if (lib.hfRepos.length) html += '</div>';
    if (moreFailed) html += errorHtml;
    if (lib.hfMore) {
      html += '<button type="button" class="secondary lib-show-more" data-act="hf-more"' + (lib.hfMoreBusy ? ' aria-disabled="true"' : '') + '>' +
        (lib.hfMoreBusy ? 'Loading…' : 'Show more') + '</button>';
    }
  } else {
    const groups = sortLibraryGroups(allLibraryGroups()).map(function (g) {
      const blob = (g.title + ' ' + g.detail + ' ' + g.source).toLowerCase();
      const quants = (g.quants || []).filter(function (x) {
        if (!passesLibraryFilter(g, x)) return false;
        const filename = x.path.split(/[/\\]/).pop() || '';
        return !q || (blob + ' ' + x.label.toLowerCase() + ' ' + filename.toLowerCase()).indexOf(q) !== -1;
      });
      return { g: g, quants: quants };
    }).filter(function (x) { return x.quants.length; });
    if (!groups.length) {
      html += '<div class="hint" style="margin:0 0 8px">' + (q || lib.filterMode !== 'all' ? 'No local model matches.' : 'No models in the library yet.') + '</div>';
    } else {
      const total = groups.reduce((sum, x) => sum + x.quants.length, 0);
      lib.page = Math.max(0, Math.min(lib.page, Math.ceil(total / LIBRARY_PAGE_SIZE) - 1));
      const start = lib.page * LIBRARY_PAGE_SIZE;
      let offset = 0;
      html += '<div class="lib-list">';
      groups.forEach(function (x) {
        const visible = x.quants.slice(Math.max(0, start - offset), Math.max(0, start + LIBRARY_PAGE_SIZE - offset));
        offset += x.quants.length;
        if (!visible.length) return;
        const g = x.g;
        const vision = groupHasVision(g);
        // An opened file's parent folder name says nothing; label it by origin.
        const opened = g.source === 'Opened';
        const sub = (opened ? ['opened file', g.hidden ? 'hidden' : '']
          : [g.detail || '', g.source && g.source !== 'Llama AIO' ? g.source : '', g.hidden ? 'hidden' : '']).filter(Boolean).join(' · ');
        html += '<div class="lib-grp" title="' + escAttr(g.title + (g.detail ? ' — ' + (opened ? 'folder ' : '') + g.detail : '') + ' · ' + (opened ? 'opened from outside the scanned folders' : g.source)) + '"><span class="lib-title">' + escText(g.title) + '</span>' + (vision ? '<span class="lib-tag vision" title="A vision projector (mmproj) sits next to these files">vision</span>' : '') + '<span class="lib-detail">' + escText(sub) + '</span></div>';
        visible.forEach(function (quant) {
          const sel = quant.path === lib.selected;
          const draft = !!lib.drafts[quant.path];
          const fit = lib.fits[quant.path] || '';
          const tip = quant.path + (quant.shardCount > 1 ? '\n' + quant.shardCount + ' shards' : '') + (fit ? '\n' + fitText(fit) : '');
          html += '<div class="lib-quant' + (sel ? ' selected' : '') + (fit === 'wont-fit' ? ' nofit' : '') + '" role="button" tabindex="0" title="' + escAttr(tip) + '" data-path="' + escAttr(quant.path) + '" data-current="' + (quant.current ? '1' : '0') + '"' + (draft ? ' aria-expanded="' + (lib.draftPath === quant.path) + '"' : '') + '>';
          html += '<span class="lib-dot' + (quant.loaded ? ' live' : '') + '"' + (quant.loaded ? ' title="Running on the server"' : '') + '></span>';
          html += '<span class="lib-cell"><span class="lib-label">' + escText(quant.label) + '</span>';
          if (draft) html += '<span class="lib-tag draft" title="DFlash draft model: use it for speculative decoding, not as the main model">draft</span>';
          if (quant.drafter) html += '<span class="lib-tag in-use" title="The drafter of the selected model">in use</span>';
          html += updateTag(quant.path) + '</span>';
          html += '<span class="lib-meta">' + escText(quant.sizeLabel || '') + '</span>';
          html += fitBarHtml(quant.path);
          html += '<button type="button" class="lib-more" data-menu-path="' + escAttr(quant.path) + '" title="More actions" aria-haspopup="menu">⋯</button>';
          if (lib.menuPath === quant.path) {
            html += '<div class="lib-menu" role="menu">';
            if (draft) html += '<button type="button" role="menuitem" data-act="use-draft" data-path="' + escAttr(quant.path) + '">Use as drafter…</button><div class="menu-sep"></div>';
            html += '<button type="button" role="menuitem" data-act="reveal" data-path="' + escAttr(quant.path) + '">Reveal in file manager</button>';
            html += '<button type="button" role="menuitem" data-act="copy-path" data-path="' + escAttr(quant.path) + '">Copy path</button>';
            if (quant.hubUrl) html += '<button type="button" role="menuitem" class="lib-ext" data-act="hf-open" data-url="' + escAttr(quant.hubUrl) + '">Open on Hugging Face' + EXTERNAL_ICON + '</button>';
            html += '<button type="button" role="menuitem" data-act="' + (g.hidden ? 'unhide' : 'hide') + '" data-path="' + escAttr(quant.path) + '">' + (g.hidden ? 'Unhide' : 'Hide from library') + '</button>';
            if (quant.owned) {
              html += '<div class="menu-sep"></div><button type="button" role="menuitem" class="danger-item" data-act="remove" data-path="' + escAttr(quant.path) + '">Delete from disk…</button>';
            }
            html += '</div>';
          }
          html += '</div>';
          if (draft && lib.draftPath === quant.path) html += draftPanelHtml(quant.path);
        });
      });
      html += '</div>';
      if (total > LIBRARY_PAGE_SIZE) {
        html += '<div class="lib-pager" role="group" aria-label="Model library pages">' +
          '<button type="button" class="secondary small" data-act="lib-prev"' + (lib.page === 0 ? ' disabled' : '') + '>Previous</button>' +
          '<span role="status">' + (start + 1) + '–' + Math.min(total, start + LIBRARY_PAGE_SIZE) + ' of ' + total + '</span>' +
          '<button type="button" class="secondary small" data-act="lib-next"' + (start + LIBRARY_PAGE_SIZE >= total ? ' disabled' : '') + '>Next</button></div>';
      }
    }
    if (q.length >= 2) {
      html += '<button type="button" class="secondary lib-wide" data-act="hf-search">Search Hugging Face for “' + escText(raw) + '”</button>';
    }
  }
  // A reply or a state update must not take the keyboard focus from the control it re-renders.
  const active = document.activeElement;
  const focused = active && active.closest('#libraryList') ? focusKey(active) : '';
  root.innerHTML = html;
  if (focused) {
    [...document.querySelectorAll<HTMLElement>('#libraryList :is([data-act], [data-path], [data-menu-path], [data-fold])')]
      .find(el => focusKey(el) === focused)?.focus({ preventScroll: true });
  }
  renderLibraryFilters();
  renderLibraryQuick();
  refreshLibrarySum();
}

export function renderLibraryPartials() {
  const el = $('libraryPartials');
  if (!el) return;
  const n = (lib.payload.partials || []).length;
  if (!n) {
    el.classList.add('hidden');
    el.textContent = '';
    return;
  }
  el.classList.remove('hidden');
  const label = lib.payload.partialSizeLabel || '';
  const resumable = (lib.payload.partials || []).some(function (p) { return p && p.resumable; });
  el.innerHTML = '<span>' + n + ' interrupted download' + (n === 1 ? '' : 's') + (label ? ' · ' + escText(label) : '') + '</span><span class="lib-actions" style="padding:0">' +
    (resumable ? '<button type="button" class="secondary small" data-act="resume-partials" title="Continue from where the download stopped">Resume</button>' : '') +
    '<button type="button" class="secondary small" data-act="clean-partials" title="Delete the incomplete files permanently">Clean</button></span>';
}

export function renderLibraryDialog() {
  const el = $('libraryDialog');
  if (!el) return;
  const found = lib.dialogPath ? findLibraryQuant(lib.dialogPath) : null;
  if (!found || !found.quant.owned) {
    lib.dialogPath = '';
    el.classList.add('hidden');
    el.innerHTML = '';
    return;
  }
  const quant = found.quant;
  const companions = found.group.companions || [];
  let html = '<div class="lib-dialog-title">' + (quant.loaded ? 'Stop and delete' : 'Delete') + ' ' + escText(quant.label) + '</div>';
  if (lib.payload.serverStarting) {
    html += '<div class="hint">The server is still starting. Wait, then delete this model.</div>';
  } else if (quant.loaded) {
    html += '<div class="hint">The server has this file mapped. It will stop before the files are deleted.</div>';
  } else {
    html += '<div class="hint">Deletes this quant from the Llama AIO models folder.</div>';
  }
  const shardTotal = Array.isArray(quant.shardPaths) ? quant.shardPaths.length : 1;
  if (shardTotal > 1) html += '<div class="hint">Deletes all ' + shardTotal + ' shard files of this quant.</div>';
  html += '<div class="hint">The files are deleted permanently and cannot be restored.</div>';
  companions.forEach(function (c) {
    const checked = Object.prototype.hasOwnProperty.call(lib.dialogChecks, c.path) ? lib.dialogChecks[c.path] : !c.shared;
    html += '<label class="lib-check"><input type="checkbox" data-companion="' + escAttr(c.path) + '"' + (checked ? ' checked' : '') + ' /> ';
    html += escText(c.name) + ' · ' + escText(c.sizeLabel || '') + (c.shared ? ' · still used by other quants' : '') + '</label>';
  });
  html += '<div class="lib-actions"><button type="button" class="secondary small" data-act="cancel-remove">Cancel</button>';
  html += '<button type="button" class="danger small" data-act="confirm-remove"' + (lib.payload.serverStarting ? ' disabled' : '') + '>' + (quant.loaded ? 'Stop and delete' : 'Delete') + '</button></div>';
  el.classList.remove('hidden');
  el.innerHTML = html;
}

export function startLibrarySearch() {
  const raw = (($('libraryFilter') && $('libraryFilter').value) || '').trim();
  if (raw.length < 2) return;
  resetLibraryNavigation('search');
  lib.hfBusy = true;
  lib.hfError = '';
  lib.hfRepos = [];
  lib.hfMore = false;
  lib.hfPageUrl = '';
  renderLibraryList();
  vscode.postMessage({ type: 'searchLibraryHf', query: raw, requestId: lib.hfRequest, sort: lib.hfSort, offset: 0 });
}

function showMoreResults() {
  const raw = (($('libraryFilter') && $('libraryFilter').value) || '').trim();
  if (lib.hfMoreBusy || raw.length < 2) return;
  resetLibraryNavigation('search');
  lib.hfMoreBusy = true;
  renderLibraryList();
  vscode.postMessage({ type: 'searchLibraryHf', query: raw, requestId: lib.hfRequest, sort: lib.hfSort, offset: lib.hfOffset });
}

function requestDraftInfo() {
  vscode.postMessage({ type: 'inspectLibraryDraft', path: lib.draftPath, requestId: ++lib.draftRequest });
}

/** A draft cannot be the model: a click explains what it can be used for. */
function toggleDraftPanel(filePath: string, show?: boolean) {
  const open = show ?? lib.draftPath !== filePath;
  if (open && lib.draftPath === filePath) return;
  lib.draftPath = open ? filePath : '';
  lib.draftInfo = null;
  if (open) requestDraftInfo();
  else lib.draftRequest++;
}

export function applyLibraryDraft(msg: Extract<ToWebviewMessage, { type: 'libraryDraft' }>) {
  lib.drafts = { ...lib.drafts, [msg.path]: true };
  // Clicked before the headers were read, so the row was taken for a model.
  if (lib.selected === msg.path) lib.selected = currentLibraryPath();
  if (msg.requestId === undefined || msg.requestId === lib.draftRequest) {
    lib.draftPath = msg.path;
    lib.draftInfo = msg;
    // The model changed while a download was looked at.
    if (msg.requestId === undefined) requestDraftInfo();
  }
  if (lib.hfMode === 'local') renderLibraryList();
}

/** After Refresh: the file may be another one under the same name. */
export function recheckDraftPanel() {
  if (lib.draftPath) requestDraftInfo();
}

/** Ask again when the selected model, its drafter or the library changed. The old answer stays until then. */
export function refreshDraftPanel(load: { draftModelPath?: string; speculativeMode?: string }) {
  const paths = allLibraryGroups().flatMap(g => g.quants.map(q => q.path));
  const key = JSON.stringify([currentLibraryPath(), load.draftModelPath, load.speculativeMode, paths]);
  const changed = key !== lib.draftKey;
  lib.draftKey = key;
  if (!lib.draftPath) return;
  if (!paths.includes(lib.draftPath)) toggleDraftPanel(lib.draftPath, false);
  else if (changed) requestDraftInfo();
}

function currentLibraryPath(): string {
  for (const g of allLibraryGroups()) for (const q of g.quants) if (q.current) return q.path;
  return '';
}

function draftPanelHtml(filePath: string): string {
  const info = lib.draftInfo;
  const label = (path: string) => {
    const found = findLibraryQuant(path);
    return '<b>' + escText(found ? shortModelLabel(found) : path.split(/[/\\]/).pop() || path) + '</b>';
  };
  let text = 'Checking which model it fits…';
  let use = '';
  if (info?.fit === 'attached') {
    text = 'In use as the drafter of ' + label(info.model) + '. ' + (info.reason ? 'It looks made for another model, so it may not work. ' : '') +
      'To change that, open Speculative decoding.';
  } else if (info?.fit === 'match') {
    text = 'Made for the selected model, ' + label(info.model) + '. As its drafter it can speed up replies.' +
      (info.replaces ? ' Replaces ' + escText(info.replaces) + '.' : '');
    use = '<button type="button" class="primary small" data-act="draft-use" data-path="' + escAttr(filePath) + '">Use as drafter</button>';
  } else if (info?.fit === 'unreadable') {
    text = 'This file cannot be read. Download it again.';
  } else if (info) {
    const hosts = info.hosts || [];
    text = 'A draft cannot run on its own. ' +
      (info.fit === 'other' ? 'It does not fit the selected model, ' + label(info.model) + '. ' : '') +
      (hosts.length ? 'Select a model it fits first: ' + hosts.slice(0, 3).map(label).join(', ') + (hosts.length > 3 ? ' and ' + (hosts.length - 3) + ' more' : '') + '.'
        : 'No model in your library matches it.');
  }
  return '<div class="lib-draft"><div role="status"' + (info?.reason ? ' title="' + escAttr(info.reason) + '"' : '') + '>' + text + '</div>' +
    '<div class="lib-actions">' + use + '<button type="button" class="secondary small" data-act="draft-close" data-path="' + escAttr(filePath) + '">Close</button></div></div>';
}

export function openLibraryMenu(filePath) {
  lib.menuPath = lib.menuPath === filePath ? '' : filePath;
  renderLibraryList();
  const first = lib.menuPath && document.querySelector<HTMLElement>('.lib-menu button');
  if (first) first.focus();
}

export function closeLibraryMenu() {
  if (!lib.menuPath) return;
  lib.menuPath = '';
  renderLibraryList();
}

export function onLibraryClick(e) {
  const more = e.target.closest ? e.target.closest('[data-menu-path]') : null;
  if (more) {
    e.stopPropagation();
    openLibraryMenu(more.getAttribute('data-menu-path') || '');
    return;
  }
  const btn = e.target.closest ? e.target.closest('[data-act]') : null;
  if (btn) {
    if (onUpdateClick(btn)) return;
    const act = btn.getAttribute('data-act');
    const filePath = btn.getAttribute('data-path') || '';
    if (btn.closest('.lib-menu')) lib.menuPath = '';
    if (act === 'reveal') vscode.postMessage({ type: 'revealInOs', path: filePath });
    else if (act === 'lib-prev' || act === 'lib-next') {
      lib.page += act === 'lib-next' ? 1 : -1;
      lib.menuPath = '';
      renderLibraryList();
      // Rendering replaces the activated button. Keep keyboard navigation on
      // the pager, including at the first/last page where that button disables.
      const pagerButton = document.querySelector<HTMLButtonElement>('[data-act="' + act + '"]:not(:disabled)') ||
        document.querySelector<HTMLButtonElement>('.lib-pager button:not(:disabled)');
      pagerButton?.focus();
    }
    else if (act === 'copy-path') vscode.postMessage({ type: 'copyPath', path: filePath });
    else if (act === 'use-draft' || act === 'draft-use' || act === 'draft-close') {
      // The button goes away; its row stays.
      [...document.querySelectorAll<HTMLElement>('#libraryList .lib-quant')]
        .find(el => el.getAttribute('data-path') === filePath)?.focus({ preventScroll: true });
      if (act === 'use-draft') toggleDraftPanel(filePath, true);
      else if (act === 'draft-use') vscode.postMessage({ type: 'useLibraryDraft', path: filePath, model: lib.draftInfo?.model || '', drafter: lib.draftInfo?.drafter });
      else {
        toggleDraftPanel(filePath, false);
        renderLibraryList();
      }
    }
    else if (act === 'hide') vscode.postMessage({ type: 'hideLibraryModel', path: filePath });
    else if (act === 'unhide') vscode.postMessage({ type: 'unhideLibraryModel', path: filePath });
    else if (act === 'remove') {
      lib.selected = filePath;
      lib.dialogPath = filePath;
      lib.dialogChecks = {};
      renderLibraryList();
      renderLibraryDialog();
    } else if (act === 'hf-search') {
      startLibrarySearch();
    } else if (act === 'hf-fit-filter') {
      const fit = btn.getAttribute('data-fit') || '';
      if (fit === 'all' || fit === 'likely' || fit === 'unknown') {
        lib.hfFitFilter = fit;
        renderLibraryList();
        document.querySelector<HTMLButtonElement>('[data-act="hf-fit-filter"][aria-pressed="true"]')?.focus();
      }
    } else if (act === 'hf-back') {
      resetLibraryNavigation(lib.hfMode === 'files' || lib.hfMode === 'license' ? 'search' : 'local');
      renderLibraryList();
    } else if (act === 'hf-repo') {
      const id = btn.getAttribute('data-repo') || '';
      const repo = lib.hfRepos.find(function (item) { return item.id === id; });
      if (repo && repo.needsConfirm) {
        resetLibraryNavigation('license');
        lib.hfFiles = { license: repo };
        renderLibraryList();
      } else if (id) {
        requestLibraryFiles(id);
      }
    } else if (act === 'hf-more') {
      showMoreResults();
    } else if (act === 'hf-license-view' || act === 'hf-open') {
      const url = btn.getAttribute('data-url') || '';
      if (url) vscode.postMessage({ type: 'openExternal', url: url });
    } else if (act === 'hf-license-ok') {
      const id = btn.getAttribute('data-repo') || '';
      requestLibraryFiles(id);
    } else if (act === 'hf-download') {
      const draft = btn.getAttribute('data-draft');
      resetLibraryNavigation();
      if ($('libraryFilter')) $('libraryFilter').value = '';
      renderLibraryList();
      vscode.postMessage({
        type: 'downloadLibraryHf',
        modelId: btn.getAttribute('data-model') || '',
        filePath: btn.getAttribute('data-file') || '',
        ...(draft ? { includeDraft: { path: draft, size: Number(btn.getAttribute('data-size')) } } : {})
      });
    }         else if (act === 'dl-pause') vscode.postMessage({ type: 'pauseDownload', id: btn.getAttribute('data-job') || '' });
    else if (act === 'dl-resume') vscode.postMessage({ type: 'resumeDownload', id: btn.getAttribute('data-job') || '' });
    else if (act === 'dl-retry') vscode.postMessage({ type: 'retryDownload', id: btn.getAttribute('data-job') || '' });
    else if (act === 'dl-cancel') vscode.postMessage({ type: 'cancelDownload', id: btn.getAttribute('data-job') || '' });
    else if (act === 'dl-page') {
      const url = btn.getAttribute('data-url') || '';
      if (url) vscode.postMessage({ type: 'openExternal', url: url });
    } else if (act === 'dl-token') vscode.postMessage({ type: 'setHfToken' });
    if (btn.closest('.lib-menu')) renderLibraryList();
    return;
  }
  if (e.target.closest && e.target.closest('.lib-menu')) return;
  const row = e.target.closest ? e.target.closest('.lib-quant') : null;
  if (!row) return;
  selectLibraryPath(row.getAttribute('data-path') || '');
}

export function selectLibraryPath(filePath) {
  if (!filePath) return;
  const found = findLibraryQuant(filePath);
  lib.menuPath = '';
  if (lib.drafts[filePath]) {
    toggleDraftPanel(filePath);
    renderLibraryList();
    return;
  }
  lib.selected = filePath;
  // An answer to an earlier click must not open a panel now.
  const requestId = ++lib.draftRequest;
  renderLibraryList();
  if (!(found && found.quant.current)) vscode.postMessage({ type: 'useLibraryModel', path: filePath, requestId });
}
