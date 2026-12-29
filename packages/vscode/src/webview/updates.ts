/**
 * New versions of local GGUFs: the notice on the Model card, and the box in the
 * library with updates, the check's results and the review of a single file.
 * The host sends everything as one view; only what is open is kept here.
 */
import { $, vscode } from "./api";
import { escAttr, escText, fmtBytes } from "./format";
import { lib, refreshLibrarySum, renderLibraryList } from "./library";
import type { ModelUpdateAction, ModelUpdateItem, ModelUpdatesView, ToWebviewMessage } from "./protocol";

type Details = Extract<ToWebviewMessage, { type: "modelUpdateDetails" }>;
type Sources = Extract<ToWebviewMessage, { type: "modelUpdateSources" }>;
/** `modelUpdate` messages without the parts that are the same for all of them. */
type Request = ModelUpdateAction extends infer A ? (A extends { type: string } ? Omit<A, "type"> : never) : never;

export const upd = {
  view: { items: [] } as ModelUpdatesView,
  /** Model whose review or source panel is open. */
  open: '',
  panel: 'review' as 'review' | 'find',
  details: null as Details | null,
  sources: null as Sources | null,
  finding: false,
  repoText: '',
  keepOld: true,
  /** The full result list is open. */
  results: false,
  /** Finished downloads the user leaves for the next start. */
  later: {} as Record<string, boolean>,
};

function send(request: Request) {
  vscode.postMessage({ type: 'modelUpdate', ...request } as ModelUpdateAction);
}

function itemOf(filePath: string): ModelUpdateItem | undefined {
  return upd.view.items.find(it => it.path === filePath);
}

/** An update the user may still want. */
function isOffered(it: ModelUpdateItem): boolean {
  return it.status === 'update' && !it.skipped && !it.stage && !it.linked;
}

export function updatePaths(): string[] {
  return upd.view.items.filter(isOffered).map(it => it.path);
}

export function updateTag(filePath: string): string {
  const it = itemOf(filePath);
  if (!it) return '';
  const tag = (cls: string, text: string, title: string) =>
    '<button type="button" class="lib-tag upd-tag' + cls + '" data-act="upd-review" data-path="' + escAttr(it.path) + '" title="' + escAttr(title) + '" aria-label="' + escAttr(title) + '">' + text + '</button>';
  if (it.stage) {
    return it.stage.state === 'ready' ? tag(' on', 'ready', 'The new version is downloaded and waits to replace this file') : '';
  }
  if (isOffered(it)) return tag(' on', 'update', 'A newer version of this file is on Hugging Face');
  if (it.status === 'unknown-source') return tag('', '?', 'Source unknown. Cannot be checked for updates: it is not known where this file came from');
  if (it.status === 'unknown-version') return tag('', '?', 'Unknown version. Matches no version in its repository, so no update is offered');
  return '';
}

/** The host's size labels say MB and GB, so sums beside them do too. */
function size(bytes: number): string {
  return fmtBytes(bytes).replace('iB', 'B');
}

function day(iso: string | undefined): string {
  const at = iso ? new Date(iso) : null;
  return at && !isNaN(at.getTime()) ? at.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' }) : '';
}

function btn(act: string, label: string, attrs: Record<string, string> = {}, cls = 'secondary'): string {
  return '<button type="button" class="' + cls + ' small" data-act="' + act + '"' +
    Object.entries(attrs).map(([k, v]) => ' data-' + k + '="' + escAttr(v) + '"').join('') + '>' + escText(label) + '</button>';
}

function closeBtn(act: string, title: string, attrs: Record<string, string>): string {
  return '<button type="button" class="icon-btn" data-act="' + act + '" title="' + escAttr(title) + '" aria-label="' + escAttr(title) + '"' +
    Object.entries(attrs).map(([k, v]) => ' data-' + k + '="' + escAttr(v) + '"').join('') + '>✕</button>';
}

/** Model card: one line about the selected model. */
export function renderUpdateNotice() {
  const el = $('modelUpdateNotice');
  if (!el) return;
  const it = upd.view.items.find(x => x.selected);
  let html = '';
  if (it?.stage?.state === 'ready' && it.loaded && !upd.later[it.path]) {
    html = '<span>' + readyText(it) + '</span><div class="btn-row">' + readyButtons(it) + '</div>';
  } else if (it && isOffered(it) && !it.noticeHidden) {
    const facts = [day(it.next?.date) ? 'uploaded ' + day(it.next?.date) : '', it.next?.sizeLabel || ''].filter(Boolean).join(' · ');
    html = '<span><b>Newer version on Hugging Face</b><br>' + escText(facts) + '</span><div class="btn-row">' +
      btn('upd-review', 'Review…', { path: it.path }) + closeBtn('upd-hide', 'Hide until the next version', { path: it.path }) + '</div>';
  }
  el.classList.toggle('hidden', !html);
  if (el.innerHTML !== html) el.innerHTML = html;
}

function readyText(it: ModelUpdateItem): string {
  const what = it.stage!.restore ? 'The version' + (day(it.stage!.date) ? ' from ' + escText(day(it.stage!.date)) : '') + ' is ready.'
    : 'New version downloaded and verified.';
  if (it.stage!.changed) return what + ' Your model file changed after this update was started, so it was not replaced.';
  if (it.stage!.problem) return what + ' ' + escText(it.stage!.problem);
  return it.loaded ? what + ' The server still uses the old file. Reloading swaps it.' : what + ' It replaces the old file when the server starts.';
}

function readyButtons(it: ModelUpdateItem): string {
  if (it.stage!.changed) return it.stage!.restore ? '' : btn('upd-recheck', 'Review again…', { path: it.path });
  if (!it.loaded) return btn('upd-swap', 'Replace now', { path: it.path });
  return btn('upd-reload', 'Reload server', {}, 'primary') + btn('upd-later', 'On next start', { path: it.path });
}

function keepBox(checked: boolean, path: string, sizeLabel: string): string {
  return '<label class="lib-check"><input type="checkbox" data-upd-keep="' + escAttr(path) + '"' + (checked ? ' checked' : '') + ' /> ' +
    'Keep the old version until I delete it' + (sizeLabel ? ' (' + escText(sizeLabel) + ' more disk space)' : '') + '</label>';
}

function stageHtml(it: ModelUpdateItem, named = true): string {
  const stage = it.stage!;
  if (stage.state === 'downloading') return '';
  let html = '<div class="upd-row">' + (named ? '<div class="upd-name">' + escText(it.name) + '</div>' : '');
  if (stage.state === 'stopped') {
    html += '<div class="hint">' + (stage.problem ? escText(stage.problem) : 'The download of the new version stopped part-way.') + ' Your current file is unchanged.</div><div class="lib-actions">' +
      btn('upd-continue', 'Continue', { path: it.path, keep: stage.keepOld ? '1' : '' }) + btn('upd-discard', 'Discard', { path: it.path }) + '</div>';
  } else {
    html += '<div class="hint">' + readyText(it) + '</div>';
    if (!stage.restore && !stage.changed) html += keepBox(stage.keepOld, it.path, it.sizeLabel);
    html += '<div class="lib-actions">' + (upd.later[it.path] && it.loaded ? '' : readyButtons(it)) + btn('upd-discard', stage.restore ? 'Keep the current one' : 'Discard', { path: it.path }) + '</div>';
  }
  return html + '</div>';
}

function keptHtml(it: ModelUpdateItem, kept: ModelUpdateItem['kept'][number], compact: boolean): string {
  const old = 'The ' + (day(kept.date) ? 'version from ' + escText(day(kept.date)) : 'other version') + ' is still on disk (' + escText(kept.sizeLabel) + ').';
  const now = it.sizeBytes && day(it.date) ? 'Now the version from ' + escText(day(it.date)) + '. ' : '';
  return '<div class="upd-row"><div class="upd-top"><span class="upd-name">' + escText(it.name) + '</span>' +
    (compact ? '' : closeBtn('upd-seen', 'Hide this note. The old version stays on disk.', { path: it.path })) + '</div>' +
    '<div class="hint">' + (it.sizeBytes ? now : 'This model was deleted. ') + old + '</div>' +
    '<div class="lib-actions">' + btn('upd-restore', it.sizeBytes ? 'Switch to it' : 'Bring it back', { path: it.path, id: kept.id }) +
    btn('upd-delete-kept', 'Delete it…', { path: it.path, id: kept.id }) + '</div></div>';
}

const HEADER_WORDS: Record<string, string> = { same: 'same', changed: 'changed', added: 'added', removed: 'removed' };

function reviewHtml(it: ModelUpdateItem): string {
  const next = it.next;
  let html = '<div class="upd-top"><span class="upd-name">' + escText(it.name) + '</span>' + closeBtn('upd-close', 'Close', {}) + '</div>';
  if (it.repo) html += '<button type="button" class="link-btn upd-repo" data-act="upd-open" data-url="' + escAttr(it.repoUrl || '') + '">' + escText(it.repo) + ' ↗</button>';
  if (it.status === 'unknown-version') {
    return html + '<div class="hint">This file matches no version in its repository. It may have been edited, so no update is offered.</div>' +
      '<div class="lib-actions">' + btn('upd-find', 'Choose another repository…', { path: it.path }) + btn('upd-never', 'Never check this file', { path: it.path }) + '</div>';
  }
  const reviewAgain = it.stage?.state === 'ready' && it.stage.changed && it.status === 'update';
  if (it.stage && !reviewAgain) return html + stageHtml(it, false);
  if (it.linked) return html + '<div class="hint">A newer version exists, but this model is a link to a file outside the Llama AIO folder, so it is not replaced.</div>';
  if (!next || it.status !== 'update') return html + '<div class="hint">This file is up to date.</div>';
  const row = (label: string, a: string, b: string) => '<tr><th scope="row">' + label + '</th><td>' + escText(a) + '</td><td>' + escText(b) + '</td></tr>';
  html += '<table class="upd-table"><thead><tr><td></td><th scope="col">Yours</th><th scope="col">New</th></tr></thead><tbody>' +
    row('Uploaded', day(it.date) || 'earlier', day(next.date) || 'unknown') +
    row('Size', it.sizeLabel, next.sizeLabel) +
    row('Checksum', it.checksum ? it.checksum + '…' : 'not read', next.checksum + '…') + '</tbody></table>';
  const details = upd.details?.path === it.path && upd.details.id === next.id ? upd.details : null;
  const h = details?.header;
  html += '<div class="upd-sub">What changed</div>';
  if (!details) html += '<div class="hint">Comparing the file headers…</div>';
  else if (!h) html += '<div class="hint">The file headers could not be compared.</div>';
  else {
    const facts = ['Chat template: ' + HEADER_WORDS[h.chatTemplate], 'Tokenizer: ' + HEADER_WORDS[h.tokenizer]];
    if (h.tensors) facts.push('Layers and quantization: ' + HEADER_WORDS[h.tensors]);
    if (h.other.length) facts.push('Other metadata: ' + h.other.slice(0, 4).join(', ') + (h.other.length > 4 ? ' and ' + (h.other.length - 4) + ' more' : ''));
    html += '<ul class="upd-facts">' + facts.map(f => '<li>' + escText(f) + '</li>').join('') + '</ul><div class="hint">From the file headers. The weights are not compared.</div>';
  }
  if (it.owned) {
    if (reviewAgain) html += '<div class="hint">The new version is already downloaded.</div>';
    if (!it.checksum) html += '<div class="hint">Your file is read first: if its checksum matches no published version, it may have been edited and is not replaced.</div>';
    html += '<div class="hint">Downloads the whole file and replaces yours after its checksum matched.' +
      (details?.freeLabel ? ' ' + escText(details.freeLabel) + ' free on this disk.' : '') + '</div>' +
      '<div class="hint">Context, profiles and LoRA adapters stay as they are.</div>' + keepBox(upd.keepOld, '', it.sizeLabel);
  } else {
    const app = it.source === 'Opened' || it.source === 'Custom' ? 'This file is outside the Llama AIO folder' : escText(it.source) + ' manages this file';
    html += '<div class="hint">' + app + ', so it is left alone. The new version is saved in the Llama AIO folder and takes over your settings and profiles.' +
      (details?.freeLabel ? ' ' + escText(details.freeLabel) + ' free on this disk.' : '') + '</div>';
  }
  return html + '<div class="lib-actions">' +
    btn('upd-update', (it.owned ? 'Update · ' : 'Download new version · ') + next.sizeLabel, { path: it.path }, 'primary') +
    (it.skipped ? btn('upd-unskip', 'Stop skipping it', { path: it.path }) : btn('upd-skip', 'Skip this version', { path: it.path })) +
    btn('upd-close', 'Not now') + '</div>';
}

function findHtml(it: ModelUpdateItem): string {
  let html = '<div class="upd-top"><span class="upd-name">Where is this model from?</span>' + closeBtn('upd-close', 'Close', {}) + '</div>' +
    '<div class="hint">' + escText(it.name) + ' · ' + escText(it.sizeLabel) + '</div>';
  const found = upd.sources?.path === it.path ? upd.sources : null;
  if (upd.finding) html += '<div class="hint">Searching Hugging Face…</div>';
  else if (found?.error) html += '<div class="hint error-hint">' + escText(found.error) + '</div>';
  else if (found && !found.candidates.length) html += '<div class="hint">No repository with a file of this name was found.</div>';
  else if (found) {
    const why = { checksum: 'same checksum', size: 'same name or size, current version', name: 'same name, different size' };
    html += found.candidates.map(c => '<div class="lib-file"><span class="grow"><b>' + escText(c.repo) + '</b><span class="lib-detail">' +
      escText(c.file) + ' · ' + escText(c.sizeLabel) + ' · ' + why[c.match] + '</span></span>' +
      btn('upd-link', 'Link', { path: it.path, repo: c.repo, file: c.file }) + '</div>').join('') +
      '<div class="hint">After linking, sizes and checksums decide whether your file is one of its versions.</div>';
  } else html += '<div class="lib-actions upd-flush">' + btn('upd-search', 'Search Hugging Face for this file name', { path: it.path }) + '</div>';
  return html + '<div class="upd-link"><input type="text" id="updRepoInput" aria-label="Repository on Hugging Face" placeholder="owner/repository" spellcheck="false" autocomplete="off" value="' + escAttr(upd.repoText) + '" />' +
    btn('upd-link', 'Link', { path: it.path }) + '</div>' +
    '<div class="lib-actions upd-flush">' + btn('upd-never', 'Never check this file', { path: it.path }) + btn('upd-close', 'Cancel') + '</div>';
}

function resultsHtml(): string {
  const all = upd.view.items;
  const group = (title: string, items: ModelUpdateItem[], row: (it: ModelUpdateItem) => string, note = '') => !items.length ? '' :
    '<div class="upd-sub">' + title + ' <span class="lib-meta">' + items.length + '</span></div>' + (note ? '<div class="hint">' + note + '</div>' : '') +
    items.map(it => '<div class="upd-line"><span class="grow" title="' + escAttr(it.path) + '">' + escText(it.name) + '</span>' + row(it) + '</div>').join('');
  const compare = all.filter(it => it.status === 'compare');
  const bytes = compare.reduce((sum, it) => sum + it.compareBytes, 0);
  const kept = all.reduce((sum, it) => sum + it.kept.filter(k => k.seen).length, 0);
  let html = group('Update available', all.filter(isOffered), it => btn('upd-review', 'Review…', { path: it.path }));
  html += group('Same size, checksum needed', compare, it => btn('upd-compare', 'Compare', { path: it.path }),
    'The size matches the current version, but a re-upload can have the same size. Comparing reads ' + size(bytes) + ' once' +
    (compare.length > 1 ? '. <button type="button" class="link-btn" data-act="upd-compare-all">Compare all</button>' : '.'));
  html += group('Links to files elsewhere', all.filter(it => it.status === 'update' && it.linked), () => '',
    'A newer version exists, but these point to files outside the Llama AIO folder, so they are not replaced.');
  html += group('Skipped version', all.filter(it => it.status === 'update' && it.skipped && !it.stage && !it.linked), it => btn('upd-review', 'Review…', { path: it.path }));
  html += group('Source unknown', all.filter(it => it.status === 'unknown-source'), it => btn('upd-find', 'Find…', { path: it.path }));
  html += group('Unknown version', all.filter(it => it.status === 'unknown-version'), it => btn('upd-find', 'Change source…', { path: it.path }),
    'These match no version in their repository. They may have been edited, so no update is offered.');
  html += group('No longer in the repository', all.filter(it => it.status === 'removed'), it => btn('upd-find', 'Change source…', { path: it.path }));
  html += group('Not checked', all.filter(it => it.status === 'unchecked'), it => it.error ? '<span class="lib-meta" title="' + escAttr(it.error) + '">failed</span>' : '');
  html += group('Up to date', all.filter(it => it.status === 'current'), it => '<span class="lib-meta">' + escText(day(it.date)) + '</span>');
  html += group('Never checked', all.filter(it => it.status === 'never'), it => btn('upd-watch', 'Check again', { path: it.path }));
  if (kept) {
    html += '<div class="upd-sub">Old versions on disk</div>' +
      all.map(it => it.kept.filter(k => k.seen).map(k => keptHtml(it, k, true)).join('')).join('');
  }
  return html + '<div class="hint">Checksums are remembered until a file changes.</div>';
}

/** Library: updates, finished downloads, kept versions, and the open panel. */
export function renderUpdateBox() {
  const el = $('libraryUpdates');
  if (!el) return;
  const { items, checking, comparing, lastCheckedAt, error } = upd.view;
  const offered = items.filter(isOffered);
  const open = upd.open ? itemOf(upd.open) : undefined;
  if (upd.open && !open) upd.open = '';
  const parts: string[] = [];
  if (open) parts.push('<div class="upd-box">' + (upd.panel === 'find' ? findHtml(open) : reviewHtml(open)) + '</div>');
  if (comparing) {
    const pct = comparing.total ? Math.min(100, Math.round(comparing.done / comparing.total * 100)) : 0;
    parts.push('<div class="lib-job"><div class="lib-job-top"><span>Comparing ' + escText(comparing.name) + '</span><span class="lib-meta">' + pct + '%</span></div>' +
      '<div class="lib-bar"><span style="width:' + pct + '%"></span></div><div class="lib-job-meta"><span>' + size(comparing.done) + ' / ' + size(comparing.total) + '</span>' +
      btn('upd-stop', 'Stop') + '</div></div>');
  }
  const stages = items.filter(it => it.stage && it.path !== open?.path).map(it => stageHtml(it)).join('');
  if (stages) parts.push('<div class="upd-box">' + stages + '</div>');
  const fresh = items.map(it => it.stage ? '' : it.kept.filter(k => !k.seen).map(k => keptHtml(it, k, false)).join('')).join('');
  if (fresh) parts.push('<div class="upd-box">' + fresh + '</div>');
  if (offered.length && !open) {
    const bytes = offered.reduce((sum, it) => sum + (it.next?.sizeBytes || 0), 0);
    parts.push('<div class="upd-bar"><span><b>' + offered.length + (offered.length === 1 ? ' update' : ' updates') + '</b> · up to ' + size(bytes) + '</span>' +
      btn('upd-all', 'Update all…') + '</div>');
  }
  if (upd.results) {
    parts.push('<div class="upd-box"><div class="upd-top"><span class="upd-name">Model updates</span>' + closeBtn('upd-results', 'Close', {}) + '</div>' +
      (error ? '<div class="hint error-hint">' + escText(error) + '</div>' : '') + resultsHtml() + '</div>');
  }
  const input = document.activeElement && document.activeElement.id === 'updRepoInput';
  el.innerHTML = parts.join('');
  if (input) {
    const again = document.getElementById('updRepoInput') as HTMLInputElement | null;
    again?.focus();
    again?.setSelectionRange(again.value.length, again.value.length);
  }
  const line = $('modelUpdatesChecked');
  if (line) {
    line.textContent = checking ? 'Checking' + (checking.total ? ' ' + checking.done + ' of ' + checking.total : '') + '…'
      : lastCheckedAt ? 'Last checked ' + ago(lastCheckedAt) : 'Not checked yet';
    $('modelUpdatesCheckBtn').disabled = !!checking;
    const show = $('modelUpdatesResultsBtn');
    show.classList.toggle('hidden', !lastCheckedAt && !error);
    show.textContent = upd.results ? 'Hide results' : 'Results';
  }
}

function ago(at: number): string {
  const min = Math.max(0, Math.round((Date.now() - at) / 60000));
  if (min < 2) return 'just now';
  if (min < 60) return min + ' min ago';
  if (min < 48 * 60) return Math.round(min / 60) + ' h ago';
  return Math.round(min / 1440) + ' days ago';
}

export function renderUpdates() {
  renderUpdateNotice();
  renderUpdateBox();
}

export function applyUpdateMessage(msg: Extract<ToWebviewMessage, { type: "modelUpdates" | "modelUpdateDetails" | "modelUpdateSources" }>) {
  if (msg.type === 'modelUpdates') {
    const before = updateSignature();
    upd.view = msg.view;
    for (const path of Object.keys(upd.later)) if (itemOf(path)?.stage?.state !== 'ready') delete upd.later[path];
    // The review ends once its update is under way or no longer offered.
    const open = itemOf(upd.open);
    if (open && upd.panel === 'review' && (open.stage?.state === 'downloading' || open.status === 'current')) upd.open = '';
    if (open && upd.panel === 'find' && open.repo && !['unknown-source', 'unknown-version', 'removed', 'unchecked'].includes(open.status)) upd.open = '';
    if (updateSignature() !== before && lib.hfMode === 'local') renderLibraryList();
    refreshLibrarySum();
  } else if (msg.path !== upd.open) {
    return;
  } else if (msg.type === 'modelUpdateDetails') {
    upd.details = msg;
  } else {
    upd.sources = msg;
    upd.finding = false;
  }
  renderUpdates();
}

/** What the library rows show, so progress messages do not redraw the list under the pointer. */
function updateSignature(): string {
  return upd.view.items.map(it => it.path + '|' + it.status + '|' + it.skipped + '|' + (it.stage?.state || '')).join('\n');
}

function openPanel(filePath: string, panel: 'review' | 'find', ask = true) {
  upd.open = filePath;
  upd.panel = panel;
  upd.keepOld = true;
  upd.repoText = '';
  upd.sources = null;
  upd.finding = false;
  if (panel === 'review' && ask) send({ action: 'review', path: filePath });
  for (const id of ['modelFold', 'libraryFold']) if ($(id)) $(id).open = true;
  renderUpdates();
  $('libraryUpdates')?.scrollIntoView?.({ block: 'nearest' });
}

/** Clicks on any `data-act="upd-…"` button. Returns false for other buttons. */
export function onUpdateClick(button: Element): boolean {
  const act = button.getAttribute('data-act') || '';
  if (!act.startsWith('upd-')) return false;
  const path = button.getAttribute('data-path') || '';
  const id = button.getAttribute('data-id') || '';
  if (act === 'upd-review') openPanel(path, itemOf(path)?.status === 'unknown-source' ? 'find' : 'review');
  else if (act === 'upd-find') openPanel(path, 'find');
  else if (act === 'upd-close') upd.open = '';
  else if (act === 'upd-results') upd.results = !upd.results;
  else if (act === 'upd-open') vscode.postMessage({ type: 'openExternal', url: button.getAttribute('data-url') || '' });
  else if (act === 'upd-reload') $('modelReloadBtn').click();
  else if (act === 'upd-later') upd.later[path] = true;
  else if (act === 'upd-search') {
    upd.finding = true;
    send({ action: 'find', path });
  }
  else if (act === 'upd-link') {
    const file = button.getAttribute('data-file');
    const repo = button.getAttribute('data-repo') || upd.repoText;
    if (repo.trim()) send({ action: 'link', path, repo, ...(file ? { file } : {}) });
  }
  else if (act === 'upd-update') send({ action: 'update', path, keepOld: upd.keepOld });
  else if (act === 'upd-continue') send({ action: 'update', path, keepOld: button.getAttribute('data-keep') === '1' });
  else if (act === 'upd-all') send({ action: 'updateAll' });
  else if (act === 'upd-compare') send({ action: 'compare', paths: [path] });
  else if (act === 'upd-compare-all') send({ action: 'compare', paths: upd.view.items.filter(it => it.status === 'compare').map(it => it.path) });
  else if (act === 'upd-stop') send({ action: 'stopCompare', path });
  else if (act === 'upd-hide') send({ action: 'hide', path });
  else if (act === 'upd-skip' || act === 'upd-never') {
    upd.open = '';
    send({ action: act === 'upd-skip' ? 'skip' : 'never', path });
  }
  else if (act === 'upd-unskip') send({ action: 'unskip', path });
  else if (act === 'upd-watch') send({ action: 'watch', path });
  else if (act === 'upd-discard') send({ action: 'discard', path });
  else if (act === 'upd-swap') send({ action: 'swap', path });
  else if (act === 'upd-recheck') {
    openPanel(path, 'review', false);
    send({ action: 'recheck', path });
  }
  else if (act === 'upd-seen') send({ action: 'seen', path });
  else if (act === 'upd-restore') send({ action: 'restore', path, id });
  else if (act === 'upd-delete-kept') send({ action: 'deleteKept', path, id });
  renderUpdates();
  return true;
}

export function onUpdateInput(input: HTMLInputElement) {
  if (input.id === 'updRepoInput') upd.repoText = input.value;
  const keep = input.getAttribute('data-upd-keep');
  if (keep === null) return;
  if (keep) send({ action: 'keepOld', path: keep, keepOld: input.checked });
  else upd.keepOld = input.checked;
}

export function checkForUpdates() {
  upd.results = true;
  send({ action: 'check' });
}
