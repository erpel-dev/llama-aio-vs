const assert = require('node:assert/strict');
const { it } = require('node:test');
const path = require('node:path');
const vm = require('node:vm');
const { buildSync } = require('esbuild');

// Run the actual library controller/rendering module with a minimal DOM sink.
// Browser layout and accessibility are checked separately in Chromium.
const source = buildSync({ stdin: { contents: "export * from './library'; export * from './updates';", resolveDir: path.join(__dirname, '../src/webview'), loader: 'ts' }, bundle: true,
  platform: 'node', format: 'cjs', write: false }).outputFiles[0].text;
function setup() {
  const elements = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id, { value: '', innerHTML: '', textContent: '', open: true,
      classList: { add() {}, remove() {}, toggle() {} } });
    return elements.get(id);
  };
  const messages = [];
  const context = vm.createContext({ module: { exports: {} },
    acquireVsCodeApi: () => ({ postMessage: m => messages.push(m) }),
    document: { getElementById: element, querySelector: () => null, querySelectorAll: () => [], activeElement: null } });
  vm.runInContext(source, context);
  const api = context.module.exports;
  const click = (act, attrs = {}) => {
    const button = { getAttribute: key => key === 'data-act' ? act : attrs[key] ?? null, closest: () => null };
    api.onLibraryClick({ target: { closest: selector => selector === '[data-act]' ? button : null } });
  };
  return { ...api, element, messages, click };
}

it('does not mark an audio-only LFM3 projector as vision', () => {
  const t = setup();
  assert.equal(t.groupHasVision({ companions: [{ role: 'mmproj', path: '/m/mmproj-LFM3-Audio-2B-Q8_0.gguf' }] }), false);
  assert.equal(t.groupHasVision({ title: 'LFM3 Audio 2B', companions: [{ role: 'mmproj', path: '/m/mmproj-Q8_0.gguf' }] }), false);
  assert.equal(t.groupHasVision({ companions: [{ role: 'mmproj', path: '/m/mmproj-LFM3-VL-2B-Q8_0.gguf' }] }), true);
  assert.equal(t.groupHasVision({ companions: [{ role: 'mmproj', path: '/m/mmproj-LFM3-Omni-2B-Q8_0.gguf' }] }), true);
});

it('ignores late repo files and errors after returning to a local filter', () => {
  const t = setup();
  t.resetLibraryNavigation('files');
  t.lib.hfFiles = { modelId: 'Qwen/repo' };
  const requestId = t.lib.hfRequest;
  t.element('libraryFilter').value = 'smollm2';
  t.resetLibraryNavigation();
  const original = t.element('libraryList').innerHTML = 'current local result';
  assert.equal(t.applyLibraryHfMessage({ type: 'libraryHfFiles', requestId, modelId: 'Qwen/repo', files: [] }), false);
  assert.equal(t.applyLibraryHfMessage({ type: 'libraryHfError', requestId, query: '', message: 'late failure' }), false);
  assert.equal(t.element('libraryList').innerHTML, original);
  assert.equal(t.lib.hfMode, 'local');
});

it('accepts current repo files but rejects another repo and a repeated-query generation', () => {
  const t = setup();
  t.resetLibraryNavigation('files'); t.lib.hfFiles = { modelId: 'current/repo' };
  assert.equal(t.applyLibraryHfMessage({ type: 'libraryHfFiles', requestId: t.lib.hfRequest, modelId: 'old/repo', files: [] }), false);
  assert.equal(t.applyLibraryHfMessage({ type: 'libraryHfFiles', requestId: t.lib.hfRequest, modelId: 'current/repo', files: [{ label: 'right.gguf', path: 'right.gguf' }] }), true);
  assert.match(t.element('libraryList').innerHTML, /right.gguf/);
  t.element('libraryFilter').value = 'same query';
  t.startLibrarySearch(); const previous = t.lib.hfRequest;
  t.startLibrarySearch();
  assert.equal(t.applyLibraryHfMessage({ type: 'libraryHfResults', requestId: previous, query: 'same query', repos: [] }), false);
});

it('pages a 600-model library without losing access to its last model', () => {
  const t = setup();
  t.lib.payload.groups = Array.from({ length: 600 }, (_, i) => ({ title: `Model ${i}`, detail: '', source: 'Llama AIO',
    quants: [{ path: `/models/${i}.gguf`, label: `Model ${i}`, sizeBytes: 1 }], companions: [] }));
  t.renderLibraryList();
  const rendered = () => t.element('libraryList').innerHTML;
  assert.equal((rendered().match(/class="lib-quant/g) || []).length, 50);
  assert.match(rendered(), /1–50 of 600/);
  for (let i = 0; i < 11; i++) t.click('lib-next');
  assert.match(rendered(), /551–600 of 600/);
  assert.match(rendered(), /data-path="\/models\/599.gguf"/);
  t.element('libraryFilter').value = 'Model 599';
  t.resetLibraryNavigation(); t.renderLibraryList();
  assert.equal((rendered().match(/class="lib-quant/g) || []).length, 1);
  assert.match(rendered(), /data-path="\/models\/599.gguf"/);
});

it('finds a model by filename even when GGUF metadata supplies its display name', () => {
  const t = setup();
  t.lib.payload.groups = [{ title: 'LFM2.5', detail: '', source: 'Local',
    quants: [{ path: 'C:\\models\\audit-0599-LFM2.5-Q8_0.gguf', label: 'Q8_0', sizeBytes: 1 }], companions: [] }];
  t.element('libraryFilter').value = 'AUDIT-0599';
  t.renderLibraryList();
  assert.match(t.element('libraryList').innerHTML, /class="lib-quant/);
  t.element('libraryFilter').value = 'nonexistent';
  t.renderLibraryList();
  assert.match(t.element('libraryList').innerHTML, /No local model matches/);
});

it('keeps unknown files out of the likely-fit count and filter', () => {
  const t = setup();
  t.resetLibraryNavigation('files');
  t.lib.hfFiles = { modelId: 'org/repo' };
  t.applyLibraryHfMessage({
    type: 'libraryHfFiles', requestId: t.lib.hfRequest, modelId: 'org/repo',
    capacityLabel: '16 GiB free VRAM now',
    files: [
      { label: 'small.gguf', path: 'small.gguf', fit: 'fits' },
      { label: 'tight.gguf', path: 'tight.gguf', fit: 'tight' },
      { label: 'large.gguf', path: 'large.gguf', fit: 'wont-fit' },
      { label: 'unknown.gguf', path: 'unknown.gguf' },
    ],
  });
  const html = () => t.element('libraryList').innerHTML;
  assert.equal(t.element('libraryFilters').hidden, true);
  assert.equal(t.element('librarySort').hidden, true);
  assert.equal(t.element('librarySum').textContent, 'Hugging Face');
  assert.match(html(), /Likely fits<span class="n">2/);
  assert.match(html(), /Fit unknown<span class="n">1/);
  t.click('hf-fit-filter', { 'data-fit': 'likely' });
  assert.match(html(), /small\.gguf/);
  assert.match(html(), /tight\.gguf/);
  assert.doesNotMatch(html(), /unknown\.gguf|large\.gguf/);
  t.click('hf-fit-filter', { 'data-fit': 'unknown' });
  assert.match(html(), /unknown\.gguf/);
  assert.doesNotMatch(html(), /small\.gguf|tight\.gguf|large\.gguf/);
  t.click('hf-fit-filter', { 'data-fit': 'all' });
  assert.equal((html().match(/class="lib-file"/g) || []).length, 4);
  t.resetLibraryNavigation('local');
  t.renderLibraryList();
  assert.equal(t.element('libraryFilters').hidden, false);
  assert.equal(t.element('librarySort').hidden, false);
});

it('offers a sized DFlash download alongside its model or separately', () => {
  const { JSDOM } = require('jsdom');
  const modelId = 'org/repo';
  const file = 'Test-27B-Q4_K.gguf';
  const draft = { path: 'DFlash/dflash-Test-27B-Q4_K.gguf', size: 1024 ** 3 };
  for (const action of ['Download', 'Model + draft', 'Draft only']) {
    const t = setup();
    t.resetLibraryNavigation('files');
    t.lib.hfFiles = { modelId };
    t.applyLibraryHfMessage({ type: 'libraryHfFiles', requestId: t.lib.hfRequest, modelId, files: [
      { path: file, label: file, drafts: [draft] }, { path: 'other.gguf', label: 'other.gguf' },
    ] });
    const doc = new JSDOM(t.element('libraryList').innerHTML).window.document;
    assert.equal(doc.querySelectorAll('.lib-dflash').length, 1);
    assert.match(doc.querySelector('.lib-dflash summary').textContent, /1.0 GiB/);
    const button = [...doc.querySelectorAll('button')].find(b => b.textContent === action);
    t.onLibraryClick({ target: button });
    assert.deepEqual(JSON.parse(JSON.stringify(t.messages.at(-1))), {
      type: 'downloadLibraryHf', modelId, filePath: action === 'Draft only' ? draft.path : file,
      ...(action === 'Model + draft' ? { includeDraft: draft } : {}),
    });
  }
});

it('offers only download actions that do something in each state', () => {
  const t = setup();
  const actions = state => {
    t.lib.downloads = [{ id: 'dl-1', label: 'a.gguf', state, received: 1, total: 2, pageUrl: 'https://example.invalid' }];
    t.renderLibraryJobs();
    return [...t.element('libraryJobs').innerHTML.matchAll(/data-act="([^"]+)"/g)].map(m => m[1]);
  };
  assert.deepEqual(actions('running'), ['dl-pause', 'dl-cancel']);
  assert.deepEqual(actions('verifying'), ['dl-cancel']);
  assert.deepEqual(actions('paused'), ['dl-resume', 'dl-cancel']);
  assert.deepEqual(actions('error'), ['dl-retry', 'dl-cancel']);
  assert.deepEqual(actions('gated'), ['dl-page', 'dl-token', 'dl-retry', 'dl-cancel']);
  t.click('dl-retry', { 'data-job': 'dl-1' });
  assert.deepEqual({ ...t.messages.at(-1) }, { type: 'retryDownload', id: 'dl-1' });
});

const updateItem = (over = {}) => ({ path: '/models/a.gguf', name: 'a.gguf', status: 'update', skipped: false, noticeHidden: false,
  selected: true, loaded: true, owned: true, linked: false, source: 'Llama AIO', repo: 'acme/A', repoUrl: 'https://huggingface.co/acme/A',
  sizeBytes: 1000, sizeLabel: '1.0 GB', date: '2025-04-29T12:00:00.000Z', checksum: 'aaaaaaaaaa', compareBytes: 0, kept: [],
  next: { id: 'n1', date: '2025-06-23T12:00:00.000Z', sizeBytes: 2 * 1024 ** 3, sizeLabel: '2.0 GB', checksum: 'bbbbbbbbbb' }, ...over });
function withUpdates(...items) {
  const t = setup();
  const show = (list, view = {}) => t.applyUpdateMessage({ type: 'modelUpdates', view: { items: list, ...view } });
  t.lib.payload.groups = [{ title: 'A', detail: '', source: 'Llama AIO', companions: [], quants: items.map(it => ({ path: it.path, label: it.name, sizeBytes: 1 })) }];
  show(items);
  return { ...t, show, list: () => t.element('libraryList').innerHTML, box: () => t.element('libraryUpdates').innerHTML, notice: () => t.element('modelUpdateNotice').innerHTML };
}

it('shows an update on the Model card, in the filters, on its row and in the summary', () => {
  const t = withUpdates(updateItem(), updateItem({ path: '/models/b.gguf', name: 'b.gguf', status: 'current', selected: false }));
  assert.match(t.notice(), /Newer version on Hugging Face/);
  assert.match(t.list(), /upd-tag on"[^>]*data-path="\/models\/a.gguf"/);
  assert.equal((t.list().match(/upd-tag/g) || []).length, 1);
  assert.match(t.element('libraryFilters').innerHTML, /Updates<span class="n">1/);
  assert.match(t.box(), /1 update<\/b> · up to 2.0 GB/);
  t.element('libraryFold').open = false;
  t.lib.countLabel = '2 GGUF';
  t.refreshLibrarySum();
  assert.match(t.element('librarySum').textContent, /2 GGUF · 1 update$/);
  for (const over of [{ noticeHidden: true }, { skipped: true }]) {
    t.show([updateItem(over)]);
    assert.equal(t.notice(), '');
  }
  assert.doesNotMatch(t.box(), /upd-bar/, 'a skipped version is no update');
  assert.doesNotMatch(t.list(), /upd-tag/);
});

it('reviews one update and sends exactly what was chosen', () => {
  const t = withUpdates(updateItem());
  t.click('upd-review', { 'data-path': '/models/a.gguf' });
  assert.deepEqual({ ...t.messages.at(-1) }, { type: 'modelUpdate', action: 'review', path: '/models/a.gguf' });
  assert.match(t.box(), /Comparing the file headers/);
  assert.match(t.box(), /aaaaaaaaaa…[\s\S]*bbbbbbbbbb…/);
  // Details of another version or file are not shown for this one.
  t.applyUpdateMessage({ type: 'modelUpdateDetails', path: '/models/a.gguf', id: 'older', freeLabel: '9 GB' });
  assert.match(t.box(), /Comparing the file headers/);
  t.applyUpdateMessage({ type: 'modelUpdateDetails', path: '/models/a.gguf', id: 'n1', freeLabel: '9 GB',
    header: { chatTemplate: 'changed', tokenizer: 'same', tensors: 'same', other: ['general.<b>'] } });
  assert.match(t.box(), /Chat template: changed/);
  assert.match(t.box(), /9 GB free/);
  assert.match(t.box(), /The weights are not compared/);
  assert.doesNotMatch(t.box(), /general\.<b>/);
  t.onUpdateInput({ id: '', checked: false, getAttribute: () => '' });
  t.click('upd-update', { 'data-path': '/models/a.gguf' });
  assert.deepEqual({ ...t.messages.at(-1) }, { type: 'modelUpdate', action: 'update', path: '/models/a.gguf', keepOld: false });
  t.show([updateItem({ stage: { state: 'downloading', keepOld: false, restore: false } })]);
  assert.doesNotMatch(t.box(), /upd-table/, 'the review closes once the download runs');
});

it('says that another app keeps its file, and never offers to replace it', () => {
  const t = withUpdates(updateItem({ owned: false, source: 'LM Studio' }));
  t.click('upd-review', { 'data-path': '/models/a.gguf' });
  assert.match(t.box(), /LM Studio manages this file, so it is left alone/);
  assert.match(t.box(), /Download new version/);
  assert.doesNotMatch(t.box(), /Keep the old version|replaces yours/);
});

it('offers a reload only while the server uses the old file', () => {
  const stage = { state: 'ready', keepOld: true, restore: false };
  const t = withUpdates(updateItem({ stage }));
  assert.match(t.notice(), /upd-reload/);
  t.click('upd-later', { 'data-path': '/models/a.gguf' });
  assert.equal(t.notice(), '');
  assert.match(t.box(), /upd-discard/);
  t.show([updateItem({ stage, loaded: false })]);
  assert.doesNotMatch(t.box(), /upd-reload/);
  assert.match(t.box(), /Replace now/);
});

it('asks for a new review when the model file changed, and does not offer linked files', () => {
  const stage = { state: 'ready', keepOld: true, restore: false, changed: true };
  const t = withUpdates(updateItem({ stage, status: 'unchecked', loaded: false }));
  assert.match(t.box(), /Your model file changed/);
  assert.doesNotMatch(t.box(), /upd-swap|upd-reload/);
  t.click('upd-recheck', { 'data-path': '/models/a.gguf' });
  assert.deepEqual({ ...t.messages.at(-1) }, { type: 'modelUpdate', action: 'recheck', path: '/models/a.gguf' });
  t.show([updateItem({ stage, loaded: false })]);
  assert.match(t.box(), /upd-update/);
  t.click('upd-close');
  t.show([updateItem({ owned: false, linked: true })]);
  assert.equal(t.notice(), '');
  assert.doesNotMatch(t.box(), /upd-all/);
});

it('groups the results of a check, and links an unknown file', () => {
  const t = withUpdates(updateItem({ status: 'compare', compareBytes: 3 * 1024 ** 3 }),
    updateItem({ path: '/models/b.gguf', name: 'b.gguf', status: 'unknown-source', next: undefined, repo: undefined, selected: false }),
    updateItem({ path: '/models/c.gguf', name: 'c.gguf', status: 'unknown-version', selected: false }));
  t.click('upd-results');
  assert.match(t.box(), /Same size, checksum needed[\s\S]*reads 3.0 GB once[\s\S]*Source unknown[\s\S]*Unknown version/);
  t.click('upd-find', { 'data-path': '/models/b.gguf' });
  t.onUpdateInput({ id: 'updRepoInput', value: 'acme/B', getAttribute: () => null });
  t.show([updateItem({ path: '/models/b.gguf', name: 'b.gguf', status: 'unknown-source', next: undefined, repo: undefined })]);
  assert.match(t.box(), /value="acme\/B"/, 'a refresh keeps what was typed');
  t.click('upd-link', { 'data-path': '/models/b.gguf' });
  assert.deepEqual({ ...t.messages.at(-1) }, { type: 'modelUpdate', action: 'link', path: '/models/b.gguf', repo: 'acme/B' });
});

const hit = (id, over = {}) => ({ id, url: 'https://huggingface.co/' + id, downloads: 57000, likes: 5, updated: '2020-12-30T12:00:00.000Z',
  badge: 'apache-2.0', needsConfirm: false, summary: '', licenseUrl: '', ...over });
function search(repos, over = {}) {
  const { JSDOM } = require('jsdom');
  const t = setup();
  t.element('libraryFilter').value = 'glimmer';
  t.startLibrarySearch();
  const reply = (page, extra = {}) => t.applyLibraryHfMessage({ type: 'libraryHfResults', requestId: t.lib.hfRequest, query: 'glimmer',
    offset: 0, more: false, pageUrl: 'https://huggingface.co/models?search=glimmer', repos: page, ...extra });
  reply(repos, over);
  const doc = () => new JSDOM(t.element('libraryList').innerHTML).window.document;
  const press = selector => t.onLibraryClick({ target: doc().querySelector(selector) });
  return { ...t, reply, doc, press, last: () => JSON.parse(JSON.stringify(t.messages.at(-1))) };
}

it('opens a result, the whole search and a repository on Hugging Face', () => {
  const t = search([hit('acme/Glimmer-GGUF')]);
  const sent = t.messages.length;
  t.press('.lib-hit-open');
  assert.deepEqual(t.last(), { type: 'openExternal', url: 'https://huggingface.co/acme/Glimmer-GGUF' });
  assert.equal(t.lib.hfMode, 'search', 'the icon does not open the file list');
  t.press('.lib-nav .lib-ext');
  assert.deepEqual(t.last(), { type: 'openExternal', url: 'https://huggingface.co/models?search=glimmer' });
  assert.equal(t.messages.length, sent + 2);
  t.press('.lib-hit-main');
  assert.equal(t.last().type, 'listLibraryHfFiles');
  assert.match(t.doc().querySelector('.lib-repo').textContent, /Glimmer-GGUF.*acme.*57k\sdownloads.*♥\s5.*2020.*apache-2\.0/);
  t.press('.lib-repo .lib-ext');
  assert.deepEqual(t.last(), { type: 'openExternal', url: 'https://huggingface.co/acme/Glimmer-GGUF' });
  t.press('[data-act="hf-back"]');
  assert.equal(t.doc().querySelectorAll('.lib-hit').length, 1);
});

it('names a license in the results only when it needs a decision, and tags drafts by name', () => {
  const t = search([hit('acme/Glimmer-GGUF'), hit('acme/Glimmer-DFlash2-GGUF', { needsConfirm: true, badge: 'llama3.1' }), hit('dflash/Glimmer-GGUF')]);
  const rows = [...t.doc().querySelectorAll('.lib-hit')].map(row => row.textContent);
  assert.doesNotMatch(rows[0], /apache/);
  assert.match(rows[1], /^Glimmer-DFlash2-GGUFdraft acme.*llama3\.1/);
  assert.doesNotMatch(rows[2], /draft/);
});

it('loads further results after the shown ones, without repeats', () => {
  const t = search([hit('a/1'), hit('a/2')], { more: true });
  t.lib.hfSort = 'likes';
  t.press('[data-act="hf-more"]');
  assert.deepEqual(t.last(), { type: 'searchLibraryHf', query: 'glimmer', requestId: t.lib.hfRequest, sort: 'likes', offset: 2 });
  assert.equal(t.doc().querySelector('[data-act="hf-more"]').getAttribute('aria-disabled'), 'true');
  const sent = t.messages.length;
  t.press('[data-act="hf-more"]');
  assert.equal(t.messages.length, sent, 'one page at a time');
  t.applyLibraryHfMessage({ type: 'libraryHfError', requestId: t.lib.hfRequest, query: 'glimmer', message: 'HF HTTP 500' });
  assert.equal(t.doc().querySelectorAll('.lib-hit').length, 2, 'a failed page keeps the results');
  assert.ok(t.doc().querySelector('.lib-list ~ .error-hint'));
  t.press('[data-act="hf-more"]');
  t.reply([hit('a/2'), hit('a/3')], { offset: 2, more: true });
  assert.deepEqual(t.lib.hfRepos.map(r => r.id).join(), 'a/1,a/2,a/3');
  t.press('[data-act="hf-more"]');
  assert.equal(t.last().offset, 4, 'a repeat still counts towards the position');
  t.reply([], { offset: 4 });
  assert.equal(t.doc().querySelector('[data-act="hf-more"]'), null);
});

it('marks what is in the library, and offers no second download of it', () => {
  const t = search([hit('acme/Glimmer-GGUF'), hit('acme/Other-GGUF')]);
  t.lib.payload.hubFiles = [['Glimmer-Q4.gguf', 'Q4'], ['mmproj.gguf', 'mmproj'], ['d.gguf', 'Q8']]
    .map(([file, label]) => ({ repo: 'Acme/Glimmer-GGUF', file, path: '/m/' + file, label }));
  t.lib.drafts = { '/m/d.gguf': true };
  t.renderLibraryList();
  assert.deepEqual([...t.doc().querySelectorAll('.lib-hit')].map(row => row.querySelector('.lib-own')?.textContent),
    ['✓ In library · Q4, mmproj, draft', undefined]);
  t.press('.lib-hit-main');
  t.applyLibraryHfMessage({ type: 'libraryHfFiles', requestId: t.lib.hfRequest, modelId: 'acme/Glimmer-GGUF', files: [
    { path: 'Glimmer-Q4.gguf', label: 'Glimmer-Q4.gguf', drafts: [{ path: 'd.gguf', size: 1 }, { path: 'e.gguf', size: 2 }] },
    { path: 'Glimmer-Q8.gguf', label: 'Glimmer-Q8.gguf' }] });
  const files = [...t.doc().querySelectorAll('.lib-file')];
  assert.match(files[0].textContent, /✓ In library$/);
  assert.match(files[1].textContent, /Download$/);
  assert.deepEqual([...t.doc().querySelectorAll('.lib-dflash .lib-actions')].map(el => el.textContent), ['✓ In library', 'Draft only']);
});

it('links a local model to its repository only when that is known', () => {
  const { JSDOM } = require('jsdom');
  const t = setup();
  const url = 'https://huggingface.co/acme/A-GGUF';
  t.lib.payload.groups = [{ title: 'A', detail: '', source: 'Llama AIO', companions: [], quants: [
    { path: '/m/a.gguf', label: 'Q4', hubUrl: url }, { path: '/m/b.gguf', label: 'Q8' }] }];
  const link = path => {
    t.lib.menuPath = path;
    t.renderLibraryList();
    return new JSDOM(t.element('libraryList').innerHTML).window.document.querySelector('.lib-menu [data-act="hf-open"]');
  };
  assert.equal(link('/m/b.gguf'), null);
  t.onLibraryClick({ target: link('/m/a.gguf') });
  assert.deepEqual({ ...t.messages.at(-1) }, { type: 'openExternal', url });
  assert.equal(t.lib.menuPath, '');
});

it('drops a pending page when a result asks to confirm its license', () => {
  const t = search([hit('acme/Llama-GGUF', { needsConfirm: true, badge: 'llama3.1', summary: 'Terms apply.' })], { more: true });
  t.press('[data-act="hf-more"]');
  const requestId = t.lib.hfRequest;
  t.press('.lib-hit-main');
  assert.equal(t.applyLibraryHfMessage({ type: 'libraryHfError', requestId, query: 'glimmer', message: 'HF HTTP 500' }), false);
  assert.match(t.element('libraryList').innerHTML, /Terms apply/);
  assert.doesNotMatch(t.element('libraryList').innerHTML, /error-hint/);
});
