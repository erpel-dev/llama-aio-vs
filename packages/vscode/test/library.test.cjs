const assert = require('node:assert/strict');
const { it } = require('node:test');
const path = require('node:path');
const vm = require('node:vm');
const { buildSync } = require('esbuild');

// Run the actual library controller/rendering module with a minimal DOM sink.
// Browser layout and accessibility are checked separately in Chromium.
const source = buildSync({ entryPoints: [path.join(__dirname, '../src/webview/library.ts')], bundle: true,
  platform: 'node', format: 'cjs', write: false }).outputFiles[0].text;
function setup() {
  const elements = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id, { value: '', innerHTML: '', textContent: '', open: true,
      classList: { add() {}, remove() {} } });
    return elements.get(id);
  };
  const messages = [];
  const context = vm.createContext({ module: { exports: {} },
    acquireVsCodeApi: () => ({ postMessage: m => messages.push(m) }),
    document: { getElementById: element, querySelector: () => null } });
  vm.runInContext(source, context);
  const api = context.module.exports;
  const click = (act, attrs = {}) => {
    const button = { getAttribute: key => key === 'data-act' ? act : attrs[key] ?? '', closest: () => null };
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
