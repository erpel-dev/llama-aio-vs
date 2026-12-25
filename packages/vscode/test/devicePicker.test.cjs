const assert = require('node:assert/strict');
const { describe, it } = require('node:test');
const path = require('node:path');
const vm = require('node:vm');
const { buildSync } = require('esbuild');

const source = buildSync({ entryPoints: [path.join(__dirname, '../src/webview/devicePicker.ts')], bundle: true,
  platform: 'node', format: 'cjs', write: false }).outputFiles[0].text;
const context = vm.createContext({ module: { exports: {} } });
vm.runInContext(source, context);
const picker = context.module.exports;

const GiB = 1024 ** 3;
const gpu = (index, shortName) => ({ index, shortName, name: 'AMD Radeon ' + shortName, totalBytes: 16 * GiB, usedBytes: 0, llamaDeviceId: 'Vulkan' + index });
const one = [gpu(0, 'RX 9070')];
const two = [gpu(0, 'RX 9070'), gpu(1, 'RX 9060 XT')];
const three = [...two, gpu(2, 'RX 9070 XT')];
/** "Auto* 9070~ RAM": * is chosen, ~ is a card Auto uses. */
const show = (buttons) => Array.from(buttons, (b) => b.label + ({ on: '*', auto: '~' }[b.state] || '')).join(' | ');
const place = (gpus, value, more = {}) =>
  show(picker.placementButtons({ gpus, value, supported: true, autoTargets: [0], autoTitle: 'Auto', ...more }));

describe('placement buttons', () => {
  it('shows the choice, and which cards Auto uses', () => {
    assert.equal(place(two, 'auto'), 'Auto* | 9070~ | 9060 XT | RAM');
    assert.equal(place(two, 'auto', { autoTargets: [0, 1] }), 'Auto* | 9070~ | 9060 XT~ | RAM');
    assert.equal(place(two, 'Vulkan1'), 'Auto | 9070 | 9060 XT* | RAM');
    assert.equal(place(two, 'ram'), 'Auto | 9070 | 9060 XT | RAM*');
    assert.equal(place(two, ''), 'Auto | 9070 | 9060 XT | RAM', 'nothing is marked while drafting is off');
  });

  it('keeps GPU | RAM when there is no card to choose', () => {
    assert.equal(place(one, 'auto'), 'GPU* | RAM');
    assert.equal(place(one, 'Vulkan0'), 'GPU* | RAM');
    assert.equal(place([], 'auto'), 'GPU* | RAM');
    assert.equal(place(two, 'auto', { supported: false }), 'GPU* | RAM');
    assert.equal(place(two.map((g) => ({ ...g, llamaDeviceId: undefined })), 'ram'), 'GPU | RAM*');
  });

  it('folds three or more cards into a menu that names the card in use', () => {
    assert.equal(place(three, 'auto'), 'Auto* | 9070 ▾~ | RAM');
    assert.equal(place(three, 'auto', { autoTargets: [0, 1, 2] }), 'Auto* | Split ▾~ | RAM');
    assert.equal(place(three, 'Vulkan2'), 'Auto | 9070 XT ▾* | RAM');
    assert.equal(place(three, 'ram'), 'Auto | GPU ▾ | RAM*');
  });

  it('keeps a saved device that is no longer there visible', () => {
    assert.equal(place(two, 'Vulkan5'), 'Auto | 9070 | 9060 XT | Vulkan5* | RAM');
    assert.equal(place(one, 'Vulkan5'), 'GPU | Vulkan5* | RAM');
  });

  it('numbers identical cards and keeps other names short', () => {
    assert.deepEqual(Array.from(picker.cardLabels([gpu(0, 'RTX 4090'), gpu(1, 'RTX 4090')])), ['GPU 0', 'GPU 1']);
    assert.deepEqual(Array.from(picker.cardLabels([gpu(0, 'RTX 4090'), gpu(1, 'Arc B580'), gpu(2, 'Tesla P40')])), ['4090', 'B580', 'Tesla P40']);
  });
});

describe('drafting', () => {
  it('puts Off first and offers On when there is nothing to place', () => {
    assert.equal(show(picker.draftingButtons(false, undefined)), 'Off* | On');
    assert.equal(show(picker.draftingButtons(true, undefined)), 'Off | On*');
    const cards = picker.placementButtons({ gpus: one, value: 'ram', supported: true, autoTargets: [0], autoTitle: '' });
    assert.equal(show(picker.draftingButtons(true, cards)), 'Off | GPU | RAM*');
  });

  it('follows the main model on Auto', () => {
    const targets = (...args) => Array.from(picker.draftAutoTargets(two, ...args));
    assert.deepEqual(targets('none', 1, ''), [1]);
    assert.deepEqual(targets('layer', 0, '1,1'), [0, 1]);
    assert.deepEqual(targets('layer', 0, '0,1'), [1]);
  });

  it('round-trips a placement through the settings', () => {
    for (const to of ['auto', 'Vulkan1', 'ram']) {
      const s = picker.draftPlacementSettings(to, 0, 'Vulkan0', true);
      assert.equal(picker.draftPlacement(s.gpuLayers, s.device, true), to);
    }
    assert.equal(picker.draftPlacementSettings('Vulkan1', 12, '', true).gpuLayers, 12, 'a partial offload is kept');
    // Without --spec-draft-device, GPU layers decide and the saved device stays for a newer build.
    assert.deepEqual({ ...picker.draftPlacementSettings('ram', 99, 'Vulkan1', false) }, { gpuLayers: 0, device: 'Vulkan1' });
    assert.equal(picker.draftPlacement(99, 'none', false), 'auto');
    assert.equal(picker.projectorPlacement(true, 'Vulkan1', false), 'auto');
    assert.equal(picker.projectorPlacement(false, 'Vulkan1', true), 'ram');
  });

  it('turns the last method back on only if this model can still run it', () => {
    const resume = picker.resumeDraftMode;
    assert.equal(resume('ngram-dflash', { mtp: true, dflash: true }), 'ngram-dflash');
    assert.equal(resume('dflash', { mtp: true, dflash: false }), 'mtp');
    assert.equal(resume('ngram', { mtp: false, dflash: false }), 'ngram');
    assert.equal(resume('mtp', { mtp: false, dflash: false }), '');
    assert.equal(resume('', { mtp: true, dflash: true }), 'dflash');
  });
});
