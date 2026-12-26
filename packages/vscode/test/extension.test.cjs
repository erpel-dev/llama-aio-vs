// Runs the compiled activate() with a stub `vscode` module and a temporary home.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const Module = require("node:module");
const { after, it } = require("node:test");

const home = fs.mkdtempSync(path.join(os.tmpdir(), "llama-aio-activate-"));
process.env.HOME = process.env.USERPROFILE = home;

const commands = new Map();
const messages = [];
/** Answers for notifications, by text; an unanswered one stays open. */
let answer = () => undefined;
const notify = kind => (message, ...rest) => {
  messages.push({ kind, message, actions: rest.filter(a => typeof a === "string") });
  return Promise.resolve(answer(message));
};
const disposable = () => ({ dispose() {} });
const opened = [];
class EventEmitter { event = disposable; fire() {} dispose() {} }
const vscode = {
  window: {
    showInformationMessage: notify("info"), showWarningMessage: notify("warning"), showErrorMessage: notify("error"),
    showTextDocument: async uri => { opened.push(uri.fsPath); },
    setStatusBarMessage: disposable,
    createStatusBarItem: () => ({ show() {}, hide() {}, dispose() {} }),
    createOutputChannel: () => ({ append() {}, appendLine() {}, clear() {}, replace() {}, show() {}, dispose() {} }),
    registerWebviewViewProvider: (_id, provider) => { vscode.sidebar = provider; return disposable(); },
    withProgress: (_o, run) => run({ report() {} }, { onCancellationRequested: disposable, isCancellationRequested: false }),
    onDidChangeWindowState: disposable, onDidCloseTerminal: disposable, state: { focused: true },
  },
  workspace: {
    getConfiguration: () => ({ get: () => undefined, update: async () => undefined, inspect: () => undefined }),
    onDidChangeConfiguration: disposable, isTrusted: true,
  },
  commands: {
    registerCommand: (id, run) => { commands.set(id, run); return disposable(); },
    executeCommand: async () => undefined,
  },
  languages: { registerInlineCompletionItemProvider: disposable },
  lm: { registerLanguageModelChatProvider: disposable, registerTool: disposable },
  env: { uiKind: 1 },
  extensions: { getExtension: () => undefined, onDidChange: disposable },
  UIKind: { Desktop: 1, Web: 2 }, StatusBarAlignment: { Left: 1, Right: 2 }, ProgressLocation: { Notification: 15 },
  ConfigurationTarget: { Global: 1 }, ThemeColor: class {}, ThemeIcon: class {}, EventEmitter,
  Uri: { file: fsPath => ({ fsPath }), joinPath: (base, ...parts) => ({ fsPath: path.join(base.fsPath, ...parts) }) },
};
const resolveFilename = Module._resolveFilename;
Module._resolveFilename = function (name, ...args) {
  return name === "vscode" ? "vscode" : resolveFilename.call(this, name, ...args);
};
require.cache.vscode = { id: "vscode", filename: "vscode", loaded: true, exports: vscode };

const core = require("@llama-aio/core");
const { activate } = require("../out-harness/extension.js");
const configPath = new core.ConfigFile().path;
const stops = [];
after(() => { stops.forEach(stop => stop()); fs.rmSync(home, { recursive: true, force: true }); });

function start(configText) {
  fs.mkdirSync(path.dirname(configPath), { recursive: true });
  fs.writeFileSync(configPath, configText);
  messages.length = opened.length = 0;
  commands.clear();
  const memento = { get: () => undefined, update: async () => undefined, keys: () => [] };
  const context = {
    subscriptions: [], extensionUri: { fsPath: path.join(__dirname, "..") }, extensionPath: path.join(__dirname, ".."),
    globalState: memento, workspaceState: memento,
    secrets: { get: async () => undefined, store: async () => undefined, delete: async () => undefined, onDidChange: disposable },
  };
  activate(context);
  stops.push(() => context.subscriptions.splice(0).forEach(s => s?.dispose?.()));
}
const until = async (check, what) => {
  const end = Date.now() + 3000;
  while (!check()) {
    assert.ok(Date.now() < end, what);
    await new Promise(r => setTimeout(r, 5));
  }
};
const said = text => messages.filter(m => m.message.includes(text));

it("warns once about a config.json it cannot read, and opens it", async () => {
  answer = message => (message.includes("could not be read") ? "Open file" : undefined);
  const broken = '{ "app": { "port": 9123, } }';
  start(broken);
  assert.equal(said("could not be read").length, 1);
  assert.match(said("could not be read")[0].message, /config\.json\.bak/);
  await until(() => opened.length === 1, "file was not opened");
  assert.equal(fs.readFileSync(opened[0], "utf8"), broken, "whichever file is opened holds the user's text");
  start("{}");
  assert.equal(said("could not be read").length, 0);
});

it("takes the next install while the restart question is open, and explains a refused one", async t => {
  answer = () => undefined;
  const proto = core.LlamaInstaller.prototype;
  t.mock.method(proto, "getUpdateCheck", async () => ({ checkFailed: true, updateAvailable: false, pending: false }));
  t.mock.method(proto, "getInstalledInfoCached", () => ({ activeBackend: "cpu", tag: "b1", binaryRunnable: true }));
  t.mock.method(core.ProcessManager.prototype, "isHttpReady", async () => true);
  let finish = [];
  t.mock.method(proto, "installOrUpgrade", () => new Promise(r => finish.push(r)));
  const model = path.join(home, "model.gguf");
  fs.writeFileSync(model, "not really a gguf");
  start(JSON.stringify({ version: 1, state: { selectedModelPath: model } }));
  // The question stays unanswered, like a notification nobody clicks.
  answer = message => (message.includes("Start the server again?") ? new Promise(() => undefined) : undefined);
  const install = commands.get("llamaAio.installLlamaCpp");

  void install();
  await until(() => finish.length === 1, "first install did not start");
  await install();
  assert.equal(finish.length, 1, "one install at a time");
  assert.equal(said("another llama.cpp install is still in progress").length, 1);

  finish[0]();
  await until(() => said("Start the server again?").length === 1, "restart was not offered");
  void install();
  await until(() => finish.length === 2, "the open question blocked the next install");
  assert.equal(said("another llama.cpp install is still in progress").length, 1);
  finish[1]();
  await until(() => said("Start the server again?").length === 2, "second restart was not offered");
});
