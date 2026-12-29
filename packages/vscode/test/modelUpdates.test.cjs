// The model update flow end to end: real files and downloads from a local
// server, a fake Hub for the metadata.
const assert = require("node:assert/strict");
const { describe, it } = require("node:test");
const { createHash } = require("node:crypto");
const fs = require("node:fs");
const http = require("node:http");
const Module = require("module");
const os = require("node:os");
const path = require("node:path");

// Core reads ~/.llama-aio-vs; never the developer's own.
const home = fs.mkdtempSync(path.join(os.tmpdir(), "llama-updates-home-"));
process.env.HOME = process.env.USERPROFILE = home;
process.on("exit", () => fs.rmSync(home, { recursive: true, force: true }));

const said = [];
let answer;
const say = (kind) => async (message, options, ...buttons) => { said.push({ kind, message, detail: options?.detail, buttons }); return answer; };
const resolveFilename = Module._resolveFilename;
Module._resolveFilename = function (request, ...rest) {
  return request === "vscode" ? "vscode" : resolveFilename.call(this, request, ...rest);
};
require.cache.vscode = { id: "vscode", filename: "vscode", loaded: true, exports: {
  window: { showErrorMessage: say("error"), showWarningMessage: say("warning"), showInformationMessage: say("info") },
} };

const core = require("@llama-aio/core");
const { ModelUpdateController } = require("../out-harness/modelUpdates.js");

const MiB = 1024 * 1024;
const sha = (data) => createHash("sha256").update(data).digest("hex");
const REPO = "acme/Demo-GGUF";
const FILE = "Demo-Q4_K_M.gguf";
/** A GGUF header with a name, padded over the size below which files count as stubs. */
function gguf(name, extra = 0) {
  const str = (s) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(s.length)); return Buffer.concat([b, Buffer.from(s)]); };
  const head = Buffer.alloc(24); head.write("GGUF"); head.writeUInt32LE(3, 4); head.writeBigUInt64LE(3n, 16);
  const kv = (key, type, value) => { const t = Buffer.alloc(4); t.writeUInt32LE(type); return Buffer.concat([str(key), t, value]); };
  const u32 = (n) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
  const data = Buffer.alloc(33 * MiB + extra);
  Buffer.concat([head, kv("general.architecture", 8, str("llama")), kv("general.name", 8, str(name)), kv("llama.context_length", 4, u32(name.length * 1024))]).copy(data);
  return data;
}
const OLD = gguf("old"), NEW = gguf("the-new-one", 64);

async function setup(t, { local = OLD, foreign = false } = {}) {
  said.length = 0; answer = undefined;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-updates-"));
  const modelsDir = path.join(dir, "models");
  const lmDir = path.join(dir, "lmstudio");
  const folder = foreign ? path.join(lmDir, "acme", "Demo-GGUF") : path.join(modelsDir, "acme__Demo-GGUF");
  fs.mkdirSync(folder, { recursive: true });
  fs.mkdirSync(modelsDir, { recursive: true });
  const model = path.join(folder, FILE);
  fs.writeFileSync(model, local);

  const served = { body: NEW, hold: false, requests: [] };
  const server = http.createServer((req, res) => {
    served.requests.push(req.url);
    res.writeHead(200, { "Content-Length": served.body.length });
    if (served.hold) return res.write(served.body.subarray(0, 1024));
    res.end(served.body);
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  process.env.HF_ENDPOINT = `http://127.0.0.1:${server.address().port}`;

  const config = new core.ConfigFile(path.join(dir, "config.json"));
  await config.setPreferences({ modelsDir, extraModelDirs: foreign ? [lmDir] : [], backend: "path" });
  const store = new core.SettingsStore(config);
  const versions = [{ data: NEW, commit: "c2", date: "2025-06-23T00:00:00.000Z" }, { data: OLD, commit: "c1", date: "2025-04-29T00:00:00.000Z" }];
  const hub = { calls: 0, down: false,
    commitIds: async () => ["c2", "c1"],
    fileVersions: async (_repo, paths, revision = "main") => {
      hub.calls++;
      if (hub.down) throw new Error("offline");
      const v = revision === "c1" ? versions[1] : versions[0];
      return paths.map((p) => ({ path: p, size: v.data.length, sha256: sha(v.data), commit: v.commit, date: v.date }));
    },
    localDestFor: (repo, file) => path.join(modelsDir, repo.replace("/", "__"), file),
    listGgufFiles: async () => [{ path: FILE, size: NEW.length, sha256: sha(NEW), url: "" }],
    searchGgufModels: async () => [{ id: REPO }, { id: "acme/other" }],
    compareHeader: async () => ({ chatTemplate: "changed", tokenizer: "same", tensors: "same", other: [] }),
  };
  const server_ = { status: { running: false } };
  const posted = [];
  const controller = new ModelUpdateController(hub, store, {
    getStatus: () => server_.status, refreshStatus: async () => server_.status, getLaunchedConfig: () => undefined,
  }, {
    post: (msg) => posted.push(msg),
    refresh: async () => { core.invalidateModelLibraryCache(); await controller.postView(); },
    selectModel: (file) => store.applySelectedModel(file, { cpuOnly: true }),
  }, path.join(dir, "model-updates.json"));
  core.invalidateModelLibraryCache();
  t.after(async () => {
    controller.dispose(); config.dispose();
    core.downloadManager.clearFinished();
    server.closeAllConnections();
    await new Promise((r) => server.close(r));
    delete process.env.HF_ENDPOINT;
    fs.rmSync(dir, { recursive: true, force: true });
  });
  const view = () => posted.filter((m) => m.type === "modelUpdates").at(-1).view;
  const item = () => view().items.find((i) => i.path === model);
  return { dir, modelsDir, folder, model, served, store, config, hub, posted, controller, server: server_, view, item };
}
const until = async (check) => {
  for (let i = 0; i < 400; i++) { if (check()) return; await new Promise((r) => setTimeout(r, 10)); }
  assert.fail("did not happen in time");
};

describe("the daily check", () => {
  it("runs once a day while it is switched on, and downloads nothing", async (t) => {
    const { controller, hub, config, served, item, model } = await setup(t);
    assert.equal(config.getPreferences().checkModelUpdates, true, "on by default");
    await config.setPreferences({ checkModelUpdates: false });
    await controller.tick();
    assert.equal(hub.calls, 0);
    await config.setPreferences({ checkModelUpdates: true });
    hub.down = true;
    await controller.tick();
    hub.down = false;
    await controller.tick();
    assert.equal(item().status, "update", "a failed check is repeated without waiting a day");
    assert.equal(item().next.date, "2025-06-23T00:00:00.000Z");
    const calls = hub.calls;
    await controller.tick();
    assert.equal(hub.calls, calls);
    await controller.tick(Date.now() + 25 * 3600_000);
    assert.ok(hub.calls > calls);
    assert.deepEqual(served.requests, []);
    assert.deepEqual(said, []);
    assert.ok(fs.readFileSync(model).equals(OLD));
  });

  it("says which files could not be checked", async (t) => {
    const { controller, hub, view, item } = await setup(t);
    hub.down = true;
    await controller.handle({ type: "modelUpdate", action: "check" });
    assert.match(view().error, /1 file could not be checked: offline/);
    assert.equal(item().error, "offline");
    assert.equal(view().checking, undefined);
  });
});

describe("updating a model", () => {
  it("downloads the pinned version, replaces the file and keeps the old one", async (t) => {
    const { controller, model, folder, served, item, posted } = await setup(t);
    await controller.check();
    await controller.handle({ type: "modelUpdate", action: "review", path: model });
    const details = posted.find((m) => m.type === "modelUpdateDetails");
    assert.equal(details.header.chatTemplate, "changed");
    assert.match(details.freeLabel, /[GM]B/);
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    assert.deepEqual(served.requests, [`/${REPO}/resolve/c2/${FILE}`]);
    assert.ok(fs.readFileSync(model).equals(NEW));
    assert.equal(item().status, "current");
    assert.equal(item().stage, undefined);
    const [kept] = item().kept;
    assert.equal(kept.date, "2025-04-29T00:00:00.000Z");
    assert.equal(fs.readdirSync(folder).length, 2);
    assert.equal(core.downloadManager.list().find((j) => j.updates)?.updates, model);

    // Deleting the old version asks first.
    await controller.handle({ type: "modelUpdate", action: "deleteKept", path: model, id: kept.id });
    assert.equal(said.at(-1).kind, "warning");
    assert.equal(fs.readdirSync(folder).length, 2);
    answer = "Delete";
    await controller.handle({ type: "modelUpdate", action: "deleteKept", path: model, id: kept.id });
    assert.deepEqual(fs.readdirSync(folder), [FILE]);
  });

  it("leaves a file the server uses alone until the next start", async (t) => {
    const { controller, model, store, server, item } = await setup(t);
    await store.applySelectedModel(model, { cpuOnly: true });
    await store.updateLoadSettings({ contextLength: 2048, cpuThreads: 3 });
    assert.equal(store.getState().modelMaxContext, 3 * 1024);
    server.status = { running: true, modelPath: model };
    await controller.check();
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    assert.ok(fs.readFileSync(model).equals(OLD));
    assert.equal(item().stage.state, "ready");
    assert.equal(item().loaded, true);
    await controller.handle({ type: "modelUpdate", action: "swap", path: model });
    assert.ok(fs.readFileSync(model).equals(OLD), "not even on request while the server has it open");
    // During a launch the status says "starting", but the old server is gone.
    server.status = { running: false, starting: true, modelPath: model };
    await controller.handle({ type: "modelUpdate", action: "keepOld", path: model, keepOld: false });
    await controller.beforeLaunch();
    assert.ok(fs.readFileSync(model).equals(NEW));
    assert.equal(store.getState().modelMaxContext, "the-new-one".length * 1024, "limits come from the new header");
    assert.equal(store.getState().loadSettings.contextLength, 2048);
    assert.equal(store.getState().loadSettings.cpuThreads, 3);
    await controller.postView();
    assert.deepEqual(item().kept, []);
  });

  it("keeps the current file when the download is damaged or cancelled", async (t) => {
    const { controller, model, folder, served, item } = await setup(t);
    await controller.check();
    served.body = Buffer.alloc(NEW.length, 1);
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    assert.equal(said.at(-1).kind, "error");
    assert.ok(fs.readFileSync(model).equals(OLD));
    assert.equal(controller.updates.readyToSwap().length, 0);

    served.hold = true;
    const job = () => core.downloadManager.list().find((j) => j.updates && j.state === "running");
    said.length = 0;
    const run = controller.retry(model);
    await until(() => job() && served.requests.length === 2);
    await until(() => item().stage?.state === "downloading");
    core.downloadManager.cancel(job().id);
    await run;
    assert.deepEqual(fs.readdirSync(folder), [FILE], "nothing is left of a cancelled update");
    assert.equal(item().stage, undefined);
    assert.equal(item().status, "update");
    assert.deepEqual(said, []);
  });

  it("finishes a download from an earlier session at startup, unless a server has the file open", async (t) => {
    const { controller, model, server } = await setup(t);
    await controller.check();
    server.status = { running: true, modelPath: model };
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    await controller.resume();
    assert.ok(fs.readFileSync(model).equals(OLD));
    server.status = { running: false };
    await controller.resume();
    assert.ok(fs.readFileSync(model).equals(NEW));
  });

  it("reads the local file before replacing it, and leaves an edited one alone", async (t) => {
    const edited = Buffer.from(OLD); edited[edited.length - 1] = 7;
    const { controller, model, served, folder, item } = await setup(t, { local: edited });
    await controller.check();
    assert.equal(item().status, "update", "the daily check only knows the size");
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: false });
    assert.match(said.at(-1).message, /matches no version/);
    assert.equal(item().status, "unknown-version");

    // Update all takes the same way.
    fs.writeFileSync(model, edited);
    await controller.check();
    answer = "Update and delete old versions";
    await controller.handle({ type: "modelUpdate", action: "updateAll" });
    assert.ok(said.some((s) => /Download 1 new version/.test(s.message)));
    assert.ok(fs.readFileSync(model).equals(edited));
    assert.deepEqual(fs.readdirSync(folder), [FILE]);
    assert.deepEqual(served.requests, []);
  });

  it("does not install a waiting download that was changed, and offers to fetch it again", async (t) => {
    const { controller, model, server, folder, item } = await setup(t);
    await controller.check();
    server.status = { running: true, modelPath: model };
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: false });
    const staged = path.join(folder, fs.readdirSync(folder).find((name) => name.includes(".update-")));
    const damaged = Buffer.from(NEW); damaged[damaged.length - 1] = 9;
    fs.writeFileSync(staged, damaged);
    server.status = { running: false };
    await controller.resume();
    assert.ok(fs.readFileSync(model).equals(OLD));
    assert.equal(item().stage.state, "stopped");
    assert.match(item().stage.problem, /no longer matches its checksum/);
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: false });
    assert.ok(fs.readFileSync(model).equals(NEW));
    assert.equal(item().checksum, sha(NEW).slice(0, 10));
  });

  it("keeps a model that was replaced while the update waited, and asks for a new review", async (t) => {
    const { controller, model, server, item, served } = await setup(t);
    await controller.check();
    server.status = { running: true, modelPath: model };
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: false });
    const mine = gguf("mine", 32);
    fs.writeFileSync(model, mine);
    server.status = { running: false };
    await controller.beforeLaunch();
    await controller.beforeLaunch();
    assert.ok(fs.readFileSync(model).equals(mine));
    assert.equal(said.filter((s) => s.kind === "warning").length, 1, "said once, not at every start");
    await controller.postView();
    assert.equal(item().stage.changed, true);
    await controller.handle({ type: "modelUpdate", action: "recheck", path: model });
    assert.equal(item().status, "unknown-version");
    // Had it been a published version, the finished download would be used.
    fs.writeFileSync(model, OLD);
    await controller.handle({ type: "modelUpdate", action: "recheck", path: model });
    assert.equal(item().status, "update");
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    assert.ok(fs.readFileSync(model).equals(NEW));
    assert.equal(served.requests.length, 1);
  });

  it("never writes through a link to a file outside the Llama AIO folder", async (t) => {
    const { controller, model, dir, served, item } = await setup(t);
    const target = path.join(dir, "elsewhere.gguf");
    fs.renameSync(model, target);
    fs.symlinkSync(target, model);
    core.invalidateModelLibraryCache();
    await controller.check();
    assert.deepEqual([item().status, item().owned, item().linked], ["update", false, true]);
    await controller.handle({ type: "modelUpdate", action: "updateAll" });
    assert.deepEqual(said, [], "not part of Update all");
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: false });
    assert.match(said.at(-1).message, /link to a file outside/);
    assert.ok(fs.readFileSync(target).equals(OLD));
    assert.ok(fs.lstatSync(model).isSymbolicLink());
    assert.deepEqual(served.requests, []);
  });

  it("does not start what does not fit on the disk", async (t) => {
    const { controller, model, served, folder } = await setup(t);
    await controller.check();
    t.mock.method(fs.promises, "statfs", async () => ({ bavail: 10, bsize: 4096 }));
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    assert.match(said.at(-1).message, /Not enough disk space: 33\.0 MB needed, 40\.0 KB free/);
    assert.deepEqual(served.requests, []);
    assert.deepEqual(fs.readdirSync(folder), [FILE]);
  });

  it("asks once for all updates and does nothing when dismissed", async (t) => {
    const { controller, model, served } = await setup(t);
    await controller.check();
    await controller.handle({ type: "modelUpdate", action: "updateAll" });
    assert.match(said[0].message, /Download 1 new version/);
    assert.match(said[0].detail, /Demo-Q4_K_M\.gguf/);
    assert.deepEqual(served.requests, []);
    answer = "Update and delete old versions";
    await controller.handle({ type: "modelUpdate", action: "updateAll" });
    assert.ok(fs.readFileSync(model).equals(NEW));
    assert.deepEqual(fs.readdirSync(path.dirname(model)), [FILE]);
  });

  it("saves the new version of another app's file in the Llama AIO folder, with the settings", async (t) => {
    const { controller, model, modelsDir, store, item } = await setup(t, { foreign: true });
    await store.applySelectedModel(model, { cpuOnly: true });
    await store.updateLoadSettings({ cpuThreads: 3 });
    await controller.check();
    assert.equal(item().status, "unknown-source", "a custom folder does not say where a file is from");
    await controller.handle({ type: "modelUpdate", action: "link", path: model, repo: `https://huggingface.co/${REPO}/tree/main` });
    assert.equal(item().status, "update");
    assert.equal(item().owned, false);
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    const dest = path.join(modelsDir, "acme__Demo-GGUF", FILE);
    assert.ok(fs.readFileSync(dest).equals(NEW));
    assert.ok(fs.readFileSync(model).equals(OLD));
    assert.deepEqual(fs.readdirSync(path.dirname(model)), [FILE]);
    assert.equal(store.getState().selectedModelPath, dest);
    assert.equal(store.getState().loadSettings.cpuThreads, 3);
    assert.equal(item().skipped, true, "not offered again for the old file");
  });

  it("does not touch another version the Llama AIO folder already has", async (t) => {
    const { controller, model, modelsDir } = await setup(t, { foreign: true });
    const own = path.join(modelsDir, "acme__Demo-GGUF", FILE);
    fs.mkdirSync(path.dirname(own)); fs.writeFileSync(own, OLD);
    await controller.handle({ type: "modelUpdate", action: "link", path: model, repo: REPO });
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    assert.match(said.at(-1).message, /already has another version/);
    assert.ok(fs.readFileSync(own).equals(OLD));
  });

  it("drops a waiting download when its model is deleted, and offers the kept version of a deleted one", async (t) => {
    const { controller, model, folder, server, view } = await setup(t);
    await controller.check();
    server.status = { running: true, modelPath: model };
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    assert.equal(fs.readdirSync(folder).length, 2);
    await controller.forget([fs.realpathSync(model)]);
    assert.deepEqual(fs.readdirSync(folder), [FILE]);
    server.status = { running: false };
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    fs.rmSync(model);
    core.invalidateModelLibraryCache();
    await controller.postView();
    const [gone] = view().items;
    assert.equal(gone.sizeBytes, 0);
    await controller.handle({ type: "modelUpdate", action: "restore", path: model, id: gone.kept[0].id });
    assert.ok(fs.readFileSync(model).equals(OLD));
  });
});

describe("files whose source or version is not known", () => {
  it("compares the checksum on request only", async (t) => {
    const sameSize = Buffer.from(NEW); sameSize[sameSize.length - 1] = 7;
    const { controller, model, item } = await setup(t, { local: sameSize });
    await controller.check();
    assert.equal(item().status, "compare");
    assert.equal(item().compareBytes, NEW.length);
    await controller.handle({ type: "modelUpdate", action: "compare", paths: [model, "/etc/passwd"] });
    assert.equal(item().status, "unknown-version", "same size, but edited: no update");
    await controller.handle({ type: "modelUpdate", action: "update", path: model, keepOld: true });
    assert.match(said.at(-1).message, /matches no version/);
    assert.ok(fs.readFileSync(model).equals(sameSize));
  });

  it("finds candidates by name, and refuses what is no repository", async (t) => {
    const { controller, model, posted, item } = await setup(t, { foreign: true });
    await controller.handle({ type: "modelUpdate", action: "find", path: model });
    const { candidates } = posted.find((m) => m.type === "modelUpdateSources");
    assert.deepEqual(candidates.map((c) => [c.repo, c.match]), [[REPO, "name"], ["acme/other", "name"]]);
    await controller.handle({ type: "modelUpdate", action: "link", path: model, repo: "nonsense" });
    assert.match(said.at(-1).message, /owner\/name/);
    await controller.handle({ type: "modelUpdate", action: "never", path: model });
    assert.equal(item().status, "never");
  });
});
