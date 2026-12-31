import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import * as fs from "node:fs";
import fsModule = require("node:fs");
import * as os from "node:os";
import * as path from "node:path";
import { beforeEach, describe, it, type TestContext } from "node:test";
import { compareGgufHeader } from "../src/ggufMetadata";
import { HubHttpError, type HubFileVersion } from "../src/huggingFace";
import { listLocalModelEntries, listPartialDownloads } from "../src/modelLibrary";
import { hubSourceFromPath, isHubRepoId, matchHubFile, ModelUpdates } from "../src/modelUpdates";
import { miniGguf } from "./helpers";

const sum = (content: string) => createHash("sha256").update(content).digest("hex");
type Files = Record<string, string>;

/** A repository whose history is a list of file trees, newest first. */
class FakeHub {
  requests: string[] = [];
  fail?: Error;
  constructor(public repos: Record<string, Files[]>) {}
  async commitIds(modelId: string) {
    this.requests.push(`commits ${modelId}`);
    return this.repos[modelId]!.map((_, i, all) => `c${all.length - i}`);
  }
  async fileVersions(modelId: string, paths: string[], revision = "main"): Promise<HubFileVersion[]> {
    this.requests.push(`files ${modelId} ${revision}`);
    if (this.fail) throw this.fail;
    const history = this.repos[modelId];
    if (!history) throw new HubHttpError(401, "HF HTTP 401: Invalid username or password.");
    const at = revision === "main" ? 0 : history.length - Number(revision.slice(1));
    return paths.flatMap((file) => {
      const content = history[at]?.[file];
      if (content === undefined) return [];
      let since = at; // The oldest commit in a row with this very content.
      while (history[since + 1]?.[file] === content) since++;
      const n = history.length - since;
      return [{ path: file, size: content.length, sha256: sum(content), commit: `c${n}`, date: `2025-01-${String(n).padStart(2, "0")}T00:00:00.000Z` }];
    });
  }
}

const REPO = "acme/Demo-GGUF";
const FILE = "Demo-Q4_K_M.gguf";

function setup(t: TestContext, hub: FakeHub, local: string | Files = "AAAA") {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-model-updates-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const modelsDir = path.join(dir, "models");
  const repoDir = path.join(modelsDir, "acme__Demo-GGUF");
  fs.mkdirSync(repoDir, { recursive: true });
  const files = typeof local === "string" ? { [FILE]: local } : local;
  for (const [name, content] of Object.entries(files)) fs.writeFileSync(path.join(repoDir, name), content);
  const stateFile = path.join(dir, "model-updates.json");
  const create = () => new ModelUpdates(hub, () => ({ modelsDir, roots: [] }), stateFile);
  const model = path.join(repoDir, Object.keys(files)[0]!);
  return { dir, modelsDir, repoDir, model, stateFile, updates: create(), create };
}

/** Pretend the download manager fetched and verified every part. */
async function download(updates: ModelUpdates, model: string, contents: string[], keepOld = true) {
  await updates.compare(model); // Only an identified file may be replaced.
  const version = updates.resultFor(model)!.remote!;
  const staged = await updates.stage(model, version, keepOld);
  staged.parts.forEach((part, i) => fs.writeFileSync(part.staged, contents[i]!));
  await updates.markReady(model);
  return staged;
}

describe("where a GGUF came from", () => {
  const place = { modelsDir: "/data/models", roots: [{ dir: "/home/u/.lmstudio/models", source: "LM Studio" }, { dir: "/opt/x", source: "Custom" }] };
  const from = (file: string) => hubSourceFromPath(file, place);
  it("is read from the folders of Llama AIO, LM Studio and the Hugging Face cache", () => {
    assert.deepEqual(from("/data/models/acme__Demo-GGUF/Q4/Demo.gguf"), { modelId: "acme/Demo-GGUF", filePath: "Q4/Demo.gguf" });
    assert.deepEqual(from("/home/u/.lmstudio/models/acme/Demo-GGUF/Demo.gguf"), { modelId: "acme/Demo-GGUF", filePath: "Demo.gguf" });
    assert.deepEqual(from("/home/u/.cache/huggingface/hub/models--acme--Demo-GGUF/snapshots/0123abc/Q4/Demo.gguf"),
      { modelId: "acme/Demo-GGUF", filePath: "Q4/Demo.gguf" });
  });
  it("is unknown elsewhere, and for names that are no repository", () => {
    for (const file of ["/opt/x/acme/Demo-GGUF/Demo.gguf", "/data/models/Demo.gguf", "/home/u/.lmstudio/models/Demo.gguf",
      "/home/u/.lmstudio/models/my models/some repo/Demo.gguf"]) assert.equal(from(file), undefined, file);
    assert.equal(isHubRepoId("a/../b"), false);
    assert.equal(isHubRepoId("a/.."), false);
    assert.equal(isHubRepoId("acme/Demo-1.5_x"), true);
  });
});

it("lists the sources of many files, a linked one before its folder", async (t) => {
  const { updates, model, modelsDir } = setup(t, new FakeHub({}));
  const loose = path.join(modelsDir, "loose.gguf");
  fs.writeFileSync(loose, "x");
  assert.deepEqual([...updates.sourcesFor([model, loose])], [[model, { modelId: REPO, filePath: FILE }]]);
  await updates.link(model, { modelId: "other/Repo", filePath: "Other.gguf" });
  await updates.link(loose, { modelId: "loose/Repo", filePath: "Loose.gguf" });
  assert.deepEqual([...updates.sourcesFor([model, loose]).values()].map((s) => s.modelId), ["other/Repo", "loose/Repo"]);
});

describe("checking for a newer version", () => {
  let hub: FakeHub;
  beforeEach(() => { hub = new FakeHub({ [REPO]: [{ [FILE]: "CCCCCC" }, { [FILE]: "BBBB" }, { [FILE]: "AAAA" }, { "README.md": "x" }] }); });

  it("finds an update by size alone when only one older version has that size", async (t) => {
    hub.repos[REPO] = [{ [FILE]: "CCCCCC" }, { [FILE]: "BB" }, { [FILE]: "AAAA" }];
    const { updates, model } = setup(t, hub);
    await updates.check([model]);
    const result = updates.resultFor(model)!;
    assert.equal(result.status, "update");
    assert.equal(result.byChecksum, false);
    assert.equal(result.localDate, "2025-01-01T00:00:00.000Z");
    assert.equal(result.remote!.id, sum("CCCCCC"));
    assert.equal(result.remote!.date, "2025-01-03T00:00:00.000Z");
    // The next day nothing changed: one request, no walk through the history.
    hub.requests = [];
    await updates.check([model]);
    assert.deepEqual(hub.requests, [`files ${REPO} main`]);
    assert.equal(updates.resultFor(model)!.localDate, "2025-01-01T00:00:00.000Z");
  });

  it("gives no date when several versions have the size, until the checksum is known", async (t) => {
    const { updates, model } = setup(t, hub);
    await updates.check([model]);
    assert.equal(updates.resultFor(model)!.status, "update");
    assert.equal(updates.resultFor(model)!.localDate, undefined);
    await updates.compare(model);
    assert.equal(updates.resultFor(model)!.localDate, "2025-01-02T00:00:00.000Z");
  });

  it("does not guess for a re-upload of the same size: it asks for the checksum", async (t) => {
    hub.repos[REPO] = [{ [FILE]: "ZZZZ" }, { [FILE]: "AAAA" }];
    const { updates, model, create } = setup(t, hub);
    await updates.check([model]);
    assert.equal(updates.resultFor(model)!.status, "compare");
    assert.equal(updates.bytesToCompare(model), 4);
    await updates.compare(model);
    assert.equal(updates.resultFor(model)!.status, "update");
    assert.equal(updates.resultFor(model)!.byChecksum, true);
    // Remembered across windows, until the file changes.
    assert.equal(create().bytesToCompare(model), 0);
    fs.writeFileSync(model, "ZZZZ");
    fs.utimesSync(model, new Date(), new Date(Date.now() + 5000));
    assert.equal(create().bytesToCompare(model), 4);
    assert.equal(updates.resultFor(model), undefined, "a result belongs to the file that was checked");
    await updates.compare(model);
    assert.equal(updates.resultFor(model)!.status, "current");
  });

  it("offers nothing for a file that is no version of the repository", async (t) => {
    for (const local of ["edited-by-hand", "XXXXXX"]) {
      const { updates, model } = setup(t, hub, local);
      await updates.check([model]);
      if (local.length === 6) await updates.compare(model);
      assert.equal(updates.resultFor(model)!.status, "unknown-version");
    }
  });

  it("checks a split model as one set", async (t) => {
    const a = "Big-00001-of-00002.gguf", b = "Big-00002-of-00002.gguf";
    hub.repos[REPO] = [{ [a]: "head", [b]: "NEW-BODY" }, { [a]: "head", [b]: "body" }];
    const { updates, model, repoDir } = setup(t, hub, { [a]: "head", [b]: "body" });
    await updates.check([model]);
    const { status, remote } = updates.resultFor(model)!;
    assert.equal(status, "update");
    assert.deepEqual(remote!.parts.map((part) => part.path), [a, b]);
    assert.equal(remote!.commit, "c2");
    fs.rmSync(path.join(repoDir, b));
    await updates.check([model]);
    assert.equal(updates.resultFor(model)!.status, "unknown-version", "an incomplete set is not updated");
  });

  it("reports a file the repository dropped, a folder that is no repository, and unknown files", async (t) => {
    const { updates, model, modelsDir } = setup(t, hub);
    const other = path.join(modelsDir, "someone__else", "Demo.gguf");
    const loose = path.join(modelsDir, "loose.gguf");
    fs.mkdirSync(path.dirname(other)); fs.writeFileSync(other, "x"); fs.writeFileSync(loose, "x");
    hub.repos[REPO]!.unshift({});
    await updates.check([model, other, loose], { all: true });
    assert.deepEqual([model, other, loose].map((file) => updates.resultFor(file)!.status), ["removed", "unknown-source", "unknown-source"]);
    assert.ok(updates.read().lastCheckedAt);
  });

  it("keeps the last result and stays due when Hugging Face cannot be reached", async (t) => {
    const { updates, model } = setup(t, hub);
    await updates.check([model]);
    assert.equal(updates.read().lastCheckedAt, undefined, "one model is not the daily check");
    hub.fail = new Error("getaddrinfo ENOTFOUND huggingface.co");
    const { failed } = await updates.check([model], { all: true });
    assert.equal(failed.length, 1);
    assert.equal(updates.resultFor(model)!.status, "update");
    assert.equal(updates.read().lastCheckedAt, undefined);
  });

  it("stops asking once Hugging Face says there were too many requests", async (t) => {
    const { updates, modelsDir } = setup(t, hub);
    const files = Array.from({ length: 12 }, (_, i) => path.join(modelsDir, `acme__r${i}`, "m.gguf"));
    for (const file of files) { fs.mkdirSync(path.dirname(file)); fs.writeFileSync(file, "x"); }
    hub.fail = new HubHttpError(429, "HF HTTP 429");
    const { failed } = await updates.check(files, { all: true });
    assert.equal(failed.length, 12);
    assert.ok(hub.requests.length <= 4, String(hub.requests.length));
  });

  it("links a file to a repository, or leaves it alone for good", async (t) => {
    const { updates, modelsDir } = setup(t, hub);
    const loose = path.join(modelsDir, "renamed.gguf");
    fs.writeFileSync(loose, "BBBB");
    await updates.link(loose, { modelId: REPO, filePath: FILE });
    await updates.compare(loose);
    assert.equal(updates.resultFor(loose)!.status, "update");
    assert.throws(() => updates.link(loose, { modelId: "a/b/c", filePath: FILE }));
    assert.throws(() => updates.link(loose, { modelId: REPO, filePath: "../x.gguf" }));
    await updates.neverCheck(loose, true);
    hub.requests = [];
    await updates.check([loose]);
    assert.deepEqual(hub.requests, []);
  });

  it("knows the checksum of a Hugging Face cache file without reading it", async (t) => {
    const { updates, dir } = setup(t, hub);
    const blobs = path.join(dir, "hub", "models--acme--Demo-GGUF", "blobs");
    const snapshot = path.join(dir, "hub", "models--acme--Demo-GGUF", "snapshots", "abc");
    fs.mkdirSync(blobs, { recursive: true }); fs.mkdirSync(snapshot, { recursive: true });
    fs.writeFileSync(path.join(blobs, sum("BBBB")), "BBBB");
    fs.symlinkSync(path.join(blobs, sum("BBBB")), path.join(snapshot, FILE));
    await updates.check([path.join(snapshot, FILE)]);
    const result = updates.resultFor(path.join(snapshot, FILE))!;
    assert.deepEqual([result.status, result.byChecksum, result.localDate], ["update", true, "2025-01-03T00:00:00.000Z"]);
  });
});

describe("replacing a model with its new version", () => {
  const hub = () => new FakeHub({ [REPO]: [{ [FILE]: "CCCCCC" }, { [FILE]: "AAAA" }] });

  it("swaps the file under the same name, keeps the old one, and goes back", async (t) => {
    const { updates, model, repoDir, modelsDir, create } = setup(t, hub());
    await updates.compare(model);
    const staged = await download(updates, model, ["CCCCCC"]);
    assert.equal(fs.readFileSync(model, "utf8"), "AAAA", "nothing changes before the swap");
    assert.deepEqual(updates.readyToSwap(), [model]);
    // Neither file may show up as a model or as an interrupted download.
    const config = { get: (key: string) => key === "modelsDir" ? modelsDir : undefined, update: async () => undefined };
    assert.ok(listLocalModelEntries(config as never).every((entry) => !entry.path.startsWith(staged.parts[0]!.staged)));
    assert.deepEqual(listPartialDownloads(modelsDir), []);

    await updates.swap(model);
    assert.equal(fs.readFileSync(model, "utf8"), "CCCCCC");
    assert.deepEqual(updates.readyToSwap(), []);
    assert.equal(updates.resultFor(model)!.status, "current");
    assert.equal(updates.localVersionId(model), sum("CCCCCC"), "the verified checksum moved along");
    const [kept] = updates.record(model).kept!;
    assert.equal(kept!.date, "2025-01-01T00:00:00.000Z");
    assert.equal(fs.readFileSync(kept!.parts[0]!.file, "utf8"), "AAAA");
    assert.equal(fs.readdirSync(repoDir).length, 2);
    assert.equal(fs.readdirSync(repoDir).filter((name) => name.endsWith(".gguf")).length, 1);

    await create().restore(model, kept!.id);
    await updates.swap(model);
    assert.equal(fs.readFileSync(model, "utf8"), "AAAA");
    assert.equal(updates.resultFor(model)!.status, "update");
    assert.equal(updates.record(model).skipped, sum("CCCCCC"), "the version just rejected is not offered again");
    const newer = updates.record(model).kept!;
    assert.equal(newer.length, 1);
    assert.equal(fs.readFileSync(newer[0]!.parts[0]!.file, "utf8"), "CCCCCC");

    await updates.deleteKept(model, newer[0]!.id);
    assert.deepEqual(fs.readdirSync(repoDir), [FILE]);
    assert.equal(updates.record(model).kept, undefined);
  });

  it("swaps once when several windows try at the same time", async (t) => {
    const { updates, model, create, repoDir } = setup(t, hub());
    await updates.check([model]);
    await download(updates, model, ["CCCCCC"]);
    await Promise.all([create(), create(), create()].map((window) => window.swap(model)));
    assert.equal(fs.readFileSync(model, "utf8"), "CCCCCC");
    assert.equal(updates.record(model).kept!.length, 1);
    assert.equal(fs.readdirSync(repoDir).length, 2);
  });

  it("deletes the old version when asked to", async (t) => {
    const { updates, model, repoDir } = setup(t, hub());
    await updates.check([model]);
    await download(updates, model, ["CCCCCC"], false);
    await updates.swap(model);
    assert.deepEqual(fs.readdirSync(repoDir), [FILE]);
    assert.equal(fs.readFileSync(model, "utf8"), "CCCCCC");
  });

  it("never swaps in an incomplete file", async (t) => {
    const { updates, model } = setup(t, hub());
    await updates.compare(model);
    const staged = await updates.stage(model, updates.resultFor(model)!.remote!, true);
    await assert.rejects(updates.markReady(model), /missing or incomplete/);
    await updates.swap(model);
    assert.equal(fs.readFileSync(model, "utf8"), "AAAA");
    fs.writeFileSync(staged.parts[0]!.staged, "CCCCCC");
    await updates.markReady(model);
    fs.writeFileSync(staged.parts[0]!.staged, "CC");
    await assert.rejects(updates.swap(model), /missing or incomplete/);
    assert.equal(fs.readFileSync(model, "utf8"), "AAAA");
    await updates.discardStaged(model);
    assert.equal(fs.existsSync(staged.parts[0]!.staged), false);
  });

  const a = "Big-00001-of-00002.gguf", b = "Big-00002-of-00002.gguf";
  const split = () => new FakeHub({ [REPO]: [{ [a]: "HEAD-2", [b]: "BODY-2" }, { [a]: "head", [b]: "body" }] });
  const content = (dir: string) => [a, b].map((name) => fs.readFileSync(path.join(dir, name), "utf8"));

  it("puts every part back when one of them cannot be replaced", async (t) => {
    const { updates, model, repoDir } = setup(t, split(), { [a]: "head", [b]: "body" });
    await updates.check([model]);
    await download(updates, model, ["HEAD-2", "BODY-2"]);
    const rename = fsModule.renameSync;
    const mock = t.mock.method(fsModule, "renameSync", (from: string, to: string) => {
      if (String(from) === path.join(fs.realpathSync(repoDir), b)) throw Object.assign(new Error("EBUSY: in use"), { code: "EBUSY" });
      rename(from, to);
    });
    await assert.rejects(updates.swap(model), /EBUSY/);
    assert.deepEqual(content(repoDir), ["head", "body"]);
    assert.deepEqual(updates.readyToSwap(), [model], "it waits for the next chance");
    mock.mock.restore();
    await updates.swap(model);
    assert.deepEqual(content(repoDir), ["HEAD-2", "BODY-2"]);
  });

  it("finishes a swap that a crash interrupted between two parts", async (t) => {
    const { updates, model, repoDir, create, stateFile } = setup(t, split(), { [a]: "head", [b]: "body" });
    await updates.check([model]);
    const staged = await download(updates, model, ["HEAD-2", "BODY-2"]);
    // As a crash leaves it: marked as swapping, the first part done, the second renamed away.
    const data = JSON.parse(fs.readFileSync(stateFile, "utf8"));
    data.models[model].staged.swapping = ".previous-crash";
    fs.writeFileSync(stateFile, JSON.stringify(data));
    const [one, two] = staged.parts;
    fs.renameSync(one!.dest, `${one!.dest}.previous-crash`);
    fs.renameSync(one!.staged, one!.dest);
    fs.renameSync(two!.dest, `${two!.dest}.previous-crash`);
    const again = create();
    await assert.rejects(again.restore(model, "x"), /no longer/);
    await again.swap(model);
    assert.deepEqual(content(repoDir), ["HEAD-2", "BODY-2"]);
    const [kept] = again.record(model).kept!;
    assert.deepEqual(kept!.parts.map((part) => fs.readFileSync(part.file, "utf8")), ["head", "body"]);
    assert.ok(kept!.version, "the old version is still known by its checksum");
  });

  it("undoes an interrupted swap whose remaining new file is damaged", async (t) => {
    const { updates, model, repoDir, create, stateFile } = setup(t, split(), { [a]: "head", [b]: "body" });
    const staged = await download(updates, model, ["HEAD-2", "BODY-2"], false);
    const data = JSON.parse(fs.readFileSync(stateFile, "utf8"));
    data.models[model].staged.swapping = ".previous-crash";
    fs.writeFileSync(stateFile, JSON.stringify(data));
    const [one, two] = staged.parts;
    fs.renameSync(one!.dest, `${one!.dest}.previous-crash`);
    fs.renameSync(one!.staged, one!.dest);
    fs.writeFileSync(two!.staged, "BODY-x");
    await assert.rejects(create().swap(model), /no longer matches its checksum/);
    assert.deepEqual(content(repoDir), ["head", "body"]);
    assert.deepEqual(updates.readyToSwap(), []);
  });

  it("does not delete a part that was replaced while its swap was interrupted", async (t) => {
    const { updates, model, repoDir, create, stateFile } = setup(t, split(), { [a]: "head", [b]: "body" });
    const staged = await download(updates, model, ["HEAD-2", "BODY-2"], false);
    const data = JSON.parse(fs.readFileSync(stateFile, "utf8"));
    data.models[model].staged.swapping = ".previous-crash";
    fs.writeFileSync(stateFile, JSON.stringify(data));
    const [one, two] = staged.parts;
    fs.renameSync(one!.dest, `${one!.dest}.previous-crash`);
    fs.renameSync(one!.staged, one!.dest);
    fs.writeFileSync(two!.dest, "mine");
    await create().swap(model);
    assert.deepEqual(content(repoDir), ["HEAD-2", "BODY-2"]);
    assert.deepEqual(create().record(model).kept![0]!.parts.map((part) => fs.readFileSync(part.file, "utf8")), ["head", "mine"]);
  });

  it("does not swap in a new version that changed after it was verified", async (t) => {
    const { updates, model, create } = setup(t, hub());
    const staged = await download(updates, model, ["CCCCCC"], false);
    fs.writeFileSync(staged.parts[0]!.staged, "CCCCCx");
    await assert.rejects(create().swap(model), /no longer matches its checksum/);
    assert.equal(fs.readFileSync(model, "utf8"), "AAAA");
    assert.deepEqual(updates.readyToSwap(), [], "it has to be downloaded again");
    // The same bytes with a new time are read again, and fine.
    fs.writeFileSync(staged.parts[0]!.staged, "CCCCCC");
    await updates.markReady(model);
    fs.utimesSync(staged.parts[0]!.staged, 1, 1);
    await updates.swap(model);
    assert.equal(fs.readFileSync(model, "utf8"), "CCCCCC");
    assert.equal(updates.localVersionId(model), sum("CCCCCC"));
  });

  it("checks every part of a split model before it moves the first", async (t) => {
    const { updates, model, repoDir } = setup(t, split(), { [a]: "head", [b]: "body" });
    const staged = await download(updates, model, ["HEAD-2", "BODY-2"], false);
    fs.writeFileSync(staged.parts[1]!.staged, "BODY-x");
    await assert.rejects(updates.swap(model), /no longer matches its checksum/);
    assert.deepEqual(content(repoDir), ["head", "body"]);
  });

  it("leaves a file alone that was replaced while the update waited", async (t) => {
    const { updates, model, repoDir } = setup(t, hub());
    await download(updates, model, ["CCCCCC"], false);
    assert.equal(updates.stagedChanged(model), false);
    fs.writeFileSync(model, "mine");
    assert.equal(updates.stagedChanged(model), true);
    await assert.rejects(updates.swap(model), /changed after this update was started/);
    assert.equal(fs.readFileSync(model, "utf8"), "mine");
    // A fresh review: this one is no published version, so nothing may replace it.
    const remote = updates.resultFor(model)?.remote ?? { id: sum("CCCCCC"), sizeBytes: 6, parts: [{ path: FILE, size: 6, sha256: sum("CCCCCC") }] };
    await updates.compare(model);
    assert.equal(updates.resultFor(model)!.status, "unknown-version");
    await assert.rejects(updates.stage(model, remote, false), /not identified/);
    // Back to the old version: the finished download is used without fetching it again.
    fs.writeFileSync(model, "AAAA");
    await updates.compare(model);
    assert.equal((await updates.stage(model, remote, false)).state, "ready");
    await updates.swap(model);
    assert.equal(fs.readFileSync(model, "utf8"), "CCCCCC");
    assert.deepEqual(fs.readdirSync(repoDir), [FILE]);
  });

  it("replaces nothing that was only recognised by its size", async (t) => {
    const { updates, model } = setup(t, hub(), "AAAx");
    await updates.check([model]);
    const result = updates.resultFor(model)!;
    assert.deepEqual([result.status, result.byChecksum], ["update", false]);
    await assert.rejects(updates.stage(model, result.remote!, false), /not identified/);
    await updates.compare(model);
    assert.equal(updates.resultFor(model)!.status, "unknown-version");
  });

  it("refuses a split model with a part that is a link to another folder", async (t) => {
    const { updates, model, dir, repoDir } = setup(t, split(), { [a]: "head" });
    const target = path.join(dir, "elsewhere.gguf");
    fs.writeFileSync(target, "body");
    fs.symlinkSync(target, path.join(repoDir, b));
    await updates.compare(model);
    const { remote, status } = updates.resultFor(model)!;
    assert.equal(status, "update");
    assert.equal(updates.canReplace(model), false);
    await assert.rejects(updates.stage(model, remote!, false), /Llama AIO models folder/);
    assert.equal(fs.readFileSync(target, "utf8"), "body");
  });

  it("refuses the swap when a part was turned into a link after the download", async (t) => {
    const { updates, model, dir, repoDir } = setup(t, split(), { [a]: "head", [b]: "body" });
    await download(updates, model, ["HEAD-2", "BODY-2"], false);
    const target = path.join(dir, "elsewhere.gguf");
    fs.renameSync(path.join(repoDir, b), target); // Same file, same stamp.
    fs.symlinkSync(target, path.join(repoDir, b));
    await assert.rejects(updates.swap(model), /Llama AIO models folder/);
    assert.deepEqual(content(repoDir), ["head", "body"]);
    assert.equal(fs.readFileSync(target, "utf8"), "body");
  });

  it("refuses to replace a file outside the Llama AIO folder", async (t) => {
    const { updates, dir, model } = setup(t, hub());
    await updates.check([model]);
    const foreign = path.join(dir, "lmstudio.gguf");
    fs.writeFileSync(foreign, "AAAA");
    await assert.rejects(updates.stage(foreign, updates.resultFor(model)!.remote!, true), /Llama AIO models folder/);
  });

  it("forgets deleted models but not those on a drive that is missing", async (t) => {
    const { updates, model, modelsDir } = setup(t, hub());
    const drive = path.join(modelsDir, "drive", "m.gguf");
    fs.mkdirSync(path.dirname(drive)); fs.writeFileSync(drive, "x");
    await updates.link(drive, { modelId: REPO, filePath: FILE });
    await updates.compare(model);
    fs.rmSync(model);
    fs.renameSync(path.dirname(drive), path.join(modelsDir, "unplugged"));
    await updates.prune();
    assert.deepEqual(Object.keys(updates.read().models), [drive]);
    assert.deepEqual(updates.read().checksums, {});
  });

  it("keeps a copy of a state file it cannot read", async (t) => {
    const { updates, model, stateFile } = setup(t, hub());
    fs.writeFileSync(stateFile, "{ broken");
    t.mock.method(console, "warn", () => undefined);
    await updates.neverCheck(model, true);
    assert.equal(fs.readFileSync(`${stateFile}.bak`, "utf8"), "{ broken");
    assert.equal(updates.record(model).never, true);
  });
});

describe("matchHubFile", () => {
  const files = [{ path: "Q4/Demo-Q4.gguf", size: 4 }, { path: "Demo-Q8.gguf", size: 8 }, { path: "Demo-F16.gguf", size: 16 }];
  it("prefers the name, then a size only one file has", () => {
    assert.equal(matchHubFile("/x/demo-q4.gguf", 5, files)?.path, "Q4/Demo-Q4.gguf");
    assert.equal(matchHubFile("/x/renamed.gguf", 8, files)?.path, "Demo-Q8.gguf");
    assert.equal(matchHubFile("/x/renamed.gguf", 9, files), undefined);
    assert.equal(matchHubFile("/x/renamed.gguf", 8, [...files, { path: "Other-Q8.gguf", size: 8 }]), undefined);
  });
});

describe("compareGgufHeader", () => {
  const header = (over: Record<string, unknown> = {}) => miniGguf({
    "general.architecture": { type: "string", value: "qwen3" },
    "tokenizer.ggml.tokens": { type: "string[]", value: ["a", "b", "c"] },
    "tokenizer.chat_template": { type: "string", value: "{{ messages }}" },
    ...over,
  } as never);
  it("names what differs, and says when it needs more bytes", (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-header-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, "m.gguf");
    fs.writeFileSync(file, header());
    assert.deepEqual(compareGgufHeader(file, header()), { chatTemplate: "same", tokenizer: "same", tensors: "same", other: [] });
    const changed = header({ "tokenizer.chat_template": { type: "string", value: "{{ other }}" }, "general.url": { type: "string", value: "x" } });
    assert.deepEqual(compareGgufHeader(file, changed), { chatTemplate: "changed", tokenizer: "same", tensors: "same", other: ["general.url"] });
    assert.equal(compareGgufHeader(file, changed.subarray(0, changed.length - 70)), "truncated");
    assert.throws(() => compareGgufHeader(file, Buffer.from("not a gguf file at all.....")), /Not a GGUF/);
  });
});

