import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import { ConfigFile } from "../src/config";
import { SettingsStore } from "../src/settings";

describe("ConfigFile", () => {
  it("serializes real processes across the entire read/merge/write", { timeout: 8000 }, async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-writers-"));
    const file = path.join(dir, "config.json");
    const release = path.join(dir, "release");
    const config = new ConfigFile(file);
    await config.ensureExists();
    const script = `
      const fs = require('fs');
      const { ConfigFile } = require(process.argv[1]);
      const config = new ConfigFile(process.argv[2]);
      const role = process.argv[3];
      process.send('started');
      config.updatePreferences(current => {
        fs.writeFileSync(process.argv[4] + '.' + role, 'entered');
        if (role === 'first') {
          process.send('holding');
          const until = Date.now() + 4000;
          while (!fs.existsSync(process.argv[4])) {
            if (Date.now() > until) throw new Error('release timed out');
            Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 5);
          }
          return { port: 9001 };
        }
        if (current.port !== 9001) throw new Error('read an obsolete snapshot');
        return { host: '0.0.0.0' };
      }).then(() => { config.dispose(); process.disconnect(); }, err => { console.error(err); process.exit(1); });
    `;
    const launch = (role: string) => {
      const child = spawn(process.execPath, ["-e", script, require.resolve("../src/config"), file, role, release], {
        stdio: ["ignore", "ignore", "pipe", "ipc"],
      });
      let errors = "";
      child.stderr?.on("data", (part) => { errors += part; });
      const messages: string[] = [];
      child.on("message", (msg) => messages.push(String(msg)));
      const done = new Promise<void>((resolve, reject) => {
        child.on("error", reject);
        child.on("exit", (code) => code === 0 ? resolve() : reject(new Error(errors || `writer exited ${code}`)));
      });
      done.catch(() => undefined);
      t.after(() => child.kill());
      return { messages, done };
    };
    t.after(() => { config.dispose(); fs.rmSync(dir, { recursive: true, force: true }); });
    const waitFor = async (check: () => boolean) => {
      const until = Date.now() + 3000;
      while (!check()) {
        assert.ok(Date.now() < until, "worker did not reach its barrier");
        await new Promise((resolve) => setTimeout(resolve, 5));
      }
    };
    const first = launch("first");
    await waitFor(() => first.messages.includes("holding"));
    const second = launch("second");
    await waitFor(() => second.messages.includes("started"));
    await new Promise((resolve) => setTimeout(resolve, 50));
    assert.equal(fs.existsSync(release + ".second"), false, "second writer waits outside the transaction");
    fs.writeFileSync(release, "continue");
    await Promise.all([first.done, second.done]);
    const saved = JSON.parse(fs.readFileSync(file, "utf8"));
    assert.equal(saved.app.port, 9001);
    assert.equal(saved.app.host, "0.0.0.0");
    assert.equal(fs.existsSync(file + ".lock"), false);
  });

  it("merges concurrent load/request/server patches using their latest snapshot", async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-patches-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, "config.json");
    const a = new SettingsStore(new ConfigFile(file));
    const b = new SettingsStore(new ConfigFile(file));
    await Promise.all([
      a.updateLoadSettings({ contextLength: 8192 }), b.updateLoadSettings({ gpuOffload: 7 }),
      a.updateRequestSettings({ temperature: 0.2 }), b.updateRequestSettings({ topP: 0.7 }),
      a.setRemoteServer("https://example.invalid", "test"), b.confirmPlainHttp("http://example.invalid"),
    ]);
    const saved = new ConfigFile(file).get();
    assert.equal(saved.state.loadSettings.contextLength, 8192);
    assert.equal(saved.state.loadSettings.gpuOffload, 7);
    assert.equal(saved.state.requestSettings.temperature, 0.2);
    assert.equal(saved.state.requestSettings.topP, 0.7);
    assert.equal(saved.app.server.remoteUrl, "https://example.invalid");
    assert.deepEqual(saved.app.server.plainHttpConfirmed, ["http://example.invalid"]);
  });

  it("re-points a saved main GPU and split from the pre-fix GPU order once", async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-gpuorder-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, "config.json");
    const store = new SettingsStore(new ConfigFile(file));
    await store.updateLoadSettings({ mainGpu: 0, tensorSplit: "90,10", splitMode: "none" });
    const gpus = [
      { totalBytes: 16e9, source: "sysfs:card0", llamaDeviceId: "Vulkan0", legacyIndex: 1 },
      { totalBytes: 16e9, source: "sysfs:card1", llamaDeviceId: "Vulkan1", legacyIndex: 0 },
    ];
    assert.equal(await store.migrateLegacyGpuOrder(gpus), true);
    let load = new SettingsStore(new ConfigFile(file)).getState().loadSettings;
    assert.equal(load.mainGpu, 1);
    assert.equal(load.tensorSplit, "10,90");
    // The user's later choice in the new order is never remapped again.
    await store.updateLoadSettings({ mainGpu: 0 });
    assert.equal(await new SettingsStore(new ConfigFile(file)).migrateLegacyGpuOrder(gpus), false);
    load = new SettingsStore(new ConfigFile(file)).getState().loadSettings;
    assert.equal(load.mainGpu, 0);
    assert.equal(new ConfigFile(file).get().state.gpuOrderRevision, 1);
  });

  it("does not swap the cards back when an older version drops the migration flag", async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-gpuorder-old-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, "config.json");
    const store = new SettingsStore(new ConfigFile(file));
    await store.updateLoadSettings({ mainGpu: 0, tensorSplit: "90,10", splitMode: "none" });
    const gpus = [
      { totalBytes: 16e9, source: "sysfs:card1", llamaDeviceId: "Vulkan0", legacyIndex: 1 },
      { totalBytes: 16e9, source: "sysfs:card0", llamaDeviceId: "Vulkan1", legacyIndex: 0 },
    ];
    assert.equal(await store.migrateLegacyGpuOrder(gpus), true);
    assert.ok(fs.existsSync(path.join(dir, "gpu-order-v1")));
    // Llama AIO 0.3.9 rewrites config.json with the fields it knows (seen live).
    const raw = JSON.parse(fs.readFileSync(file, "utf8"));
    delete raw.state.gpuOrderRevision;
    fs.writeFileSync(file, JSON.stringify(raw));
    const fresh = new SettingsStore(new ConfigFile(file));
    assert.equal(fresh.getState().loadSettings.mainGpu, 1);
    assert.equal(await fresh.migrateLegacyGpuOrder(gpus), false, "a second swap would undo the first");
    const load = new SettingsStore(new ConfigFile(file)).getState().loadSettings;
    assert.equal(load.mainGpu, 1);
    assert.equal(load.tensorSplit, "10,90");
    assert.equal(new ConfigFile(file).get().state.gpuOrderRevision, 1, "flag restored from the marker");
  });

  describe("after an older version rewrites the config", () => {
    // Same two cards as the dev PC: new order [9060 XT, 9070 XT]; before the fix [9070 XT, 9060 XT].
    const gpus = [
      { totalBytes: 16e9, name: "AMD Radeon RX 9060 XT", source: "sysfs:card1", llamaDeviceId: "Vulkan0", legacyIndex: 1 },
      { totalBytes: 16e9, name: "AMD Radeon RX 9070 XT", source: "sysfs:card0", llamaDeviceId: "Vulkan1", legacyIndex: 0 },
    ];
    const setup = async (t: { after: (fn: () => void) => void }) => {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-gpuorder-edge-"));
      t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
      const file = path.join(dir, "config.json");
      const store = new SettingsStore(new ConfigFile(file));
      await store.updateLoadSettings({ mainGpu: 0, tensorSplit: "90,10", splitMode: "layer" });
      await store.migrateLegacyGpuOrder(gpus);
      return { file, dir };
    };
    const dropFlag = (file: string, mutate?: (r: any) => void) => {
      const raw = JSON.parse(fs.readFileSync(file, "utf8"));
      delete raw.state.gpuOrderRevision;
      mutate?.(raw);
      fs.writeFileSync(file, JSON.stringify(raw));
    };
    const load = (file: string) => new SettingsStore(new ConfigFile(file)).getState().loadSettings;

    it("remaps a GPU choice an older version saved in its own order", async (t) => {
      const { file } = await setup(t);
      // 0.3.9 lists the 9070 XT first: its "main GPU 1, 30/70" means 9060 XT main, 30% on the 9070 XT.
      dropFlag(file, (r) => { r.state.loadSettings.mainGpu = 1; r.state.loadSettings.tensorSplit = "30,70"; });
      assert.equal(await new SettingsStore(new ConfigFile(file)).migrateLegacyGpuOrder(gpus), true);
      assert.equal(load(file).mainGpu, 0, "the 9060 XT is position 0 now");
      assert.equal(load(file).tensorSplit, "70,30");
    });

    it("migrates a restored pre-migration backup although the marker exists", async (t) => {
      const { file } = await setup(t);
      dropFlag(file, (r) => { r.state.loadSettings.mainGpu = 0; r.state.loadSettings.tensorSplit = "90,10"; });
      assert.equal(await new SettingsStore(new ConfigFile(file)).migrateLegacyGpuOrder(gpus), true);
      assert.equal(load(file).mainGpu, 1);
      assert.equal(load(file).tensorSplit, "10,90");
    });

    it("still picks the stronger card for a fresh config when a marker is left over", async (t) => {
      const { file } = await setup(t);
      fs.unlinkSync(file);
      assert.equal(await new SettingsStore(new ConfigFile(file)).migrateLegacyGpuOrder(gpus), true);
      assert.equal(load(file).mainGpu, 1);
    });
  });

  it("starts a fresh two-GPU config on the stronger card, once", async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-maingpu-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, "config.json");
    const store = new SettingsStore(new ConfigFile(file));
    const gpus = [
      { totalBytes: 16e9, name: "AMD Radeon RX 9060 XT", source: "sysfs:card0", llamaDeviceId: "Vulkan0" },
      { totalBytes: 16e9, name: "AMD Radeon RX 9070 XT", source: "sysfs:card1", llamaDeviceId: "Vulkan1" },
    ];
    // No llama.cpp ids yet (runtime not installed): the order is not final, wait.
    assert.equal(await store.migrateLegacyGpuOrder(gpus.map((g) => ({ ...g, llamaDeviceId: undefined }))), false);
    assert.equal(new ConfigFile(file).get().state.gpuOrderRevision, undefined);
    assert.equal(await store.migrateLegacyGpuOrder(gpus), true);
    assert.equal(store.getState().loadSettings.mainGpu, 1);
    await store.updateLoadSettings({ mainGpu: 0 });
    assert.equal(await store.migrateLegacyGpuOrder(gpus), false, "a later choice is the user's");
    assert.equal(store.getState().loadSettings.mainGpu, 0);
  });

  it("keeps a saved split and main GPU when the order did not change", async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-keepsplit-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, "config.json");
    const store = new SettingsStore(new ConfigFile(file));
    await store.updateLoadSettings({ mainGpu: 0, tensorSplit: "60,40" });
    const gpus = [
      { totalBytes: 16e9, name: "AMD Radeon RX 9060 XT", source: "sysfs:card0", llamaDeviceId: "Vulkan0" },
      { totalBytes: 16e9, name: "AMD Radeon RX 9070 XT", source: "sysfs:card1", llamaDeviceId: "Vulkan1" },
    ];
    assert.equal(await store.migrateLegacyGpuOrder(gpus), false);
    assert.equal(store.getState().loadSettings.mainGpu, 0);
    assert.equal(store.getState().loadSettings.tensorSplit, "60,40");
  });

  it("recovers an abandoned lock and releases a lock after a failed write", async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-lock-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, "config.json");
    fs.mkdirSync(file + ".lock");
    const stale = new Date(Date.now() - 30_000);
    fs.utimesSync(file + ".lock", stale, stale);
    const config = new ConfigFile(file);
    await config.setPreferences({ port: 9002 });
    const rename = t.mock.method(require("fs"), "renameSync", () => { throw new Error("write failed"); });
    await assert.rejects(config.setPreferences({ port: 9003 }), /write failed/);
    assert.equal(config.getPreferences().port, 9002, "failed writes do not update the cache");
    assert.equal(fs.existsSync(file + ".lock"), false);
    rename.mock.restore();
    await config.setPreferences({ port: 9004 });
    assert.equal(config.getPreferences().port, 9004);
  });

  it("announces a peer's edit that a local write absorbed, and keeps it", async () => {
    const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "llama-aio-config-")), "config.json");
    const config = new ConfigFile(file);
    await config.setPreferences({ port: 8742 } as never);

    // The TUI writes a new port; this window writes something else before its watcher fires.
    const peer = JSON.parse(fs.readFileSync(file, "utf8"));
    peer.app.port = 9000;
    fs.writeFileSync(file, JSON.stringify(peer, null, 2));

    const external: number[] = [];
    config.onDidChangeExternally((c) => external.push(c.app.port as number));
    await config.setPreferences({ launchMode: "background" } as never);

    assert.deepEqual(external, [9000], "the absorbed peer edit is announced once");
    assert.equal(config.getPreferences().port, 9000, "peer edit kept");
    assert.equal(config.getPreferences().launchMode, "background", "local edit applied");

    // A plain local write with nothing new on disk is not external.
    await config.setPreferences({ launchMode: "externalTerminal" } as never);
    assert.equal(external.length, 1);
    config.dispose();
  });
});

describe("a config.json that cannot be read", () => {
  const setup = (t: { after(fn: () => void): void }, text: string) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-broken-"));
    const file = path.join(dir, "config.json");
    fs.writeFileSync(file, text);
    const config = new ConfigFile(file);
    t.after(() => { config.dispose(); fs.rmSync(dir, { recursive: true, force: true }); });
    return { file, config };
  };

  it("is kept as config.json.bak before the first save replaces it", async (t) => {
    const broken = '{ "app": { "port": 9123, } }';
    const { file, config } = setup(t, broken);
    await config.ensureExists();
    assert.equal(config.unreadable, true);
    assert.equal(fs.readFileSync(file, "utf8"), broken, "opening it changes nothing");
    await config.setPreferences({ port: 9001 });
    assert.equal(fs.readFileSync(config.backupPath, "utf8"), broken);
    assert.equal(JSON.parse(fs.readFileSync(file, "utf8")).app.port, 9001);
    assert.equal(config.unreadable, false);
    await config.setPreferences({ port: 9002 });
    assert.equal(fs.readFileSync(config.backupPath, "utf8"), broken, "later saves keep the copy");
  });

  for (const name of ["config.json", "profiles.json"]) {
    it(`stops a save while another window's ${name} cannot be read`, async (t) => {
      const { file, config } = setup(t, JSON.stringify({ version: 1, app: { port: 9000 } }));
      const failing = path.join(path.dirname(file), name);
      const peer = new ConfigFile(file);
      t.after(() => peer.dispose());
      await peer.setPreferences({ port: 8888 });
      if (!fs.existsSync(failing)) fs.writeFileSync(failing, "{}");
      const before = [fs.readFileSync(file, "utf8"), fs.readFileSync(failing, "utf8")];

      const nodeFs = require("node:fs") as typeof fs;
      const read = nodeFs.readFileSync;
      const mocked = t.mock.method(nodeFs, "readFileSync", ((target: string, ...rest: []) => {
        if (target === failing) throw Object.assign(new Error("EIO: i/o error, read"), { code: "EIO" });
        return read(target, ...rest);
      }) as typeof read);
      await assert.rejects(config.setPreferences({ autoStart: true }), /could not be read: EIO/);
      await config.ensureExists();
      mocked.mock.restore();
      assert.deepEqual([fs.readFileSync(file, "utf8"), fs.readFileSync(failing, "utf8")], before);

      await config.setPreferences({ autoStart: true });
      const { app } = JSON.parse(fs.readFileSync(file, "utf8"));
      assert.deepEqual([app.port, app.autoStart], [8888, true], "a later save keeps both changes");
    });
  }

  it("is used again once it is corrected, without a copy", async (t) => {
    const { file, config } = setup(t, "{ nope");
    assert.equal(config.unreadable, true);
    fs.writeFileSync(file, JSON.stringify({ version: 1, app: { port: 9123 } }));
    await config.setPreferences({ autoStart: true });
    assert.equal(config.unreadable, false);
    assert.equal(config.getPreferences().port, 9123);
    assert.equal(fs.existsSync(config.backupPath), false);
  });
});

describe("extra server ports", () => {
  it("keeps whole ports once, and reads typed lists", async () => {
    const { normalizeServerPorts, parseServerPortList } = await import("../src/config");
    assert.deepEqual(normalizeServerPorts([8001, "9000", 8001, 0, 70000, 1.5, "x", null]), [8001, 9000]);
    assert.deepEqual(normalizeServerPorts("8001"), []);
    assert.deepEqual(parseServerPortList("8001, 9000 9100;9100"), { ports: [8001, 9000, 9100] });
    assert.deepEqual(parseServerPortList(""), { ports: [] });
    assert.deepEqual(parseServerPortList("8001, abc"), { invalid: "abc" });
    assert.deepEqual(parseServerPortList("70000"), { invalid: "70000" });
  });
});

describe("checkModelUpdates preference", () => {
  it("is on by default and only turns off for an explicit false", async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-modelupdates-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, "config.json");
    // A config written before the preference existed.
    fs.writeFileSync(file, JSON.stringify({ version: 1, app: { port: 9000 } }));
    assert.equal(new ConfigFile(file).getPreferences().checkModelUpdates, true);
    await new ConfigFile(file).accessor().update("checkModelUpdates", false);
    assert.equal(new ConfigFile(file).accessor().get<boolean>("checkModelUpdates"), false);
  });
});

describe("autoUpdateLlamaCpp preference", () => {
  it("is off by default and only turns on for an explicit true", async (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-config-autoupdate-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, "config.json");
    const config = new ConfigFile(file);
    await config.ensureExists();
    assert.equal(config.getPreferences().autoUpdateLlamaCpp, false);
    await config.accessor().update("autoUpdateLlamaCpp", true);
    assert.equal(new ConfigFile(file).accessor().get<boolean>("autoUpdateLlamaCpp"), true);
    // A hand-edited non-boolean value stays off.
    const raw = JSON.parse(fs.readFileSync(file, "utf8"));
    raw.app.autoUpdateLlamaCpp = "yes";
    fs.writeFileSync(file, JSON.stringify(raw));
    assert.equal(new ConfigFile(file).getPreferences().autoUpdateLlamaCpp, false);
  });
});
