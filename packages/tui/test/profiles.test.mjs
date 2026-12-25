// Switching settings profiles in the Load pane, against a real settings store.
//   npm test -w @llama-aio/tui
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { it } from "node:test";
import { ConfigFile, SettingsStore } from "@llama-aio/core";
import { switchProfile } from "../out/profiles.js";

/** Smallest GGUF header the metadata reader accepts. */
function modelGguf() {
  const u32 = (n) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
  const u64 = (n) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; };
  const str = (v) => Buffer.concat([u64(Buffer.byteLength(v)), Buffer.from(v)]);
  return Buffer.concat([u32(0x46554747), u32(3), u64(0), u64(2),
    str("general.architecture"), u32(8), str("llama"), str("llama.context_length"), u32(4), u32(262144), Buffer.alloc(64)]);
}

it("parks unsaved edits while stepping through the profiles", async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-tui-profiles-"));
  const config = new ConfigFile(path.join(dir, "config.json"));
  t.after(() => { config.dispose(); fs.rmSync(dir, { recursive: true, force: true }); });
  const store = new SettingsStore(config);
  const model = path.join(dir, "Alpha-Q4_K_M.gguf");
  fs.writeFileSync(model, modelGguf());
  await store.applySelectedModel(model, { cpuOnly: true });
  await store.updateLoadSettings({ contextLength: 32768 });
  const fast = await store.saveProfile("Fast", false);
  await store.updateLoadSettings({ contextLength: 98304 });
  await store.updateRequestSettings({ temperature: 0.2 });
  const agent = await store.saveProfile("Agent", true);
  await store.updateLoadSettings({ contextLength: 100352 });
  await store.updateRequestSettings({ temperature: 0.4 });
  const context = () => store.getState().loadSettings.contextLength;

  const parked = new Map();
  const go = (id) => switchProfile(store, parked, id, true);
  assert.equal(await go(agent.id), undefined, "already there");
  assert.match(await go("auto"), /^Profile Auto\. Unsaved edits to Agent come back/);
  assert.equal(await go(fast.id), "Profile Fast. F12 reloads the server.");
  assert.equal(context(), 32768);
  assert.match(await go(agent.id), /^Profile Agent, with your unsaved edits/);
  assert.equal(context(), 100352);
  assert.equal(store.getState().requestSettings.temperature, 0.4);
  assert.equal(store.getProfilesView().changes.length, 2);
  await store.revertProfile();
  await go(fast.id);
  await go(agent.id);
  assert.equal(context(), 98304, "nothing is parked after the edits were discarded");
  assert.match(await go("gone"), /no longer exists/);
});
