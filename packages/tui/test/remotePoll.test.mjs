// Remote polling must not repaint after the TUI has quit, even when a probe is
// still in flight. Runs on the compiled module (no terminal renderer needed).
//   npm test -w @llama-aio/tui
import assert from "node:assert/strict";
import { it } from "node:test";
import { createRemotePoller } from "../out/remotePoll.js";

function harness(remote = true) {
  const pending = [];
  let repaints = 0;
  const poller = createRemotePoller({
    isRemote: () => remote,
    refresh: () => new Promise((resolve, reject) => pending.push({ resolve, reject })),
    repaint: () => {
      repaints++;
    },
  });
  return { poller, pending, repaints: () => repaints };
}

const settle = () => new Promise((r) => setImmediate(r));

it("repaints once a probe settles", async () => {
  const h = harness();
  h.poller.poll();
  h.pending[0].resolve();
  await settle();
  assert.equal(h.repaints(), 1);
});

it("does not repaint when quitting with a probe still pending", async () => {
  const h = harness();
  h.poller.poll();
  h.poller.stop();
  h.pending[0].resolve();
  await settle();
  assert.equal(h.repaints(), 0);
  h.poller.poll();
  assert.equal(h.pending.length, 1, "no probe after stop");
});

it("survives a rejected probe and stays quiet after stop", async () => {
  const h = harness();
  h.poller.poll();
  h.poller.poll();
  h.pending[0].reject(new Error("offline"));
  await settle();
  assert.equal(h.repaints(), 1);
  h.poller.stop();
  h.pending[1].reject(new Error("offline"));
  await settle();
  assert.equal(h.repaints(), 1);
});

it("does not probe in local mode", () => {
  const h = harness(false);
  h.poller.poll();
  assert.equal(h.pending.length, 0);
});
