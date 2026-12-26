import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { effectiveServerUiState } from "../src/types";

describe("effectiveServerUiState", () => {
  it("shows starting while a launch is in progress", () => {
    assert.deepEqual(effectiveServerUiState({ starting: true }), {
      starting: true,
      ready: false,
    });
  });

  it("keeps showing a reload while the old server still answers", () => {
    assert.deepEqual(
      effectiveServerUiState({ starting: true, running: true }),
      { starting: true, ready: false }
    );
    assert.deepEqual(
      effectiveServerUiState({ starting: true, httpReady: true }),
      { starting: true, ready: false }
    );
  });

  it("is ready once a server answers and no launch is in progress", () => {
    assert.deepEqual(effectiveServerUiState({ running: true }), { starting: false, ready: true });
    assert.deepEqual(effectiveServerUiState({ httpReady: true }), { starting: false, ready: true });
  });

  it("is stopped when nothing is up", () => {
    assert.deepEqual(effectiveServerUiState({}), { starting: false, ready: false });
  });
});
