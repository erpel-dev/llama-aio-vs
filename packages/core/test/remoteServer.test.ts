import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import { describe, it, beforeEach, afterEach } from "node:test";
import {
  formatRemoteDiagnostics,
  parseLlamaMetrics,
  parseSlots,
  parseStrataMetrics,
  parseVllmMetrics,
  applyVllmThroughput,
  probeRemoteServer,
  type RemoteServerInfo,
  remoteLoadBusy,
  remoteSlotContext,
  remoteStateLabel,
  remoteStateUsable,
  RemoteServerMonitor,
  pickServedModel,
} from "../src/remoteServer";
import { legacyRemoteHostUrl } from "../src/settings";

describe("legacyRemoteHostUrl", () => {
  it("migrates a non-local host and leaves this machine alone", () => {
    assert.equal(legacyRemoteHostUrl("10.1.2.3", 8080, ["192.168.0.4"]), "http://10.1.2.3:8080");
    assert.equal(legacyRemoteHostUrl("127.0.0.1", 8080, []), undefined);
    assert.equal(legacyRemoteHostUrl("0.0.0.0", 8080, []), undefined);
    assert.equal(legacyRemoteHostUrl("192.168.0.4", 8080, ["192.168.0.4"]), undefined);
  });
});

it("uses reachability language for a preview and connection language after connecting", () => {
  assert.equal(remoteStateLabel("ready"), "Connected");
  assert.equal(remoteStateLabel("ready", { modelConfirmed: true }), "Reachable · model ready");
  for (const state of ["ready", "busy"] as const) {
    assert.equal(remoteStateLabel(state, { modelConfirmed: false }), "Reachable · model unconfirmed");
  }
  assert.equal(remoteStateLabel("limited", { modelConfirmed: true }), "Reachable · limited capabilities");
  assert.equal(remoteStateLabel("limited", { modelConfirmed: false }), "Reachable · model unconfirmed");
  assert.equal(remoteStateLabel("auth", { modelConfirmed: false }), "API key required");
});

describe("probeRemoteServer", () => {
  let server: Server;
  let base = "";
  let mode = "ready";
  let modelOverrides: Record<string, unknown>;
  let nativeBody: unknown;
  let nativeStatus: number;
  let seenPaths: string[];
  let modelsBody: unknown;

  beforeEach(() => {
    modelOverrides = {};
    nativeBody = undefined;
    nativeStatus = 200;
    seenPaths = [];
    modelsBody = undefined;
  });

  afterEach(async () => {
    if (server) {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });

  async function listen() {
    server = createServer((req, res) => {
      const path = req.url || "";
      seenPaths.push(path);
      if (mode === "desktop") {
        res.setHeader("access-control-allow-headers", "content-type, authorization, x-strata-client");
      }
      if (mode === "desktop" && path === "/api/health") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ ok: true, backend: { kind: "native" }, engine: {} }));
        return;
      }
      if (path === "/api/native" && nativeBody !== undefined) {
        res.writeHead(nativeStatus, { "content-type": "application/json" });
        res.end(JSON.stringify(nativeBody));
        return;
      }
      if (mode === "loading" && path === "/health") {
        res.writeHead(503);
        res.end('{"error":{"message":"Loading model"}}');
        return;
      }
      if (mode === "no-health" && path === "/health") {
        res.writeHead(404);
        res.end("nope");
        return;
      }
      if (path === "/health") {
        res.writeHead(200);
        res.end(mode === "desktop" ? "<!doctype html><html>Strata Desktop</html>" : '{"status":"ok"}');
        return;
      }
      if (path === "/v1/models") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify(modelsBody ?? {
            data: [
              {
                id: mode === "desktop" ? "q2_0" : "qwythos-9b.gguf",
                owned_by: mode === "desktop" ? "strata" : undefined,
                meta: { size: 1000, n_params: 9e9, n_ctx_train: 1048576,
                  ...(mode === "desktop" ? { label: "Qwen3.8-Flash-Next Q2_0" } : {}) },
                max_model_len: 32768,
                ...modelOverrides,
              },
            ],
          })
        );
        return;
      }
      if (path === "/slots") {
        if (mode === "slots-off" || mode === "ready" || mode === "metrics-only" || mode === "vllm") {
          res.writeHead(mode === "slots-off" ? 501 : 404);
          res.end('{"error":{"message":"This server does not support metrics endpoint."}}');
          return;
        }
        const busy = mode === "busy" || mode === "queued" ? (mode === "queued" ? 1 : 4) : 0;
        const total = mode === "busy" ? 4 : 2;
        const slots = Array.from({ length: total }, (_, id) => ({
          id,
          is_processing: id < busy,
          prompt: "secret prompt text",
          n_ctx: 32768,
        }));
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify(slots));
        return;
      }
      if (path === "/metrics") {
        if (mode === "vllm") {
          res.writeHead(200, { "content-type": "text/plain" });
          res.end(
            [
              "# HELP vllm:num_requests_running Number of requests in model execution batches.",
              "# TYPE vllm:num_requests_running gauge",
              'vllm:num_requests_running{model_name="org/model-a"} 5',
              'vllm:num_requests_running{model_name="org/model-b"} 3',
              'vllm:num_requests_waiting{model_name="org/model-a"} 1',
              'vllm:generation_tokens_total{model_name="org/model-a"} 1000',
              'vllm:prompt_tokens_total{model_name="org/model-a"} 4000',
              "vllm:e2e_request_latency_seconds_bucket{le=\"1.0\"} 4",
            ].join("\n")
          );
          return;
        }
        if (mode !== "busy" && mode !== "queued" && mode !== "metrics-only") {
          res.writeHead(501);
          res.end('{"error":{"message":"This server does not support metrics endpoint."}}');
          return;
        }
        const deferred = mode === "busy" ? 3 : mode === "queued" ? 2 : 0;
        const processing = mode === "busy" ? 4 : mode === "queued" ? 1 : 0;
        res.writeHead(200, { "content-type": "text/plain" });
        res.end(
          [
            "# HELP llamacpp:predicted_tokens_seconds Average generation throughput in tokens/s.",
            "# TYPE llamacpp:predicted_tokens_seconds gauge",
            `llamacpp:predicted_tokens_seconds ${mode === "busy" ? 61 : 0}`,
            `llamacpp:prompt_tokens_seconds ${mode === "busy" ? 1900 : 0}`,
            `llamacpp:requests_processing{job="llama"} ${processing}`,
            `llamacpp:requests_deferred ${deferred}`,
            "llamacpp:kv_cache_usage_ratio 0.42",
            "llamacpp:prompt_tokens_total 100",
          ].join("\n")
        );
        return;
      }
      if (mode === "llama-swap" && path.startsWith("/props")) {
        // llama-swap answers /props only for a named model, from that model's backend.
        const named = path === "/props?model=coder&autoload=false";
        res.writeHead(named ? 200 : 400, { "content-type": "application/json" });
        res.end(named ? JSON.stringify({ model_path: "/models/Qwen4-35B-A3B-UD-Q4_K_M.gguf", total_slots: 1 }) : '{"error":"model required"}');
        return;
      }
      if (path === "/props") {
        if (mode === "desktop") {
          res.writeHead(200, { "content-type": "text/html" });
          res.end("<!doctype html><html>Strata Desktop</html>");
          return;
        }
        if (mode === "auth" || mode === "limited" || mode === "vllm") {
          res.writeHead(mode === "auth" ? 401 : 404);
          res.end(mode === "auth" ? "unauthorized" : "missing");
          return;
        }
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            default_generation_settings: { n_ctx: 65536 },
            total_slots: 2,
            model_path: "/srv/models/qwythos-9b.gguf",
            model_alias: "qwythos-9b",
            build_info: "b10517-abc",
            modalities: { vision: true },
            chat_template_caps: { reasoning_effort_levels: ["low", "xhigh"] },
          })
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const addr = server.address();
    if (!addr || typeof addr === "string") {
      throw new Error("no port");
    }
    base = `http://127.0.0.1:${addr.port}`;
  }

  it("retains template reasoning levels from /props", async () => {
    await listen();
    const info = await probeRemoteServer(base);
    assert.deepEqual(info.chatTemplateCaps?.reasoning_effort_levels, ["low", "xhigh"]);
  });

  it("takes effort levels from Radiance's model card when /props lists none, or is missing", async () => {
    modelOverrides = { owned_by: "radiance", capabilities: { reasoning_efforts: ["none", "minimal", "low", "high", "max"] } };
    await listen();
    // This fixture's /props names its own levels, which win.
    assert.deepEqual((await probeRemoteServer(base)).chatTemplateCaps?.reasoning_effort_levels, ["low", "xhigh"]);
    mode = "limited";
    assert.deepEqual((await probeRemoteServer(base)).chatTemplateCaps?.reasoning_effort_levels, ["low", "high", "max"]);
    modelOverrides = { owned_by: "radiance", capabilities: { reasoning_efforts: null } };
    // Known to have no fixed levels, unlike a server that reports nothing.
    assert.deepEqual((await probeRemoteServer(base)).chatTemplateCaps, { reasoning_effort_levels: [] });
    mode = "ready";
  });

  it("takes Hy4 effort levels from Strata Desktop's engine metrics", async () => {
    mode = "desktop";
    modelOverrides = { id: "hy4-flash-q4_k_m", meta: { label: "Tencent Hy4.1-Flash Q4_K_M" } };
    nativeBody = { instances: [{ id: "a", apiModelId: "hy4-flash-q4_k_m", status: "ready", vision: false,
      metrics: { engine: { max_context: 65536, reasoning_efforts: ["no_think", "low", "high", "max"] } } }] };
    await listen();
    assert.deepEqual((await probeRemoteServer(base)).chatTemplateCaps?.reasoning_effort_levels, ["low", "high", "max"]);
    mode = "ready";
  });

  it("reads a llama.cpp server as ready", async () => {
    mode = "ready";
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.state, "ready");
    assert.equal(info.isLlamaCpp, true);
    assert.equal(info.modelId, "qwythos-9b.gguf");
    assert.equal(info.modelAlias, "qwythos-9b");
    assert.equal(info.modelName, undefined);
    assert.equal(info.slotContext, 65536);
    assert.equal(info.vision, true);
    assert.equal(info.servedContext, 32768);
    assert.equal(remoteStateUsable(info.state), true);
    assert.equal(remoteSlotContext(info), 65536);
    assert.equal(info.slotsBusy, undefined);
    const slots = info.probes.find((p) => p.path === "/slots");
    const metrics = info.probes.find((p) => p.path === "/metrics");
    assert.equal(slots?.ok, null);
    assert.match(slots?.detail || "", /--slots/);
    assert.equal(metrics?.ok, null);
    assert.match(metrics?.detail || "", /--metrics/);
  });

  it("reads the GGUF behind a loaded llama-swap model from its backend's /props, without starting one", async () => {
    mode = "llama-swap";
    const card = { id: "coder", object: "model", owned_by: "llama-swap", name: "Coder (Q4)",
      meta: { llamaswap: { aliases: ["code-model"], type: "model" } } };
    modelsBody = { object: "list", data: [{ ...card, id: "chat", status: { value: "unloaded" } }, { ...card, status: { value: "loaded" } }] };
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.modelId, "coder");
    assert.equal(info.modelName, "Coder (Q4)");
    assert.deepEqual(info.modelAliases, ["code-model"]);
    assert.equal(info.modelPath, "/models/Qwen4-35B-A3B-UD-Q4_K_M.gguf");
    assert.equal(info.isLlamaCpp, false, "the other llama-server routes still need a model name");
    assert.ok(seenPaths.includes("/props?model=coder&autoload=false"));
    assert.deepEqual(info.probes.find(p => p.path === "/props?model"),
      { path: "/props?model", ok: true, status: 200, detail: "coder: Qwen4-35B-A3B-UD-Q4_K_M.gguf" });

    await new Promise<void>((resolve) => server.close(() => resolve()));
    seenPaths = [];
    modelsBody = { object: "list", data: [{ ...card, status: { value: "unloaded" } }] };
    await listen();
    const idle = await probeRemoteServer(base);
    assert.equal(idle.modelPath, undefined);
    assert.equal(seenPaths.some(p => p.startsWith("/props?")), false, "an unloaded model is not asked for, so it is not started");
  });

  it("keeps a model card's checkpoint apart from llama-server's model_path", async () => {
    mode = "limited";
    for (const [card, checkpoint] of [
      [{ id: "coder", owned_by: "vllm", root: "Qwen/Qwen4-35B-A3B" }, "Qwen/Qwen4-35B-A3B"],
      [{ id: "flashnext", owned_by: "radiance", root: "/models/qwen3.8-next-flash-iqr-v4.rad" }, "/models/qwen3.8-next-flash-iqr-v4.rad"],
      [{ id: "user.mine", owned_by: "lemonade", checkpoint: "unsloth/Qwen3-8B-GGUF:Q4_1" }, "unsloth/Qwen3-8B-GGUF:Q4_1"],
      [{ id: "Llama 3.2 1B Instruct", owned_by: "humanity", root: "Llama 3.2 1B Instruct" }, undefined],
    ] as const) {
      modelsBody = { object: "list", data: [card] };
      await listen();
      const info = await probeRemoteServer(base);
      assert.equal(info.modelCheckpoint, checkpoint, card.id);
      assert.equal(info.servedBy, card.owned_by, card.id);
      assert.equal(info.modelPath, undefined, "the sidebar never treats a remote checkpoint as a local file");
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
    server = undefined as unknown as Server;
  });

  it("retains alias identities and fork labels without treating every provider as Strata", async () => {
    mode = "limited";
    modelOverrides = { id: "private-alias", alias_of: "glm-5.3-flash", aliases: [null, "glm-5.3-flash"],
      owned_by: "project-maya", meta: { label: "GLM-5.3-Flash", aliases: ["glm-5.3-flash", 123] } };
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.modelId, "private-alias");
    assert.equal(info.modelAlias, "glm-5.3-flash");
    assert.deepEqual(info.modelAliases, ["glm-5.3-flash"]);
    assert.equal(info.modelName, "GLM-5.3-Flash");
    assert.equal(seenPaths.includes("/api/native"), false);
  });

  it("retains Strata Desktop's family label for an opaque API ID without /props", async () => {
    mode = "desktop";
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.modelId, "q2_0");
    assert.equal(info.modelName, "Qwen3.8-Flash-Next Q2_0");
    assert.equal(info.modelAlias, undefined);
    assert.equal(info.state, "limited");
    assert.equal(remoteStateUsable(info.state), true);
  });

  function useStrataDesktop() {
    mode = "desktop";
    modelOverrides = { max_model_len: undefined, meta: { instanceId: "target", n_ctx_train: 1048576 } };
  }

  for (const field of ["n_ctx", "context"]) {
    it(`uses the served 256K context from model metadata ${field}`, async () => {
      useStrataDesktop();
      modelOverrides.meta = { [field]: 262144 };
      await listen();
      const info = await probeRemoteServer(base);
      assert.equal(remoteSlotContext(info), 262144);
      // The context needs no management route, but vision still comes from /api/native.
      assert.equal(seenPaths.includes("/api/native"), true);
      assert.equal(info.probes.find(p => p.path === "/api/native")?.ok, null);
    });
  }

  it("uses the matching Strata engine's runtime context instead of stale configuration or another model", async () => {
    useStrataDesktop();
    nativeBody = { instances: [
      { id: "other", apiModelId: "other-model", status: "ready", metrics: { engine: { max_context: 8192 } } },
      { id: "target", apiModelId: "q2_0", status: "ready", context: 65536,
        metrics: { engine: { max_context: 262144 } }, requests: [{ prompt: "never retain" }] },
    ] };
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(remoteSlotContext(info), 262144);
    assert.equal(info.state, "limited");
    assert.equal(info.probes.find(p => p.path === "/api/native")?.ok, true);
    assert.equal(JSON.stringify(info).includes("never retain"), false);
    assert.match(formatRemoteDiagnostics(info, { url: base, hasApiKey: false }), /Served context: 262144/);
  });

  for (const instance of [
    { id: "other", apiModelId: "q2_0", status: "ready", metrics: { engine: { max_context: 262144 } } },
    { id: "target", apiModelId: "other-model", status: "ready", metrics: { engine: { max_context: 262144 } } },
    { id: "target", apiModelId: "q2_0", status: "loading", metrics: { engine: { max_context: 262144 } } },
    ...[undefined, 0, -1, 1.5, "262144"].map(n => ({ id: "target", apiModelId: "q2_0", status: "ready", context: 1048576,
      metrics: { engine: { max_context: n } } })),
  ]) {
    it(`ignores unmatched or invalid runtime context: ${JSON.stringify(instance)}`, async () => {
      useStrataDesktop();
      nativeBody = { instances: [instance] };
      await listen();
      const info = await probeRemoteServer(base);
      assert.equal(remoteSlotContext(info), 32768);
      assert.equal(info.state, "limited");
    });
  }

  it("keeps chat usable when the optional Strata runtime endpoint requires different access", async () => {
    useStrataDesktop();
    nativeBody = { error: "private runtime details" };
    nativeStatus = 401;
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(remoteStateUsable(info.state), true);
    assert.equal(remoteSlotContext(info), 32768);
    assert.equal(JSON.stringify(info).includes("private runtime details"), false);
  });

  it("reads picture support from the matching Strata engine because /props is the app's HTML", async () => {
    useStrataDesktop();
    nativeBody = { instances: [
      { id: "other", apiModelId: "other-model", status: "ready", vision: true },
      { id: "target", apiModelId: "q2_0", status: "ready", vision: true,
        metrics: { engine: { max_context: 262144, images: true } } },
    ] };
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.isLlamaCpp, false);
    assert.equal(info.vision, true);
    assert.equal(remoteSlotContext(info), 262144);
    assert.match(info.probes.find(p => p.path === "/api/native")?.detail || "", /vision/);
  });

  it("asks Strata for picture support even when the context came from /v1/models", async () => {
    useStrataDesktop();
    modelOverrides.meta = { instanceId: "target", context: 262144 };
    nativeBody = { instances: [
      { id: "target", apiModelId: "q2_0", status: "ready", metrics: { engine: { images: true } } },
    ] };
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.vision, true);
    assert.equal(remoteSlotContext(info), 262144);
  });

  it("keeps vision off when the Strata engine has no picture reader", async () => {
    useStrataDesktop();
    nativeBody = { instances: [
      { id: "target", apiModelId: "q2_0", status: "ready", vision: false,
        metrics: { engine: { max_context: 262144, images: false } } },
    ] };
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.vision, false);
    assert.match(formatRemoteDiagnostics(info, { url: base, hasApiKey: false }), /Vision: no/);
  });

  it("does not use training limits or query Strata management routes for other servers", async () => {
    useStrataDesktop();
    modelOverrides.owned_by = "another-provider";
    modelOverrides.meta = { context: 262144, n_ctx_train: 1048576 };
    await listen();
    assert.equal(remoteSlotContext(await probeRemoteServer(base)), 32768);
    assert.equal(seenPaths.includes("/api/native"), false);
  });

  it("announces served-context changes so the Copilot picker refreshes after a context reload", async () => {
    useStrataDesktop();
    modelOverrides.meta = { context: 262144 };
    await listen();
    const monitor = new RemoteServerMonitor(() => base);
    const limits: number[] = [];
    monitor.onDidChange(info => limits.push(remoteSlotContext(info)));
    try {
      await monitor.refresh(true);
      modelOverrides.meta = { context: 131072 };
      await monitor.refresh(true);
      assert.deepEqual(limits, [262144, 131072]);
    } finally {
      monitor.dispose();
    }
  });

  it("keeps the last runtime context when telemetry disappears from the same loaded Strata engine", async () => {
    useStrataDesktop();
    const instance = { id: "target", apiModelId: "q2_0", status: "ready", loadedAt: "2026-10-25T16:00:00Z",
      context: 65536, metrics: { engine: { max_context: 262144 } } as unknown };
    nativeBody = { instances: [instance] };
    await listen();
    const monitor = new RemoteServerMonitor(() => base);
    const limits: number[] = [];
    monitor.onDidChange(info => limits.push(remoteSlotContext(info)));
    try {
      assert.equal(remoteSlotContext(await monitor.refresh(true)), 262144);
      // Strata's native-control poll clears metrics on any failed engine/MCP request.
      instance.metrics = null;
      const missing = await monitor.refresh(true);
      assert.equal(remoteSlotContext(missing), 262144);
      assert.match(formatRemoteDiagnostics(missing, { url: base, hasApiKey: false }), /last reported context 262144 \(same loaded engine\)/);
      assert.deepEqual(limits, [262144]);
      // A valid lower runtime value always replaces the remembered limit.
      instance.metrics = { engine: { max_context: 131072 } };
      assert.equal(remoteSlotContext(await monitor.refresh(true)), 131072);
      assert.deepEqual(limits, [262144, 131072]);
    } finally {
      monitor.dispose();
    }
  });

  it("recovers runtime context and profile identity when Desktop's model list is temporarily empty", async () => {
    useStrataDesktop();
    modelsBody = { data: [] };
    nativeBody = { instances: [{ id: "target", apiModelId: "unsloth-ud-iq4_xs", status: "ready",
      label: "Qwen3.8-Flash-Next (Unsloth) UD-IQ4_XS", aliases: ["qwen3.8-flash-next-unsloth-ud-iq4_xs"],
      loadedAt: "2026-10-25T16:00:00Z", context: 65536, metrics: { engine: { max_context: 262144 } } }] };
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.state, "limited");
    assert.equal(info.modelId, "unsloth-ud-iq4_xs");
    assert.equal(info.modelName, "Qwen3.8-Flash-Next (Unsloth) UD-IQ4_XS");
    assert.deepEqual(info.modelAliases, ["qwen3.8-flash-next-unsloth-ud-iq4_xs"]);
    assert.equal(remoteSlotContext(info), 262144);
  });

  for (const outage of ["empty", "loading", "down"]) {
    it(`keeps the previous model/context during a Strata ${outage} interval and accepts a smaller context on recovery`, async () => {
      useStrataDesktop();
      const instance = { id: "target", apiModelId: "q2_0", label: "Qwen3.8-Flash-Next Q2_0",
        status: "ready", loadedAt: "2026-10-25T16:00:00Z", metrics: { engine: { max_context: 262144 } } };
      nativeBody = { instances: [instance] };
      await listen();
      const monitor = new RemoteServerMonitor(() => base);
      try {
        const first = await monitor.refresh(true);
        assert.equal(remoteSlotContext(first), 262144);
        modelsBody = { data: [] };
        nativeBody = { instances: outage === "loading" ? [{ ...instance, status: "loading", metrics: null }] : [] };
        if (outage === "down") mode = "loading";
        const missing = await monitor.refresh(true);
        assert.equal(missing?.state, outage === "empty" ? "no-model" : "loading");
        assert.equal(remoteStateUsable(missing?.state), false);
        assert.equal(missing?.modelId, first?.modelId);
        assert.equal(missing?.modelName, first?.modelName);
        assert.equal(remoteSlotContext(missing), 262144);
        assert.equal(missing?.lastKnownModel, true);
        assert.match(formatRemoteDiagnostics(missing, { url: base, hasApiKey: false }), /last known/);
        mode = "desktop";
        modelsBody = undefined;
        instance.loadedAt = "2026-10-25T16:01:00Z";
        instance.metrics.engine.max_context = 65536;
        nativeBody = { instances: [instance] };
        const recovered = await monitor.refresh(true);
        assert.equal(remoteSlotContext(recovered), 65536);
        assert.equal(recovered?.lastKnownModel, undefined);
        assert.equal(remoteStateUsable(recovered?.state), true);
      } finally {
        monitor.dispose();
      }
    });
  }

  it("does not pick an arbitrary model from multiple ready engines when /v1/models is empty", async () => {
    useStrataDesktop();
    modelsBody = { data: [] };
    nativeBody = { instances: ["first", "second"].map(id => ({ id, apiModelId: id, status: "ready",
      metrics: { engine: { max_context: 262144 } } })) };
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.modelId, undefined);
    assert.equal(info.servedContext, undefined);
  });

  for (const change of ["reload", "instance", "model", "no timestamp", "loading", "unavailable"]) {
    it(`does not reuse an old Strata context after ${change}`, async () => {
      useStrataDesktop();
      const instance: Record<string, unknown> = { id: "target", apiModelId: "q2_0", status: "ready",
        loadedAt: "2026-10-25T16:00:00Z", metrics: { engine: { max_context: 262144 } } };
      nativeBody = { instances: [instance] };
      await listen();
      const monitor = new RemoteServerMonitor(() => base);
      try {
        assert.equal(remoteSlotContext(await monitor.refresh(true)), 262144);
        instance.metrics = null;
        if (change === "reload") instance.loadedAt = "2026-10-25T16:01:00Z";
        if (change === "instance") instance.id = "replacement";
        if (change === "model") instance.apiModelId = "other-model";
        if (change === "no timestamp") delete instance.loadedAt;
        if (change === "loading") instance.status = "loading";
        if (change === "unavailable") nativeStatus = 503;
        assert.equal(remoteSlotContext(await monitor.refresh(true)), 32768);
        instance.metrics = { engine: { max_context: 65536 } };
        instance.id = "target";
        instance.apiModelId = "q2_0";
        instance.status = "ready";
        nativeStatus = 200;
        assert.equal(remoteSlotContext(await monitor.refresh(true)), 65536);
      } finally {
        monitor.dispose();
      }
    });
  }

  it("marks every slot busy and keeps the queue from /metrics", async () => {
    mode = "busy";
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.state, "busy");
    assert.equal(remoteStateUsable(info.state), true);
    assert.equal(remoteStateLabel(info.state), "Connected · busy");
    assert.equal(info.slotsBusy, 4);
    assert.equal(info.slotsTotal, 4);
    assert.equal(info.requestsDeferred, 3);
    assert.equal(info.serverGenTokPerSec, 61);
    assert.equal(info.serverPromptTokPerSec, 1900);
    assert.equal(JSON.stringify(info).includes("secret prompt"), false);
  });

  it("is busy when requests are queued even if a slot is free", async () => {
    mode = "queued";
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.state, "busy");
    assert.equal(info.slotsBusy, 1);
    assert.equal(info.slotsTotal, 2);
    assert.equal(info.requestsDeferred, 2);
  });

  it("stays ready when /slots and /metrics are turned off", async () => {
    mode = "slots-off";
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.state, "ready");
    assert.equal(info.slotsBusy, undefined);
    assert.equal(info.probes.find((p) => p.path === "/slots")?.status, 501);
  });

  it("uses /metrics processing when /slots is off", async () => {
    mode = "metrics-only";
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.state, "ready");
    assert.equal(info.slotsBusy, 0);
    assert.equal(info.slotsTotal, 2);
    assert.equal(info.serverGenTokPerSec, 0);
  });

  it("turns a 401 on /props into auth while keeping the public model name", async () => {
    mode = "auth";
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.state, "auth");
    assert.equal(info.modelId, "qwythos-9b.gguf");
    assert.equal(remoteStateUsable(info.state), false);
  });

  it("reads vLLM Prometheus metrics on a server without /props", async () => {
    mode = "vllm";
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.state, "limited");
    assert.equal(info.isLlamaCpp, false);
    assert.equal(info.requestsProcessing, 8);
    assert.equal(info.requestsDeferred, 1);
    assert.equal(info.vllmGenerationTokensTotal, 1000);
    assert.equal(info.vllmPromptTokensTotal, 4000);
    assert.equal(info.serverGenTokPerSec, undefined);
    assert.equal(info.probes.find((p) => p.path === "/metrics")?.ok, true);
    assert.equal(info.probes.find((p) => p.path === "/slots")?.ok, null);
  });

  it("treats a server without /props as limited and uses max_model_len", async () => {
    mode = "limited";
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.state, "limited");
    assert.equal(info.isLlamaCpp, false);
    assert.equal(remoteSlotContext(info), 32768);
    assert.equal(remoteStateUsable(info.state), true);
  });

  it("maps /health 503 to loading", async () => {
    mode = "loading";
    await listen();
    const info = await probeRemoteServer(base);
    assert.equal(info.state, "loading");
  });

  it("redacts the API key in diagnostics", () => {
    const text = formatRemoteDiagnostics(
      { url: "http://box:8080", state: "ready", checkedAt: 1, isLlamaCpp: true, probes: [], modelId: "m" },
      { url: "http://box:8080", label: "box", hasApiKey: true }
    );
    assert.match(text, /redacted/);
    assert.doesNotMatch(text, /sk-|secret|Bearer/);
  });

  it("includes slot load in diagnostics and not slot prompt text", () => {
    const text = formatRemoteDiagnostics(
      {
        url: "http://box:8080",
        state: "busy",
        checkedAt: 1,
        isLlamaCpp: true,
        probes: [],
        slotsBusy: 4,
        slotsTotal: 4,
        requestsDeferred: 3,
        serverGenTokPerSec: 61,
      },
      { url: "http://box:8080", hasApiKey: false }
    );
    assert.match(text, /Slots busy: 4\/4/);
    assert.match(text, /Queued: 3/);
    assert.match(text, /Server gen: 61 tok\/s/);
    assert.doesNotMatch(text, /prompt text/i);
  });
});

describe("RemoteServerMonitor and a probe that is out of date", () => {
  const setup = async (t: { after(fn: () => Promise<void>): void }) => {
    let model = "old";
    let hold: Promise<void> | undefined;
    let entered!: () => void;
    const held = new Promise<void>((r) => (entered = r));
    const server = createServer(async (req, res) => {
      // The answer is decided when the request arrives, like a rejected old key.
      const name = model;
      if (hold) { entered(); await hold; }
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify(req.url === "/v1/models" ? { data: [{ id: name }] } : { status: "ok" }));
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const url = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
    const monitor = new RemoteServerMonitor(() => url);
    let release!: () => void;
    hold = new Promise<void>((r) => (release = r));
    t.after(async () => {
      release();
      monitor.dispose();
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    });
    return { monitor, held, release, answerAs(name: string) { model = name; hold = undefined; } };
  };

  it("does not let an answer from before reset() replace the new one", async (t) => {
    const s = await setup(t);
    const seen: Array<string | undefined> = [];
    s.monitor.onDidChange((info) => seen.push(info.modelId));
    const old = s.monitor.refresh(true);
    await s.held;
    s.answerAs("new");
    s.monitor.reset();
    assert.equal((await s.monitor.refresh(true))?.modelId, "new");
    s.release();
    assert.equal((await old)?.modelId, "new", "whoever waited for the old probe gets the current answer");
    assert.equal(s.monitor.current()?.modelId, "new");
    assert.deepEqual(seen, ["new"]);
  });

  it("starts a full probe for a forced refresh instead of joining a routine one", async (t) => {
    const s = await setup(t);
    const routine = s.monitor.refresh();
    await s.held;
    s.answerAs("new");
    assert.equal((await s.monitor.refresh(true))?.modelId, "new");
    s.release();
    await routine;
    assert.equal(s.monitor.current()?.modelId, "new");
  });
});

describe("slot and metrics parsers", () => {
  it("counts is_processing and drops prompt text", () => {
    const parsed = parseSlots(
      JSON.stringify([
        { id: 0, is_processing: true, prompt: "do not keep" },
        { id: 1, is_processing: false, prompt: "also secret" },
      ])
    );
    assert.deepEqual(parsed, { busy: 1, total: 2 });
    assert.equal(parseSlots('{"error":{"message":"off"}}'), undefined);
    assert.equal(parseSlots("not json"), undefined);
  });

  it("reads the four gauges and ignores the rest", () => {
    const parsed = parseLlamaMetrics(
      [
        "# HELP llamacpp:requests_deferred queued",
        "llamacpp:requests_deferred 3",
        "llamacpp:requests_processing 4",
        "llamacpp:predicted_tokens_seconds 61.2",
        "llamacpp:prompt_tokens_seconds 1900",
        "llamacpp:kv_cache_tokens 100",
        "llamacpp:predicted_tokens_seconds NaN",
      ].join("\n")
    );
    assert.equal(parsed?.requestsDeferred, 3);
    assert.equal(parsed?.requestsProcessing, 4);
    assert.equal(parsed?.serverGenTokPerSec, 61.2);
    assert.equal(parsed?.serverPromptTokPerSec, 1900);
    assert.equal("kv" in (parsed || {}), false);
  });

  it("reads Strata's JSON metrics and ignores request history", () => {
    const idle = parseStrataMetrics(
      JSON.stringify({
        live: { state: "idle", queued: 0, tok_s: null, tok_s_mean: null, prefill_tok_s_mean: null },
        totals: { prompt_tokens: 1000, reused: 400, output_tokens: 200, prompt_ms: 2000, decode_ms: 4000 },
        requests: [{ input: "do not keep", output: "secret" }],
      })
    );
    assert.equal(idle?.requestsDeferred, 0);
    assert.equal(idle?.requestsProcessing, 0);
    assert.equal(idle?.serverGenTokPerSec, 50);
    assert.equal(idle?.serverPromptTokPerSec, 300);
    assert.equal(JSON.stringify(idle).includes("secret"), false);

    const live = parseStrataMetrics(
      JSON.stringify({
        live: { state: "generating", queued: 2, tok_s: 61, prefill_tok_s_mean: null, running: 1 },
        totals: { prompt_tokens: 1000, reused: 0, output_tokens: 10, prompt_ms: 1000, decode_ms: 1000 },
      })
    );
    assert.equal(live?.requestsDeferred, 2);
    assert.equal(live?.requestsProcessing, 1);
    assert.equal(live?.serverGenTokPerSec, 61);
    assert.equal(live?.serverPromptTokPerSec, 1000);
    assert.equal(parseStrataMetrics("not json"), undefined);
    assert.equal(parseStrataMetrics('{"error":{"message":"off"}}'), undefined);
  });

  it("sums vLLM series and keeps token totals out of the tok/s fields", () => {
    const parsed = parseVllmMetrics(
      [
        'vllm:num_requests_running{model_name="a"} 5',
        'vllm:num_requests_running{model_name="b"} 3',
        'vllm:num_requests_waiting{model_name="a"} 2',
        "vllm:generation_tokens_total 27453",
        "vllm:prompt_tokens_total 9000",
        'vllm:e2e_request_latency_seconds_bucket{le="1.0"} 4',
        "vllm:avg_generation_throughput_toks_per_s 40",
      ].join("\n")
    );
    assert.equal(parsed?.requestsProcessing, 8);
    assert.equal(parsed?.requestsDeferred, 2);
    assert.equal(parsed?.generationTokensTotal, 27453);
    assert.equal(parsed?.promptTokensTotal, 9000);
    assert.equal(parsed?.serverGenTokPerSec, 40);
    assert.equal(parseVllmMetrics("# just a comment\n"), undefined);
  });

  it("turns two vLLM counter scrapes into tok/s", () => {
    const prev: RemoteServerInfo = {
      url: "http://vllm:8000",
      state: "limited",
      checkedAt: 0,
      isLlamaCpp: false,
      probes: [],
      vllmGenerationTokensTotal: 1000,
      vllmPromptTokensTotal: 5000,
      vllmMetricsAt: 0,
    };
    const next: RemoteServerInfo = {
      ...prev,
      checkedAt: 15_000,
      vllmGenerationTokensTotal: 1180,
      vllmPromptTokensTotal: 6500,
      vllmMetricsAt: 15_000,
    };
    applyVllmThroughput(prev, next);
    assert.equal(next.serverGenTokPerSec, 12);
    assert.equal(next.serverPromptTokPerSec, 100);
    const reset = { ...next, vllmGenerationTokensTotal: 10, serverGenTokPerSec: undefined, serverPromptTokPerSec: undefined };
    applyVllmThroughput(next, reset);
    assert.equal(reset.serverGenTokPerSec, undefined);
    const kept = { ...next, serverGenTokPerSec: 40, vllmGenerationTokensTotal: 2000 };
    applyVllmThroughput(next, kept);
    assert.equal(kept.serverGenTokPerSec, 40);
  });

  it("treats a full slot set or a queue as busy", () => {
    assert.equal(remoteLoadBusy({ slotsBusy: 4, slotsTotal: 4 }), true);
    assert.equal(remoteLoadBusy({ slotsBusy: 1, slotsTotal: 4, requestsDeferred: 2 }), true);
    assert.equal(remoteLoadBusy({ slotsBusy: 0, slotsTotal: 4, requestsDeferred: 0 }), false);
    assert.equal(remoteLoadBusy({}), false);
  });
});

describe("pickServedModel", () => {
  it("prefers the loaded model of a llama-server router over the first entry", () => {
    // Shape of llama-server --models-dir /v1/models after a chat with the second model.
    const data = [
      { id: "LFM3-1.7B-QAD-Q4_0", status: { value: "unloaded" } },
      { id: "Qwen3.5-2B-Q4_K_M", status: { value: "loaded" } },
    ];
    assert.equal(pickServedModel(data)?.id, "Qwen3.5-2B-Q4_K_M");
    const mixed: Array<{ id: string; status?: unknown }> = [{ id: "a", status: { value: "unloaded" } }, { id: "b", status: "loading" }];
    assert.equal(pickServedModel(mixed)?.id, "b");
    // Single-model servers (no status) and an all-unloaded router keep the first entry.
    assert.equal(pickServedModel<{ id: string; status?: unknown }>([{ id: "only" }])?.id, "only");
    assert.equal(pickServedModel([{ id: "x", status: { value: "unloaded" } }, { id: "y", status: { value: "unloaded" } }])?.id, "x");
    assert.equal(pickServedModel([]), undefined);
  });
});
