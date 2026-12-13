import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { createServer } from "node:http";
import { setServerApiKeyProvider } from "../src/serverHttp";
import {
  discoverLoopbackLlamaServers,
  localListenerName,
  parseLsofListeners,
  parseNetstatListeners,
  parseSsListeners,
  probeLocalBasaltServer,
  probeLocalBigMoeOnEdgeServer,
  probeLocalGpt4AllServer,
  probeLocalJanServer,
  probeLocalKoboldCppServer,
  probeLocalLemonadeServer,
  probeLocalLlamaSwapServer,
  probeLocalLocalAiServer,
  probeLocalLmStudioServer,
  probeLocalOllamaServer,
  probeLocalOpenAiCompatibleServer,
  probeLocalSglangServer,
  probeLocalTabbyApiServer,
  probeLocalVllmServer,
  probeLocalProjectMayaServer,
  probeLocalQEngineServer,
  probeLocalRadianceServer,
  probeLocalRustingStrataServer,
  probeLocalSeppiaServer,
  probeLocalStrataServer,
  strataListenerRole,
} from "../src/localServers";

const SS = `
State  Recv-Q Send-Q Local Address:Port Peer Address:PortProcess
LISTEN 0      128        127.0.0.1:8080      0.0.0.0:*    users:(("llama-server",pid=42,fd=3))
LISTEN 0      128            [::1]:8080         [::]:*    users:(("llama-server",pid=42,fd=4))
LISTEN 0      128          0.0.0.0:8742      0.0.0.0:*    users:(("llama-server",pid=7,fd=5))
LISTEN 0      128             [::]:8742         [::]:*    users:(("llama-server",pid=7,fd=6))
LISTEN 0      128        127.0.0.1:3000      0.0.0.0:*    users:(("node",pid=9,fd=3))
LISTEN 0      128     192.168.1.5:8081      0.0.0.0:*    users:(("llama-server",pid=11,fd=3))
LISTEN 0      128                *:22             *:*
LISTEN 0      128            [::1]:9090         [::]:*    users:(("llama-server",pid=3,fd=1))
`;

const CMDS: Record<number, string> = {
  42: "/opt/llama/llama-server -m model.gguf --port 8080",
  7: "llama-server -m other.gguf --host 0.0.0.0 --port 8742",
  9: "node /app/server.js --port 3000",
  11: "/opt/llama/llama-server -m lan.gguf --host 192.168.1.5",
  3: "/opt/llama/llama-server --host ::1 --port 9090",
  15: "/home/timo/Strata/.venv/bin/python /home/timo/Strata/serve/server.py --engine strata --port 8080",
};

describe("parseSsListeners", () => {
  it("reads pid, bind, and port, and drops lines with no pid", () => {
    const sockets = parseSsListeners(SS);
    assert.ok(sockets.some((s) => s.pid === 42 && s.bind === "127.0.0.1" && s.port === 8080));
    assert.ok(sockets.some((s) => s.pid === 42 && s.bind === "::1" && s.port === 8080));
    assert.equal(sockets.some((s) => s.port === 22), false);
  });
});

describe("discoverLoopbackLlamaServers", () => {
  const commandLine = (pid: number) => CMDS[pid];

  it("offers loopback llama-server processes and skips everything else", () => {
    const found = discoverLoopbackLlamaServers({ sockets: parseSsListeners(SS), commandLine });
    assert.deepEqual(
      found.map((s) => `${s.name} ${s.url}`),
      [
        "llama-server http://127.0.0.1:8080",
        "llama-server http://127.0.0.1:8742",
        "llama-server http://[::1]:9090",
      ]
    );
  });

  it("does not list a pid this extension already owns", () => {
    const found = discoverLoopbackLlamaServers({
      sockets: parseSsListeners(SS),
      commandLine,
      skipPids: [7],
    });
    assert.deepEqual(
      found.map((s) => s.port),
      [8080, 9090]
    );
  });

  it("offers a Strata listener without treating it as llama-server", () => {
    const sockets = parseSsListeners(
      'LISTEN 0 128 127.0.0.1:8080 0.0.0.0:* users:(("python",pid=15,fd=7))\n'
    );
    const found = discoverLoopbackLlamaServers({ sockets, commandLine });
    assert.deepEqual(found, [{ url: "http://127.0.0.1:8080", port: 8080, pid: 15, name: "Strata" }]);
    assert.equal(localListenerName("node /app/server.js"), undefined);
    assert.equal(localListenerName("/opt/llama/llama-server -m x.gguf"), "llama-server");
    assert.equal(localListenerName("/usr/local/bin/bmoe-server -m model.gguf -c 32768"), "BigMoeOnEdge");
    assert.equal(localListenerName("C:\\Program Files\\BigMoeOnEdge\\bmoe-server.exe --port 8765"), "BigMoeOnEdge");
    assert.equal(localListenerName("/Applications/BigMoeOnEdge.app/Contents/MacOS/bmoe-desktop"), undefined, "the app window does not serve the API");
    assert.equal(localListenerName("/x/bmoe-server-tests --gtest"), undefined);
    assert.equal(localListenerName("/home/me/RustingStrata/target/release/rustingstrata serve model.gguf"), "RustingStrata");
    assert.equal(localListenerName("C:\\tools\\rustingstrata.exe"), "RustingStrata");
    assert.equal(localListenerName("/home/me/models/mistral-7b-instruct.llamafile --server --port 8080"), "llamafile");
    assert.equal(localListenerName("llamafile -m model.gguf --server"), "llamafile");
    assert.equal(localListenerName("/x/llamafile-tests"), undefined);
    assert.equal(strataListenerRole("/home/me/RustingStrata/target/release/rustingstrata"), undefined, "not Strata itself");
    assert.equal(localListenerName("/opt/radiance/bin/radiance --model /models/q.rad --port 8000"), "Radiance");
    assert.equal(localListenerName("radiance"), "Radiance");
    assert.equal(localListenerName("C:\\Radiance\\radiance.exe --port 8000"), "Radiance");
    assert.equal(localListenerName("python -m vllm-radiance.entrypoints.openai.api_server"), undefined, "the vLLM fork is not Radiance");
    assert.equal(localListenerName("/home/me/radiance/build/rad-yaml --model q.rad"), undefined, "a tool in a radiance folder");
    assert.equal(localListenerName("/usr/local/bin/seppia serve ./Qwen4-35B-A3B --port 8003"), "Seppia");
    assert.equal(localListenerName("C:\\Users\\me\\AppData\\Local\\seppia\\bin\\seppia.exe serve model.gguf"), "Seppia");
    assert.equal(localListenerName("/home/me/seppia/build/sm89/test_scheduler"), undefined, "a test binary in a seppia folder");
    assert.equal(strataListenerRole("/usr/local/bin/seppia serve m"), undefined, "not Strata");
    assert.equal(localListenerName("/usr/local/bin/llama-swap --config /etc/llama-swap/config.yaml"), "llama-swap");
    assert.equal(localListenerName("llama-swap --config llama-server-models.yaml --listen :8080"), "llama-swap",
      "llama-swap naming llama-server in its arguments is still llama-swap");
    assert.equal(localListenerName("C:\\Users\\me\\AppData\\Local\\QEngine\\llama-swap.exe -config c.yaml -listen 127.0.0.1:9292"), "llama-swap");
    assert.equal(localListenerName("/opt/llama-swap/bin/llama-server -m x.gguf --port 5800"), "llama-server",
      "a llama-server that llama-swap started from its own folder");
  });

  it("recognises Radiance and Seppia from Windows tasklist CSV on custom ports", () => {
    const found = discoverLoopbackLlamaServers({
      sockets: parseNetstatListeners([
        "TCP    127.0.0.1:19000    0.0.0.0:0    LISTENING    42",
        "TCP    127.0.0.1:19001    0.0.0.0:0    LISTENING    43",
      ].join("\n")),
      commandLine: pid => pid === 42
        ? '"Radiance.exe","42","Console","1","12,000 K"\r\n'
        : '"seppia.exe","43","Console","1","13,000 K"\r\n',
    });
    assert.deepEqual(found.map(s => [s.port, s.name]), [[19000, "Radiance"], [19001, "Seppia"]]);
  });

  it("matches the executable even when arguments mention another server", () => {
    assert.equal(localListenerName("python -m http.server --directory /home/me/radiance"), undefined);
    assert.equal(localListenerName("node app.js --name seppia"), undefined);
    assert.equal(localListenerName("/opt/radiance --model llama-server.gguf"), "Radiance");
    assert.equal(localListenerName('"C:\\Program Files\\Seppia\\seppia.exe" serve model'), "Seppia");
  });

  it("ignores aliases and directory arguments when recognising llama-swap", () => {
    assert.equal(localListenerName('"llama-swap.exe","42","Console","1","12,000 K"\r\n'), "llama-swap");
    assert.equal(localListenerName("llama-server -m m.gguf --alias llama-swap"), "llama-server");
    assert.equal(localListenerName("python -m http.server --directory /tmp/llama-swap"), undefined);
  });

  it("uses the llama-swap TLS flags to select HTTPS on any port", () => {
    const discover = (args: string, port: number) => discoverLoopbackLlamaServers({
      sockets: [{ bind: "::1", port, pid: 7 }, { bind: "127.0.0.1", port, pid: 7 }],
      commandLine: () => "llama-swap " + args,
    })[0]?.url;
    assert.equal(discover("-tls-cert-file cert.pem -tls-key-file key.pem", 8443), "https://127.0.0.1:8443");
    assert.equal(discover("--tls-cert-file=c --tls-key-file=k -listen :9443", 9443), "https://127.0.0.1:9443");
    assert.equal(discover("-listen :8443", 8443), "http://127.0.0.1:8443");
  });

  it("discovers the new default port and custom ports without a --port argument", () => {
    for (const port of [8095, 18095]) {
      const sockets = parseSsListeners(
        `LISTEN 0 128 0.0.0.0:${port} 0.0.0.0:* users:(("python",pid=15,fd=7))\n`
      );
      for (const cmd of ["python -m serve.server --engine strata", "/opt/Strata/python/python -m serve.server"]) {
        assert.deepEqual(discoverLoopbackLlamaServers({ sockets, commandLine: () => cmd }), [
          { url: `http://127.0.0.1:${port}`, port, pid: 15, name: "Strata" },
        ]);
      }
    }
  });

  it("lists only the API host of a Strata Desktop install", () => {
    // One install starts the API host, an Electron window helper, a web harness,
    // and an engine for the loaded model. Only the host is a chat target.
    const install = "/tmp/.mount_StrataKhGCjC/usr/lib/Strata";
    const desktop: Record<number, string> = {
      8267: `${install}/node ${install}/host/server/index.mjs`,
      8291: "/tmp/.mount_StrataKhGCjC/usr/bin/strata-desktop --window-child",
      15450: `${install}/node ${install}/harness/lib/bin.js --profile web --port 0 --no-open`,
      32782: `${install}/control/python/bin/python3.12 -m serve.server --engine strata --config /x.json --host 127.0.0.1 --port 18500`,
    };
    const sockets = parseSsListeners(
      [
        'LISTEN 0 511 127.0.0.1:47831 0.0.0.0:* users:(("MainThread",pid=8267,fd=23))',
        'LISTEN 0 128 127.0.0.1:34987 0.0.0.0:* users:(("strata-desktop",pid=8291,fd=19))',
        'LISTEN 0 511 127.0.0.1:43943 0.0.0.0:* users:(("MainThread",pid=15450,fd=21))',
        'LISTEN 0 256 127.0.0.1:18500 0.0.0.0:* users:(("python3.12",pid=32782,fd=11))',
      ].join("\n")
    );
    assert.deepEqual(discoverLoopbackLlamaServers({ sockets, commandLine: (pid) => desktop[pid] }), [
      { url: "http://127.0.0.1:47831", port: 47831, pid: 8267, name: "Strata" },
    ]);
  });

  it("still offers a Strata engine that runs on its own", () => {
    const sockets = parseSsListeners(
      'LISTEN 0 128 127.0.0.1:47831 0.0.0.0:* users:(("python",pid=15,fd=7))\n'
    );
    assert.deepEqual(
      discoverLoopbackLlamaServers({ sockets, commandLine: () => "/usr/local/bin/strata --serve --port 47831" }),
      [{ url: "http://127.0.0.1:47831", port: 47831, pid: 15, name: "Strata" }]
    );
  });

  it("classifies Strata processes by the role they play", () => {
    assert.equal(strataListenerRole("/x/Strata/host/server/index.mjs"), "host");
    assert.equal(strataListenerRole("C:\\Strata\\host\\server\\index.mjs"), "host");
    assert.equal(strataListenerRole("/x/strata-desktop --window-child"), "internal");
    assert.equal(strataListenerRole("/x/Strata/node /x/Strata/harness/lib/bin.js --profile web"), "internal");
    assert.equal(strataListenerRole("python -m serve.server --engine strata"), "engine");
    assert.equal(strataListenerRole("node /app/server.js"), undefined);
    assert.equal(localListenerName("/x/strata-desktop --window-child"), undefined);
  });

  it("returns nothing when the socket list could not be read", () => {
    assert.deepEqual(discoverLoopbackLlamaServers({ sockets: undefined, commandLine }), []);
  });
});

describe("Strata health discovery without process metadata", () => {
  for (const [body, expected] of [
    ['{"status":"ok","service":"strata","loaded":true}', true],
    ['{"status":"ok","service":"strata","loaded":false,"api_key":true}', true],
    ['{"status":"ok"}', false],
    ['{"service":"another-app"}', false],
    ["<html>Other application</html>", false],
  ] as const) {
    it(`identifies ${body}`, async () => {
      setServerApiKeyProvider(() => "private-key-for-another-server");
      const server = createServer((req, res) => {
        assert.equal(req.headers.authorization, undefined);
        if (req.url !== "/health") {
          res.writeHead(404);
          res.end();
          return;
        }
        res.end(body);
      });
      await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
      try {
        const addr = server.address();
        assert.ok(addr && typeof addr !== "string");
        assert.equal(await probeLocalStrataServer(`http://127.0.0.1:${addr.port}`), expected);
      } finally {
        setServerApiKeyProvider(undefined);
        await new Promise<void>((resolve, reject) => server.close(err => err ? reject(err) : resolve()));
      }
    });
  }

  it("does not probe non-loopback hosts", async () => {
    assert.equal(await probeLocalStrataServer("http://192.0.2.1:8095"), false);
  });

  it("handles invalid URLs", async () => {
    assert.equal(await probeLocalStrataServer("invalid"), false);
  });

  for (const [marker, expected] of [["x-strata-client", true], ["x-other-client", false]]) {
    it(`identifies the Desktop host via /api/health with ${marker}`, async () => {
      const server = createServer((req, res) => {
        assert.equal(req.headers.authorization, undefined);
        if (req.url === "/health") {
          res.end("<html>Strata Desktop UI</html>");
          return;
        }
        assert.equal(req.url, "/api/health");
        res.setHeader("access-control-allow-headers", `content-type, authorization, ${marker}`);
        res.end(JSON.stringify({ ok: true, uptimeSec: 1, backend: { kind: "strata", name: "Strata" }, engine: { status: "stopped" }, clients: 0 }));
      });
      await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
      try {
        const addr = server.address();
        assert.ok(addr && typeof addr !== "string");
        assert.equal(await probeLocalStrataServer(`http://127.0.0.1:${addr.port}`), expected);
      } finally {
        await new Promise<void>((resolve) => server.close(() => resolve()));
      }
    });
  }
});

describe("parseLsofListeners", () => {
  it("uses the pid column, not the truncated command name", () => {
    const text = [
      "COMMAND     PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME",
      "llama-ser   42 timo    3u  IPv4  0x1      0t0  TCP 127.0.0.1:8080 (LISTEN)",
      "node         9 timo    5u  IPv4  0x3      0t0  TCP *:3000 (LISTEN)",
    ].join("\n");
    assert.deepEqual(parseLsofListeners(text), [
      { bind: "127.0.0.1", port: 8080, pid: 42 },
      { bind: "*", port: 3000, pid: 9 },
    ]);
  });
});

describe("parseNetstatListeners", () => {
  it("reads Windows LISTENING rows", () => {
    const text = [
      "  TCP    127.0.0.1:8080         0.0.0.0:0              LISTENING       42",
      "  TCP    [::1]:8080             [::]:0                 LISTENING       42",
      "  TCP    0.0.0.0:8742           0.0.0.0:0              LISTENING       7",
    ].join("\n");
    const found = discoverLoopbackLlamaServers({ sockets: parseNetstatListeners(text), commandLine: (pid) => CMDS[pid] });
    assert.deepEqual(
      found.map((s) => s.url),
      ["http://127.0.0.1:8080", "http://127.0.0.1:8742"]
    );
  });
});

describe("BigMoeOnEdge discovery without process metadata", () => {
  const info = { version: "0.9.0", overlap_available: true, planner_available: true, host: {}, state: "ready", error: "", model: {}, generating: false, calibrating: false };
  const cases: Array<[string, number, string, boolean]> = [
    ["its /api/info", 200, JSON.stringify(info), true],
    ["its /api/info with no model loaded", 200, JSON.stringify({ ...info, state: "empty", model: null }), true],
    ["its API-key refusal", 401, '{"error":{"message":"an API key is required: send it as Authorization: Bearer <key> (or X-Api-Key: <key>)"}}', true],
    ["another server's /api/info", 200, '{"version":"1.2.3","state":"ready"}', false],
    ["another server's 401", 401, '{"error":"unauthorized"}', false],
    ["a web page", 200, "<html>Other application</html>", false],
  ];
  for (const [what, status, body, expected] of cases) {
    it(`${expected ? "identifies" : "ignores"} ${what}`, async () => {
      setServerApiKeyProvider(() => "private-key-for-another-server");
      const server = createServer((req, res) => {
        assert.equal(req.headers.authorization, undefined, "never sends the managed server's key");
        if (req.url !== "/api/info") {
          res.writeHead(404);
          res.end();
          return;
        }
        res.writeHead(status, { "content-type": "application/json" });
        res.end(body);
      });
      await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
      try {
        const addr = server.address();
        assert.ok(addr && typeof addr !== "string");
        assert.equal(await probeLocalBigMoeOnEdgeServer(`http://127.0.0.1:${addr.port}`), expected);
      } finally {
        setServerApiKeyProvider(undefined);
        await new Promise<void>((resolve) => server.close(() => resolve()));
      }
    });
  }

  it("does not probe non-loopback hosts or invalid URLs", async () => {
    assert.equal(await probeLocalBigMoeOnEdgeServer("http://192.0.2.1:8765"), false);
    assert.equal(await probeLocalBigMoeOnEdgeServer("invalid"), false);
  });
});

/** Serve one canned reply per path on loopback and run `fn` against its URL. */
async function withReplies(replies: Record<string, [number, string]>, fn: (url: string) => Promise<void>) {
  setServerApiKeyProvider(() => "private-key-for-another-server");
  const server = createServer((req, res) => {
    assert.equal(req.headers.authorization, undefined, "never sends the managed server's key");
    const [status, body] = replies[req.url || ""] ?? [404, "{}"];
    res.writeHead(status, { "content-type": "application/json" });
    res.end(body);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== "string");
    await fn(`http://127.0.0.1:${addr.port}`);
  } finally {
    setServerApiKeyProvider(undefined);
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

describe("Project Maya and RustingStrata discovery without process metadata", () => {
  // Project Maya serve/server.py /health (v1.1.65); PolyStrata and Strata answer with service: "strata".
  const maya = { status: "ok", max_context: 131072, model: "glm-5.3-flash", max_text_file: 1, model_label: "GLM-5.3-Flash · Maya-S24",
    images: false, api_key: false, defaults: {}, videos: false, version: "1.1.65", mcp_tools: false, unloaded: false,
    history_thinking: true, ablate: null };
  const polystrata = { status: "ok", max_context: 131072, model: "qwen3.8", images: false, api_key: false,
    image_generation: false, api_monitor: false, loaded: true, service: "strata" };
  const mayaCases: Array<[string, Record<string, [number, string]>, boolean]> = [
    ["Project Maya's /health", { "/health": [200, JSON.stringify(maya)] }, true],
    ["PolyStrata's /health", { "/health": [200, JSON.stringify(polystrata)] }, false],
    ["llama-server's /health", { "/health": [200, '{"status":"ok"}'] }, false],
    ["a page", { "/health": [200, "<html></html>"] }, false],
  ];
  for (const [what, replies, expected] of mayaCases) {
    it(`Project Maya: ${expected ? "identifies" : "ignores"} ${what}`, () =>
      withReplies(replies, async (url) => assert.equal(await probeLocalProjectMayaServer(url), expected)));
  }

  // RustingStrata src/main.rs /health (v1.2.4).
  const rustCases: Array<[string, Record<string, [number, string]>, boolean]> = [
    ["a loaded model", { "/health": [200, '{"status":"ok","waiting":0,"slots":1}'] }, true],
    ["no model", { "/health": [503, '{"status":"no model"}'] }, true],
    ["a model loading", { "/health": [503, '{"status":"loading"}'] }, true],
    ["llama-server ready", { "/health": [200, '{"status":"ok"}'] }, false],
    ["llama-server loading", { "/health": [503, '{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}'] }, false],
    ["extra fields", { "/health": [200, '{"status":"ok","waiting":0,"slots":1,"service":"strata"}'] }, false],
    ["Project Maya", { "/health": [200, JSON.stringify(maya)] }, false],
  ];
  for (const [what, replies, expected] of rustCases) {
    it(`RustingStrata: ${expected ? "identifies" : "ignores"} ${what}`, () =>
      withReplies(replies, async (url) => assert.equal(await probeLocalRustingStrataServer(url), expected)));
  }

  it("does not probe non-loopback hosts", async () => {
    assert.equal(await probeLocalProjectMayaServer("http://192.0.2.1:8080"), false);
    assert.equal(await probeLocalRustingStrataServer("http://192.0.2.1:8080"), false);
  });
});

describe("other common local servers, identified by their own replies", () => {
  const models = (owner: string) => JSON.stringify({ object: "list", data: [{ id: "m", object: "model", owned_by: owner }] });
  type Case = [string, (url: string) => Promise<boolean>, Record<string, [number, string]>, boolean];
  const cases: Case[] = [
    ["Ollama", probeLocalOllamaServer, { "/": [200, "Ollama is running"], "/api/version": [200, '{"version":"0.12.3"}'] }, true],
    ["Ollama look-alike without /api/version", probeLocalOllamaServer, { "/": [200, "Ollama is running"] }, false],
    ["a page on Ollama's check", probeLocalOllamaServer, { "/": [200, "<html>Ollama is running</html>"] }, false],
    ["LM Studio 0.4 (/api/v1/models)", probeLocalLmStudioServer, { "/api/v1/models": [200, JSON.stringify({ models: [
      { type: "llm", publisher: "qwen", key: "qwen/qwen3.5-2b", display_name: "Qwen3.5 2B", loaded_instances: [] }] })] }, true],
    ["LM Studio 0.4 with no models", probeLocalLmStudioServer, { "/api/v1/models": [200, '{"models":[]}'] }, true],
    ["LM Studio 0.3 (/api/v0/models)", probeLocalLmStudioServer, { "/api/v0/models": [200, JSON.stringify({ object: "list", data: [
      { id: "qwen3.5-2b", object: "model", type: "llm", publisher: "qwen", arch: "qwen35", compatibility_type: "gguf", quantization: "Q4_K_M", state: "not-loaded", max_context_length: 32768 }] })] }, true],
    ["an OpenAI model list on LM Studio's port", probeLocalLmStudioServer, { "/api/v0/models": [200, models("organization_owner")] }, false],
    ["vLLM", probeLocalVllmServer, { "/v1/models": [200, models("vllm")] }, true],
    ["llama-server's model list as vLLM", probeLocalVllmServer, { "/v1/models": [200, models("llamacpp")] }, false],
    ["SGLang", probeLocalSglangServer, { "/v1/models": [200, models("sglang")] }, true],
    ["TabbyAPI", probeLocalTabbyApiServer, { "/v1/models": [200, models("tabbyAPI")] }, true],
    ["vLLM's list as TabbyAPI", probeLocalTabbyApiServer, { "/v1/models": [200, models("vllm")] }, false],
    ["KoboldCpp", probeLocalKoboldCppServer, { "/api/extra/version": [200, '{"result":"KoboldCpp","version":"1.103","protected":false}'] }, true],
    ["another /api/extra/version", probeLocalKoboldCppServer, { "/api/extra/version": [200, '{"result":"Other","version":"1"}'] }, false],
  ];
  for (const [what, probe, replies, expected] of cases) {
    it(`${expected ? "identifies" : "ignores"} ${what}`, () =>
      withReplies(replies, async (url) => assert.equal(await probe(url), expected)));
  }

  it("does not probe non-loopback hosts", async () => {
    for (const probe of [probeLocalOllamaServer, probeLocalLmStudioServer, probeLocalVllmServer, probeLocalKoboldCppServer]) {
      assert.equal(await probe("http://192.0.2.1:11434"), false);
    }
  });
});

describe("Radiance, Basalt and Seppia, identified by their own replies", () => {
  const list = (owner: string) => JSON.stringify({ object: "list", data: [{ id: "qwen3.8-27b", object: "model", owned_by: owner }] });
  // Basalt serve/handler.py /health (v0.7.1).
  const basalt = { status: "ok", max_context: 131072, model: "qwen3.8-27b", images: false, api_key: false, loaded: true,
    loading: false, service: "basalt", percent: null, swap: null };
  // Seppia src/serve/chat.cpp health_json.
  const seppia = { status: "ok", model: "Qwen4-35B-A3B", waiting: 0, running: 1, max_queue: 8 };
  // Radiance core/server/admin.cpp health_body.
  const radiance = { status: "ok", model: "qwen3.8-27b", in_flight: 0, queue_cap: 64 };
  const strataHealth = { status: "ok", max_context: 131072, model: "qwen3.8", service: "strata" };
  type Case = [string, (url: string) => Promise<boolean>, Record<string, [number, string]>, boolean];
  const cases: Case[] = [
    ["Radiance", probeLocalRadianceServer, { "/v1/models": [200, list("radiance")] }, true],
    ["Radiance with an API key", probeLocalRadianceServer, {
      "/v1/models": [401, '{"error":{"type":"authentication_error","message":"invalid api key"}}'],
      "/health": [200, JSON.stringify(radiance)] }, true],
    ["a wedged Radiance with an API key", probeLocalRadianceServer, {
      "/v1/models": [401, "{}"], "/health": [503, JSON.stringify({ ...radiance, status: "stuck", stuck_s: 75 })] }, true],
    ["vLLM's list as Radiance", probeLocalRadianceServer, { "/v1/models": [200, list("vllm")] }, false],
    ["another keyed server as Radiance", probeLocalRadianceServer, {
      "/v1/models": [401, "{}"], "/health": [200, '{"status":"ok"}'] }, false],
    ["Radiance's list as vLLM", probeLocalVllmServer, { "/v1/models": [200, list("radiance")] }, false],
    ["Basalt", probeLocalBasaltServer, { "/health": [200, JSON.stringify(basalt)] }, true],
    ["Basalt while starting", probeLocalBasaltServer, {
      "/health": [503, JSON.stringify({ status: "starting", service: "basalt", api_key: true, startup: {} })] }, true],
    ["Strata's /health as Basalt", probeLocalBasaltServer, { "/health": [200, JSON.stringify(strataHealth)] }, false],
    ["Basalt's /health as Strata", probeLocalStrataServer, { "/health": [200, JSON.stringify(basalt)] }, false],
    ["Basalt's /health as Project Maya", probeLocalProjectMayaServer, { "/health": [200, JSON.stringify(basalt)] }, false],
    ["Basalt's /health as RustingStrata", probeLocalRustingStrataServer, { "/health": [200, JSON.stringify(basalt)] }, false],
    ["Basalt's Kobold route as KoboldCpp", probeLocalKoboldCppServer, {
      "/api/extra/version": [200, '{"result":"KoboldCpp","version":"1.122.1-basalt-raw"}'] }, false],
    ["Seppia", probeLocalSeppiaServer, { "/health": [200, JSON.stringify(seppia)] }, true],
    ["Seppia with an API key (/health stays open)", probeLocalSeppiaServer, {
      "/health": [200, JSON.stringify(seppia)], "/v1/models": [401, "{}"] }, true],
    ["Seppia's model list", probeLocalSeppiaServer, { "/v1/models": [200, list("seppia")] }, true],
    ["llama-server's /health as Seppia", probeLocalSeppiaServer, { "/health": [200, '{"status":"ok"}'] }, false],
    ["RustingStrata's /health as Seppia", probeLocalSeppiaServer, {
      "/health": [200, '{"status":"ok","waiting":0,"slots":1}'] }, false],
    ["Seppia's /health as RustingStrata", probeLocalRustingStrataServer, { "/health": [200, JSON.stringify(seppia)] }, false],
  ];
  for (const [what, probe, replies, expected] of cases) {
    it(`${expected ? "identifies" : "ignores"} ${what}`, () =>
      withReplies(replies, async (url) => assert.equal(await probe(url), expected)));
  }

  it("does not probe non-loopback hosts", async () => {
    for (const probe of [probeLocalRadianceServer, probeLocalBasaltServer, probeLocalSeppiaServer]) {
      assert.equal(await probe("http://192.0.2.1:8000"), false);
    }
  });

  it("names Basalt, not KoboldCpp, on an added port", async () => {
    const { discoverLoopbackLlamaServersOnThisMachineAsync } = await import("../src/localServers");
    const server = createServer((req, res) => {
      const body: Record<string, string> = {
        "/health": JSON.stringify(basalt),
        "/api/extra/version": '{"result":"KoboldCpp","version":"1.122.1-basalt-raw"}',
        "/v1/models": list("basalt"),
      };
      res.end(body[req.url || ""] ?? "{}");
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const port = (server.address() as { port: number }).port;
    try {
      const found = await discoverLoopbackLlamaServersOnThisMachineAsync([], [port]);
      assert.deepEqual(found.filter((s) => s.port === port).map((s) => s.name), ["Basalt"]);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });
});

describe("QEngine, llama-swap, LocalAI, Lemonade, Jan and GPT4All, identified by their own replies", () => {
  const list = (owner: string, id = "m") => JSON.stringify({ object: "list", data: [{ id, object: "model", owned_by: owner }] });
  const peer = (owner: string) => ({
    id: "kitchen/qwen", object: "model", owned_by: owner, meta: { llamaswap: { type: "peer", peerID: "kitchen" } },
  });
  // LocalAI core/http/routes/localai.go (trimmed).
  const localai = { version: "v3.12.0 (077f294)", endpoints: { models: "/v1/models", chat_completions: "/v1/chat/completions",
    completions: "/v1/completions", embeddings: "/v1/embeddings" }, endpoint_groups: {}, capabilities: {} };
  // Lemonade server/routes/lemonade/system/health.cpp.
  const lemonade = { status: "ok", version: "2026.48.3", model_loaded: null, all_models_loaded: [], max_models: {},
    pinned_models: [], pinned_helper_models: [], update_check_done: true };
  // Jan src-tauri/static/openapi.json (trimmed).
  const jan = { openapi: "3.0.0", info: { title: "Jan API Server Endpoints", version: "1.0" }, servers: [], paths: {} };
  type Case = [string, (url: string) => Promise<boolean>, Record<string, [number, string]>, boolean];
  const cases: Case[] = [
    ["QEngine", probeLocalQEngineServer, { "/v1/models": [200, list("qengine", "Qwen3.8-27B")] }, true],
    ["llama-server's list as QEngine", probeLocalQEngineServer, { "/v1/models": [200, list("llamacpp")] }, false],
    ["llama-swap", probeLocalLlamaSwapServer, { "/v1/models": [200, list("llama-swap")] }, true],
    ["another refusal as llama-swap", probeLocalLlamaSwapServer, { "/v1/models": [401, '{"error":"unauthorized"}'] }, false],
    ["LocalAI", probeLocalLocalAiServer, { "/.well-known/localai.json": [200, JSON.stringify(localai)] }, true],
    ["another discovery document as LocalAI", probeLocalLocalAiServer, {
      "/.well-known/localai.json": [200, '{"version":"1","endpoints":{}}'] }, false],
    ["Lemonade's model list", probeLocalLemonadeServer, { "/v1/models": [200, list("lemonade", "Qwen3-0.6B-GGUF")] }, true],
    ["Lemonade with nothing downloaded", probeLocalLemonadeServer, {
      "/v1/models": [200, '{"object":"list","data":[]}'], "/api/v1/health": [200, JSON.stringify(lemonade)] }, true],
    ["another health reply as Lemonade", probeLocalLemonadeServer, { "/api/v1/health": [200, '{"status":"ok","version":"1"}'] }, false],
    ["Jan", probeLocalJanServer, { "/openapi.json": [200, JSON.stringify(jan)] }, true],
    ["another OpenAPI document as Jan", probeLocalJanServer, {
      "/openapi.json": [200, '{"openapi":"3.1.0","info":{"title":"FastAPI","version":"0.1.0"}}'] }, false],
    ["GPT4All", probeLocalGpt4AllServer, { "/v1/models": [200, list("humanity", "Llama 3 8B Instruct")] }, true],
    // Port 8080 is shared by Strata, Project Maya, RustingStrata, Basalt, QEngine, llama-swap and LocalAI.
    ["llama-swap's list as QEngine", probeLocalQEngineServer, { "/v1/models": [200, list("llama-swap")] }, false],
    ["QEngine's list as llama-swap", probeLocalLlamaSwapServer, { "/v1/models": [200, list("qengine")] }, false],
    ["QEngine's list as vLLM", probeLocalVllmServer, { "/v1/models": [200, list("qengine")] }, false],
    ["QEngine's /health as RustingStrata", probeLocalRustingStrataServer, { "/health": [200, '{"status":"ok"}'] }, false],
    ["QEngine's /health as Seppia", probeLocalSeppiaServer, { "/health": [200, '{"status":"ok"}'] }, false],
    ["QEngine's /health as Basalt", probeLocalBasaltServer, { "/health": [200, '{"status":"ok","vision":"ok"}'] }, false],
    ["LocalAI's discovery document as Basalt", probeLocalBasaltServer, { "/.well-known/localai.json": [200, JSON.stringify(localai)] }, false],
    ["Jan's model list as GPT4All", probeLocalGpt4AllServer, { "/v1/models": [200, list("llama.cpp")] }, false],
  ];
  for (const [what, probe, replies, expected] of cases) {
    it(`${expected ? "identifies" : "ignores"} ${what}`, () =>
      withReplies(replies, async (url) => assert.equal(await probe(url), expected)));
  }

  it("recognises llama-swap peer catalogs even when peers retain another server's owner", async () => {
    for (const data of [[peer("vllm")], [peer("qengine"), { id: "local", owned_by: "llama-swap" }]]) {
      await withReplies({ "/v1/models": [200, JSON.stringify({ object: "list", data })] }, async (url) => {
        assert.equal(await probeLocalLlamaSwapServer(url), true);
        assert.equal(await probeLocalQEngineServer(url), false);
        assert.equal(await probeLocalVllmServer(url), false);
      });
    }
  });

  it("identifies llama-swap with API keys on by its challenge", async () => {
    const challenges = ['Basic realm="llama-swap"', 'Bearer realm="llama-swap"', 'Bearer realm="other"'];
    for (const challenge of challenges) {
      let requests = 0;
      const server = createServer((req, res) => {
        requests++;
        assert.equal(req.headers.authorization, undefined);
        res.writeHead(401, { "www-authenticate": challenge, "content-type": "text/plain" });
        res.end("unauthorized: invalid or missing API key");
      });
      await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
      try {
        const url = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
        assert.equal(await probeLocalLlamaSwapServer(url), challenge.includes("llama-swap"), challenge);
        assert.equal(requests, 1);
      } finally {
        await new Promise<void>((resolve) => server.close(() => resolve()));
      }
    }
  });

  it("does not probe non-loopback hosts", async () => {
    for (const probe of [probeLocalQEngineServer, probeLocalLlamaSwapServer, probeLocalLocalAiServer, probeLocalLemonadeServer,
      probeLocalJanServer, probeLocalGpt4AllServer]) {
      assert.equal(await probe("http://192.0.2.1:8080"), false);
    }
  });

  it("names each of them on an added port", async () => {
    const { discoverLoopbackLlamaServersOnThisMachineAsync } = await import("../src/localServers");
    const replies: Array<[string, Record<string, string>]> = [
      ["QEngine", { "/v1/models": list("qengine"), "/health": '{"status":"ok"}' }],
      ["llama-swap", { "/v1/models": list("llama-swap"), "/health": "OK" }],
      ["llama-swap", { "/v1/models": JSON.stringify({ object: "list", data: [peer("qengine")] }) }],
      ["LocalAI", { "/.well-known/localai.json": JSON.stringify(localai), "/v1/models": '{"object":"list","data":[{"id":"x","object":"model"}]}' }],
      ["Lemonade", { "/v1/models": list("lemonade") }],
      ["Jan", { "/openapi.json": JSON.stringify(jan), "/v1/models": list("llama.cpp") }],
      ["GPT4All", { "/v1/models": list("humanity") }],
    ];
    const servers = replies.map(([, body]) => createServer((req, res) => { res.end(body[req.url || ""] ?? "{}"); }));
    const ports: number[] = [];
    for (const s of servers) {
      await new Promise<void>((resolve) => s.listen(0, "127.0.0.1", resolve));
      ports.push((s.address() as { port: number }).port);
    }
    try {
      const found = await discoverLoopbackLlamaServersOnThisMachineAsync([], ports);
      assert.deepEqual(ports.map((p) => found.find((s) => s.port === p)?.name), replies.map(([name]) => name));
    } finally {
      for (const s of servers) await new Promise<void>((resolve) => s.close(() => resolve()));
    }
  });
});

describe("ports the person adds", () => {
  const cases: Array<[string, Record<string, [number, string]>, boolean]> = [
    ["an OpenAI-compatible model list", { "/v1/models": [200, '{"object":"list","data":[{"id":"my-model","object":"model"}]}'] }, true],
    ["an empty model list", { "/v1/models": [200, '{"object":"list","data":[]}'] }, true],
    ["a server that wants a key", { "/v1/models": [401, '{"error":"unauthorized"}'] }, true],
    ["a web page", { "/v1/models": [200, "<html></html>"] }, false],
    ["a list without ids", { "/v1/models": [200, '{"data":[{"name":"x"}]}'] }, false],
    ["nothing at /v1/models", {}, false],
  ];
  for (const [what, replies, expected] of cases) {
    it(`${expected ? "offers" : "ignores"} ${what}`, () =>
      withReplies(replies, async (url) => assert.equal(await probeLocalOpenAiCompatibleServer(url), expected)));
  }

  it("names a known server on an added port, and offers any other OpenAI-compatible one", async () => {
    const { discoverLoopbackLlamaServersOnThisMachineAsync } = await import("../src/localServers");
    let modelRequests = 0;
    const servers = [
      createServer((req, res) => { res.end(req.url === "/api/extra/version" ? '{"result":"KoboldCpp","version":"1"}' : '{"object":"list","data":[]}'); }),
      createServer((req, res) => {
        if (req.url === "/v1/models") modelRequests++;
        res.end(req.url === "/v1/models" ? '{"object":"list","data":[{"id":"x"}]}' : "{}");
      }),
      createServer((_req, res) => { res.end("<html>not a model server</html>"); }),
      ...Array.from({ length: 3 }, () => createServer((req, res) => {
        res.end(req.url === "/v1/models" ? '{"data":[{"id":"other"}]}' : "{}");
      })),
    ];
    const ports: number[] = [];
    for (const s of servers) {
      await new Promise<void>((resolve) => s.listen(0, "127.0.0.1", resolve));
      ports.push((s.address() as { port: number }).port);
    }
    try {
      const found = await discoverLoopbackLlamaServersOnThisMachineAsync([], ports);
      const mine = found.filter((s) => ports.includes(s.port)).map((s) => [s.port, s.name]);
      assert.deepEqual(mine, [
        [ports[0], "KoboldCpp"],
        ...[ports[1], ...ports.slice(3)].map(port => [port, "OpenAI-compatible server"]),
      ]);
      assert.equal(modelRequests, 1);
    } finally {
      for (const s of servers) await new Promise<void>((resolve) => s.close(() => resolve()));
    }
  });
});
