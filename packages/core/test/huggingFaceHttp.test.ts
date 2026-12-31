import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import * as http from "node:http";
import https = require("node:https");
import { Readable } from "node:stream";
import { describe, it, type TestContext } from "node:test";
import { HuggingFaceClient, huggingfaceSearchPage } from "../src/huggingFace";
import type { SettingsStore } from "../src/settings";

const origin = "https://huggingface.co";
const client = () => new HuggingFaceClient({
  getConfig: () => ({ get: () => "SYNTHETIC_TEST_TOKEN" }),
} as unknown as SettingsStore);

type Reply = { status?: number; headers?: http.IncomingHttpHeaders; body?: unknown };
function intercept(t: TestContext, reply: (url: URL, headers: http.OutgoingHttpHeaders) => Reply): void {
  t.mock.method(https, "get", (url: string, options: https.RequestOptions, cb: (res: http.IncomingMessage) => void) => {
    const parsed = new URL(url); // Match Node's synchronous request validation.
    if (parsed.protocol !== "https:") throw new Error("unsupported protocol");
    const response = reply(parsed, (options.headers || {}) as http.OutgoingHttpHeaders);
    const req = new EventEmitter();
    queueMicrotask(() => {
      const res = Readable.from([Buffer.from(JSON.stringify(response.body ?? []))]) as http.IncomingMessage;
      res.statusCode = response.status ?? 200;
      res.headers = response.headers || {};
      cb(res);
    });
    return req;
  });
}

it("sorts a search on the Hub and links to the same list on the website", async (t) => {
  let asked: URL | undefined;
  intercept(t, (url) => { asked = url; return { body: [{ id: "a/b", downloads: 1, likes: 2, lastModified: "2026-12-30T00:00:00.000Z" }] }; });
  const [hit] = await client().searchGgufModels("glimmer & co", 9, "lastModified");
  assert.equal(hit!.lastModified, "2026-12-30T00:00:00.000Z");
  assert.equal(asked!.searchParams.get("search"), "glimmer & co");
  assert.equal(asked!.searchParams.get("sort"), "lastModified");
  assert.equal(asked!.searchParams.get("limit"), "9");
  // Naming one field drops all others from the answer, so every used one is asked for.
  assert.deepEqual(asked!.searchParams.getAll("expand[]").sort(), ["downloads", "lastModified", "likes", "pipeline_tag", "tags"]);
  const page = new URL(huggingfaceSearchPage(" glimmer & co ", "lastModified"));
  assert.equal(page.pathname, "/models");
  assert.deepEqual([...page.searchParams], [["library", "gguf"], ["search", "glimmer & co"], ["sort", "modified"]]);
});

describe("Hugging Face metadata transport", { timeout: 5000 }, () => {
  for (const kind of ["search", "tree"] as const) {
    const request = (c: HuggingFaceClient) => kind === "search" ? c.searchGgufModels("test") : c.listGgufFiles("old/model");

    it(`resolves relative ${kind} redirects and scopes tokens to the original origin`, async (t) => {
      const seen: Array<[string, unknown]> = [];
      intercept(t, (url, headers) => {
        seen.push([url.origin, headers.Authorization]);
        if (seen.length === 1) return { status: 307, headers: { location: "/renamed" } };
        if (url.pathname === "/renamed") return { status: 302, headers: { location: "https://other-origin.invalid/final" } };
        return {};
      });
      await request(client());
      assert.deepEqual(seen, [
        [origin, "Bearer SYNTHETIC_TEST_TOKEN"],
        [origin, "Bearer SYNTHETIC_TEST_TOKEN"],
        ["https://other-origin.invalid", undefined],
      ]);
    });

    for (const location of ["http://other-origin.invalid/", "https://[invalid"]) {
      it(`rejects an unsafe or invalid ${kind} redirect (${location})`, async (t) => {
        intercept(t, () => ({ status: 302, headers: { location } }));
        await assert.rejects(request(client()), /HTTPS|Invalid URL/);
      });
    }

    it(`bounds ${kind} redirect loops separately from page count`, async (t) => {
      let hops = 0;
      intercept(t, () => {
        assert.ok(++hops <= 20, "redirect loop was not bounded");
        return { status: 302, headers: { location: "/loop" } };
      });
      await assert.rejects(request(client()), /Too many redirects/);
    });

    it(`handles synchronous request-construction errors after a ${kind} redirect`, async (t) => {
      intercept(t, (url) => {
        if (url.pathname === "/throws") throw new Error("request construction failed");
        return { status: 302, headers: { location: `${origin}/throws` } };
      });
      await assert.rejects(request(client()), /request construction failed/);
    });
  }

  it("resolves relative page links and strips credentials from cross-origin pages", async (t) => {
    const seen: unknown[] = [];
    intercept(t, (url, headers) => {
      seen.push(headers.Authorization);
      if (seen.length === 1) return {
        headers: { link: '<?cursor=2>; rel="next"' },
        body: [{ path: "a.gguf", type: "file", size: 1 }],
      };
      if (url.search === "?cursor=2") return {
        headers: { link: '<https://other-origin.invalid/page3>; rel="next"' },
        body: [{ path: "b.gguf", type: "file", size: 2 }],
      };
      return { body: [{ path: "c.gguf", type: "file", size: 3 }] };
    });
    const files = await client().listGgufFiles("org/model");
    assert.deepEqual(files.map((f) => f.path), ["a.gguf", "b.gguf", "c.gguf"]);
    assert.deepEqual(seen, ["Bearer SYNTHETIC_TEST_TOKEN", "Bearer SYNTHETIC_TEST_TOKEN", undefined]);
  });

  it("asks for file versions with a POST that survives a renamed repository", async (t) => {
    const seen: Array<{ url: string; method?: string; auth: unknown; body: unknown }> = [];
    t.mock.method(https, "request", (url: string, options: https.RequestOptions, cb: (res: http.IncomingMessage) => void) => {
      const req = new EventEmitter() as EventEmitter & { end(body: Buffer): void };
      req.end = (body) => {
        seen.push({ url, method: options.method, auth: (options.headers as http.OutgoingHttpHeaders).Authorization, body: JSON.parse(String(body)) });
        const first = seen.length === 1;
        const reply = [
          { type: "file", path: "Q4/a.gguf", size: 10, lfs: { oid: "a".repeat(64), size: 10 }, lastCommit: { id: "c0ffee", date: "2025-06-23T00:24:03.000Z" } },
          { type: "directory", path: "Q4" },
        ];
        queueMicrotask(() => {
          const res = Readable.from([Buffer.from(first ? "" : JSON.stringify(reply))]) as http.IncomingMessage;
          res.statusCode = first ? 307 : 200;
          res.headers = first ? { location: "/api/models/new/name/paths-info/main" } : {};
          cb(res);
        });
      };
      return req;
    });
    assert.deepEqual(await client().fileVersions("old/name", ["Q4/a.gguf"]), [
      { path: "Q4/a.gguf", size: 10, sha256: "a".repeat(64), commit: "c0ffee", date: "2025-06-23T00:24:03.000Z" },
    ]);
    const body = { paths: ["Q4/a.gguf"], expand: true };
    assert.deepEqual(seen, [
      { url: `${origin}/api/models/old/name/paths-info/main`, method: "POST", auth: "Bearer SYNTHETIC_TEST_TOKEN", body },
      { url: `${origin}/api/models/new/name/paths-info/main`, method: "POST", auth: "Bearer SYNTHETIC_TEST_TOKEN", body },
    ]);
  });

  it("rejects malformed pagination URLs as a handled error", async (t) => {
    intercept(t, () => ({ headers: { link: '<https://[invalid>; rel="next"' } }));
    await assert.rejects(client().listGgufFiles("org/model"), /Invalid URL/);
  });
});
