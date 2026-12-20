import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { describe, it } from "node:test";
import {
  collapseSplitGgufFiles,
  companionGgufFiles,
  describeLanguageGgufFile,
  downloadPickerFiles,
  ggufHitsFromTree,
  languageGgufFiles,
  listedGgufOwner,
  listGgufFilesForReuse,
  parseNextLink,
  isFirstGgufPart,
  remoteShardPaths,
  splitGgufGroupKey,
} from "../src/huggingFace";

describe("parseNextLink", () => {
  it("reads the RFC 8288 next URL", () => {
    assert.equal(
      parseNextLink('</api/models/org/repo/tree/main?recursive=true&cursor=abc>; rel="next"'),
      "/api/models/org/repo/tree/main?recursive=true&cursor=abc"
    );
  });

  it("ignores other rels and missing headers", () => {
    assert.equal(parseNextLink('</x>; rel="prev"'), undefined);
    assert.equal(parseNextLink(undefined), undefined);
  });
});

describe("ggufHitsFromTree", () => {
  it("keeps nested .gguf files and skips directories", () => {
    const hits = ggufHitsFromTree("unsloth/Qwen3.8-Flash-Next-GGUF", [
      { type: "directory", path: "UD-Q4_K_XL", size: 0 },
      { type: "file", path: "README.md", size: 100 },
      { type: "file", path: "mmproj-F16.gguf", size: 9e8 },
      {
        type: "file",
        path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf",
        size: 1000,
      },
    ]);
    assert.deepEqual(
      hits.map((f) => f.path).sort(),
      [
        "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf",
        "mmproj-F16.gguf",
      ].sort()
    );
  });

  it("copies lfs size and sha256 onto the hit", () => {
    const hits = ggufHitsFromTree("org/model", [
      {
        type: "file",
        path: "model-Q4_K_M.gguf",
        size: 133,
        lfs: { oid: "sha256:" + "ab".repeat(32), size: 12345 },
      },
    ]);
    assert.equal(hits[0]?.size, 12345);
    assert.equal(hits[0]?.sha256, "ab".repeat(32));
    assert.match(hits[0]?.url || "", /org\/model\/resolve\/main\/model-Q4_K_M\.gguf/);
  });
});

describe("split GGUF picker collapse", () => {
  const shards = [
    {
      path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
      size: 10,
      url: "",
    },
    {
      path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf",
      size: 20,
      url: "",
    },
    {
      path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf",
      size: 30,
      url: "",
    },
    {
      path: "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf",
      size: 40,
      url: "",
    },
    { path: "mmproj-F16.gguf", size: 9e8, url: "" },
    { path: "MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf", size: 2e9, url: "" },
    { path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00002.gguf", size: 5, url: "" },
    { path: "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00002-of-00002.gguf", size: 7, url: "" },
  ];

  it("groups shards that share a stem and folder", () => {
    assert.equal(
      splitGgufGroupKey("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf"),
      "UD-Q4_K_XL/qwen3.8-flash-next-ud-q4_k_xl-of-00004"
    );
    assert.equal(splitGgufGroupKey("plain-Q4_K_M.gguf"), undefined);
  });

  it("lists one language row per quant with summed size", () => {
    const rows = languageGgufFiles(shards);
    assert.deepEqual(
      rows.map((f) => f.path),
      [
        "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
        "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00002.gguf",
      ]
    );
    assert.equal(rows[0]?.size, 100);
    assert.equal(rows[0]?.shardCount, 4);
    assert.equal(rows[1]?.size, 12);
    assert.equal(rows[1]?.shardCount, 2);
  });

  it("labels the picker with shard count", () => {
    const [row] = collapseSplitGgufFiles(shards.slice(0, 4));
    assert.match(describeLanguageGgufFile(row!, shards), /4 shards/);
  });

  it("keeps two layouts of one stem as two rows", () => {
    const rows = collapseSplitGgufFiles([
      { path: "Example-Q4-00001-of-00002.gguf", size: 1, url: "" },
      { path: "Example-Q4-00002-of-00002.gguf", size: 1, url: "" },
      { path: "Example-Q4-00001-of-00003.gguf", size: 1, url: "" },
      { path: "Example-Q4-00002-of-00003.gguf", size: 1, url: "" },
      { path: "Example-Q4-00003-of-00003.gguf", size: 1, url: "" },
    ]);
    assert.deepEqual(rows.map((r) => [r.path, r.shardCount]), [
      ["Example-Q4-00001-of-00002.gguf", 2],
      ["Example-Q4-00001-of-00003.gguf", 3],
    ]);
  });

  it("maps any shard to the picker row that owns it", () => {
    const rows = languageGgufFiles(shards);
    const owner = listedGgufOwner(rows, "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00002-of-00002.gguf");
    assert.equal(owner?.path, "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00002.gguf");
    assert.equal(listedGgufOwner(rows, "UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00002-of-00003.gguf"), undefined);
    assert.equal(listedGgufOwner(rows, "missing.gguf"), undefined);
  });

  it("expands a picked shard into every remote part", () => {
    assert.deepEqual(remoteShardPaths("UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"), [
      "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
      "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf",
      "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf",
      "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf",
    ]);
    assert.deepEqual(remoteShardPaths("mmproj-F16.gguf"), ["mmproj-F16.gguf"]);
  });

  it("recognises the first part of a local GGUF with either path separator", () => {
    // DFlash discovery skips later shards. Windows paths used to fail every time.
    assert.equal(isFirstGgufPart("C:\\models\\dflash\\Qwen3.6-27B-DFlash-Q8_0.gguf"), true);
    assert.equal(isFirstGgufPart("C:\\models\\Qwen3.6-27B-DFlash-00001-of-00002.gguf"), true);
    assert.equal(isFirstGgufPart("C:\\models\\Qwen3.6-27B-DFlash-00002-of-00002.gguf"), false);
    assert.equal(isFirstGgufPart("/m/Qwen3.6-27B-DFlash-00001-of-00011.gguf"), true);
    assert.equal(isFirstGgufPart("/m/Qwen3.6-27B-DFlash-00011-of-00011.gguf"), false);
    assert.equal(isFirstGgufPart("/m/Qwen3.6-27B-DFlash.gguf"), true);
  });
});

describe("companion-only download picker", () => {
  const hermihg = [{ path: "mmproj-Qwen3.8-27B-Q5_K-MIX.gguf", size: 347213792, url: "" }];

  it("offers mmproj files when a repo has no language GGUF", () => {
    assert.deepEqual(languageGgufFiles(hermihg).map((f) => f.path), []);
    assert.deepEqual(
      companionGgufFiles(hermihg).map((f) => f.path),
      ["mmproj-Qwen3.8-27B-Q5_K-MIX.gguf"]
    );
    const picker = downloadPickerFiles(hermihg);
    assert.equal(picker.companionOnly, true);
    assert.deepEqual(
      picker.files.map((f) => f.path),
      ["mmproj-Qwen3.8-27B-Q5_K-MIX.gguf"]
    );
    assert.match(describeLanguageGgufFile(hermihg[0]!, hermihg), /vision projector/);
  });

  it("still prefers language files when a repo has both", () => {
    const mixed = [
      { path: "Qwen3.8-27B-Q4_K_M.gguf", size: 17e9, url: "" },
      { path: "mmproj-F16.gguf", size: 9e8, url: "" },
      { path: "mtp-gemma-4-12B-it.gguf", size: 8e8, url: "" },
    ];
    const picker = downloadPickerFiles(mixed);
    assert.equal(picker.companionOnly, false);
    assert.deepEqual(
      picker.files.map((f) => f.path),
      ["Qwen3.8-27B-Q4_K_M.gguf"]
    );
    assert.deepEqual(
      companionGgufFiles(mixed).map((f) => f.path).sort(),
      ["mmproj-F16.gguf", "mtp-gemma-4-12B-it.gguf"].sort()
    );
  });

  it("does not offer imatrix dumps as companions", () => {
    const onlyImatrix = [{ path: "imatrix-qwen3.8-27b.gguf", size: 13642624, url: "" }];
    const picker = downloadPickerFiles(onlyImatrix);
    assert.equal(picker.companionOnly, true);
    assert.deepEqual(picker.files, []);
  });
});

describe("listGgufFilesForReuse", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "llama-aio-reuse-"));
  const hf = (listing: () => Promise<never[]>) => ({
    listGgufFiles: listing,
    localDestFor: (modelId: string, filePath: string) => path.join(dir, modelId.replace("/", "__"), filePath),
  });
  const offline = () => Promise.reject(new Error("listing offline"));

  it("returns the listing when it loads", async () => {
    assert.deepEqual(await listGgufFilesForReuse(hf(async () => []), "o/r", "a.gguf"), []);
  });

  it("allows a fresh transfer when the listing fails and nothing is on disk", async () => {
    assert.equal(await listGgufFilesForReuse(hf(offline), "o/r", "missing-00001-of-00002.gguf"), undefined);
  });

  it("refuses unverifiable reuse when any part is already on disk", async () => {
    fs.mkdirSync(path.join(dir, "o__r"), { recursive: true });
    fs.writeFileSync(path.join(dir, "o__r", "m-00002-of-00002.gguf"), "x");
    await assert.rejects(listGgufFilesForReuse(hf(offline), "o/r", "m-00001-of-00002.gguf"), /cannot be verified.*listing offline|listing offline.*cannot be verified/s);
  });
});
