/**
 * Resumable HTTPS download with idle timeout, size check, and optional sha256.
 */
import { createHash, type Hash } from "crypto";
import * as fs from "fs";
import * as http from "http";
import * as https from "https";
import * as path from "path";
import * as lockfile from "proper-lockfile";
import { ensureDirs } from "./paths";

export class DownloadAbortError extends Error {
  constructor(public readonly reason: "cancel" | "pause") {
    super(reason === "pause" ? "Download paused" : "Download cancelled");
    this.name = "DownloadAbortError";
  }
}

export class GatedDownloadError extends Error {
  constructor(
    public readonly pageUrl: string,
    public readonly status: number
  ) {
    super(
      `HTTP ${status}: this repository is gated. Accept the licence on the model page and add a Hugging Face token.`
    );
    this.name = "GatedDownloadError";
  }
}

export class DownloadVerifyError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "DownloadVerifyError";
  }
}

export interface HttpDownloadProgress {
  received: number;
  total: number;
  bytesPerSec: number;
}

export interface HttpDownloadOptions {
  url: string;
  dest: string;
  token?: string;
  expectedSize?: number;
  /** Hex sha256 (with or without a `sha256:` prefix). */
  expectedSha256?: string;
  headers?: Record<string, string>;
  /** Model page to open when HF returns 401/403. */
  gatedPageUrl?: string;
  idleTimeoutMs?: number;
  signal?: AbortSignal;
  onProgress?: (info: HttpDownloadProgress) => void;
}

const DEFAULT_IDLE_MS = 45_000;
const MAX_REDIRECTS = 8;

export function normalizeSha256(value: string | undefined): string | undefined {
  if (!value) {
    return undefined;
  }
  const hex = value.replace(/^sha256:/i, "").trim().toLowerCase();
  return /^[0-9a-f]{64}$/.test(hex) ? hex : undefined;
}

export function partialDownloadPath(dest: string): string {
  return dest.endsWith(".partial") ? dest : `${dest}.partial`;
}

function request(
  url: string,
  options: https.RequestOptions,
  cb: (res: http.IncomingMessage) => void
): http.ClientRequest {
  return url.startsWith("http://") ? http.get(url, options, cb) : https.get(url, options, cb);
}

/**
 * Resolve a redirect `Location` against the URL that sent it. HF answers a
 * renamed repo with a relative `307 /new-org/model/resolve/…`.
 * Throws on an HTTPS → HTTP downgrade.
 */
export function resolveRedirect(from: string, location: string): string {
  const next = new URL(location, from);
  if (new URL(from).protocol === "https:" && next.protocol !== "https:") {
    throw new Error(`Refusing redirect from HTTPS to ${next.protocol.replace(/:$/, "").toUpperCase()} (${next.host})`);
  }
  return next.toString();
}

/**
 * The bearer token goes only to the origin it was issued for. HF `/resolve/`
 * hops to CDN / presigned storage URLs that must not see it.
 */
export function sendsTokenTo(originalUrl: string, url: string): boolean {
  try {
    return new URL(originalUrl).origin === new URL(url).origin;
  } catch {
    return false;
  }
}

function hashFile(
  filePath: string,
  hash: Hash = createHash("sha256"),
  options: { signal?: AbortSignal; onBytes?: (bytes: number) => void } = {}
): Promise<Hash> {
  return new Promise((resolve, reject) => {
    const stream = fs.createReadStream(filePath, { highWaterMark: 1024 * 1024, signal: options.signal });
    stream.on("data", (chunk) => {
      hash.update(chunk);
      options.onBytes?.(chunk.length);
    });
    stream.on("error", reject);
    stream.on("end", () => resolve(hash));
  });
}

/** Hex sha256 of a file. Reads all of it, so minutes for a big GGUF on a slow disk. */
export async function fileSha256(
  filePath: string,
  options?: { signal?: AbortSignal; onBytes?: (bytes: number) => void }
): Promise<string> {
  return (await hashFile(filePath, undefined, options)).digest("hex");
}

async function existingIsComplete(
  dest: string,
  expectedSize?: number,
  expectedSha256?: string
): Promise<boolean> {
  if (!fs.existsSync(dest)) {
    return false;
  }
  const st = fs.statSync(dest);
  if (!st.isFile() || st.size <= 0) {
    return false;
  }
  if (expectedSize && st.size !== expectedSize) {
    return false;
  }
  if (expectedSha256) {
    const got = await fileSha256(dest);
    return got === expectedSha256;
  }
  return !!expectedSize || st.size > 0;
}

/**
 * Download `url` to `dest`. Writes `dest.partial` until size (and sha256, when
 * known) check out, then renames. A dropped connection leaves the partial so
 * the next call can send `Range`.
 */
export async function downloadHttpFile(options: HttpDownloadOptions): Promise<string> {
  if (options.signal?.aborted) {
    throw new DownloadAbortError(options.signal.reason === "pause" ? "pause" : "cancel");
  }
  const partial = partialDownloadPath(options.dest);
  ensureDirs(path.dirname(partial));
  // Coordinate direct/TUI downloads and other extension windows with both
  // writers and the partial-file cleaner. Heartbeats protect long transfers.
  const release = await lockfile.lock(partial, { realpath: false });
  try {
    return await downloadHttpFileUnlocked(options);
  } finally {
    await release();
  }
}

async function downloadHttpFileUnlocked(options: HttpDownloadOptions): Promise<string> {
  const dest = options.dest;
  const expectedSha256 = normalizeSha256(options.expectedSha256);
  const expectedSize =
    options.expectedSize && options.expectedSize > 0 ? options.expectedSize : undefined;

  if (await existingIsComplete(dest, expectedSize, expectedSha256)) {
    return dest;
  }
  // An existing file that is not this one stays until the verified download is
  // renamed over it: a failed or cancelled transfer must not cost the user the
  // copy they had.
  const partial = partialDownloadPath(dest);
  ensureDirs(path.dirname(partial));

  let existing = 0;
  try {
    const st = fs.statSync(partial);
    if (st.isFile()) {
      existing = st.size;
    }
  } catch {
    existing = 0;
  }

  if (expectedSize && existing > expectedSize) {
    fs.unlinkSync(partial);
    existing = 0;
  }

  const signal = options.signal;
  if (signal?.aborted) {
    throw new DownloadAbortError("cancel");
  }

  // Hash the resumed prefix before the request goes out. Doing it after the
  // ranged response arrived left the socket unread for minutes on big quants.
  let hash: Hash | undefined;
  if (expectedSha256) {
    hash = existing > 0 ? await hashFile(partial) : createHash("sha256");
    if (signal?.aborted) {
      throw new DownloadAbortError("cancel");
    }
  }

  // Every byte is already here (stopped between the last byte and the rename).
  // Asking for the rest would get a 416 and fetch the whole file again.
  if (expectedSize && existing === expectedSize) {
    if (!hash || hash.digest("hex") === expectedSha256) {
      fs.renameSync(partial, dest);
      return dest;
    }
    fs.unlinkSync(partial);
    existing = 0;
    hash = createHash("sha256");
  }

  await new Promise<void>((resolve, reject) => {
    let settled = false;
    let idle: NodeJS.Timeout | undefined;
    let req: http.ClientRequest | undefined;
    let out: fs.WriteStream | undefined;
    const idleMs = options.idleTimeoutMs ?? DEFAULT_IDLE_MS;
    const startedAt = Date.now();
    let received = existing;
    let lastTick = startedAt;
    let lastBytes = existing;
    let responseBytes = 0;
    let rangeBytes: number | undefined;

    const fail = (err: Error) => {
      if (settled) {
        return;
      }
      settled = true;
      if (idle) {
        clearTimeout(idle);
      }
      signal?.removeEventListener("abort", onAbort);
      req?.destroy();
      if (out && !out.closed) {
        // A resumed attempt may open this same partial file immediately.
        // Release the queue's slot only after the old writer is closed.
        out.once("close", () => reject(err));
        out.destroy();
      } else {
        reject(err);
      }
    };

    const ok = () => {
      if (settled) {
        return;
      }
      settled = true;
      if (idle) {
        clearTimeout(idle);
      }
      signal?.removeEventListener("abort", onAbort);
      resolve();
    };

    const onAbort = () => {
      const reason = (signal as AbortSignal & { reason?: string }).reason;
      fail(new DownloadAbortError(reason === "pause" ? "pause" : "cancel"));
    };
    signal?.addEventListener("abort", onAbort);

    const bumpIdle = () => {
      if (idle) {
        clearTimeout(idle);
      }
      idle = setTimeout(() => fail(new Error("Download stalled (idle timeout)")), idleMs);
    };

    /** Drop the partial and start over from byte 0. */
    const restartFromZero = () => {
      try {
        fs.unlinkSync(partial);
      } catch {
        // ignore
      }
      existing = 0;
      received = 0;
      lastBytes = 0;
      hash = expectedSha256 ? createHash("sha256") : undefined;
    };

    const go = (url: string, hops: number) => {
      if (settled) {
        return;
      }
      if (hops > MAX_REDIRECTS) {
        fail(new Error("Too many redirects"));
        return;
      }
      const headers: Record<string, string> = {
        "User-Agent": "llama-aio-vs",
        Accept: "*/*",
        ...(options.headers || {}),
      };
      if (options.token && sendsTokenTo(options.url, url)) {
        headers.Authorization = `Bearer ${options.token}`;
      }
      if (existing > 0) {
        headers.Range = `bytes=${existing}-`;
      }
      bumpIdle(); // Include DNS/connect/TLS/headers and each redirect target.
      try {
        req = request(url, { headers }, (res) => {
          if (settled) {
            res.destroy();
            return;
          }
          const status = res.statusCode || 0;
          if (status >= 300 && status < 400 && res.headers.location) {
            res.resume();
            let next: string;
            try {
              next = resolveRedirect(url, res.headers.location);
            } catch (err) {
              fail(err instanceof Error ? err : new Error(String(err)));
              return;
            }
            go(next, hops + 1);
            return;
          }
          if (status === 401 || status === 403) {
            res.resume();
            fail(new GatedDownloadError(options.gatedPageUrl || url, status));
            return;
          }
          if (status === 416 && existing > 0) {
            res.resume();
            restartFromZero();
            go(options.url, hops + 1);
            return;
          }
          if (status < 200 || status >= 300) {
            res.resume();
            fail(new Error(`Download failed: HTTP ${status}`));
            return;
          }

          if (status === 200 && existing > 0) {
            // Server ignored Range: the body is the whole file.
            restartFromZero();
          }

          const length = Number(res.headers["content-length"] || 0);
          responseBytes = 0;
          rangeBytes = undefined;
          if (status === 206) {
            const match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(res.headers["content-range"] || "");
            const [start, end, size] = match ? match.slice(1).map(Number) : [];
            if (!match || ![start, end, size].every(Number.isSafeInteger) ||
              start !== existing || end < start || end !== size - 1 ||
              (expectedSize !== undefined && size !== expectedSize) ||
              (length > 0 && length !== end - start + 1)) {
              res.resume();
              fail(new DownloadVerifyError("Invalid Content-Range for resumed download"));
              return;
            }
            rangeBytes = end - start + 1;
          }
          const total =
            status === 206 && length > 0
              ? existing + length
              : length > 0
                ? length
                : expectedSize || 0;

          out = fs.createWriteStream(partial, { flags: existing > 0 ? "a" : "w" });
          bumpIdle();
          res.on("error", fail);
          out.on("error", fail);
          res.on("data", (chunk: Buffer) => {
            received += chunk.length;
            responseBytes += chunk.length;
            hash?.update(chunk);
            bumpIdle();
            const now = Date.now();
            const dt = Math.max(1, now - lastTick);
            if (now - lastTick >= 250) {
              const bytesPerSec = ((received - lastBytes) * 1000) / dt;
              lastTick = now;
              lastBytes = received;
              options.onProgress?.({ received, total, bytesPerSec });
            }
          });
          res.pipe(out);
          out.on("finish", () => {
            out?.close((closeErr) => {
              if (closeErr) {
                fail(closeErr);
                return;
              }
              if (rangeBytes !== undefined && responseBytes !== rangeBytes) {
                fail(new DownloadVerifyError("Resumed response length did not match Content-Range"));
                return;
              }
              if (expectedSha256 && hash) {
                const got = hash.digest("hex");
                if (got !== expectedSha256) {
                  fail(new DownloadVerifyError(`sha256 mismatch (got ${got.slice(0, 12)}…)`));
                  return;
                }
              }
              ok();
            });
          });
        });
      } catch (err) {
        // Malformed URL or header: http.get throws synchronously.
        fail(err instanceof Error ? err : new Error(String(err)));
        return;
      }
      req.on("error", fail);
    };

    go(options.url, 0);
  });

  if (signal?.aborted) {
    throw new DownloadAbortError(signal.reason === "pause" ? "pause" : "cancel");
  }
  const st = fs.statSync(partial);
  if (expectedSize && st.size !== expectedSize) {
    throw new DownloadVerifyError(
      `Downloaded size ${st.size} did not match expected ${expectedSize}`
    );
  }
  fs.renameSync(partial, dest);
  return dest;
}
