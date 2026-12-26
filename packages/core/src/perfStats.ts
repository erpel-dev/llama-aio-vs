import { Emitter } from "./events";
import type { ContextBreakdown } from "./contextBreakdown";
import { scaleBreakdownToServerPrompt } from "./contextBreakdown";
import { positiveRate } from "./llamaTimings";
import type { PromptReplacementStats } from "./promptReplacer";
import type { SpeculativeMode } from "./types";

export type ContextLevel = "ok" | "warn" | "critical";

/** How a request ended. */
export type PerfOutcome = "completed" | "cancelled" | "failed";

/**
 * What an in-flight request is doing, as far as it can be observed:
 * `waiting` = sent, nothing back yet; `prompt` = the server reported prompt
 * progress; `generating` = output tokens are arriving.
 */
export type PerfStage = "waiting" | "prompt" | "generating";

/** Server-measured prompt processing (llama.cpp `prompt_progress`). */
export interface PromptProgress {
  total: number;
  /** Tokens reused from the prefix cache (part of `processed`). */
  cache: number;
  processed: number;
  timeMs: number;
}

/** One finished Copilot → llama.cpp call, for the sidebar history list. */
export interface PerfCallSummary {
  finishedAt: number;
  /** Completed (default when absent), cancelled or failed. */
  outcome?: PerfOutcome;
  /** Server/model identity the call ran against (see `PerfStats.setTarget`). */
  target?: string;
  durationMs?: number;
  completionTokens?: number;
  promptTokens?: number;
  genTokPerSec?: number;
  promptTokPerSec?: number;
  cacheHitPct?: number;
  draftAcceptancePct?: number;
  tokensSaved?: number;
}

const PERF_HISTORY_MAX = 8;
/** Ignore the first ~400 ms of wall-clock tok/s — that window is almost always a spike. */
const LIVE_GEN_MIN_MS = 400;
const LIVE_GEN_MIN_TOKENS = 16;
const GEN_EMA = 0.35;

/** Last (or in-flight) generation performance from llama-server. */
export interface GenerationPerf {
  /** True while a Copilot chat response is streaming. */
  generating: boolean;
  /** Wall-clock start of the current/last generation. */
  startedAt?: number;
  /** Wall-clock end of the last completed generation. */
  finishedAt?: number;
  promptTokens?: number;
  completionTokens?: number;
  /** Slot context size (n_ctx) used for the meter. */
  contextLimit?: number;
  /** promptTokens / contextLimit · 100 */
  contextPct?: number;
  contextLevel?: ContextLevel;
  /** True when prompt token count is a client-side estimate. */
  contextEstimated?: boolean;
  /** Prompt processing speed (tok/s), from llama timings when available. */
  promptTokPerSec?: number;
  /** Generation speed (tok/s). Prefer server timings; else live estimate. */
  genTokPerSec?: number;
  /** True when genTokPerSec came from a live estimate, not server timings. */
  estimated?: boolean;
  source?: "server" | "estimate";
  /** Speculative / MTP draft tokens generated (`timings.draft_n`). */
  draftTokens?: number;
  /** Speculative / MTP draft tokens accepted (`timings.draft_n_accepted`). */
  draftTokensAccepted?: number;
  /** 100 * draftTokensAccepted / draftTokens when draftTokens > 0. */
  draftAcceptancePct?: number;
  /** Prompt tokens reused from the KV prefix cache (`timings.cache_n`). */
  cachedPromptTokens?: number;
  /** Prompt tokens evaluated this call (`timings.prompt_n`). */
  processedPromptTokens?: number;
  /** 100 * cached / (cached + processed) — prompt cache hit rate. */
  cacheHitPct?: number;
  /** Current load-settings speculative mode. */
  speculativeMode?: SpeculativeMode;
  /** System-prompt find/replace savings for the last request. */
  promptReplacements?: PromptReplacementStats;
  /** Segmented context-bar breakdown (Tools / System / History / …). */
  contextBreakdown?: ContextBreakdown;
  /**
   * True while generating and prompt/reuse/MTP numbers are still from the
   * previous completed call (llama.cpp only sends those timings at the end).
   */
  showingPreviousCall?: boolean;
  /** Model mode this extension sent with the last request on this target (e.g. "No Think"). */
  modelMode?: string;
  /** Stage of the in-flight request; undefined when idle. */
  stage?: PerfStage;
  /** Latest server prompt progress for the in-flight request (never estimated). */
  promptProgress?: PromptProgress;
  /** True when this request asked the server for prompt progress. */
  progressRequested?: boolean;
  /** Max output tokens reserved for the reply (counts against the window). */
  replyReserve?: number;
  /** True when the reply streamed reasoning; completion tokens then include thinking. */
  thinking?: boolean;
  /** How the last (non-generating) request ended; undefined before any request. */
  outcome?: PerfOutcome;
  /** Server/model identity these numbers belong to. */
  target?: string;
  /** Newest-first summaries of recent calls on the current target. */
  history?: PerfCallSummary[];
}

/** Snapshot of the last Copilot → llama.cpp chat request (for debug "View context"). */
export interface LastChatRequestContext {
  capturedAt: string;
  model: string;
  slotContext: number;
  estimatedPromptTokens: number;
  /** Present when the rendered text was counted by the server before inference. */
  promptTokenSource?: "server-tokenizer";
  messageCount: number;
  toolCount: number;
  /** OpenAI-style messages forwarded to llama.cpp. */
  messages: unknown[];
  /** OpenAI-style tool definitions (may be large). */
  tools: unknown[];
  promptReplacements?: PromptReplacementStats;
  /** Selected Copilot model mode (e.g. Think / No Think), if any. */
  modelMode?: string;
  contextBreakdown?: ContextBreakdown;
}

/** Snapshot of the last streamed assistant reply (for empty-response debugging). */
export interface LastChatResponseTrace {
  capturedAt: string;
  model: string;
  toolsEnabled: boolean;
  /** Raw concatenated delta/message content from the stream. */
  assembledText: string;
  /** Raw reasoning_content from the stream (think models). */
  assembledReasoning: string;
  /** Text after stripping think tags + recognized <tool_call> XML blocks. */
  visibleText: string;
  /** OpenAI-style tool_calls assembled from the stream. */
  structuredToolCalls: Array<{ id: string; name: string; arguments: string }>;
  /** Qwen/Hermes XML tool calls parsed from assembledText. */
  xmlToolCalls: Array<{ name: string; input: object; raw: string }>;
  /** Parts actually reported to Copilot Chat. */
  emittedTextChars: number;
  emittedReasoningChars?: number;
  emittedToolCallCount: number;
  finishReason?: string;
  emptyToChat: boolean;
  note?: string;
}

function formatRate(n: number | undefined): string | undefined {
  if (typeof n !== "number" || !Number.isFinite(n) || n <= 0) {
    return undefined;
  }
  return n >= 100 ? n.toFixed(0) : n.toFixed(1);
}

function contextLevel(pct: number | undefined): ContextLevel | undefined {
  if (typeof pct !== "number" || !Number.isFinite(pct)) {
    return undefined;
  }
  if (pct >= 90) {
    return "critical";
  }
  if (pct >= 80) {
    return "warn";
  }
  return "ok";
}

function withContextFields(
  base: GenerationPerf,
  promptTokens: number | undefined,
  contextLimit: number | undefined,
  contextEstimated?: boolean
): Pick<
  GenerationPerf,
  "promptTokens" | "contextLimit" | "contextPct" | "contextLevel" | "contextEstimated"
> {
  const limit = contextLimit ?? base.contextLimit;
  const prompt = promptTokens ?? base.promptTokens;
  let contextPct: number | undefined;
  if (typeof prompt === "number" && typeof limit === "number" && limit > 0) {
    contextPct = Math.min(999, Math.round((prompt / limit) * 1000) / 10);
  }
  return {
    promptTokens: prompt,
    contextLimit: limit,
    contextPct,
    contextLevel: contextLevel(contextPct),
    contextEstimated:
      contextEstimated !== undefined ? contextEstimated : base.contextEstimated,
  };
}

/** One request's own numbers, so requests that overlap do not overwrite each other. */
interface PerfRun {
  id: number;
  perf: GenerationPerf;
  /** Which chat it belongs to, for the context warning. */
  chat?: string;
  /** Wall-clock of the first completion token (excludes prompt eval from live tok/s). */
  genStartedAt?: number;
  /** EMA of live generation tok/s (avoids the first-sample spike). */
  smoothedGen?: number;
  /** Prompt tok/s reported for this request; `perf` may still show the previous call's. */
  promptRate?: number;
}

export interface ContextAlert {
  level: "warn" | "critical";
  pct: number;
  used: number;
  limit: number;
}

/** Chats whose context warning level is remembered. */
const ALERT_CHATS_MAX = 100;

export class PerfStats {
  private readonly _onDidChange = new Emitter<GenerationPerf>();
  readonly onDidChange = this._onDidChange.event;

  /** The request on display: the newest in flight, else the last one that ended. */
  private shown: PerfRun = { id: 0, perf: { generating: false } };
  /** Requests in flight on the current target, oldest first. */
  private readonly runs = new Map<number, PerfRun>();
  private history: PerfCallSummary[] = [];
  /** Highest warning already given, per target and chat. */
  private readonly alertBands = new Map<string, 80 | 90>();
  private pendingAlert: ContextAlert | undefined;
  /** Last Copilot → llama.cpp chat request (for debug "View context"). */
  private lastRequest: LastChatRequestContext | undefined;
  /** Last streamed assistant payload (for debug "View last response"). */
  private lastResponse: LastChatResponseTrace | undefined;
  private nextRequest = 1;
  private target: string | undefined;

  get(): GenerationPerf {
    const target = this.target;
    const history = target === undefined
      ? this.history.slice()
      : this.history.filter((h) => h.target === undefined || h.target === target);
    return { ...this.shown.perf, history };
  }

  /**
   * Bind the live numbers to one server + model. A different target clears
   * the live tiles (they described another model) and makes any in-flight
   * request's late events stale; history rows stay but are filtered to the
   * active target, so switching back shows that target's calls again.
   */
  setTarget(target: string | undefined): void {
    if (target === this.target) {
      return;
    }
    this.target = target;
    this.runs.clear();
    this.pendingAlert = undefined;
    this.shown = { id: 0, perf: { generating: false, speculativeMode: this.shown.perf.speculativeMode, target } };
    this._onDidChange.fire(this.get());
  }

  getTarget(): string | undefined {
    return this.target;
  }

  /** The request an event belongs to; undefined when it ended or its target is gone. */
  private run(requestId: number | undefined): PerfRun | undefined {
    return requestId === undefined ? this.shown : this.runs.get(requestId);
  }

  /** Announce live progress; a request behind the one on display changes nothing to see. */
  private changed(run: PerfRun): void {
    if (run === this.shown) {
      this._onDidChange.fire(this.get());
    }
  }

  /**
   * `run` ended. While others are still in flight, show the newest of those:
   * the display must not read as idle. The finished numbers stay in the history,
   * and in the tiles until that request has its own.
   */
  private finish(run: PerfRun): void {
    this.runs.delete(run.id);
    const next = run === this.shown ? [...this.runs.values()].at(-1) : undefined;
    if (!next) {
      return;
    }
    const done = run.perf;
    const perf = next.perf;
    const noRates = perf.genTokPerSec === undefined && perf.promptTokPerSec === undefined;
    if (done.outcome === "completed" && (perf.showingPreviousCall || noRates)) {
      next.perf = {
        ...perf,
        promptTokPerSec: done.promptTokPerSec,
        genTokPerSec: done.genTokPerSec,
        draftTokens: done.draftTokens,
        draftTokensAccepted: done.draftTokensAccepted,
        draftAcceptancePct: done.draftAcceptancePct,
        cachedPromptTokens: done.cachedPromptTokens,
        processedPromptTokens: done.processedPromptTokens,
        cacheHitPct: done.cacheHitPct,
        showingPreviousCall: true,
      };
    }
    this.shown = next;
  }

  hasLastRequestContext(): boolean {
    return !!this.lastRequest;
  }

  hasLastResponseTrace(): boolean {
    return !!this.lastResponse;
  }

  getLastRequestContext(): LastChatRequestContext | undefined {
    return this.lastRequest ? structuredClone(this.lastRequest) : undefined;
  }

  getLastResponseTrace(): LastChatResponseTrace | undefined {
    return this.lastResponse ? structuredClone(this.lastResponse) : undefined;
  }

  /** Store the outbound chat body for later inspection in an editor. */
  recordRequestContext(
    ctx: Omit<LastChatRequestContext, "capturedAt" | "messageCount" | "toolCount"> & {
      capturedAt?: string;
    }
  ): void {
    this.lastRequest = {
      capturedAt: ctx.capturedAt || new Date().toISOString(),
      model: ctx.model,
      slotContext: ctx.slotContext,
      estimatedPromptTokens: ctx.estimatedPromptTokens,
      ...(ctx.promptTokenSource ? { promptTokenSource: ctx.promptTokenSource } : {}),
      messageCount: Array.isArray(ctx.messages) ? ctx.messages.length : 0,
      toolCount: Array.isArray(ctx.tools) ? ctx.tools.length : 0,
      messages: ctx.messages,
      tools: ctx.tools,
      promptReplacements: ctx.promptReplacements,
      modelMode: ctx.modelMode,
      contextBreakdown: ctx.contextBreakdown,
    };
  }

  /** Store the last streamed assistant payload (including empty-to-Chat cases). */
  recordResponseTrace(
    trace: Omit<LastChatResponseTrace, "capturedAt" | "emptyToChat"> & {
      capturedAt?: string;
      emptyToChat?: boolean;
    }
  ): void {
    const emptyToChat =
      trace.emptyToChat ??
      (trace.emittedTextChars <= 0 && trace.emittedToolCallCount <= 0);
    this.lastResponse = {
      capturedAt: trace.capturedAt || new Date().toISOString(),
      model: trace.model,
      toolsEnabled: trace.toolsEnabled,
      assembledText: trace.assembledText,
      assembledReasoning: trace.assembledReasoning || "",
      visibleText: trace.visibleText,
      structuredToolCalls: trace.structuredToolCalls,
      xmlToolCalls: trace.xmlToolCalls,
      emittedTextChars: trace.emittedTextChars,
      emittedReasoningChars: trace.emittedReasoningChars,
      emittedToolCallCount: trace.emittedToolCallCount,
      finishReason: trace.finishReason,
      emptyToChat,
      note: trace.note,
    };
    this._onDidChange.fire(this.get());
  }

  /** Human-readable dump of the last request (markdown + JSON). */
  formatLastRequestContext(): string | undefined {
    const ctx = this.lastRequest;
    if (!ctx) {
      return undefined;
    }
    const lines: string[] = [
      "# Llama AIO — last Copilot → llama.cpp call",
      "",
      `- Captured: ${ctx.capturedAt}`,
      `- Model: ${ctx.model}`,
      `- Slot context: ${ctx.slotContext.toLocaleString()} tokens`,
      ctx.promptTokenSource === "server-tokenizer"
        ? `- Prompt tokens: ${ctx.estimatedPromptTokens.toLocaleString()} (server tokenizer)`
        : `- Estimated prompt tokens: ${ctx.estimatedPromptTokens.toLocaleString()}`,
      `- Messages: ${ctx.messageCount}`,
      `- Tools: ${ctx.toolCount}`,
    ];
    if (ctx.modelMode) {
      lines.push(`- Model mode: ${ctx.modelMode}`);
    }
    if (ctx.contextBreakdown) {
      const parts = ctx.contextBreakdown.segments
        .filter((s) => s.tokens > 0)
        .map((s) => `${s.label} ≈${s.tokens.toLocaleString()}`);
      if (parts.length) {
        lines.push(`- Context breakdown: ${parts.join(" · ")}`);
      }
    }
    if (ctx.promptReplacements) {
      const pr = ctx.promptReplacements;
      lines.push(
        `- Prompt replacements: ${pr.enabled ? "on" : "off"}` +
          (pr.enabled
            ? ` · saved ≈${pr.tokensSaved.toLocaleString()} tokens (${pr.pctSaved}% of request)`
            : "")
      );
      if (pr.matchedRuleNames.length) {
        lines.push(`- Matched rules: ${pr.matchedRuleNames.join("; ")}`);
      }
    }
    lines.push("", "");

    if (Array.isArray(ctx.tools) && ctx.tools.length) {
      lines.push("## Tool names");
      lines.push("");
      for (const t of ctx.tools) {
        const fn = (t as { function?: { name?: string; description?: string } }).function;
        const name = fn?.name || "(unnamed)";
        const desc = (fn?.description || "").replace(/\s+/g, " ").trim();
        lines.push(`- \`${name}\`${desc ? ` — ${desc.slice(0, 160)}${desc.length > 160 ? "…" : ""}` : ""}`);
      }
      lines.push("");
    }

    if (Array.isArray(ctx.messages)) {
      lines.push("## Messages");
      lines.push("");
      ctx.messages.forEach((m, i) => {
        const msg = m as {
          role?: string;
          content?: string | null;
          tool_call_id?: string;
          tool_calls?: unknown;
        };
        const role = msg.role || "?";
        lines.push(`### [${i}] ${role}${msg.tool_call_id ? ` (tool_call_id=${msg.tool_call_id})` : ""}`);
        lines.push("");
        if (msg.content != null && msg.content !== "") {
          lines.push("```");
          lines.push(String(msg.content));
          lines.push("```");
          lines.push("");
        }
        if (msg.tool_calls) {
          lines.push("```json");
          lines.push(JSON.stringify(msg.tool_calls, null, 2));
          lines.push("```");
          lines.push("");
        }
        if ((msg.content == null || msg.content === "") && !msg.tool_calls) {
          lines.push("_(empty)_");
          lines.push("");
        }
      });
    }

    lines.push("## Raw JSON (messages + tools)");
    lines.push("");
    lines.push("```json");
    lines.push(
      JSON.stringify(
        {
          model: ctx.model,
          slotContext: ctx.slotContext,
          estimatedPromptTokens: ctx.estimatedPromptTokens,
          messages: ctx.messages,
          tools: ctx.tools,
        },
        null,
        2
      )
    );
    lines.push("```");
    lines.push("");
    return lines.join("\n");
  }

  /** Human-readable dump of the last assistant stream (markdown). */
  formatLastResponseTrace(): string | undefined {
    const ctx = this.lastResponse;
    if (!ctx) {
      return undefined;
    }
    const lines: string[] = [
      "# Llama AIO — last llama.cpp → Copilot response",
      "",
      `- Captured: ${ctx.capturedAt}`,
      `- Model: ${ctx.model}`,
      `- Tools enabled: ${ctx.toolsEnabled ? "yes" : "no"}`,
      `- Emitted to Chat: ${ctx.emittedTextChars.toLocaleString()} text chars, ${ctx.emittedToolCallCount} tool call(s)`,
      `- Thinking emitted: ${(ctx.emittedReasoningChars ?? 0).toLocaleString()} chars`,
      `- Finish reason: ${ctx.finishReason || "not reported"}`,
      `- Empty to Chat: ${ctx.emptyToChat ? "yes" : "no"}`,
    ];
    if (ctx.note) {
      lines.push(`- Note: ${ctx.note}`);
    }
    lines.push("");

    lines.push("## Assembled stream text (raw content)");
    lines.push("");
    if (ctx.assembledText) {
      lines.push("```");
      lines.push(ctx.assembledText);
      lines.push("```");
    } else {
      lines.push("_(empty — no delta/message content in the SSE stream)_");
    }
    lines.push("");

    lines.push("## Assembled reasoning_content");
    lines.push("");
    if (ctx.assembledReasoning) {
      lines.push("```");
      lines.push(ctx.assembledReasoning);
      lines.push("```");
    } else {
      lines.push("_(empty)_");
    }
    lines.push("");

    lines.push("## Visible text (after stripping think tags + tool XML)");
    lines.push("");
    if (ctx.visibleText) {
      lines.push("```");
      lines.push(ctx.visibleText);
      lines.push("```");
    } else {
      lines.push("_(empty)_");
    }
    lines.push("");

    lines.push("## Structured tool_calls (OpenAI stream)");
    lines.push("");
    if (ctx.structuredToolCalls.length) {
      lines.push("```json");
      lines.push(JSON.stringify(ctx.structuredToolCalls, null, 2));
      lines.push("```");
    } else {
      lines.push("_(none)_");
    }
    lines.push("");

    lines.push("## Parsed XML tool_calls");
    lines.push("");
    if (ctx.xmlToolCalls.length) {
      for (const [i, call] of ctx.xmlToolCalls.entries()) {
        lines.push(`### [${i}] \`${call.name}\``);
        lines.push("");
        lines.push("```json");
        lines.push(JSON.stringify(call.input, null, 2));
        lines.push("```");
        lines.push("");
        lines.push("<details><summary>Raw XML</summary>");
        lines.push("");
        lines.push("```");
        lines.push(call.raw);
        lines.push("```");
        lines.push("");
        lines.push("</details>");
        lines.push("");
      }
    } else {
      lines.push(
        "_(none matched `<tool_call>` XML — Hermes `<function=` / Cursor `<arg_key>` / `<arg_value>`)_"
      );
      lines.push("");
    }

    lines.push("## Tips");
    lines.push("");
    lines.push(
      "- If **Empty to Chat** is yes but Assembled text/reasoning is not empty, the model likely used a tool format we do not parse, or tools were enabled and everything was stripped without a valid parse."
    );
    lines.push(
      "- If both content and reasoning are empty while the terminal showed tokens, the stream may use a field we still do not read."
    );
    lines.push("");
    return lines.join("\n");
  }

  /**
   * Keep speculative label in sync with Load settings (clears stale drafts when off).
   * `undefined` = not known (remote server): draft stats show only when timings carry them.
   */
  setSpeculativeMode(mode: SpeculativeMode | undefined): void {
    const clearDrafts = mode === "off";
    const hadDrafts =
      this.shown.perf.draftTokens !== undefined ||
      this.shown.perf.draftTokensAccepted !== undefined ||
      this.shown.perf.draftAcceptancePct !== undefined;
    if (this.shown.perf.speculativeMode === mode && !(clearDrafts && hadDrafts)) {
      return;
    }
    this.shown.perf = {
      ...this.shown.perf,
      speculativeMode: mode,
      ...(clearDrafts
        ? {
            draftTokens: undefined,
            draftTokensAccepted: undefined,
            draftAcceptancePct: undefined,
          }
        : {}),
    };
    this._onDidChange.fire(this.get());
  }

  begin(opts?: {
    contextLimit?: number;
    estimatedPromptTokens?: number;
    promptReplacements?: PromptReplacementStats;
    speculativeMode?: SpeculativeMode | undefined;
    contextBreakdown?: ContextBreakdown;
    /** Server/model identity; a change resets live numbers first. */
    target?: string;
    /** The request asked for llama.cpp `prompt_progress`. */
    progressRequested?: boolean;
    /** Mode applied to this request; undefined = profile-free sampling. */
    modelMode?: string;
    replyReserve?: number;
    /** Identity of the chat (see `conversationKey`): each chat gets its own context warning. */
    chat?: string;
  }): number {
    if (opts && "target" in opts) {
      this.setTarget(opts.target);
    }
    const requestId = this.nextRequest++;
    const prev = this.shown.perf;
    const ctx = withContextFields(
      prev,
      opts?.estimatedPromptTokens,
      opts?.contextLimit ?? prev.contextLimit,
      // A count left over from the previous call is no measurement of this one.
      opts?.estimatedPromptTokens !== undefined || prev.promptTokens !== undefined ? true : prev.contextEstimated
    );
    const perf: GenerationPerf = {
      generating: true,
      startedAt: Date.now(),
      estimated: true,
      source: "estimate",
      completionTokens: undefined,
      thinking: undefined,
      stage: "waiting",
      promptProgress: undefined,
      progressRequested: !!opts?.progressRequested,
      modelMode: opts?.modelMode,
      replyReserve: opts?.replyReserve,
      // Keep last-call prompt / reuse / MTP / gen until this request's
      // timings arrive — llama.cpp does not send draft_n / cache_n mid-stream.
      promptTokPerSec: prev.promptTokPerSec,
      genTokPerSec: prev.genTokPerSec,
      draftTokens: prev.draftTokens,
      draftTokensAccepted: prev.draftTokensAccepted,
      draftAcceptancePct: prev.draftAcceptancePct,
      cachedPromptTokens: prev.cachedPromptTokens,
      processedPromptTokens: prev.processedPromptTokens,
      cacheHitPct: prev.cacheHitPct,
      showingPreviousCall: !!(
        prev.promptTokPerSec ||
        prev.cacheHitPct !== undefined ||
        prev.draftAcceptancePct !== undefined ||
        prev.genTokPerSec
      ),
      speculativeMode: opts?.speculativeMode ?? prev.speculativeMode,
      promptReplacements: opts?.promptReplacements ?? prev.promptReplacements,
      contextBreakdown: opts?.contextBreakdown ?? prev.contextBreakdown,
      outcome: undefined,
      target: this.target,
      ...ctx,
    };
    this.shown = { id: requestId, perf, chat: opts?.chat };
    this.runs.set(requestId, this.shown);
    this._onDidChange.fire(this.get());
    return requestId;
  }

  /**
   * Live update while tokens stream. Uses server tok/s when provided;
   * otherwise estimates from elapsed time since the first completion token
   * (so prompt eval does not drag the generation rate down).
   */
  tick(
    completionTokens: number,
    opts?: { genTokPerSec?: number; promptTokPerSec?: number; now?: number; requestId?: number }
  ): void {
    const run = this.run(opts?.requestId);
    if (!run?.perf.generating || !run.perf.startedAt) {
      return;
    }
    const now = opts?.now ?? Date.now();
    const promptTokPerSec = positiveRate(opts?.promptTokPerSec) ?? run.perf.promptTokPerSec;
    const serverGen = positiveRate(opts?.genTokPerSec);
    let genTokPerSec = run.perf.genTokPerSec;
    let estimated = run.perf.estimated;
    let source = run.perf.source;
    let nextCompletion = run.perf.completionTokens;
    let showingPreviousCall = run.perf.showingPreviousCall;
    if (positiveRate(opts?.promptTokPerSec)) {
      run.promptRate = promptTokPerSec;
      showingPreviousCall = false;
    }

    let stage = run.perf.stage;
    if (typeof completionTokens === "number" && completionTokens > 0) {
      stage = "generating";
      nextCompletion = completionTokens;
      if (!run.genStartedAt) {
        run.genStartedAt = now;
      }
      if (serverGen) {
        run.smoothedGen =
          run.smoothedGen == null
            ? serverGen
            : run.smoothedGen * (1 - GEN_EMA) + serverGen * GEN_EMA;
        genTokPerSec = run.smoothedGen;
        estimated = false;
        source = "server";
        showingPreviousCall = false;
      } else if (source === "server" && positiveRate(run.perf.genTokPerSec) && !run.perf.showingPreviousCall) {
        genTokPerSec = run.perf.genTokPerSec;
        estimated = false;
      } else {
        const elapsedMs = Math.max(0, now - run.genStartedAt);
        if (elapsedMs >= LIVE_GEN_MIN_MS && completionTokens >= LIVE_GEN_MIN_TOKENS) {
          const instant = completionTokens / (elapsedMs / 1000);
          run.smoothedGen =
            run.smoothedGen == null
              ? instant
              : run.smoothedGen * (1 - GEN_EMA) + instant * GEN_EMA;
          genTokPerSec = run.smoothedGen;
          estimated = true;
          source = "estimate";
          showingPreviousCall = false;
        }
      }
    } else if (serverGen) {
      run.smoothedGen =
        run.smoothedGen == null
          ? serverGen
          : run.smoothedGen * (1 - GEN_EMA) + serverGen * GEN_EMA;
      genTokPerSec = run.smoothedGen;
      estimated = false;
      source = "server";
      showingPreviousCall = false;
    }

    run.perf = {
      ...run.perf,
      completionTokens: nextCompletion,
      genTokPerSec,
      estimated,
      source,
      promptTokPerSec,
      showingPreviousCall,
      stage,
    };
    this.changed(run);
  }

  /** Server prompt progress for the in-flight request; ignored once output started. */
  promptProgress(progress: PromptProgress, requestId?: number): void {
    const run = this.run(requestId);
    if (!run?.perf.generating || run.perf.stage === "generating") {
      return;
    }
    run.perf = { ...run.perf, stage: "prompt", promptProgress: { ...progress } };
    this.changed(run);
  }

  /** Update context meter without ending the generation (e.g. early usage). */
  updateContext(opts: {
    promptTokens?: number;
    contextLimit?: number;
    estimated?: boolean;
    requestId?: number;
  }): void {
    const run = this.run(opts.requestId);
    if (!run) {
      return;
    }
    const ctx = withContextFields(
      run.perf,
      opts.promptTokens,
      opts.contextLimit ?? run.perf.contextLimit,
      opts.estimated
    );
    let contextBreakdown = run.perf.contextBreakdown;
    if (
      contextBreakdown &&
      typeof opts.promptTokens === "number" &&
      opts.estimated === false
    ) {
      contextBreakdown = scaleBreakdownToServerPrompt(
        contextBreakdown,
        opts.promptTokens,
        opts.contextLimit ?? run.perf.contextLimit
      );
    }
    run.perf = { ...run.perf, ...ctx, contextBreakdown };
    this.checkContext(run);
    this._onDidChange.fire(this.get());
  }

  /**
   * Final numbers from llama-server `timings` / `usage`. What they omit stays
   * empty unless this request reported it earlier: `run.perf` can still show
   * the previous call's rates, and those are not this request's measurements.
   */
  complete(partial: Partial<GenerationPerf>, requestId?: number): void {
    const run = this.run(requestId);
    if (!run) {
      return;
    }
    const finishedAt = Date.now();
    const startedAt = run.perf.startedAt;
    const serverGen = positiveRate(partial.genTokPerSec);
    const serverPrompt = positiveRate(partial.promptTokPerSec);
    let genTokPerSec = serverGen ?? positiveRate(run.smoothedGen);
    const completionTokens = partial.completionTokens ?? run.perf.completionTokens;
    const source = partial.source || (serverGen ? "server" : "estimate");
    if (
      !positiveRate(genTokPerSec) &&
      typeof completionTokens === "number" &&
      (run.genStartedAt || startedAt)
    ) {
      const origin = run.genStartedAt ?? startedAt!;
      const elapsedSec = Math.max(LIVE_GEN_MIN_MS / 1000, (finishedAt - origin) / 1000);
      genTokPerSec = completionTokens / elapsedSec;
    }

    const ctx = withContextFields(
      run.perf,
      partial.promptTokens,
      partial.contextLimit ?? run.perf.contextLimit,
      partial.promptTokens !== undefined ? source !== "server" : run.perf.contextEstimated
    );
    // Server usage is authoritative.
    if (partial.promptTokens !== undefined && source === "server") {
      ctx.contextEstimated = false;
    }

    let draftTokens: number | undefined;
    let draftTokensAccepted: number | undefined;
    let draftAcceptancePct: number | undefined;
    if ("draftTokens" in partial) {
      if (typeof partial.draftTokens === "number" && partial.draftTokens > 0) {
        draftTokens = partial.draftTokens;
        draftTokensAccepted =
          typeof partial.draftTokensAccepted === "number" ? partial.draftTokensAccepted : 0;
        draftAcceptancePct = Math.round((draftTokensAccepted / draftTokens) * 1000) / 10;
      }
      // else: timings omitted draft_n / draft_n===0 → leave undefined (MTP: —)
    }

    let cachedPromptTokens: number | undefined;
    let processedPromptTokens: number | undefined;
    let cacheHitPct: number | undefined;
    if ("cachedPromptTokens" in partial || "processedPromptTokens" in partial) {
      cachedPromptTokens = partial.cachedPromptTokens;
      processedPromptTokens = partial.processedPromptTokens;
      const total = (cachedPromptTokens ?? 0) + (processedPromptTokens ?? 0);
      if (typeof cachedPromptTokens === "number" && total > 0) {
        cacheHitPct = Math.round((cachedPromptTokens / total) * 1000) / 10;
      }
    }

    const speculativeMode = partial.speculativeMode ?? run.perf.speculativeMode;
    if (speculativeMode === "off") {
      draftTokens = undefined;
      draftTokensAccepted = undefined;
      draftAcceptancePct = undefined;
    }

    let contextBreakdown = partial.contextBreakdown ?? run.perf.contextBreakdown;
    if (
      contextBreakdown &&
      typeof partial.promptTokens === "number" &&
      source === "server"
    ) {
      contextBreakdown = scaleBreakdownToServerPrompt(
        contextBreakdown,
        partial.promptTokens,
        partial.contextLimit ?? run.perf.contextLimit
      );
    }

    run.perf = {
      ...run.perf,
      ...partial,
      completionTokens,
      genTokPerSec,
      promptTokPerSec: serverPrompt ?? run.promptRate,
      draftTokens,
      draftTokensAccepted,
      draftAcceptancePct,
      cachedPromptTokens,
      processedPromptTokens,
      cacheHitPct,
      speculativeMode,
      contextBreakdown,
      generating: false,
      showingPreviousCall: false,
      finishedAt,
      estimated: !serverGen,
      source,
      outcome: "completed",
      target: this.target,
      stage: undefined,
      ...ctx,
    };
    run.smoothedGen = undefined;
    this.pushHistory(run.perf, startedAt, finishedAt);
    this.checkContext(run);
    this.finish(run);
    this._onDidChange.fire(this.get());
  }

  /**
   * End the current request without final timings. Only this request's own
   * output counts: a request cancelled during prefill reports 0 tokens rather
   * than borrowing the previous answer's count. Rates from the previous call
   * stay visible (still flagged as previous) so the tiles are not blanked.
   */
  abort(outcome: Exclude<PerfOutcome, "completed"> = "cancelled", requestId?: number): void {
    const run = this.run(requestId);
    if (!run?.perf.generating) {
      return;
    }
    const finishedAt = Date.now();
    const startedAt = run.perf.startedAt;
    run.perf = {
      ...run.perf,
      generating: false,
      finishedAt,
      outcome,
      stage: undefined,
      completionTokens: run.perf.completionTokens ?? 0,
    };
    run.smoothedGen = undefined;
    const durationMs = typeof startedAt === "number" && finishedAt >= startedAt ? finishedAt - startedAt : undefined;
    this.history = [
      {
        finishedAt,
        durationMs,
        outcome,
        target: this.target,
        completionTokens: run.perf.completionTokens,
        promptTokens: run.perf.contextEstimated ? undefined : run.perf.promptTokens,
      },
      ...this.history,
    ].slice(0, PERF_HISTORY_MAX);
    this.finish(run);
    this._onDidChange.fire(this.get());
  }

  private pushHistory(p: GenerationPerf, startedAt: number | undefined, finishedAt: number): void {
    const durationMs =
      typeof startedAt === "number" && finishedAt >= startedAt ? finishedAt - startedAt : undefined;
    const hasRate = positiveRate(p.genTokPerSec) || positiveRate(p.promptTokPerSec);
    const hasTokens =
      (typeof p.completionTokens === "number" && p.completionTokens > 0) ||
      (typeof p.promptTokens === "number" && p.promptTokens > 0);
    if (!hasRate && !hasTokens) {
      return;
    }
    const saved = p.promptReplacements?.enabled ? p.promptReplacements.tokensSaved : undefined;
    this.history = [
      {
        finishedAt,
        durationMs,
        outcome: "completed" as const,
        target: this.target,
        completionTokens: p.completionTokens,
        promptTokens: p.promptTokens,
        genTokPerSec: positiveRate(p.genTokPerSec),
        promptTokPerSec: positiveRate(p.promptTokPerSec),
        cacheHitPct: p.cacheHitPct,
        draftAcceptancePct: p.draftAcceptancePct,
        tokensSaved: typeof saved === "number" && saved > 0 ? saved : undefined,
      },
      ...this.history,
    ].slice(0, PERF_HISTORY_MAX);
  }

  /**
   * The context warning that is due, once: at 80% and at 90% per chat. A chat is
   * warned again only after it dropped below 70% itself (e.g. was summarized),
   * so small side requests between its turns do not bring the warning back.
   */
  consumeContextAlert(): ContextAlert | undefined {
    const alert = this.pendingAlert;
    this.pendingAlert = undefined;
    return alert;
  }

  private checkContext(run: PerfRun): void {
    const { contextPct: pct, promptTokens: used, contextLimit: limit, contextEstimated } = run.perf;
    // An estimate can be far off: it neither warns nor takes a warning back.
    if (contextEstimated !== false) {
      return;
    }
    if (typeof pct !== "number" || typeof used !== "number" || typeof limit !== "number") {
      return;
    }
    const key = JSON.stringify([this.target, run.chat]);
    if (pct < 70) {
      this.alertBands.delete(key);
      return;
    }
    if (pct < 80) {
      return;
    }
    const band = pct >= 90 ? 90 : 80;
    const given = this.alertBands.get(key) ?? 0;
    // Re-inserted at the end, so the chats in use are the ones remembered.
    this.alertBands.delete(key);
    this.alertBands.set(key, given === 90 ? 90 : band);
    if (this.alertBands.size > ALERT_CHATS_MAX) {
      this.alertBands.delete(this.alertBands.keys().next().value!);
    }
    if (band > given) {
      this.pendingAlert = { level: band === 90 ? "critical" : "warn", pct, used, limit };
    }
  }

  /** Compact label for the status bar. */
  statusBarText(serverReady: boolean): string {
    if (!serverReady) {
      return "$(circle-slash) Llama AIO";
    }
    const p = this.shown.perf;
    const rate = formatRate(p.genTokPerSec);
    const ctx =
      typeof p.contextPct === "number"
        ? `${p.contextPct >= 10 ? Math.round(p.contextPct) : p.contextPct}% ctx`
        : undefined;
    if (p.generating) {
      const bits = ["$(sync~spin) Llama AIO", rate ? `${rate} t/s` : undefined, ctx].filter(
        Boolean
      );
      return bits.join(" ");
    }
    const icon =
      p.contextLevel === "critical"
        ? "$(warning)"
        : p.contextLevel === "warn"
          ? "$(info)"
          : "$(rocket)";
    const bits = [icon + " Llama AIO", rate ? `${rate} t/s` : undefined, ctx].filter(Boolean);
    return bits.join(" ") || "$(rocket) Llama AIO";
  }

  private mtpDetailLine(p: GenerationPerf): string | undefined {
    if (p.speculativeMode === undefined) {
      if (typeof p.draftTokens === "number" && p.draftTokens > 0) {
        const accepted = p.draftTokensAccepted ?? 0;
        const pct =
          typeof p.draftAcceptancePct === "number"
            ? p.draftAcceptancePct
            : Math.round((accepted / p.draftTokens) * 1000) / 10;
        return `draft: ${pct.toFixed(1)}% accepted (${accepted.toLocaleString()}/${p.draftTokens.toLocaleString()})`;
      }
      return undefined;
    }
    const label =
      p.speculativeMode === "dflash" || p.speculativeMode === "ngram-dflash"
        ? p.speculativeMode === "ngram-dflash"
          ? "N-gram+DFlash"
          : "DFlash"
        : p.speculativeMode === "ngram"
          ? "N-gram"
          : p.speculativeMode === "ngram-mtp"
            ? "N-gram+MTP"
            : "MTP";
    if (p.speculativeMode === "off") {
      return "Speculative: off";
    }
    if (typeof p.draftTokens === "number" && p.draftTokens > 0) {
      const accepted = p.draftTokensAccepted ?? 0;
      const pct =
        typeof p.draftAcceptancePct === "number"
          ? p.draftAcceptancePct
          : Math.round((accepted / p.draftTokens) * 1000) / 10;
      return `${label}: ${pct.toFixed(1)}% accepted (${accepted.toLocaleString()}/${p.draftTokens.toLocaleString()})`;
    }
    return `${label}: —`;
  }

  /** Multi-line tooltip / sidebar summary. */
  detailLines(): string[] {
    const p = this.shown.perf;
    if (!p.startedAt && p.genTokPerSec === undefined && p.contextPct === undefined) {
      const mtp = this.mtpDetailLine(p);
      return mtp ? ["No generation yet", mtp] : ["No generation yet"];
    }
    const lines: string[] = [];
    if (p.generating) {
      lines.push(!p.completionTokens ? "Waiting for first token…"
        : p.showingPreviousCall ? "Generating… (rates from last call until timings arrive)" : "Generating…");
    }
    if (
      typeof p.promptTokens === "number" &&
      typeof p.contextLimit === "number" &&
      typeof p.contextPct === "number"
    ) {
      const approx = p.contextEstimated ? " ≈" : "";
      lines.push(
        `Context:${approx} ${p.promptTokens.toLocaleString()} / ${p.contextLimit.toLocaleString()} (${p.contextPct}%)${
          p.contextLevel === "critical"
            ? " · nearly full"
            : p.contextLevel === "warn"
              ? " · running low"
              : ""
        }`
      );
    }
    const gen = formatRate(p.genTokPerSec);
    const prompt = formatRate(p.promptTokPerSec);
    if (gen) {
      lines.push(`Generation: ${gen} tok/s` + (p.estimated ? " (est.)" : ""));
    }
    if (prompt) {
      lines.push(`Prompt: ${prompt} tok/s`);
    }
    if (typeof p.promptTokens === "number" || typeof p.completionTokens === "number") {
      lines.push(
        `Tokens: ${p.promptTokens?.toLocaleString() ?? "—"} prompt · ${
          p.completionTokens?.toLocaleString() ?? "—"
        } completion`
      );
    }
    if (typeof p.cacheHitPct === "number") {
      lines.push(
        `Prompt reuse: ${p.cacheHitPct}% (${(p.cachedPromptTokens ?? 0).toLocaleString()} cached · ${(
          p.processedPromptTokens ?? 0
        ).toLocaleString()} evaluated)`
      );
    }
    const mtp = this.mtpDetailLine(p);
    if (mtp) {
      lines.push(mtp);
    }
    if (p.finishedAt && p.startedAt && !p.generating) {
      const sec = ((p.finishedAt - p.startedAt) / 1000).toFixed(1);
      lines.push(`Duration: ${sec}s`);
    }
    return lines.length ? lines : ["No generation yet"];
  }

  dispose(): void {
    this._onDidChange.dispose();
  }
}
