import type * as http from "http";
import { createHash } from "crypto";
import { perfTargetKey } from "./perfTarget";
import { isReasoningControlUnavailable, maySupportReasoningControl, requestReasoningEnd } from "./reasoningControl";
import type { ChatThinkingControl } from "./webview/protocol";
import * as path from "path";
import * as vscode from "vscode";
import {
  applyModeToRequestBody,
  adaptRequestToServer,
  applyReplacementsToSystemMessages,
  buildModeConfigurationSchema,
  buildReplacementStats,
  ConnectionError,
  connectionHint,
  duplicateToolCallHint,
  conversationKey,
  estimateContextBreakdown,
  estimateTokensFromChars,
  fingerprintsSinceLastUserMessage,
  formatExceedContextError,
  formatToolResultContent,
  joinServerUrl,
  loadPromptReplacements,
  messageContentChars,
  messagesHaveImageParts,
  openChatStream,
  overthinkingLogitBias,
  parseChatStream,
  PerfStats,
  pickServedModel,
  isLlamaRouterModel,
  positiveRate,
  ProcessManager,
  remoteSlotContext,
  remoteModelIdentity,
  remoteStateUsable,
  resolveModelModes,
  resolveLocalModelModes,
  resolveRemoteModelModes,
  mergeEffortCaps,
  resolveServerModelModes,
  type ChatTemplateCaps,
  quickestModeName,
  resolveModeParams,
  rewriteToolInput,
  serverJson,
  SettingsStore,
  SseStreamError,
  toolCallFingerprint,
  WIKIPEDIA_LOOKUP_SYSTEM_HINT,
  WIKIPEDIA_LOOKUP_TOOL_NAME,
  wikipediaLookupToolDefinition,
  withSystemHints,
  type ChatStreamPart,
  type ChatStreamPhase,
  type ChatStreamStats,
  type ModelModeSet,
  type PromptReplacement,
  type PromptReplacementStats,
  type RemoteServerInfo,
} from "@llama-aio/core";

const DUPLICATE_TOOL_CALL_SYSTEM_HINT =
  "Do not repeat a tool call with the same arguments in this turn. If file search returned no matches, broaden the glob (**/*llama* not **/llama) or grep for a symbol. Re-reading a file later is fine.";

interface OpenAiModel {
  id: string;
  owned_by?: string;
  alias_of?: string;
  aliases?: unknown;
  meta?: { label?: string; aliases?: unknown; n_ctx?: number; llamaswap?: { aliases?: unknown } };
  root?: unknown;
  name?: unknown;
  checkpoint?: unknown;
  checkpoints?: { main?: unknown };
  max_model_len?: number;
  context_length?: number;
  architecture?: { input_modalities?: string[] };
  memory?: { effective?: { n_ctx?: number } };
  /** llama-server router: `{ value: "loaded" | "unloaded" | "loading" }`. */
  status?: unknown;
}

/** `slotContext`: per-slot context from the loaded model's props, or estimated from a loaded sibling. */
type RouterModel = OpenAiModel & { imageInput?: boolean; slotContext?: number };

interface OpenAiModelsResponse {
  data?: OpenAiModel[];
}

interface ServerProps {
  build_info?: string;
  chat_template_caps?: ChatTemplateCaps;
  default_generation_settings?: { n_ctx?: number };
  total_slots?: number;
  model_path?: string;
  model_alias?: string;
  modalities?: { vision?: boolean };
}

type OpenAiContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } };

type OpenAiChatMessage =
  | {
      role: "system" | "user" | "assistant";
      content: string | null | OpenAiContentPart[];
      tool_calls?: OpenAiToolCall[];
      reasoning_content?: string;
    }
  | { role: "tool"; content: string; tool_call_id: string };

type OpenAiToolCall = {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
};

type StatsEvent = ChatStreamStats;

/** Chat error text for a failed request: HTTP bodies are parsed, network errors get one hint. */
function positiveNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : undefined;
}

/** A router catalog entry's context: the whole model instance, shared by all its slots. */
function catalogContext(model: OpenAiModel): number | undefined {
  return [model.memory?.effective?.n_ctx, model.max_model_len, model.meta?.n_ctx].map(positiveNumber).find(n => n);
}

function describeRequestError(
  err: unknown,
  endpoint: string,
  extras?: { maxContext?: number; hasImages?: boolean; operatorLabel?: string }
): Error {
  if (!(err instanceof ConnectionError)) {
    return err instanceof Error ? err : new Error(String(err));
  }
  if (err.kind === "cancelled") {
    return new Error("Cancelled");
  }
  if (err.kind === "auth") {
    return new Error(
      `${err.message} ${connectionHint("auth", endpoint)} Use “Set API key…” in the Llama AIO sidebar.`
    );
  }
  if (err.kind === "loading") {
    return new Error(`${err.message} ${connectionHint("loading", endpoint)} Send the chat again when the sidebar shows Connected.`);
  }
  if (err.status) {
    return new Error(formatHttpError(err.status, err.body || "", extras));
  }
  return new Error(`${err.message} ${connectionHint(err.kind, endpoint)}`);
}

function formatHttpError(
  status: number,
  text: string,
  extras?: { maxContext?: number; hasImages?: boolean; operatorLabel?: string }
): string {
  try {
    const json = JSON.parse(text) as {
      error?: { message?: string; type?: string; n_prompt_tokens?: number; n_ctx?: number };
      message?: string;
    };
    const err = json.error || json;
    const msg = (err as { message?: string }).message || text;
    const nPrompt = (err as { n_prompt_tokens?: number }).n_prompt_tokens;
    const nCtx = (err as { n_ctx?: number }).n_ctx;
    if (
      /exceed.*context|exceed_context_size/i.test(msg) ||
      (typeof nPrompt === "number" && typeof nCtx === "number" && nPrompt > nCtx)
    ) {
      return formatExceedContextError({
        nPrompt: typeof nPrompt === "number" ? nPrompt : undefined,
        nCtx: typeof nCtx === "number" ? nCtx : undefined,
        maxContext: extras?.maxContext,
        hasImages: extras?.hasImages,
        operatorLabel: extras?.operatorLabel,
        serverMessage: msg,
      });
    }
    return `HTTP ${status}: ${msg}`;
  } catch {
    return `HTTP ${status}: ${text.slice(0, 400)}`;
  }
}

function asImagePart(part: unknown): { mimeType: string; data: Uint8Array } | undefined {
  if (!part || typeof part !== "object") {
    return undefined;
  }
  const rec = part as { mimeType?: unknown; data?: unknown; value?: unknown };
  const mime = typeof rec.mimeType === "string" ? rec.mimeType : "";
  if (!/^image\//i.test(mime)) {
    return undefined;
  }
  const raw = rec.data ?? rec.value;
  if (raw instanceof Uint8Array) {
    return { mimeType: mime, data: raw };
  }
  if (typeof Buffer !== "undefined" && Buffer.isBuffer(raw)) {
    return { mimeType: mime, data: raw };
  }
  return undefined;
}

function imageToDataUrl(img: { mimeType: string; data: Uint8Array }): string {
  return `data:${img.mimeType};base64,${Buffer.from(img.data).toString("base64")}`;
}

function extractTextFromPart(part: unknown): string {
  if (typeof part === "string") {
    return part;
  }
  if (part instanceof vscode.LanguageModelTextPart) {
    return part.value;
  }
  if (part && typeof part === "object") {
    if ("value" in part && typeof (part as { value: unknown }).value === "string") {
      return (part as { value: string }).value;
    }
    if ("text" in part && typeof (part as { text: unknown }).text === "string") {
      return (part as { text: string }).text;
    }
  }
  return "";
}

function stringifyToolResult(content: readonly unknown[]): string {
  return formatToolResultContent(content);
}

// Newer hosts expose this runtime class even when compiling against older
// stable VS Code typings. Keep older hosts' existing text-stream behavior.
type ThinkingPart = { value: string | string[] };
function thinkingPartConstructor(): (new (value: string | string[]) => ThinkingPart) | undefined {
  return (vscode as unknown as { LanguageModelThinkingPart?: new (value: string | string[]) => ThinkingPart }).LanguageModelThinkingPart;
}

/** GLM's clear_thinking policy, also for remote adapters that drop the kwarg. */
function clearEarlierReasoning(messages: OpenAiChatMessage[]): OpenAiChatMessage[] {
  let lastUser = -1;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === "user") { lastUser = i; break; }
  }
  return messages.map((message, i) => {
    if (i >= lastUser || message.role !== "assistant") return message;
    const clean = { ...message };
    delete clean.reasoning_content;
    if (typeof clean.content === "string") {
      clean.content = clean.content.replace(/<think(?:ing)?\b[^>]*>[\s\S]*?<\/think(?:ing)?\s*>/gi, "");
    }
    return clean;
  });
}

function toOpenAiMessages(
  messages: readonly vscode.LanguageModelChatRequestMessage[]
): OpenAiChatMessage[] {
  const out: OpenAiChatMessage[] = [];

  for (const msg of messages) {
    const textParts: string[] = [];
    const reasoningParts: string[] = [];
    const imageParts: Array<{ mimeType: string; data: Uint8Array }> = [];
    const toolCalls: OpenAiToolCall[] = [];
    const toolResults: Array<{ callId: string; content: string }> = [];

    for (const part of msg.content) {
      const Thinking = thinkingPartConstructor();
      if (Thinking && part instanceof Thinking) {
        reasoningParts.push(Array.isArray(part.value) ? part.value.join("") : part.value);
        continue;
      }
      if (part instanceof vscode.LanguageModelToolCallPart) {
        toolCalls.push({
          id: part.callId,
          type: "function",
          function: {
            name: part.name,
            arguments: JSON.stringify(part.input ?? {}),
          },
        });
        continue;
      }
      if (part instanceof vscode.LanguageModelToolResultPart) {
        toolResults.push({
          callId: part.callId,
          content: stringifyToolResult(part.content),
        });
        continue;
      }
      const image = asImagePart(part);
      if (image) {
        imageParts.push(image);
        continue;
      }
      const mime = part && typeof part === "object" && "mimeType" in part
        ? (part as { mimeType?: unknown }).mimeType : undefined;
      if (typeof mime === "string" && /^(?:audio|video)\//i.test(mime)) {
        throw new Error("Llama AIO chat does not currently support audio or video input. Use text or a supported image instead.");
      }
      const text = extractTextFromPart(part);
      if (text) {
        textParts.push(text);
      }
    }

    const textContent = textParts.join("");
    const role =
      msg.role === vscode.LanguageModelChatMessageRole.User
        ? "user"
        : msg.role === vscode.LanguageModelChatMessageRole.Assistant
          ? "assistant"
          : "system";

    if (role === "system") {
      if (textContent) {
        out.push({ role: "system", content: textContent });
      }
      continue;
    }

    if (role === "assistant") {
      if (textContent || toolCalls.length > 0 || reasoningParts.length > 0) {
        out.push({
          role: "assistant",
          content: textContent || null,
          ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
          ...(reasoningParts.length > 0 ? { reasoning_content: reasoningParts.join("") } : {}),
        });
      }
      continue;
    }

    // Tool results must follow the assistant tool_calls immediately. Copilot
    // puts the follow-up user text in the same turn, so emit tools first.
    for (const toolResult of toolResults) {
      out.push({
        role: "tool",
        tool_call_id: toolResult.callId,
        content: toolResult.content,
      });
    }
    if (imageParts.length > 0) {
      const content: OpenAiContentPart[] = [];
      if (textContent) {
        content.push({ type: "text", text: textContent });
      }
      for (const img of imageParts) {
        content.push({ type: "image_url", image_url: { url: imageToDataUrl(img) } });
      }
      out.push({ role: "user", content });
    } else if (textContent) {
      out.push({ role: "user", content: textContent });
    }
  }

  return out;
}

/**
 * Open the chat stream and run it through core's shared SSE parser. Request
 * and stream failures become chat-facing errors; a cancelled request ends
 * quietly instead of surfacing a socket error.
 */
async function* streamChatCompletions(
  endpoint: string,
  body: Record<string, unknown>,
  token: vscode.CancellationToken,
  extras?: { maxContext?: number; hasImages?: boolean; operatorLabel?: string; separateReasoning?: boolean;
    onProgress?: (trace: Extract<ChatStreamPart, { kind: "trace" }>) => void;
    onCompletionId?: (id: string, signal: AbortSignal) => void;
    onPhaseChange?: (phase: ChatStreamPhase) => void }
): AsyncGenerator<ChatStreamPart> {
  const toolsEnabled = Array.isArray(body.tools) && (body.tools as unknown[]).length > 0;
  const abort = new AbortController();
  const cancelSub = token.onCancellationRequested(() => abort.abort());
  try {
    let stream: http.IncomingMessage;
    try {
      stream = await openChatStream(endpoint, body, abort.signal);
    } catch (err) {
      if (abort.signal.aborted) {
        return;
      }
      throw describeRequestError(err, endpoint, extras);
    }
    try {
      yield* parseChatStream(stream, { toolsEnabled, signal: abort.signal, separateReasoning: extras?.separateReasoning,
        onProgress: extras?.onProgress, onPhaseChange: extras?.onPhaseChange,
        onCompletionId: extras?.onCompletionId ? id => extras.onCompletionId?.(id, abort.signal) : undefined });
    } catch (err) {
      if (abort.signal.aborted) {
        return;
      }
      if (err instanceof SseStreamError) {
        throw new vscode.LanguageModelError(err.message);
      }
      throw describeRequestError(err, endpoint, extras);
    } finally {
      stream.destroy();
    }
  } finally {
    cancelSub.dispose();
    abort.abort();
  }
}

type ActiveThinkingReply = {
  view: ChatThinkingControl;
  completionId: string;
  endpoint: string;
  modelId: string;
  signal: AbortSignal;
};

export class LlamaAioChatProvider implements vscode.LanguageModelChatProvider {
  private readonly tokenCounts = new Map<string, { at: number; value: Promise<number> }>();
  private readonly _onDidChangeModelInformation = new vscode.EventEmitter<void>();
  readonly onDidChangeLanguageModelChatInformation = this._onDidChangeModelInformation.event;
  private readonly thinkingReplies = new Map<number, ActiveThinkingReply>();
  private readonly thinkingChange = new vscode.EventEmitter<void>();
  readonly onDidChangeChatThinking = this.thinkingChange.event;

  chatThinkingControl(): ChatThinkingControl | undefined {
    return [...this.thinkingReplies.values()].at(-1)?.view;
  }

  async finishChatThinking(requestId: number): Promise<void> {
    const reply = this.thinkingReplies.get(requestId);
    if (!reply || reply.signal.aborted || (reply.view.status !== "ready" && reply.view.status !== "retry")) return;
    reply.view = { ...reply.view, status: "requesting" };
    this.thinkingChange.fire();
    let status: ChatThinkingControl["status"] = "requested";
    try {
      await requestReasoningEnd(reply.endpoint, reply.modelId, reply.completionId, reply.signal);
    } catch (error) {
      status = isReasoningControlUnavailable(error) ? "unavailable" : "retry";
    }
    if (reply.signal.aborted || this.thinkingReplies.get(requestId) !== reply) return;
    reply.view = { ...reply.view, status };
    this.thinkingChange.fire();
  }

  constructor(
    private readonly store: SettingsStore,
    private readonly processManager: ProcessManager,
    private readonly perf: PerfStats,
    private readonly extensionPath: string
  ) {}

  private cachedRules: PromptReplacement[] | undefined;
  private cachedRulesKey: string | undefined;
  /** One toast per session when the slot is under 16k but the prompt still fits. */
  private warnedSmallSlot = false;
  /** Successful /health, /props, and /v1/models probes shared across one chat turn. */
  private static readonly PROBE_TTL_MS = 2_000;
  /** A request waits this long for the router to load its model; the chat itself would wait as long. */
  private static readonly ROUTER_LOAD_TIMEOUT_MS = 300_000;
  private readyProbe: { endpoint: string; at: number } | undefined;
  private propsProbe: { endpoint: string; at: number; props: ServerProps } | undefined;
  private modelProbe: { endpoint: string; at: number; modelId: string; modelName?: string; modelAlias?: string; modelAliases?: string[]; modelCheckpoint?: string } | undefined;
  /**
   * Last served id → label that /v1/models reported. Kept because a probe taken
   * while the server swaps models can list the id without its label, which used
   * to advertise the model without its thinking modes until a window reload.
   */
  private lastServedLabel: { endpoint: string; modelId: string; name: string } | undefined;
  /**
   * Last mode set advertised for endpoint + model. A probe that answers without
   * the bits that identify the family (Strata swaps models, /props is a web UI)
   * must not silently drop the user's thinking modes.
   */
  private lastModeSet: { endpoint: string; modelId: string; modeSet: ModelModeSet } | undefined;
  /** What Copilot last received, so a changed answer can be announced once. */
  private announcedModels: string | undefined;

  private async getReplacementRules(): Promise<PromptReplacement[]> {
    const custom = this.store.getPromptReplacementsFile();
    const file =
      custom ||
      path.join(this.extensionPath, "prompt-replacements", "default-prompt-replacements.json");
    if (this.cachedRules && this.cachedRulesKey === file) {
      return this.cachedRules;
    }
    try {
      this.cachedRules = await loadPromptReplacements(file);
      this.cachedRulesKey = file;
      return this.cachedRules;
    } catch (e) {
      console.warn(
        `Llama AIO: failed to load prompt replacements from ${file}:`,
        e instanceof Error ? e.message : e
      );
      this.cachedRules = [];
      this.cachedRulesKey = file;
      return [];
    }
  }

  private async prepareMessagesWithReplacements(
    messages: OpenAiChatMessage[]
  ): Promise<{
    messages: OpenAiChatMessage[];
    enabled: boolean;
    matchedRuleNames: string[];
    /** Characters removed from system text. Negative when a rule expands it. */
    charsSaved: number;
  }> {
    const enabled = this.store.isPromptReplacementsEnabled();
    if (!enabled) {
      return { messages, enabled: false, matchedRuleNames: [], charsSaved: 0 };
    }
    const rules = await this.getReplacementRules();
    const { messages: next, matchedRuleNames } = applyReplacementsToSystemMessages(messages, rules);
    let charsSaved = 0;
    for (let i = 0; i < messages.length; i++) {
      const before = messages[i]?.content;
      const after = next[i]?.content;
      if (typeof before === "string" && typeof after === "string") {
        charsSaved += before.length - after.length;
      }
    }
    return { messages: next, enabled: true, matchedRuleNames, charsSaved };
  }

  notifyChanged(): void {
    this.tokenCounts.clear();
    this.modelProbe = undefined;
    this.propsProbe = undefined;
    this.readyProbe = undefined;
    if (this.routerCatalog?.endpoint !== this.routerEndpoint()) this.routerCatalog = undefined;
    else if (this.routerCatalog) this.routerCatalog.at = 0;
    this.routerCatalogRevision++;
    this._onDidChangeModelInformation.fire();
  }

  private async fetchServerProps(routerModel?: string, endpoint = this.store.getEndpoint()): Promise<ServerProps | undefined> {
    if (routerModel) {
      const url = new URL(joinServerUrl(endpoint, "/props"));
      url.searchParams.set("model", routerModel);
      url.searchParams.set("autoload", "false");
      return serverJson<ServerProps>(url.toString(), { timeoutMs: 3000 }).catch(() => undefined);
    }
    const hit = this.propsProbe;
    if (hit && hit.endpoint === endpoint && Date.now() - hit.at < LlamaAioChatProvider.PROBE_TTL_MS) {
      return hit.props;
    }
    if (this.store.isRemote() && this.processManager.remote.current()?.isLlamaCpp === false) {
      return undefined;
    }
    try {
      const props = await serverJson<ServerProps>(joinServerUrl(endpoint, "/props"), {
        timeoutMs: this.store.isRemote() ? 5000 : 3000,
      });
      if (props) {
        this.propsProbe = { endpoint, at: Date.now(), props };
      }
      return props;
    } catch {
      return undefined;
    }
  }

  /** Props of a router model, loading it first. Undefined when the router cannot load it (e.g. no autoload). */
  private async loadRouterModelProps(routerModel: string, token: vscode.CancellationToken): Promise<ServerProps | undefined> {
    const abort = new AbortController();
    const sub = token.onCancellationRequested(() => abort.abort());
    if (token.isCancellationRequested) abort.abort();
    const url = new URL(joinServerUrl(this.store.getEndpoint(), "/props"));
    url.searchParams.set("model", routerModel);
    try {
      return await serverJson<ServerProps>(url.toString(), {
        timeoutMs: LlamaAioChatProvider.ROUTER_LOAD_TIMEOUT_MS, signal: abort.signal });
    } catch {
      return undefined;
    } finally {
      sub.dispose();
    }
  }

  /** Last probe of the remote server, or undefined in local mode. */
  private remoteInfo(): RemoteServerInfo | undefined {
    return this.store.isRemote() ? this.processManager.remote.current() : undefined;
  }

  /** One successful /health probe is reused for a short window (P-12). */
  private async serverReady(): Promise<boolean> {
    const endpoint = this.store.getEndpoint();
    const hit = this.readyProbe;
    if (hit && hit.endpoint === endpoint && Date.now() - hit.at < LlamaAioChatProvider.PROBE_TTL_MS
      && (!this.store.isRemote() || remoteStateUsable(this.remoteInfo()?.state))) {
      return true;
    }
    let ready: boolean;
    if (this.store.isRemote()) {
      const info = await this.processManager.remote.refresh();
      ready = remoteStateUsable(info?.state);
    } else {
      ready = await this.processManager.isHttpReady();
    }
    if (ready) {
      this.readyProbe = { endpoint, at: Date.now() };
    }
    return ready;
  }

  /** Why a remote chat cannot be sent right now, with one targeted hint. */
  private remoteNotReadyMessage(): string {
    const target = this.store.getServerTarget();
    const info = this.processManager.remote.current();
    switch (info?.state) {
      case "loading":
        return `${target.label} is still loading the model. Send the chat again when the Llama AIO sidebar shows Connected.`;
      case "no-model":
        return `${target.label} reports no loaded model. Load a model in Strata, then send the chat again.`;
      case "auth":
        return `${target.label} rejected the request (401): it needs an API key. Use “Set API key…” in the Llama AIO sidebar.`;
      case "unreachable":
        return `Llama AIO cannot reach ${target.label} (${info.error?.message || "no answer"}). ${connectionHint(info.error?.kind, target.baseUrl)}`;
      default:
        return `Llama AIO is still connecting to ${target.label}. Send the chat again in a moment.`;
    }
  }

  /**
   * Per-request context for the current server. Remote: what the server says,
   * never this machine's load settings.
   */
  private slotContext(props: ServerProps | undefined): number {
    const fromServer = props?.default_generation_settings?.n_ctx;
    if (fromServer) {
      return fromServer;
    }
    if (this.store.isRemote()) {
      return remoteSlotContext(this.remoteInfo());
    }
    return this.store.getSlotContextSize(this.store.getState().loadSettings);
  }

  /** Count the rendered prompt only for large text requests; optional on compatible servers. */
  private async countLargePrompt(body: Record<string, unknown>, token: vscode.CancellationToken, routerModel?: string): Promise<number | undefined> {
    if ((this.store.isRemote() && this.remoteInfo()?.isLlamaCpp !== true && !routerModel)
      || messagesHaveImageParts(body.messages as OpenAiChatMessage[])) return undefined;
    const abort = new AbortController();
    const sub = token.onCancellationRequested(() => abort.abort());
    if (token.isCancellationRequested) abort.abort();
    const endpoint = this.store.getEndpoint();
    const options = { method: "POST" as const, timeoutMs: 5000, signal: abort.signal };
    const routing = routerModel ? { model: routerModel } : {};
    try {
      const rendered = await serverJson<{ prompt?: unknown }>(joinServerUrl(endpoint, "/apply-template"), {
        ...options, body: JSON.stringify({ ...routing, messages: body.messages, tools: body.tools,
          tool_choice: body.tool_choice, chat_template_kwargs: body.chat_template_kwargs }),
      });
      if (typeof rendered?.prompt !== "string" || !rendered.prompt) return undefined;
      const result = await serverJson<{ tokens?: unknown }>(joinServerUrl(endpoint, "/tokenize"), {
        ...options, body: JSON.stringify({ ...routing, content: rendered.prompt, add_special: true, parse_special: true }),
      });
      return Array.isArray(result?.tokens) && result.tokens.length > 0 ? result.tokens.length : undefined;
    } catch {
      // Strata and some proxies do not expose these optional endpoints. The
      // inference server must then decide whether an estimated prompt fits.
      return undefined;
    } finally {
      sub.dispose();
    }
  }

  /**
   * Model-mode lookup. Remote servers match their canonical alias, filename,
   * then served id; the local GGUF selection describes a different model.
   *
   * Whatever matched once is remembered per endpoint + model, because a probe
   * taken while the server reloads (or while Strata answers /props with its web
   * UI) reports neither the label nor the path, and the picker would otherwise
   * drop the thinking modes until VS Code is reloaded.
   */
  private serverModeSet: { endpoint: string; modelId: string; served?: string; modeSet: ModelModeSet } | undefined;

  private modeSetFor(modelId: string, props: ServerProps | undefined): ModelModeSet | undefined {
    const profile = this.curatedModeSetFor(modelId, props);
    const remote = this.remoteInfo();
    const probed = remote?.modelId === modelId ? remote.chatTemplateCaps : undefined;
    // Radiance and Strata report effort levels outside /props' caps; the probe collects them.
    const caps = props ? mergeEffortCaps(props.chat_template_caps, probed) : probed;
    const endpoint = this.store.getEndpoint();
    // One id can serve another checkpoint later; an outage keeps the last known one.
    const served = remote?.modelId === modelId
      ? JSON.stringify([remote.modelCheckpoint, remote.modelPath, remote.modelName, remote.strataInstanceId, remote.strataLoadedAt]) : undefined;
    if (caps !== undefined) {
      const found = resolveServerModelModes(profile, caps);
      this.serverModeSet = found ? { endpoint, modelId, served, modeSet: found } : undefined;
      return found;
    }
    if (props) {
      this.serverModeSet = undefined;
      return profile;
    }
    const last = this.serverModeSet;
    return last?.endpoint === endpoint && last.modelId === modelId
      && (!served || !last.served || last.served === served) ? last.modeSet : profile;
  }

  private curatedModeSetFor(modelId: string, props: ServerProps | undefined): ModelModeSet | undefined {
    const endpoint = this.store.getEndpoint();
    if (!this.store.isRemote()) {
      return resolveLocalModelModes(this.store.getState().modelCapabilities, modelId,
        props?.model_path || this.processManager.getLaunchedConfig()?.modelPath);
    }
    const remote = this.remoteInfo();
    const cached = this.modelProbe;
    const current = cached?.endpoint === endpoint && cached.modelId === modelId ? cached : undefined;
    const remoteApplies = !remote?.modelId || remote.modelId === modelId;
    const file = props?.model_path || (remoteApplies ? remote?.modelPath : undefined);
    const checkpoint = current?.modelCheckpoint ?? (remoteApplies ? remote?.modelCheckpoint : undefined);
    const canonical = props?.model_alias || current?.modelAlias || (remoteApplies ? remote?.modelAlias : undefined);
    const aliases = current?.modelAliases ?? (remoteApplies ? remote?.modelAliases : undefined);
    // The remote server may run on a different OS. Match only its filename,
    // never a parent folder or this machine's selected GGUF.
    const filename = file?.split(/[/\\]/).pop();
    const cachedName = cached?.endpoint === endpoint && cached.modelId === modelId
      ? cached.modelName : undefined;
    const rememberedLabel = this.lastServedLabel;
    const rememberedName = rememberedLabel && rememberedLabel.endpoint === endpoint && rememberedLabel.modelId === modelId
      ? rememberedLabel.name : undefined;
    const name = cachedName
      ?? (remote?.modelId === modelId ? remote.modelName : undefined);
    const hasIdentity = !!(canonical || filename || checkpoint || name || aliases?.some(alias => alias !== modelId));
    const found = resolveRemoteModelModes({ modelAlias: canonical, modelPath: filename, modelCheckpoint: checkpoint,
      modelName: name, modelId, modelAliases: aliases })
      ?? (!hasIdentity ? resolveModelModes(undefined, rememberedName) : undefined);
    if (found) {
      this.lastModeSet = { endpoint, modelId, modeSet: found };
      return found;
    }
    // Nothing identified the model: keep the modes worked out from the last
    // answer. An identified model that matches no family keeps none, so
    // switching models cannot inherit the previous one's modes.
    if (hasIdentity) {
      this.lastModeSet = undefined;
      if (rememberedName) this.lastServedLabel = undefined;
      return undefined;
    }
    const remembered = this.lastModeSet;
    return remembered && remembered.endpoint === endpoint && remembered.modelId === modelId
      ? remembered.modeSet
      : undefined;
  }

  private routerCatalog?: { endpoint: string; at: number; models: RouterModel[] };
  private routerCatalogRevision = 0;

  private routerEndpoint(): string | undefined {
    return this.store.isRemote() && this.store.getConfig()?.get<boolean>("showRouterModels") === true
      ? this.store.getEndpoint()
      : undefined;
  }

  private async routerModels(refresh = true): Promise<RouterModel[]> {
    const endpoint = this.routerEndpoint();
    if (!endpoint) return [];
    const cached = this.routerCatalog?.endpoint === endpoint ? this.routerCatalog : undefined;
    if (!refresh || (cached && Date.now() - cached.at < LlamaAioChatProvider.PROBE_TTL_MS)) {
      return cached?.models ?? [];
    }
    const revision = this.routerCatalogRevision;
    const fallback = () => this.routerEndpoint() === endpoint && this.routerCatalog?.endpoint === endpoint
      ? this.routerCatalog.models
      : [];
    try {
      const listing = await serverJson<OpenAiModelsResponse>(joinServerUrl(endpoint, "/v1/models"), { timeoutMs: 5000 });
      if (!Array.isArray(listing?.data) || this.routerEndpoint() !== endpoint || this.routerCatalogRevision !== revision) return fallback();
      const byId = new Map<string, OpenAiModel>();
      // A model in transition stays listed, or Copilot drops a chat's selection
      // while the router swaps models: an unloading model is still available,
      // and one listed before keeps its place while it re-downloads.
      const listedBefore = new Set(cached?.models.map(model => model.id));
      for (const entry of listing.data) {
        const status = (entry?.status as { value?: string } | undefined)?.value;
        if (entry && typeof entry.id === "string" && entry.id.trim() && entry.owned_by === "llamacpp" &&
            isLlamaRouterModel(entry) && (status === "loaded" || status === "loading" ||
              status === "unloaded" || status === "sleeping" || status === "unloading" ||
              ((status === "downloading" || status === "incomplete") && listedBefore.has(entry.id)))) {
          byId.set(entry.id, entry);
        }
      }
      const knownVision = new Map(cached?.models.map(model => [model.id, model.imageInput]));
      const remote = this.remoteInfo();
      const models = await Promise.all([...byId.values()].map(async (model): Promise<RouterModel> => {
        const modalities = model.architecture?.input_modalities;
        let imageInput = Array.isArray(modalities) ? modalities.includes("image") : undefined;
        let slotContext: number | undefined;
        if ((model.status as { value?: string }).value === "loaded") {
          // The catalog's n_ctx is the whole context; Copilot needs one slot's share.
          const props = await this.fetchServerProps(model.id, endpoint);
          slotContext = positiveNumber(props?.default_generation_settings?.n_ctx);
          imageInput ??= props?.modalities?.vision ?? (remote?.modelId === model.id && remote.vision === true ? true : undefined);
        }
        return { ...model, imageInput: imageInput ?? knownVision.get(model.id), slotContext };
      }));
      // An unloaded model has no props. The router starts it with the same
      // slot settings as a loaded one, so reuse that model's slots-per-context share.
      const sibling = models.find(model => model.slotContext && catalogContext(model));
      const slots = sibling ? Math.max(1, Math.round(catalogContext(sibling)! / sibling.slotContext!)) : 1;
      for (const model of models) {
        const total = catalogContext(model);
        if (!model.slotContext && total) model.slotContext = Math.floor(total / slots);
      }
      if (this.routerEndpoint() !== endpoint || this.routerCatalogRevision !== revision) return fallback();
      this.routerCatalog = { endpoint, at: Date.now(), models };
      return models;
    } catch {
      return fallback();
    }
  }

  /** Per-slot context of a router model, as `slotContext` is for a single model. */
  private routerContext(model: RouterModel, props?: ServerProps): number {
    const remote = this.remoteInfo();
    const context = positiveNumber(props?.default_generation_settings?.n_ctx) ?? model.slotContext ?? catalogContext(model);
    if (context) return context;
    const fallback = remoteSlotContext(remote?.modelId === model.id ? remote : undefined);
    return typeof model.context_length === "number" && Number.isFinite(model.context_length) && model.context_length > 0
      ? Math.min(fallback, model.context_length)
      : fallback;
  }

  private routerModeSet(model: OpenAiModel, props?: ServerProps): ModelModeSet | undefined {
    const identity = remoteModelIdentity(model);
    const profile = resolveRemoteModelModes({
      ...identity,
      modelAlias: props?.model_alias ?? identity.modelAlias,
      modelPath: props?.model_path?.split(/[/\\]/).pop(),
    });
    return props?.chat_template_caps ? resolveServerModelModes(profile, props.chat_template_caps) : profile;
  }

  private async cachedModelId(fallback: string): Promise<string> {
    const endpoint = this.store.getEndpoint();
    const hit = this.modelProbe;
    if (hit && hit.endpoint === endpoint && Date.now() - hit.at < LlamaAioChatProvider.PROBE_TTL_MS) {
      return hit.modelId;
    }
    try {
      const models = await serverJson<OpenAiModelsResponse>(joinServerUrl(endpoint, "/v1/models"), {
        timeoutMs: this.store.isRemote() ? 5000 : 3000,
      });
      const first = pickServedModel(models.data);
      const modelId = first?.id;
      if (modelId) {
        const identity = remoteModelIdentity(first);
        const modelName = identity.modelName;
        this.modelProbe = { ...identity, endpoint, at: Date.now(), modelId };
        if (modelName) {
          this.lastServedLabel = { endpoint, modelId, name: modelName };
        }
        return modelId;
      }
    } catch {
      // fall through to the selected file name
    }
    return fallback;
  }

  async provideLanguageModelChatInformation(
    _options: { silent: boolean },
    _token: vscode.CancellationToken
  ): Promise<vscode.LanguageModelChatInformation[]> {
    const target = this.store.getServerTarget();
    const remote = target.mode === "remote";
    const ready = await this.serverReady();
    const state = this.store.getState();
    const remoteInfo = this.remoteInfo();
    const selected = state.selectedModelPath;
    // The fallback must be the id the server will report: Copilot keeps the
    // chosen model by id, so a different id while llama-server is stopped or
    // loading (the file name vs. the served path) dropped the selection.
    // llama-server without --alias serves the model path as its id.
    const fallback = remote
      ? remoteInfo?.modelId || this.store.getServerPreferences().lastRemoteModelId || "remote-model"
      : selected || "local-model";
    const routerModels = await this.routerModels(ready);
    if (routerModels.length) {
      const infos = routerModels.map(model => {
        const serverSlotCtx = this.routerContext(model);
        const maxOutput = Math.min(state.requestSettings.maxTokens, Math.floor(serverSlotCtx / 4));
        const modeSet = this.routerModeSet(model);
        return {
          id: model.id,
          name: `Llama AIO: ${model.id}`,
          family: "llama-aio",
          version: "1.0.0",
          maxInputTokens: Math.max(1024, serverSlotCtx - maxOutput),
          maxOutputTokens: maxOutput,
          statusIcon: new vscode.ThemeIcon("llama-aio-model"),
          detail: `llama.cpp router · ${target.label}`,
          capabilities: { toolCalling: true, imageInput: model.imageInput === true },
          ...(modeSet ? { configurationSchema: buildModeConfigurationSchema(modeSet) } : {}),
        };
      });
      // Identity only, as for a single model: the context comes from the loaded
      // model and changes whenever the router loads or unloads one.
      this.announceIfChanged(JSON.stringify(infos.map(info => [info.id, info.capabilities, info.configurationSchema])));
      return infos;
    }
    const modelId = ready ? await this.cachedModelId(fallback) : fallback;
    if (remote && ready && modelId !== "remote-model") {
      void this.store.setLastRemoteModelId(modelId, target.baseUrl).catch(() => undefined);
    }

    const props = ready ? await this.fetchServerProps() : undefined;
    const serverSlotCtx = this.slotContext(props);
    const maxOutput = Math.min(state.requestSettings.maxTokens, Math.floor(serverSlotCtx / 4));
    const maxInput = Math.max(1024, serverSlotCtx - maxOutput);
    const shortName = modelId.split(/[/\\]/).pop() || modelId;
    const vision = remote
      ? !!(props?.modalities?.vision ?? remoteInfo?.vision)
      : (props?.modalities?.vision ?? !!(state.loadSettings.mmprojPath || "").trim());
    const modeSet = this.modeSetFor(modelId, props);
    const where = remote
      ? `${remoteInfo?.isLlamaCpp === false ? "OpenAI-compatible server" : "llama.cpp"} on ${target.label} · ${target.baseUrl}`
      : `Local llama.cpp at ${target.baseUrl}`;
    const info: vscode.LanguageModelChatInformation & {
      configurationSchema?: { properties: Record<string, unknown> };
      statusIcon?: vscode.ThemeIcon;
    } = {
      id: modelId,
      name: `Llama AIO: ${shortName}`,
      family: "llama-aio",
      version: "1.0.0",
      maxInputTokens: maxInput,
      maxOutputTokens: maxOutput,
      statusIcon: new vscode.ThemeIcon("llama-aio-model"),
      tooltip: (modeSet
        ? `${where} · slot context ${serverSlotCtx} · modes: ${Object.keys(modeSet.modes).join(", ")}${vision ? " · vision" : ""}`
        : `${where} · slot context ${serverSlotCtx}${vision ? " · vision" : ""}`)
        + (remoteInfo?.lastKnownModel ? " · last known model; waiting for server" : ""),
      detail: remote
        ? `${serverSlotCtx} ctx/slot · ${target.label}`
        : `${serverSlotCtx} ctx/slot · ${state.selectedModelPath || target.baseUrl}`,
      capabilities: {
        toolCalling: true,
        imageInput: vision,
      },
    };
    if (modeSet) {
      info.configurationSchema = buildModeConfigurationSchema(modeSet);
    }
    // Copilot caches what a provider returns and only re-queries when told to.
    // A probe taken while the server swapped models can hide the thinking modes
    // (no /v1/models label yet), so announce again once the answer improves.
    // Only identity is compared: context and load change every few seconds and
    // are announced by the remote watcher, so including them would thrash.
    this.announceIfChanged([info.id, info.name, modeSet ? modeSet.familyLabel : ""].join("|"));
    return [info];
  }

  /** Fires the model-information event once when the advertised model changed. */
  private announceIfChanged(signature: string): void {
    const previous = this.announcedModels;
    this.announcedModels = signature;
    if (previous !== undefined && previous !== signature) {
      // These probes already contain the new identity. Invalidating them in
      // the queued announcement can erase a newer /models answer while its
      // /props probe is still pending, resurrecting an old remembered profile.
      setTimeout(() => this._onDidChangeModelInformation.fire(), 0);
    }
  }

  async provideLanguageModelChatResponse(
    model: vscode.LanguageModelChatInformation,
    messages: readonly vscode.LanguageModelChatRequestMessage[],
    options: vscode.ProvideLanguageModelChatResponseOptions,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    token: vscode.CancellationToken
  ): Promise<void> {
    const remote = this.store.isRemote();
    if (!(await this.serverReady())) {
      if (remote) {
        throw new vscode.LanguageModelError(this.remoteNotReadyMessage());
      }
      const starting = this.processManager.getStatus().starting;
      throw new vscode.LanguageModelError(
        starting
          ? "Llama AIO server is still starting. Wait until it is ready, then send the chat again."
          : "Llama AIO server is not running. Start it from the Llama AIO sidebar, then send the chat again."
      );
    }
    if (!remote && this.processManager.getStatus().configDirty) {
      throw new vscode.LanguageModelError(
        "Llama AIO load settings changed. Reload the server from the sidebar before chatting. A chat request will not restart it."
      );
    }

    const state = this.store.getState();
    const remoteInfo = this.remoteInfo();
    const serverLabel = this.store.getServerTarget().label;
    const routerModel = (await this.routerModels()).find(entry => entry.id === model.id);
    let props = await this.fetchServerProps(routerModel?.id);
    if (routerModel && !positiveNumber(props?.default_generation_settings?.n_ctx)) {
      // The model is not loaded and this request makes the router load it.
      // Wait for that load so the context check and the reply clamp below use
      // the loaded model's slot context instead of a catalog estimate.
      props = await this.loadRouterModelProps(routerModel.id, token) ?? props;
      if (token.isCancellationRequested) return;
    }
    const slotCtx = routerModel ? this.routerContext(routerModel, props) : this.slotContext(props);

    const convertedRaw = toOpenAiMessages(messages);
    let tools =
      options.tools?.map((t) => ({
        type: "function",
        function: {
          name: t.name,
          description: t.description,
          parameters: t.inputSchema,
        },
      })) ?? undefined;

    if (this.store.isWikipediaLookupEnabled()) {
      const wiki = wikipediaLookupToolDefinition();
      const already = tools?.some((t) => t.function.name === WIKIPEDIA_LOOKUP_TOOL_NAME);
      // Ask mode has no tools; don't emit a call Copilot cannot run.
      if (!already && tools?.length) {
        tools = [...tools, wiki];
      }
    }

    const prepared = await this.prepareMessagesWithReplacements(convertedRaw);
    const guardDuplicates = this.store.isDuplicateToolCallGuardEnabled();
    const hints: string[] = [];
    if (guardDuplicates && tools?.length) {
      hints.push(DUPLICATE_TOOL_CALL_SYSTEM_HINT);
    }
    if (
      this.store.isWikipediaLookupEnabled() &&
      tools?.some((t) => t.function.name === WIKIPEDIA_LOOKUP_TOOL_NAME)
    ) {
      hints.push(WIKIPEDIA_LOOKUP_SYSTEM_HINT);
    }
    // Front, not end: strict templates reject a trailing system message.
    let converted = withSystemHints(prepared.messages, hints);

    const body: Record<string, unknown> = {
      model: model.id,
      messages: converted,
      temperature: state.requestSettings.temperature,
      top_p: state.requestSettings.topP,
      top_k: state.requestSettings.topK,
      max_tokens: Math.min(state.requestSettings.maxTokens, Math.floor(slotCtx / 4)),
      // Explicit so requests never inherit llama-server's built-in sampler
      // defaults (min_p 0.05 …). Curated model modes still override below.
      min_p: state.requestSettings.minP,
      presence_penalty: state.requestSettings.presencePenalty,
      frequency_penalty: state.requestSettings.frequencyPenalty,
      repeat_penalty: state.requestSettings.repeatPenalty,
      stream: true,
      stream_options: { include_usage: true },
    };
    // llama.cpp streams measured prompt progress on request. Only ask servers
    // known to be llama.cpp: strict OpenAI-compatible servers reject unknown fields.
    const wantsProgress = !remote || remoteInfo?.isLlamaCpp === true;
    if (wantsProgress) {
      body.return_progress = true;
    }
    if (tools?.length) {
      body.tools = tools;
      body.tool_choice = options.toolMode === vscode.LanguageModelChatToolMode.Required ? "required" : "auto";
    }

    const modeSet = routerModel ? this.routerModeSet(routerModel, props) : this.modeSetFor(model.id, props);
    const Thinking = modeSet?.preserveReasoning ? thinkingPartConstructor() : undefined;
    // VS Code supplies modelConfiguration even for public API calls, filling
    // it from editor defaults. An explicit per-request effort must override
    // that default; SDK/schema selection remains the fallback.
    const modelConfiguration = {
      ...(options as { modelConfiguration?: Record<string, unknown> }).modelConfiguration,
      ...options.modelOptions,
    };
    // The sidebar's test message asks for the quickest mode so a thinking
    // model on CPU answers within the test's time limit.
    const quickReply = modelConfiguration.llamaAioQuickReply === true;
    delete modelConfiguration.llamaAioQuickReply;
    let appliedModeName: string | undefined;
    if (modeSet) {
      const { modeName, params } = resolveModeParams(modeSet,
        quickReply ? { ...modelConfiguration, reasoningEffort: quickestModeName(modeSet) } : modelConfiguration);
      appliedModeName = modeName;
      if (params.chat_template_kwargs?.clear_thinking === true || params.chat_template_kwargs?.preserve_thinking === false) {
        converted = clearEarlierReasoning(converted);
        body.messages = converted;
      }
      if (modeSet.inlineReasoningHistory) {
        converted = converted.map(message => {
          if (message.role !== "assistant" || !message.reasoning_content || Array.isArray(message.content)) return message;
          const { reasoning_content, ...rest } = message;
          return { ...rest, content: `<think>${reasoning_content}</think>${message.content || ""}` };
        });
        body.messages = converted;
      }
      applyModeToRequestBody(body, params);
    }
    adaptRequestToServer(body, remote ? remoteInfo?.servedBy : undefined, modeSet);

    let toolChars = 0;
    if (tools?.length) {
      try {
        toolChars = JSON.stringify(tools).length;
      } catch {
        toolChars = 0;
      }
    }
    const requestChars = messageContentChars(converted) + toolChars;
    const tokensAfter = estimateTokensFromChars(requestChars);
    const tokensBefore = estimateTokensFromChars(requestChars + prepared.charsSaved);
    const replacementStats: PromptReplacementStats = buildReplacementStats({
      enabled: prepared.enabled,
      tokensBefore,
      tokensAfter,
      matchedRuleNames: prepared.matchedRuleNames,
    });
    // Use characters for this trigger: token-dense languages and code can
    // already be near the limit while the four-characters estimate looks low.
    const countedPromptTokens = requestChars >= Math.min(16384, Math.floor(slotCtx / 2))
      ? await this.countLargePrompt(body, token, routerModel?.id) : undefined;
    if (token.isCancellationRequested) return;
    const estimatedPromptTokens = countedPromptTokens ?? tokensAfter;
    if (countedPromptTokens !== undefined && countedPromptTokens >= slotCtx) {
      throw new vscode.LanguageModelError(
        remote
          ? `This prompt is ${estimatedPromptTokens} tokens and ${serverLabel}'s context window is ${slotCtx} per slot. ` +
              `The server must be restarted with a larger --ctx-size or fewer -np slots.`
          : `This prompt is ${estimatedPromptTokens} tokens and the context window is ${slotCtx} per slot. ` +
              `It does not fit. Raise the Context window or set Max Concurrent Predictions to 1, then Reload.`
      );
    }
    if (countedPromptTokens !== undefined && typeof body.max_tokens === "number") {
      body.max_tokens = Math.min(body.max_tokens, slotCtx - countedPromptTokens);
    }
    if (slotCtx < 16384 && !this.warnedSmallSlot) {
      this.warnedSmallSlot = true;
      void vscode.window.showWarningMessage(
        remote
          ? `${serverLabel}'s context window is ${slotCtx} tokens per slot (under 16k). This prompt fits, but Copilot agent turns often need more. ` +
              `The server must be restarted with a larger --ctx-size and fewer parallel slots.`
          : `Llama AIO's context window is ${slotCtx} tokens per slot (under 16k). This prompt fits, but Copilot agent turns often need more. ` +
              `Set the Context window ≥ 65536 and Max Concurrent Predictions = 1, then Reload.`
      );
    }
    const contextBreakdown = estimateContextBreakdown(
      converted,
      tools ?? [],
      slotCtx
    );
    this.perf.recordRequestContext({
      model: model.id,
      slotContext: slotCtx,
      estimatedPromptTokens,
      ...(countedPromptTokens !== undefined ? { promptTokenSource: "server-tokenizer" as const } : {}),
      messages: converted,
      tools: tools ?? [],
      promptReplacements: replacementStats,
      modelMode: appliedModeName,
      contextBreakdown,
    });
    const requestId = this.perf.begin({
      ...(() => { const target = perfTargetKey(this.store, this.processManager); return target ? { target } : {}; })(),
      contextLimit: slotCtx,
      estimatedPromptTokens,
      promptReplacements: replacementStats,
      speculativeMode: remote ? undefined : state.loadSettings.speculativeMode || "off",
      contextBreakdown,
      progressRequested: wantsProgress,
      modelMode: appliedModeName,
      replyReserve: typeof body.max_tokens === "number" ? body.max_tokens : undefined,
      chat: conversationKey(convertedRaw),
    });
    if (countedPromptTokens !== undefined) {
      this.perf.updateContext({ promptTokens: countedPromptTokens, contextLimit: slotCtx, estimated: false, requestId });
    }
    let lastServerStats: StatsEvent | undefined;
    let lastCompletionTokens = 0;
    let lastPromptTokens: number | undefined = countedPromptTokens;
    let lastTickAt = 0;
    let emittedTextChars = 0;
    let hasVisibleText = false;
    let emittedReasoningChars = 0;
    let emittedToolCallCount = 0;
    const priorToolCalls = guardDuplicates
      ? fingerprintsSinceLastUserMessage(convertedRaw)
      : new Set<string>();
    const seenThisTurn = new Set<string>();
    let skippedDuplicateHint = false;
    let lastTrace:
      | {
          assembledText: string;
          assembledReasoning: string;
          visibleText: string;
          structuredToolCalls: Array<{ id: string; name: string; arguments: string }>;
          xmlToolCalls: Array<{ name: string; input: object; raw: string }>;
          toolsEnabled: boolean;
          finishReason?: string;
        }
      | undefined;
    // After mode sampling, so a Copilot mode that rewrites temperature does not
    // drop the penalty. Ids are resolved once per model from /tokenize.
    const skipBias = !!routerModel || (remote && remoteInfo?.isLlamaCpp === false);
    const markerBias = skipBias
      ? undefined
      : await overthinkingLogitBias(
          this.store.getEndpoint(),
          remote ? model.id || remoteInfo?.modelId || "" : state.selectedModelPath || "",
          state.requestSettings.overthinkingPenalty,
          state.requestSettings.overthinkingPenaltyStrength
        );
    if (markerBias) {
      body.logit_bias = markerBias;
    }
    const recordTrace = (note?: string) => this.perf.recordResponseTrace({
      model: model.id,
      toolsEnabled: lastTrace?.toolsEnabled ?? !!tools?.length,
      assembledText: lastTrace?.assembledText ?? "",
      assembledReasoning: lastTrace?.assembledReasoning ?? "",
      visibleText: lastTrace?.visibleText ?? "",
      structuredToolCalls: lastTrace?.structuredToolCalls ?? [],
      xmlToolCalls: lastTrace?.xmlToolCalls ?? [],
      emittedTextChars, emittedReasoningChars, emittedToolCallCount,
      finishReason: lastTrace?.finishReason,
      emptyToChat: !hasVisibleText && emittedToolCallCount <= 0,
      note,
    });
    const endpoint = this.store.getEndpoint();
    const controllable = wantsProgress && !quickReply &&
      maySupportReasoningControl(props?.build_info ?? remoteInfo?.buildInfo);
    let completion: { id: string; signal: AbortSignal } | undefined;
    let reasoning = false;
    const clearThinkingControl = () => {
      if (this.thinkingReplies.delete(requestId)) this.thinkingChange.fire();
    };
    const showThinkingControl = () => {
      if (!reasoning || !completion || completion.signal.aborted || this.thinkingReplies.has(requestId)) return;
      this.thinkingReplies.set(requestId, {
        view: { requestId, model: model.name || model.id, status: "ready" },
        completionId: completion.id, endpoint, modelId: model.id, signal: completion.signal,
      });
      this.thinkingChange.fire();
    };
    if (controllable) body.reasoning_control = true;
    recordTrace("Request in progress; waiting for server output.");
    try {
      for await (const event of streamChatCompletions(endpoint, body, token, {
        maxContext: remote ? remoteInfo?.trainedContext : state.modelCapabilities?.maxContextLength,
        hasImages: messagesHaveImageParts(converted),
        operatorLabel: remote ? serverLabel : undefined,
        separateReasoning: !!Thinking,
        onCompletionId: controllable ? (id, signal) => {
          completion = { id, signal };
          showThinkingControl();
        } : undefined,
        onPhaseChange: controllable ? phase => {
          reasoning = phase === "reasoning";
          if (reasoning) showThinkingControl();
          else clearThinkingControl();
        } : undefined,
        onProgress: trace => {
          lastTrace = trace;
          recordTrace("Response in progress; stream has not completed.");
        },
      })) {
        if (event.kind === "prompt_progress") {
          this.perf.promptProgress(
            { total: event.total, cache: event.cache, processed: event.processed, timeMs: event.timeMs },
            requestId
          );
          continue;
        }
        if (event.kind === "text") {
          emittedTextChars += event.text.length;
          hasVisibleText ||= !!event.text.trim();
          progress.report(new vscode.LanguageModelTextPart(event.text));
        } else if (event.kind === "reasoning" && Thinking) {
          emittedReasoningChars += event.text.length;
          progress.report(new Thinking(event.text) as unknown as vscode.LanguageModelResponsePart);
        } else if (event.kind === "tool_call") {
          const input = rewriteToolInput(event.name, event.input);
          const fp = toolCallFingerprint(event.name, input);
          if (guardDuplicates && (priorToolCalls.has(fp) || seenThisTurn.has(fp))) {
            if (!skippedDuplicateHint) {
              skippedDuplicateHint = true;
              const hint = duplicateToolCallHint(event.name, input);
              emittedTextChars += hint.length;
              hasVisibleText = true;
              progress.report(new vscode.LanguageModelTextPart(hint));
            }
            continue;
          }
          seenThisTurn.add(fp);
          emittedToolCallCount += 1;
          progress.report(
            new vscode.LanguageModelToolCallPart(
              event.callId,
              event.name,
              input && typeof input === "object" ? (input as object) : {}
            )
          );
        } else if (event.kind === "trace") {
          lastTrace = event;
        } else if (event.kind === "stats") {
          if (typeof event.completionTokens === "number") {
            lastCompletionTokens = event.completionTokens;
          }
          if (typeof event.promptTokens === "number") {
            lastPromptTokens = event.promptTokens;
            this.perf.updateContext({
              promptTokens: event.promptTokens,
              contextLimit: slotCtx,
              estimated: false,
              requestId,
            });
          }
          const gen = positiveRate(event.genTokPerSec);
          const prompt = positiveRate(event.promptTokPerSec);
          const hasServerExtras =
            gen !== undefined ||
            prompt !== undefined ||
            event.draftTokens !== undefined ||
            event.cachedPromptTokens !== undefined ||
            event.processedPromptTokens !== undefined;
          if (hasServerExtras) {
            lastServerStats = event;
          }
          // Tick during the stream — do not complete() until the SSE ends, or
          // a mid-stream timings object (prompt tok/s) would hide "Generating…".
          if (typeof event.completionTokens === "number" || gen || prompt) {
            const now = Date.now();
            if (now - lastTickAt >= 250 || gen || prompt) {
              lastTickAt = now;
              this.perf.tick(event.completionTokens ?? lastCompletionTokens, {
                genTokPerSec: gen,
                promptTokPerSec: prompt,
                requestId,
              });
            }
          }
        }
      }
      if (token.isCancellationRequested) {
        // User stopped the request: no stats, no "empty reply" error.
        recordTrace("Request cancelled before the stream completed; partial output retained.");
        this.perf.abort("cancelled", requestId);
        return;
      }
      if (lastServerStats) {
        this.perf.complete({
          promptTokens: lastServerStats.promptTokens ?? lastPromptTokens,
          completionTokens:
            (lastServerStats.completionTokens ?? lastCompletionTokens) || undefined,
          promptTokPerSec: lastServerStats.promptTokPerSec,
          genTokPerSec: lastServerStats.genTokPerSec,
          draftTokens: lastServerStats.draftTokens,
          draftTokensAccepted: lastServerStats.draftTokensAccepted,
          cachedPromptTokens: lastServerStats.cachedPromptTokens,
          processedPromptTokens: lastServerStats.processedPromptTokens,
          contextLimit: slotCtx,
          source: "server",
          thinking: emittedReasoningChars > 0,
        }, requestId);
      } else {
        this.perf.complete({
          promptTokens: lastPromptTokens ?? estimatedPromptTokens,
          completionTokens: lastCompletionTokens || undefined,
          contextLimit: slotCtx,
          source: lastPromptTokens !== undefined ? "server" : "estimate",
          thinking: emittedReasoningChars > 0,
        }, requestId);
      }

      // Thinking alone is not an answer: the SDK bridge requires visible text
      // or a tool call and otherwise replaces it with "No response returned".
      const emptyToChat = !hasVisibleText && emittedToolCallCount <= 0;
      const thinkingOnly = emptyToChat && emittedReasoningChars > 0;
      recordTrace(emptyToChat
        ? thinkingOnly ? "Thinking returned without an answer or tool call." : "No text/tool calls emitted to Chat."
        : undefined);

      if (emptyToChat) {
        if (thinkingOnly) {
          throw new vscode.LanguageModelError(lastTrace?.finishReason === "length"
            ? `The model used its ${body.max_tokens}-token output limit on thinking without producing an answer or tool call. Increase Max tokens in Chat Requests, then try again.`
            : "The model returned thinking but no answer or tool call. Try again, or open Llama AIO → View last response to inspect the output.");
        }
        throw new Error(
          "Empty reply to Chat (no text or tool calls). Open Llama AIO → View last response."
        );
      }
    } catch (e) {
      recordTrace(token.isCancellationRequested ? "Request cancelled; partial output retained."
        : `Request failed: ${e instanceof Error ? e.message : String(e)}`);
      this.perf.abort(token.isCancellationRequested ? "cancelled" : "failed", requestId);
      if (token.isCancellationRequested) {
        return;
      }
      throw e;
    } finally {
      clearThinkingControl();
    }
  }

  async provideTokenCount(
    model: vscode.LanguageModelChatInformation,
    text: string | vscode.LanguageModelChatRequestMessage,
    token: vscode.CancellationToken
  ): Promise<number> {
    const messages = typeof text === "string" ? undefined : toOpenAiMessages([text]);
    const chars = typeof text === "string" ? text.length : messageContentChars(messages!);
    const estimate = Math.ceil(chars / 4);
    if (chars < 4096 || token.isCancellationRequested
      || (this.store.isRemote() && (this.remoteInfo()?.isLlamaCpp !== true || this.remoteInfo()?.isLlamaRouter))
      || (messages && messagesHaveImageParts(messages))) return estimate;
    const endpoint = this.store.getEndpoint();
    const key = `${endpoint}|${model.id}|${typeof text === "string" ? "text" : "message"}|${createHash("sha256").update(typeof text === "string" ? text : JSON.stringify(messages)).digest("hex")}`;
    const hit = this.tokenCounts.get(key);
    if (hit && Date.now() - hit.at < 5000) {
      this.tokenCounts.delete(key);
      this.tokenCounts.set(key, hit);
      return hit.value;
    }
    const value = (async () => {
      if (messages) {
        const profile = this.modeSetFor(model.id, undefined);
        return await this.countLargePrompt({ messages,
          chat_template_kwargs: profile ? resolveModeParams(profile, undefined).params.chat_template_kwargs : undefined }, token) ?? estimate;
      }
      const abort = new AbortController();
      const sub = token.onCancellationRequested(() => abort.abort());
      try {
        const result = await serverJson<{ tokens?: unknown }>(joinServerUrl(endpoint, "/tokenize"), {
          method: "POST", body: JSON.stringify({ content: text, add_special: false, parse_special: true }),
          timeoutMs: 5000, signal: abort.signal,
        });
        return Array.isArray(result?.tokens) ? result.tokens.length : estimate;
      } catch {
        return estimate;
      } finally {
        sub.dispose();
      }
    })();
    this.tokenCounts.set(key, { at: Date.now(), value });
    while (this.tokenCounts.size > 128) this.tokenCounts.delete(this.tokenCounts.keys().next().value!);
    return value;
  }
}
