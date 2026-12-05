import * as fs from "fs";
import * as vscode from "vscode";
import { diagnoseModelLoadFailure, getLogPath, LaunchCancelledError, llamaBuildNumber, ProcessManager, TerminalLaunchError } from "@llama-aio/core";

let channel: vscode.OutputChannel | undefined;
let processManager: ProcessManager | undefined;

export function initServerDiagnostics(pm: ProcessManager): vscode.Disposable {
  processManager = pm;
  channel = vscode.window.createOutputChannel("Llama AIO");
  return channel;
}

function output(): vscode.OutputChannel {
  if (!channel) {
    channel = vscode.window.createOutputChannel("Llama AIO");
  }
  return channel;
}

export function showServerOutput(): void {
  output().show(true);
}

/** Open ~/.llama-aio-vs/runtime/llama-server.log in the editor. */
export async function openServerLog(): Promise<void> {
  const logPath = getLogPath();
  if (!fs.existsSync(logPath)) {
    void vscode.window.showWarningMessage(
      `No server log yet (${logPath}). Start the server once to create it.`
    );
    return;
  }
  const doc = await vscode.workspace.openTextDocument(vscode.Uri.file(logPath));
  await vscode.window.showTextDocument(doc, { preview: true });
}

/** Copy the argv the next start would use. */
export async function copyServerCommandLine(): Promise<void> {
  if (!processManager) {
    void vscode.window.showErrorMessage("Llama AIO is not ready to build a command line yet.");
    return;
  }
  try {
    const line = processManager.describeCommandLine();
    await vscode.env.clipboard.writeText(line);
    output().appendLine(`# command line\n${line}`);
    void vscode.window.showInformationMessage("Copied the llama-server command line.");
  } catch (e) {
    void vscode.window.showErrorMessage(
      `Could not copy the command line: ${e instanceof Error ? e.message : String(e)}`
    );
  }
}

/**
 * Write a failed start/reload to the Llama AIO output channel, including the
 * last 20 log lines, and show an error toast that can open that channel.
 * The channel is not forced into view (an auto-start failure at window open
 * should not steal focus). A start cancelled by Stop is not an error.
 */
/**
 * `retryInBackground` switches the launch mode to Background and starts again;
 * it is offered when an external terminal never ran llama-server. The prompt is
 * not awaited there, so the failed launch releases its claim before the retry.
 */
/** What the failure report needs to offer a llama.cpp update. */
export interface LaunchFailureUpdateContext {
  installed?: { tag?: string; binaryVersion?: string };
  /**
   * Latest release tag from an actual release lookup (not one seeded by
   * installing a tag); no update is offered when installed is already that new.
   */
  latestTag?: string;
  /** When this launch began: only a log it wrote is diagnosed. */
  launchStartedAt: number;
  /** System (PATH) binaries are updated by their package manager, not here. */
  pathBackend?: boolean;
  updateAndRetry: () => Promise<unknown>;
}

export async function reportLaunchFailure(
  prefix: string,
  error: unknown,
  retryInBackground?: () => Promise<unknown>,
  update?: LaunchFailureUpdateContext
): Promise<void> {
  if (error instanceof LaunchCancelledError) {
    vscode.window.setStatusBarMessage("Llama AIO: server start cancelled", 4000);
    return;
  }
  const message = error instanceof Error ? error.message : String(error);
  const out = output();
  out.appendLine("");
  out.appendLine(`# ${new Date().toISOString()} ${prefix}`);
  out.appendLine(message);
  const recent = processManager?.readRecentLogLines(20) || "";
  if (recent && !message.includes(recent)) {
    out.appendLine("");
    out.appendLine("# last 20 log lines");
    out.appendLine(recent);
  }
  if (error instanceof TerminalLaunchError && retryInBackground) {
    void vscode.window.showErrorMessage(`${prefix}: ${message}`, "Start in Background mode", "Show output").then(async (pick) => {
      if (pick === "Start in Background mode") {
        await retryInBackground();
      } else if (pick === "Show output") {
        out.show(true);
      }
    });
    return;
  }
  // llama.cpp loader errors ("unknown pre-tokenizer type: 'qwen4'") are long
  // and cryptic; most mean the model is newer than the installed build.
  // A failure before spawn (missing model, invalid settings) leaves the
  // previous server's log in place: diagnose only a log this launch wrote.
  const launchLog = update ? processManager?.readLaunchLogLines(update.launchStartedAt, 80) || "" : "";
  const diagnosis = update ? diagnoseModelLoadFailure(`${message}\n${launchLog}`) : undefined;
  if (diagnosis && update) {
    out.appendLine("");
    out.appendLine(`# diagnosis: ${diagnosis.summary} (${diagnosis.evidence})`);
    const installedBuild = llamaBuildNumber(update.installed);
    const latestBuild = llamaBuildNumber({ tag: update.latestTag });
    const onLatest = installedBuild !== undefined && latestBuild !== undefined && installedBuild >= latestBuild;
    const cause = diagnosis.confidence === "definite"
      ? "The model is newer than this llama.cpp build."
      : "This usually means the model is newer than this llama.cpp build (or the file is damaged or mismatched).";
    if (onLatest) {
      const pick = await vscode.window.showErrorMessage(
        `${prefix}: ${diagnosis.summary} Even the newest llama.cpp release (b${latestBuild}) cannot load it yet; it may need a later release or a fork.`,
        "Show output"
      );
      if (pick === "Show output") out.show(true);
      return;
    }
    const action = update.pathBackend ? undefined : "Update llama.cpp & retry";
    const pick = await vscode.window.showErrorMessage(
      `${prefix}: ${diagnosis.summary} ${cause}` +
        (update.pathBackend ? " Update the system llama-server package, or switch to a Vulkan, CUDA, or CPU build." : ""),
      ...(action ? [action, "Show output"] : ["Show output"])
    );
    // Dismissing the toast also resolves undefined: require the defined action.
    if (action !== undefined && pick === action) {
      void update.updateAndRetry();
    } else if (pick === "Show output") {
      out.show(true);
    }
    return;
  }
  const choice = await vscode.window.showErrorMessage(`${prefix}: ${message}`, "Show output");
  if (choice === "Show output") {
    out.show(true);
  }
}
