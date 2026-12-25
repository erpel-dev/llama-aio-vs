/**
 * Public surface of the shared core. Both the VS Code extension and the TUI
 * build on exactly these pieces — nothing here may import a frontend.
 */

export * from "./chatClient";
export * from "./chatStream";
export * from "./downloadManager";
export * from "./dflash";
export * from "./httpDownload";
export * from "./config";
export * from "./contextBreakdown";
export * from "./events";
export * from "./execRunner";
export * from "./externalTerminal";
export * from "./ggufMetadata";
export * from "./llamaBuildRequirements";
export * from "./loraAdapter";
export * from "./attachmentCandidates";
export * from "./gpuInfo";
export * from "./hfLicense";
export * from "./huggingFace";
export * from "./installSwap";
export * from "./launchLock";
export * from "./localServers";
export * from "./llamaInstaller";
export * from "./llamaFeatures";
export * from "./llamaTimings";
export * from "./memoryEstimate";
export * from "./memoryView";
export * from "./settingsDiff";
export * from "./settingsProfiles";
export * from "./modelLibrary";
export * from "./modelPickerInfo";
export * from "./modelModes";
export * from "./nixCompat";
export * from "./overthinkingBias";
export * from "./paths";
export * from "./perfStats";
export * from "./processIdentity";
export * from "./processManager";
export * from "./promptReplacer";
export * from "./recommendSettings";
export * from "./remoteServer";
export * from "./serverHttp";
export * from "./serverArgs";
export * from "./settings";
export * from "./rocmRuntime";
export * from "./syclRuntime";
export * from "./sseStream";
export * from "./toolResultText";
export * from "./streamTextGate";
export * from "./toolCallGuard";
export * from "./types";
export * from "./wikipediaLookup";
export * from "./xmlToolCalls";
export * from "./localApiKey";
export * from "./webUiGateway";
