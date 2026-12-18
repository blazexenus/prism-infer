import createClient, { type Client, type ClientOptions } from "openapi-fetch";
import type { components, operations, paths } from "./generated/schema.js";

export {
  buildPrismHeaders,
  type PrismAuthStyle,
  type PrismHeaderOptions,
  PrismHttpError,
  type PrismHttpErrorOptions,
  type PrismLane,
} from "./headers.ts";
export {
  type AnthropicMessageStreamEvent,
  type ChatCompletionChunk,
  type ChatCompletionChunkChoice,
  type ChatCompletionChunkDelta,
  iterateSseEvents,
  type PrismSseEvent,
  type PrismSseJsonEvent,
  type PrismSseOptions,
  type PrismStreamRequestOptions,
  streamAnthropicMessages,
  streamChatCompletions,
  streamSseJson,
} from "./sse.ts";

export type PrismClient = Client<paths>;
export type PrismFetch = NonNullable<ClientOptions["fetch"]>;

export interface PrismClientOptions extends ClientOptions {
  /** Optional static Bearer API key injected as `Authorization: Bearer <apiKey>`. */
  apiKey?: string;
}

export type { components, operations, paths };

export type PrismSchemas = components["schemas"];

export type AccelBackend = PrismSchemas["AccelBackend"];
export type AnthropicContentBlockIn = PrismSchemas["AnthropicContentBlockIn"];
export type AnthropicContentBlockOut = PrismSchemas["AnthropicContentBlockOut"];
export type AnthropicMessageIn = PrismSchemas["AnthropicMessageIn"];
export type AnthropicMessagesRequest = PrismSchemas["AnthropicMessagesRequest"];
export type AnthropicMessagesResponse = PrismSchemas["AnthropicMessagesResponse"];
export type AnthropicSystemPrompt = PrismSchemas["AnthropicSystemPrompt"];
export type AnthropicThinkingConfig = PrismSchemas["AnthropicThinkingConfig"];
export type AnthropicToolChoice = PrismSchemas["AnthropicToolChoice"];
export type AnthropicToolDef = PrismSchemas["AnthropicToolDef"];
export type ApiErrorBody = PrismSchemas["ApiErrorBody"];
export type ApiErrorEnvelope = PrismSchemas["ApiErrorEnvelope"];
export type ApiKeyRole = PrismSchemas["ApiKeyRole"];
export type BatchObject = PrismSchemas["BatchObject"];
export type ChatCompletionRequest = PrismSchemas["ChatCompletionRequest"];
export type ChatCompletionResponse = PrismSchemas["ChatCompletionResponse"];
export type ChatToolChoiceNamedFunction = PrismSchemas["ChatToolChoiceNamedFunction"];
export type ConcurrencySnapshot = PrismSchemas["ConcurrencySnapshot"];
export type CreateBatchRequest = PrismSchemas["CreateBatchRequest"];
export type DashboardSnapshot = PrismSchemas["DashboardSnapshot"];
export type DeviceHealthRecord = PrismSchemas["DeviceHealthRecord"];
export type DevicesHealthzResponse = PrismSchemas["DevicesHealthzResponse"];
export type EmbeddingRequest = PrismSchemas["EmbeddingRequest"];
export type EmbeddingResponse = PrismSchemas["EmbeddingResponse"];
export type EngineRuntimeStatus = PrismSchemas["EngineRuntimeStatus"];
export type ExactCacheSnapshot = PrismSchemas["ExactCacheSnapshotDto"];
export type FileObject = PrismSchemas["FileObject"];
export type HalDeviceSummary = PrismSchemas["HalDeviceSummaryDto"];
export type HardwareConfig = PrismSchemas["HardwareConfig"];
export type HealthzResponse = PrismSchemas["HealthzResponse"];
export type MemoryTierSnapshot = PrismSchemas["MemoryTierSnapshot"];
export type ModelListItem = PrismSchemas["ModelListItem"];
export type ModelPullSource = PrismSchemas["ModelPullSource"];
export type ModelSpec = PrismSchemas["ModelSpec"];
export type ModelTaskKind = PrismSchemas["ModelTaskKind"];
export type ModelsListResponse = PrismSchemas["ModelsListResponse"];
export type PlacementTier = PrismSchemas["PlacementTier"];
export type QuantizationMode = PrismSchemas["QuantizationMode"];
export type ReconcileModelState = PrismSchemas["ReconcileModelState"];
export type ReconcileModelTarget = PrismSchemas["ReconcileModelTarget"];
export type ReconcileModelsRequest = PrismSchemas["ReconcileModelsRequest"];
export type ReconcileModelsResponse = PrismSchemas["ReconcileModelsResponse"];
export type RerankRequest = PrismSchemas["RerankRequest"];
export type RerankResponse = PrismSchemas["RerankResponse"];
export type ResidencyMode = PrismSchemas["ResidencyMode"];
export type ResidencySwitchRequest = PrismSchemas["ResidencySwitchRequest"];
export type ResponsesApiRequest = PrismSchemas["ResponsesApiRequest"];
export type ResponsesApiResponse = PrismSchemas["ResponsesApiResponse"];
export type ResponsesToolChoiceNamedFunction = PrismSchemas["ResponsesToolChoiceNamedFunction"];
export type ScanModelsRequest = PrismSchemas["ScanModelsRequest"];
export type ScanModelsResponse = PrismSchemas["ScanModelsResponse"];
export type ScannedModelEntry = PrismSchemas["ScannedModelEntry"];
export type ScannedModelFormat = PrismSchemas["ScannedModelFormat"];
export type ShmSupervisorSnapshot = PrismSchemas["ShmSupervisorSnapshot"];
export type SpilloverSnapshot = PrismSchemas["SpilloverSnapshot"];
export type StartPackJobRequest = PrismSchemas["StartPackJobRequest"];
export type StartPullJobRequest = PrismSchemas["StartPullJobRequest"];
export type StudioJobKind = PrismSchemas["StudioJobKind"];
export type StudioJobListResponse = PrismSchemas["StudioJobListResponse"];
export type StudioJobRecord = PrismSchemas["StudioJobRecord"];
export type StudioJobStatus = PrismSchemas["StudioJobStatus"];
export type StudioRuntimeOverviewResponse = PrismSchemas["StudioRuntimeOverviewResponse"];
export type TelemetrySummary = PrismSchemas["TelemetrySummaryDto"];
export type ToolChoiceMode = PrismSchemas["ToolChoiceMode"];
export type TopologyResponse = PrismSchemas["TopologyResponse"];
export type VegasSnapshot = PrismSchemas["VegasSnapshotDto"];

/**
 * Create a typed OpenAPI client for the `prism-infer` HTTP API.
 *
 * Accepts a custom `fetch` transport (e.g. a Tauri IPC bridge) via `options.fetch`.
 */
export function createPrismClient(options: PrismClientOptions = {}): PrismClient {
  const { apiKey, headers, ...clientOptions } = options;
  const mergedHeaders = new Headers(
    headers instanceof Headers || Array.isArray(headers) ? headers : undefined,
  );
  if (headers && !(headers instanceof Headers) && !Array.isArray(headers)) {
    for (const [key, value] of Object.entries(headers)) {
      if (value === undefined || value === null) {
        continue;
      }
      if (Array.isArray(value)) {
        for (const item of value) {
          mergedHeaders.append(key, String(item));
        }
      } else {
        mergedHeaders.set(key, String(value));
      }
    }
  }
  const trimmedKey = apiKey?.trim();
  if (trimmedKey && !mergedHeaders.has("authorization")) {
    mergedHeaders.set("Authorization", `Bearer ${trimmedKey}`);
  }
  return createClient<paths>({
    ...clientOptions,
    headers: mergedHeaders,
  });
}
