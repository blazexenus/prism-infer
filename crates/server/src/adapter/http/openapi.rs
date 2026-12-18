//! OpenAPI 3.1 single source of truth generated from strongly typed server contracts.

use prism_protocol::{
    AccelBackend, ApiKeyRole, EngineRuntimeStatus, HardwareConfig, KvCacheDtype, ModelDefaults,
    ModelPullSource, ModelSpec, ModelTaskKind, PRISM_ENGINE_VERSION, PlacementTier,
    PrismArtifactMetaJson, QuantizationMode, ReconcileModelState, ReconcileModelTarget,
    ReconcileModelsRequest, ReconcileModelsResponse, ResidencyMode, ResidencySwitchRequest,
    WorkerIsolation,
};
use utoipa::Modify;
use utoipa::OpenApi;
use utoipa::openapi::security::{HttpAuthScheme, HttpBuilder, SecurityScheme};

use crate::adapter::http::anthropic::{
    AnthropicCacheControl, AnthropicContentBlockIn, AnthropicContentBlockOut, AnthropicErrorBody,
    AnthropicErrorEnvelope, AnthropicImageSource, AnthropicMessageContentIn, AnthropicMessageIn,
    AnthropicMessagesRequest, AnthropicMessagesResponse, AnthropicSystemPrompt,
    AnthropicThinkingConfig, AnthropicToolChoice, AnthropicToolChoiceObject,
    AnthropicToolChoiceString, AnthropicToolDef, AnthropicUsage,
};
use crate::adapter::http::batches::JsonFileUploadRequest;
use crate::adapter::http::{anthropic, batches, chat, dashboard, studio};
use crate::domain::{
    ApiErrorBody, ApiErrorEnvelope, BackendAvailabilityDto, BackendAvailabilityStatusDto,
    BatchListResponse, BatchObject, BatchRequestCounts, ChatAssistantMessage, ChatChoice, ChatChoiceLogprobs,
    ChatCompletionRequest, ChatCompletionResponse, ChatContentDto, ChatContentPart, ChatMessageDto,
    ChatTokenLogprob, ChatTopLogprob, ConcurrencySnapshot, CreateBatchRequest, DashboardSnapshot,
    DeviceHealthRecord, DeviceHealthStatus, DevicesHealthzResponse, EmbeddingInput, EmbeddingItem,
    EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, EmbeddingVectorDto,
    ExactCacheSnapshotDto, ExecPlanTopologySummary, FileDeletedResponse, FileListResponse,
    FileObject, HalDeviceSummaryDto, HealthzCapabilities, HealthzResponse, ImageUrlDto,
    InputAudioDto, JsonSchemaSpecSchemaDto, MemoryTierSnapshot, ModelListItem,
    ModelTopologyArtifact, ModelsListResponse, ParsedToolCallDto, ParsedToolFunctionDto,
    PromptTokensDetails, QuarantineReason, RerankDocumentInput, RerankDocumentText, RerankRequest,
    RerankResponse, RerankResultItem, ResponseFormatSchemaDto, ResponsesApiRequest,
    ResponsesApiResponse, ResponsesInputDto, ResponsesInputTokensDetails, ResponsesOutputContent,
    ResponsesOutputItem, ResponsesOutputTokensDetails, ResponsesReasoningDto,
    ResponsesSummaryText, ResponsesTextConfigDto, ResponsesUsageStats, ScanModelsRequest,
    ScanModelsResponse, ScannedModelEntry, ScannedModelFormat, ServerError, ShmOverallState,
    ShmSupervisorSnapshot, ShmWorkerRole, ShmWorkerSnapshot, ShmWorkerState, SpilloverSnapshot,
    StartPackJobRequest, StartPullJobRequest, StopSequencesDto, StreamOptionsDto, StudioJobKind,
    StudioJobListResponse, StudioJobRecord, StudioJobStatus, StudioRuntimeOverviewResponse,
    SupervisorOverallStatus, TelemetrySummaryDto, TopologyResponse, UnloadModelResponse,
    UsageStats, VegasSnapshotDto,
};

struct BearerSecurityAddon;

impl Modify for BearerSecurityAddon {
    fn modify(&self, openapi: &mut utoipa::openapi::OpenApi) {
        let components = openapi.components.get_or_insert_with(Default::default);
        components.add_security_scheme(
            "bearer_auth",
            SecurityScheme::Http(
                HttpBuilder::new()
                    .scheme(HttpAuthScheme::Bearer)
                    .bearer_format("API Key")
                    .build(),
            ),
        );
    }
}

#[derive(OpenApi)]
#[openapi(
    info(
        title = "prism HTTP API",
        version = PRISM_ENGINE_VERSION,
        description = "Standalone heterogeneous local LLM inference daemon & Studio control plane."
    ),
    modifiers(&BearerSecurityAddon),
    paths(
        chat::handle_healthz,
        chat::handle_healthz_devices,
        chat::handle_metrics,
        dashboard::handle_dashboard_snapshot,
        chat::handle_list_models,
        chat::handle_chat_completions,
        anthropic::handle_anthropic_messages,
        chat::handle_embeddings,
        chat::handle_rerank,
        chat::responses_stream::handle_responses,
        batches::files_http::handle_list_files,
        batches::files_http::handle_upload_file,
        batches::files_http::handle_get_file,
        batches::files_http::handle_delete_file,
        batches::files_http::handle_get_file_content,
        batches::handle_list_batches,
        batches::handle_create_batch,
        batches::handle_get_batch,
        batches::handle_cancel_batch,
        chat::handle_topology,
        chat::handle_reconcile_models,
        chat::handle_load_model,
        chat::handle_unload_model,
        chat::handle_get_residency,
        chat::handle_switch_residency,
        studio::handle_studio_runtime,
        studio::handle_studio_scan_models,
        studio::handle_studio_list_jobs,
        studio::handle_studio_get_job,
        studio::handle_studio_cancel_job,
        studio::handle_studio_start_pull_job,
        studio::handle_studio_start_pack_job,
    ),
    components(schemas(
        AccelBackend,
        ApiKeyRole,
        WorkerIsolation,
        ModelTaskKind,
        QuantizationMode,
        KvCacheDtype,
        ResidencyMode,
        EngineRuntimeStatus,
        PlacementTier,
        ModelPullSource,
        HardwareConfig,
        ModelDefaults,
        ModelSpec,
        PrismArtifactMetaJson,
        ReconcileModelTarget,
        ReconcileModelsRequest,
        ReconcileModelState,
        ReconcileModelsResponse,
        ResidencySwitchRequest,
        ApiErrorBody,
        ApiErrorEnvelope,
        HealthzCapabilities,
        HealthzResponse,
        DeviceHealthStatus,
        QuarantineReason,
        DeviceHealthRecord,
        ShmWorkerState,
        ShmWorkerRole,
        ShmOverallState,
        SupervisorOverallStatus,
        ShmWorkerSnapshot,
        ShmSupervisorSnapshot,
        ConcurrencySnapshot,
        BackendAvailabilityStatusDto,
        BackendAvailabilityDto,
        DevicesHealthzResponse,
        MemoryTierSnapshot,
        TelemetrySummaryDto,
        VegasSnapshotDto,
        ExactCacheSnapshotDto,
        SpilloverSnapshot,
        DashboardSnapshot,
        ModelListItem,
        ModelsListResponse,
        ExecPlanTopologySummary,
        ModelTopologyArtifact,
        TopologyResponse,
        StopSequencesDto,
        ImageUrlDto,
        InputAudioDto,
        ChatContentPart,
        ChatContentDto,
        ChatMessageDto,
        JsonSchemaSpecSchemaDto,
        ResponseFormatSchemaDto,
        StreamOptionsDto,
        ChatCompletionRequest,
        ParsedToolFunctionDto,
        ParsedToolCallDto,
        PromptTokensDetails,
        UsageStats,
        ChatTopLogprob,
        ChatTokenLogprob,
        ChatChoiceLogprobs,
        ChatAssistantMessage,
        ChatChoice,
        ChatCompletionResponse,
        EmbeddingInput,
        EmbeddingRequest,
        EmbeddingVectorDto,
        EmbeddingItem,
        EmbeddingUsage,
        EmbeddingResponse,
        RerankDocumentInput,
        RerankRequest,
        RerankDocumentText,
        RerankResultItem,
        RerankResponse,
        ResponsesInputDto,
        ResponsesTextConfigDto,
        ResponsesReasoningDto,
        ResponsesApiRequest,
        ResponsesSummaryText,
        ResponsesOutputContent,
        ResponsesOutputItem,
        ResponsesInputTokensDetails,
        ResponsesOutputTokensDetails,
        ResponsesUsageStats,
        ResponsesApiResponse,
        FileObject,
        FileListResponse,
        FileDeletedResponse,
        BatchRequestCounts,
        BatchListResponse,
        BatchObject,
        CreateBatchRequest,
        ScannedModelFormat,
        StudioJobKind,
        StudioJobStatus,
        ScanModelsRequest,
        ScannedModelEntry,
        ScanModelsResponse,
        StartPullJobRequest,
        StartPackJobRequest,
        StudioJobRecord,
        StudioJobListResponse,
        HalDeviceSummaryDto,
        StudioRuntimeOverviewResponse,
        UnloadModelResponse,
        JsonFileUploadRequest,
        AnthropicSystemPrompt,
        AnthropicThinkingConfig,
        AnthropicToolChoiceString,
        AnthropicToolChoiceObject,
        AnthropicToolChoice,
        AnthropicImageSource,
        AnthropicCacheControl,
        AnthropicErrorBody,
        AnthropicErrorEnvelope,
        AnthropicContentBlockIn,
        AnthropicMessageContentIn,
        AnthropicMessageIn,
        AnthropicToolDef,
        AnthropicMessagesRequest,
        AnthropicContentBlockOut,
        AnthropicUsage,
        AnthropicMessagesResponse,
    ))
)]
pub struct PrismOpenApi;

/// Builds the full OpenAPI 3.1 document from `PrismOpenApi`.
#[must_use]
pub fn build_openapi_doc() -> utoipa::openapi::OpenApi {
    PrismOpenApi::openapi()
}

/// Serializes the OpenAPI 3.1 document as pretty-printed JSON.
pub fn build_openapi_json() -> Result<String, ServerError> {
    let doc = build_openapi_doc();
    Ok(serde_json::to_string_pretty(&doc)?)
}
