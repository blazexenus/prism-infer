use thiserror::Error;

#[derive(Debug, Error)]
pub enum InferError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("HAL error: {0}")]
    Hal(#[from] prism_hal::HalError),
    #[error("unsupported model architecture: {0}")]
    UnsupportedArchitecture(String),
    #[error("invalid model artifact: {0}")]
    InvalidArtifact(String),
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("context length exceeded: prompt_tokens={prompt_tokens}, max_model_len={max_model_len}")]
    ContextLengthExceeded {
        prompt_tokens: usize,
        max_model_len: usize,
    },
    #[error("too many requests: {0}")]
    TooManyRequests(String),
    #[error("placement fused (hardware SLA exceeded): {0}")]
    PlacementFused(String),
    #[error("request cancelled")]
    Cancelled,
}
