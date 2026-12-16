//! Strongly typed server domain errors (HTTP-status-agnostic).

use std::fmt;

use prism_engine::error::InferError;
use thiserror::Error;

use crate::domain::supervisor::SupervisorError;

/// Semantic cause of static API key authentication or rate-limit rejection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiKeyRejectionKind {
    MissingApiKey,
    InvalidApiKey,
    ConcurrencyLimitExceeded,
    RpmLimitExceeded,
    TpmLimitExceeded,
    DailyTokenLimitExceeded,
    LimiterUnavailable,
}

impl ApiKeyRejectionKind {
    #[must_use]
    pub const fn status_code(self) -> u16 {
        match self {
            Self::MissingApiKey | Self::InvalidApiKey => 401,
            Self::ConcurrencyLimitExceeded
            | Self::RpmLimitExceeded
            | Self::TpmLimitExceeded
            | Self::DailyTokenLimitExceeded => 429,
            Self::LimiterUnavailable => 500,
        }
    }

    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::MissingApiKey => "missing_api_key",
            Self::InvalidApiKey => "invalid_api_key",
            Self::ConcurrencyLimitExceeded => "concurrency_limit_exceeded",
            Self::RpmLimitExceeded => "rpm_limit_exceeded",
            Self::TpmLimitExceeded => "tpm_limit_exceeded",
            Self::DailyTokenLimitExceeded => "daily_token_limit_exceeded",
            Self::LimiterUnavailable => "limiter_unavailable",
        }
    }
}

/// Rejection details emitted by `ApiKeyLimiter`.
#[derive(Debug, Clone)]
pub struct ApiKeyRejection {
    pub kind: ApiKeyRejectionKind,
    pub status_code: u16,
    pub retry_after: Option<String>,
    pub code: &'static str,
    pub message: String,
}

impl ApiKeyRejection {
    #[must_use]
    pub fn new(kind: ApiKeyRejectionKind, retry_after: Option<String>, message: String) -> Self {
        Self {
            kind,
            status_code: kind.status_code(),
            retry_after,
            code: kind.code(),
            message,
        }
    }
}

impl fmt::Display for ApiKeyRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ApiKeyRejection {}

/// Top-level server domain/infrastructure error mapped into CLI exit or HTTP response in outer layers.
#[derive(Debug, Error)]
pub enum ServerError {
    #[error("{0}")]
    Config(String),
    #[error(transparent)]
    Infer(#[from] InferError),
    #[error(transparent)]
    Supervisor(#[from] SupervisorError),
    #[error(transparent)]
    ApiKeyRejected(#[from] ApiKeyRejection),
    #[error("{message}")]
    SpilloverBlocked {
        status_code: u16,
        kind: &'static str,
        code: &'static str,
        message: String,
    },
    #[error("{0}")]
    BatchNotConfigured(String),
    #[error("{message}")]
    NotFound { code: &'static str, message: String },
    #[error("{message}")]
    BadRequest { code: &'static str, message: String },
    #[error("{message}")]
    ConfidentialBlocked { code: &'static str, message: String },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}
