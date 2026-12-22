//! Server application use-cases and port definitions.
//!
//! Strictly unidirectional: depends only on `domain`, `prism_engine`, and `prism_protocol`
//! (`axum`, `crate::infra`, and `crate::adapter` are strictly forbidden).

pub mod config;
pub mod dispatch;
pub mod proc_metrics;
pub mod studio;

pub use config::*;
pub use dispatch::*;
pub use proc_metrics::*;
pub use studio::*;
