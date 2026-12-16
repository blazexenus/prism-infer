//! Infrastructure implementations for configuration loading, HA supervision, and standalone enterprise state.
//!
//! Strictly unidirectional: must not depend on `axum` or `crate::adapter`.

pub mod config;
pub mod enterprise;
pub mod studio;
pub mod supervisor;
