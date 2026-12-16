//! Server domain contracts, errors, configuration schemas, supervisor state models, and HTTP DTOs.
//!
//! Zero framework dependencies (`axum`/`reqwest`/`crate::{app,infra,adapter}` are strictly forbidden).

pub mod config;
pub mod error;
pub mod http_dto;
pub mod studio;
pub mod supervisor;

pub use config::*;
pub use error::*;
pub use http_dto::*;
pub use studio::*;
pub use supervisor::*;
