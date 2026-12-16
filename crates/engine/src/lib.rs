#![forbid(unsafe_code)]
//! `prism-engine`: pure Rust heterogeneous LLM inference microkernel.

pub mod error;
pub mod facade;
pub mod frontend;
pub mod loader;
pub mod placement;
pub mod policy;
pub mod runtime;
pub mod scheduler;

pub use facade::InProcessEngine;
