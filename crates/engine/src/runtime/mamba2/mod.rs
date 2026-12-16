//! Mamba-2 Structured State Space Duality (SSD) layer module.
//!
//! Provides recurrent/conv state management with atomic [`Mamba2StateShadow`] rollback,
//! single-token decode and chunked prefill SSD kernels, and unified HF Safetensors / GGUF
//! weight loading for Nemotron-3, Jamba, and pure Mamba-2 architectures.

pub mod kernel;
pub mod loader;
pub mod state;

#[cfg(test)]
mod tests;

pub use kernel::{Mamba2Dims, Mamba2Layer, Mamba2Scratch};
pub use loader::mamba2_layer_indices;
pub use state::{Mamba2LayerState, Mamba2StateShadow};
