//! atlantico: single-architecture inference engine for atlantico-encoder (ModernBERT PT-BR).

#[cfg(not(target_arch = "wasm32"))]
pub mod capi;
pub mod config;
pub mod cpu;
pub mod json;
#[cfg(not(target_arch = "wasm32"))]
pub mod metal;
#[cfg(not(target_arch = "wasm32"))]
pub mod model;
#[cfg(not(target_arch = "wasm32"))]
pub mod ops;
pub mod pretok;
pub mod redact;
#[cfg(not(target_arch = "wasm32"))]
pub mod server;
#[cfg(not(target_arch = "wasm32"))]
pub mod static_dan;
pub mod static_model;
pub mod static_sparse;
pub mod tokenizer;
pub mod unicode_tables;
#[cfg(not(target_arch = "wasm32"))]
pub mod vulkan;
#[cfg(target_arch = "wasm32")]
pub mod wasm;
#[cfg(not(target_arch = "wasm32"))]
pub mod weights;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
