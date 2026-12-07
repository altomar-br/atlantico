//! atlantico: single-architecture inference engine for atlantico-encoder (ModernBERT PT-BR).

pub mod capi;
pub mod config;
pub mod cpu;
pub mod json;
pub mod metal;
pub mod model;
pub mod ops;
pub mod pretok;
pub mod server;
pub mod static_dan;
pub mod static_model;
pub mod static_sparse;
pub mod tokenizer;
pub mod unicode_tables;
pub mod vulkan;
pub mod weights;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
