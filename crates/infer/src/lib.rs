//! Catsy's own inference engine.
//!
//! Runs Gemma 4 (GGUF weights) directly from Rust: no LiteRT, no llama.cpp.
//! One long-lived session keeps its KV cache, so each turn only computes the
//! tokens that are new since the last one.

pub mod gguf;
pub mod math;
pub mod model;
pub mod packed;
pub mod pool;
pub mod session;
pub mod quant;
pub mod tokenizer;
pub mod whisper;
pub mod kokoro;
