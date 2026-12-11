//! # catsy-harness
//!
//! A headless, event-driven, plugin-based agent harness for an always-on phone
//! companion. One continuous session (the main agent), background agents that can
//! be spawned / steered / cancelled, hooks for policies and approvals, fast
//! decision models (Jev / Laya) for gating and triggers, and state in SQLite +
//! plain files.
//!
//! ```no_run
//! # async fn demo() -> anyhow::Result<()> {
//! use catsy_harness::{Harness, llm::{LlmPlugin, OpenAiCompat}, plugins};
//! let h = Harness::builder("/data/catsy")
//!     .plugin(LlmPlugin::new(OpenAiCompat::new("local", "http://127.0.0.1:8080/v1", "gemma")))
//!     .plugin(plugins::Persona::default())
//!     .plugin(plugins::Permissions::default())
//!     .plugin(plugins::AgentTools)
//!     .plugin(plugins::Scheduler::default())
//!     .plugin(plugins::Memory::default())
//!     .plugin(plugins::Companion::default())
//!     .build()
//!     .await?;
//! h.send_user_message("coucou !").await?;
//! # Ok(()) }
//! ```

pub mod agent;
pub mod approval;
pub mod decide;
pub mod event;
pub mod harness;
pub mod hooks;
pub mod host;
pub mod llm;
pub mod plugin;
pub mod plugins;
pub mod projection;
pub mod prompt;
pub mod store;
pub mod tool;

pub use agent::{AgentInfo, AgentStatus, SpawnOptions};
pub use event::{Event, EventKind, MAIN_AGENT, TurnEnd};
pub use harness::{Harness, HarnessBuilder};
pub use hooks::{Hook, HookCx, ToolDecision};
pub use plugin::{HarnessConfig, Plugin, SetupCx, slots};
pub use tool::{FnTool, Risk, Tool, ToolCtx, ToolOutput, ToolSpec};
