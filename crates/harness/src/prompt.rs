//! The system prompt is assembled from sections contributed by plugins
//! (persona, companion vitals, core memory, phone context, time...).

use async_trait::async_trait;

use crate::agent::AgentInfo;
use crate::harness::Harness;

#[async_trait]
pub trait PromptContributor: Send + Sync {
    /// Lower comes first.
    fn order(&self) -> i32 {
        100
    }
    /// Changes from turn to turn (time, battery, vitals...). Dynamic sections
    /// are sent next to the newest message instead of in the system prompt, so
    /// the system prompt stays identical and local models can reuse their cache.
    fn dynamic(&self) -> bool {
        false
    }
    /// Changes now and then (core memory). Rendered after the tool list, so an
    /// edit only invalidates the end of a local model's cached prompt.
    fn volatile(&self) -> bool {
        false
    }
    async fn contribute(&self, h: &Harness, agent: &AgentInfo) -> Option<String>;
}

/// Built-in: base instructions for background workers.
pub(crate) struct BasePrompt;

/// Built-in: the current time (dynamic).
pub(crate) struct TimePrompt;

#[async_trait]
impl PromptContributor for TimePrompt {
    fn order(&self) -> i32 {
        1
    }
    fn dynamic(&self) -> bool {
        true
    }
    async fn contribute(&self, _h: &Harness, _agent: &AgentInfo) -> Option<String> {
        let now = chrono::Local::now();
        // pre-formatted ("9h05") so small models copy it instead of reformatting it ("9h5")
        Some(format!("time {} (say \"{}\") {}", now.format("%H:%M"), now.format("%-Hh%M"), now.format("%a %d %b %Y")))
    }
}

const WORKER_PROMPT: &str = "You are a background worker agent. You were given one task by the main assistant. \
Use your tools to complete it, then answer with a concise final report: what you did, what you found, \
and anything that still needs the user's decision. Do not chat; your final message is returned verbatim to the main assistant.";

#[async_trait]
impl PromptContributor for BasePrompt {
    fn order(&self) -> i32 {
        0
    }
    async fn contribute(&self, _h: &Harness, agent: &AgentInfo) -> Option<String> {
        (!agent.is_main()).then(|| WORKER_PROMPT.to_string())
    }
}
