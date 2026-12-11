//! Hooks intercept the loop at well-defined points. They can rewrite model
//! requests, allow / deny / ask about tool calls, and post-process results.
//! This is the blocking layer: permissions, scripted policies, redaction...

use async_trait::async_trait;

use crate::agent::AgentInfo;
use crate::harness::Harness;
use crate::llm::{ModelRequest, ToolCall};
use crate::tool::{ToolOutput, ToolSpec};

#[derive(Debug, Clone, PartialEq)]
pub enum ToolDecision {
    Allow,
    Deny(String),
    /// Pause the loop and ask the user.
    Ask { title: String, detail: String },
}

pub struct HookCx<'a> {
    pub harness: &'a Harness,
    pub agent: &'a AgentInfo,
}

#[async_trait]
pub trait Hook: Send + Sync {
    fn name(&self) -> &str;
    /// Lower runs first.
    fn priority(&self) -> i32 {
        0
    }
    async fn before_model(&self, _cx: &HookCx<'_>, _req: &mut ModelRequest) -> anyhow::Result<()> {
        Ok(())
    }
    /// May rewrite `call.arguments`. The first Deny wins; any Ask triggers an approval.
    async fn before_tool(&self, _cx: &HookCx<'_>, _spec: &ToolSpec, _call: &mut ToolCall) -> anyhow::Result<ToolDecision> {
        Ok(ToolDecision::Allow)
    }
    async fn after_tool(&self, _cx: &HookCx<'_>, _call: &ToolCall, _out: &mut ToolOutput) -> anyhow::Result<()> {
        Ok(())
    }
}
