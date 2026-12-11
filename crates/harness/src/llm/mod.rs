//! Model-facing types and the `llm` service slot. The model call stays a plain,
//! visible function: `provider.complete(request, deltas)`.

pub mod openai;
pub mod router;
pub mod scripted;
pub mod text_tools;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;

pub use openai::OpenAiCompat;
pub use router::{LlmPlugin, LlmRouter};
pub use scripted::ScriptedLlm;
pub use text_tools::{ChatTemplate, TextGenerator, TextToolsLlm};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Images attached to the message (data URLs), e.g. phone screenshots.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
}

impl Message {
    pub fn user(text: impl Into<String>) -> Self {
        Self { role: Role::User, content: text.into(), tool_calls: vec![], tool_call_id: None, images: vec![] }
    }
    pub fn assistant(text: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self { role: Role::Assistant, content: text.into(), tool_calls, tool_call_id: None, images: vec![] }
    }
    pub fn tool(call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_calls: vec![],
            tool_call_id: Some(call_id.into()),
            images: vec![],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRequest {
    /// Empty = provider default.
    pub model: String,
    pub system: String,
    /// Fresh, per-turn context (time, device state...). Providers without a
    /// cache just append it to `system`.
    #[serde(default)]
    pub context: String,
    /// System sections that change now and then (core memory); rendered after
    /// the tools by local templates.
    #[serde(default)]
    pub system_tail: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolDef>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AssistantTurn {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Usage,
}

impl AssistantTurn {
    pub fn text(t: impl Into<String>) -> Self {
        Self { text: t.into(), ..Default::default() }
    }
    pub fn call(name: &str, args: Value) -> Self {
        Self {
            text: String::new(),
            tool_calls: vec![ToolCall { id: format!("call_{}", uuid::Uuid::new_v4().simple()), name: name.into(), arguments: args }],
            usage: Usage::default(),
        }
    }
}

/// The `llm` slot. Implementations stream text deltas into `deltas` and return the
/// complete turn. Cancellation = dropping the future.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn name(&self) -> &str;
    async fn complete(&self, req: ModelRequest, deltas: mpsc::UnboundedSender<String>) -> anyhow::Result<AssistantTurn>;
}
