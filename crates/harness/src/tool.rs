//! Tools: what the agent can do. Each tool declares a JSON-schema, a risk level
//! (used by permission policies) and runs with a cancellation token.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::event::{AgentId, EventKind};
use crate::harness::Harness;
use crate::llm::ToolDef;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Risk {
    /// Reads or harmless actions (time, search memory, set a timer).
    Safe,
    /// Touches personal data or changes local state (read SMS, edit calendar).
    Sensitive,
    /// Acts on the world in the user's name (send message, pay, call, delete).
    Dangerous,
}

/// Tag for cosmetic tools (e.g. `express`): a model round that only calls
/// these next to a reply ends the turn.
pub const AMBIENT: &str = "ambient";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    pub risk: Risk,
    /// Free-form tags (e.g. "phone", "agents") used for filtering per agent.
    #[serde(default)]
    pub tags: Vec<String>,
}

impl ToolSpec {
    pub fn new(name: &str, description: &str, parameters: Value) -> Self {
        Self { name: name.into(), description: description.into(), parameters, risk: Risk::Safe, tags: vec![] }
    }
    pub fn risk(mut self, r: Risk) -> Self {
        self.risk = r;
        self
    }
    pub fn tag(mut self, t: &str) -> Self {
        self.tags.push(t.into());
        self
    }
    pub fn def(&self) -> ToolDef {
        ToolDef { name: self.name.clone(), description: self.description.clone(), parameters: self.parameters.clone() }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ToolOutput {
    /// What the model sees.
    pub content: String,
    /// Structured payload for the UI (cards, images, lists...).
    pub data: Option<Value>,
    pub is_error: bool,
    /// Images to show the model on the next step (data URLs), e.g. a screenshot.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
}

impl ToolOutput {
    pub fn text(s: impl Into<String>) -> Self {
        Self { content: s.into(), ..Default::default() }
    }
    pub fn json(v: Value) -> Self {
        Self { content: v.to_string(), data: Some(v), ..Default::default() }
    }
    pub fn error(s: impl Into<String>) -> Self {
        Self { content: s.into(), is_error: true, ..Default::default() }
    }
}

/// Everything a running tool may need.
#[derive(Clone)]
pub struct ToolCtx {
    pub harness: Harness,
    pub agent: AgentId,
    pub call_id: String,
    pub cancel: CancellationToken,
}

impl ToolCtx {
    /// Report progress to the UI (transient event).
    pub async fn progress(&self, message: impl Into<String>) {
        let _ = self
            .harness
            .emit(Some(&self.agent), EventKind::ToolProgress { call_id: self.call_id.clone(), message: message.into() })
            .await;
    }
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;
    async fn call(&self, args: Value, cx: ToolCtx) -> anyhow::Result<ToolOutput>;
}

type BoxFut = Pin<Box<dyn Future<Output = anyhow::Result<ToolOutput>> + Send>>;

/// A tool from a closure: `FnTool::new(spec, |args, cx| async move { ... })`.
pub struct FnTool {
    spec: ToolSpec,
    f: Box<dyn Fn(Value, ToolCtx) -> BoxFut + Send + Sync>,
}

impl FnTool {
    pub fn new<F, Fut>(spec: ToolSpec, f: F) -> Self
    where
        F: Fn(Value, ToolCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = anyhow::Result<ToolOutput>> + Send + 'static,
    {
        Self { spec, f: Box::new(move |a, c| Box::pin(f(a, c))) }
    }
}

#[async_trait]
impl Tool for FnTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }
    async fn call(&self, args: Value, cx: ToolCtx) -> anyhow::Result<ToolOutput> {
        (self.f)(args, cx).await
    }
}

#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn register(&mut self, tool: impl Tool + 'static) -> anyhow::Result<()> {
        self.register_arc(Arc::new(tool))
    }

    pub fn register_arc(&mut self, tool: Arc<dyn Tool>) -> anyhow::Result<()> {
        let name = tool.spec().name;
        if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
            anyhow::bail!("tool name '{name}' must match [a-zA-Z0-9_-]+");
        }
        if self.tools.insert(name.clone(), tool).is_some() {
            anyhow::bail!("tool '{name}' registered twice");
        }
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.values().map(|t| t.spec()).collect()
    }
}

/// Helper to read typed arguments with a readable error for the model.
pub fn arg<T: serde::de::DeserializeOwned>(args: &Value, key: &str) -> anyhow::Result<T> {
    let v = args.get(key).cloned().unwrap_or(Value::Null);
    serde_json::from_value(v).map_err(|e| anyhow::anyhow!("invalid or missing argument '{key}': {e}"))
}

pub fn opt_arg<T: serde::de::DeserializeOwned>(args: &Value, key: &str) -> anyhow::Result<Option<T>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => serde_json::from_value(v.clone()).map(Some).map_err(|e| anyhow::anyhow!("invalid argument '{key}': {e}")),
    }
}
