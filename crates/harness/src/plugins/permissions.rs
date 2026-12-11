//! Permission policy: per-tool modes chosen by the user (never by the model),
//! with defaults derived from each tool's risk level.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::harness::Harness;
use crate::hooks::{Hook, HookCx, ToolDecision};
use crate::llm::ToolCall;
use crate::plugin::{Plugin, SetupCx, slots};
use crate::tool::{Risk, ToolSpec};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PermissionMode {
    Allow,
    Ask,
    Deny,
}

#[derive(Clone)]
pub struct Permissions {
    /// Risk level at or above which the default is Ask.
    pub ask_from: Risk,
    /// Approve everything without asking (tests, dev).
    pub auto_approve: bool,
    overrides: Arc<RwLock<HashMap<String, PermissionMode>>>,
}

impl Default for Permissions {
    fn default() -> Self {
        Self { ask_from: Risk::Dangerous, auto_approve: false, overrides: Default::default() }
    }
}

impl Permissions {
    pub fn auto_approve() -> Self {
        Self { auto_approve: true, ..Default::default() }
    }

    pub fn mode_for(&self, spec: &ToolSpec) -> PermissionMode {
        if let Some(m) = self.overrides.read().unwrap().get(&spec.name) {
            return *m;
        }
        if spec.risk >= self.ask_from && !self.auto_approve { PermissionMode::Ask } else { PermissionMode::Allow }
    }

    /// Called from the UI (settings), persisted in the store.
    pub async fn set(&self, h: &Harness, tool: &str, mode: Option<PermissionMode>) -> anyhow::Result<()> {
        match mode {
            Some(m) => {
                self.overrides.write().unwrap().insert(tool.into(), m);
                h.store().kv_set("permissions", tool, &json!(m)).await?;
            }
            None => {
                self.overrides.write().unwrap().remove(tool);
                h.store().kv_delete("permissions", tool).await?;
            }
        }
        Ok(())
    }
}

struct PermissionHook(Permissions);

#[async_trait]
impl Hook for PermissionHook {
    fn name(&self) -> &str {
        "permissions"
    }
    fn priority(&self) -> i32 {
        -100
    }
    async fn before_tool(&self, _cx: &HookCx<'_>, spec: &ToolSpec, call: &mut ToolCall) -> anyhow::Result<ToolDecision> {
        Ok(match self.0.mode_for(spec) {
            PermissionMode::Allow => ToolDecision::Allow,
            PermissionMode::Deny => ToolDecision::Deny(format!("the user has disabled '{}'", spec.name)),
            PermissionMode::Ask => ToolDecision::Ask {
                title: format!("Allow {}?", spec.name.replace('_', " ")),
                detail: serde_json::to_string_pretty(&call.arguments).unwrap_or_default(),
            },
        })
    }
}

#[async_trait]
impl Plugin for Permissions {
    fn name(&self) -> &'static str {
        "permissions"
    }
    fn requires(&self) -> &[&'static str] {
        &[slots::STORE]
    }
    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        cx.hooks.push(Arc::new(PermissionHook(self.clone())));
        cx.services.provide("permissions", self.clone())?;
        Ok(())
    }
    async fn start(&self, h: &Harness) -> anyhow::Result<()> {
        for (tool, v) in h.store().kv_list("permissions").await? {
            if let Ok(m) = serde_json::from_value::<PermissionMode>(v) {
                self.overrides.write().unwrap().insert(tool, m);
            }
        }
        Ok(())
    }
}
