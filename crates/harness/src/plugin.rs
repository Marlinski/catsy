//! Everything is a plugin. A plugin fills service slots (`provides`), depends on
//! others (`requires`), and during `setup` registers tools, hooks and prompt
//! sections. `start` runs once the harness is live (spawn watchers, timers...).

use std::any::Any;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, bail};
use async_trait::async_trait;

use crate::harness::Harness;
use crate::hooks::Hook;
use crate::prompt::PromptContributor;
use crate::tool::ToolRegistry;

/// Well-known slot names.
pub mod slots {
    /// `Arc<dyn Store>`
    pub const STORE: &str = "store";
    /// `Arc<dyn LlmProvider>`
    pub const LLM: &str = "llm";
    /// `Arc<dyn Projector>`
    pub const PROJECTION: &str = "projection";
    /// `Arc<dyn HostBridge>` — the phone.
    pub const HOST: &str = "host";
    /// `Arc<dyn Decider>` — fast decision model (Jev, Laya...).
    pub const DECIDE: &str = "decide";
}

/// Typed service registry keyed by slot name.
#[derive(Default)]
pub struct Services {
    map: HashMap<String, Box<dyn Any + Send + Sync>>,
}

impl Services {
    pub fn provide<T: Any + Send + Sync + Clone>(&mut self, slot: &str, value: T) -> anyhow::Result<()> {
        if self.map.contains_key(slot) {
            bail!("service slot '{slot}' is already provided");
        }
        self.map.insert(slot.to_string(), Box::new(value));
        Ok(())
    }

    /// Replace (or set) a slot, e.g. to wrap an existing service.
    pub fn replace<T: Any + Send + Sync + Clone>(&mut self, slot: &str, value: T) {
        self.map.insert(slot.to_string(), Box::new(value));
    }

    pub fn get<T: Any + Send + Sync + Clone>(&self, slot: &str) -> anyhow::Result<T> {
        let b = self.map.get(slot).ok_or_else(|| anyhow!("no plugin provides slot '{slot}'"))?;
        b.downcast_ref::<T>()
            .cloned()
            .ok_or_else(|| anyhow!("slot '{slot}' holds a different type than {}", std::any::type_name::<T>()))
    }

    pub fn has(&self, slot: &str) -> bool {
        self.map.contains_key(slot)
    }
}

#[derive(Debug, Clone)]
pub struct HarnessConfig {
    pub data_dir: PathBuf,
    /// Max model steps (model call + tools) per turn.
    pub max_steps: usize,
    /// How deep subagents may spawn subagents.
    pub max_agent_depth: u32,
    /// Max concurrently running background agents.
    pub max_running_agents: usize,
    /// Rough context budget in characters for the projection.
    pub context_chars: usize,
    pub temperature: Option<f32>,
    /// Model name override for subagents (empty = provider default).
    pub subagent_model: String,
}

impl HarnessConfig {
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            data_dir: data_dir.into(),
            max_steps: 24,
            max_agent_depth: 2,
            max_running_agents: 4,
            context_chars: 48_000,
            temperature: None,
            subagent_model: String::new(),
        }
    }
}

pub struct SetupCx<'a> {
    pub config: &'a HarnessConfig,
    pub services: &'a mut Services,
    pub tools: &'a mut ToolRegistry,
    pub hooks: &'a mut Vec<Arc<dyn Hook>>,
    pub prompts: &'a mut Vec<Arc<dyn PromptContributor>>,
}

#[async_trait]
pub trait Plugin: Send + Sync + 'static {
    fn name(&self) -> &'static str;
    fn provides(&self) -> &[&'static str] {
        &[]
    }
    fn requires(&self) -> &[&'static str] {
        &[]
    }
    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()>;
    async fn start(&self, _h: &Harness) -> anyhow::Result<()> {
        Ok(())
    }
    async fn stop(&self, _h: &Harness) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Order plugins so every requirement is set up before its dependents.
pub(crate) fn order_plugins(plugins: Vec<Arc<dyn Plugin>>, preset: &[&str]) -> anyhow::Result<Vec<Arc<dyn Plugin>>> {
    let mut provided: Vec<String> = preset.iter().map(|s| s.to_string()).collect();
    let mut pending = plugins;
    let mut ordered = Vec::new();
    while !pending.is_empty() {
        let before = pending.len();
        let mut rest = Vec::new();
        for p in pending {
            if p.requires().iter().all(|r| provided.iter().any(|x| x == r)) {
                provided.extend(p.provides().iter().map(|s| s.to_string()));
                ordered.push(p);
            } else {
                rest.push(p);
            }
        }
        if rest.len() == before {
            let missing: Vec<String> = rest
                .iter()
                .map(|p| {
                    let m: Vec<_> = p.requires().iter().filter(|r| !provided.iter().any(|x| x == *r)).collect();
                    format!("{} needs {:?}", p.name(), m)
                })
                .collect();
            bail!("unsatisfied plugin requirements: {}", missing.join("; "));
        }
        pending = rest;
    }
    Ok(ordered)
}
