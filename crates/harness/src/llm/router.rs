//! The default `llm` slot: a router over named providers, switchable at runtime
//! (e.g. local Gemma on the phone vs. an online model).

use std::sync::{Arc, RwLock};

use anyhow::anyhow;
use async_trait::async_trait;
use tokio::sync::mpsc;

use super::{AssistantTurn, LlmProvider, ModelRequest};
use crate::plugin::{Plugin, SetupCx, slots};

pub struct LlmRouter {
    providers: RwLock<Vec<Arc<dyn LlmProvider>>>,
    active: RwLock<String>,
}

impl LlmRouter {
    pub fn new(default: Arc<dyn LlmProvider>) -> Self {
        let name = default.name().to_string();
        Self { providers: RwLock::new(vec![default]), active: RwLock::new(name) }
    }

    pub fn add(&self, p: Arc<dyn LlmProvider>) {
        self.providers.write().unwrap().push(p);
    }

    pub fn names(&self) -> Vec<String> {
        self.providers.read().unwrap().iter().map(|p| p.name().to_string()).collect()
    }

    pub fn active(&self) -> String {
        self.active.read().unwrap().clone()
    }

    pub fn set_active(&self, name: &str) -> anyhow::Result<()> {
        if !self.names().iter().any(|n| n == name) {
            return Err(anyhow!("unknown model provider '{name}'"));
        }
        *self.active.write().unwrap() = name.to_string();
        Ok(())
    }

    fn current(&self) -> Arc<dyn LlmProvider> {
        let active = self.active();
        self.providers.read().unwrap().iter().find(|p| p.name() == active).cloned().expect("active provider exists")
    }
}

#[async_trait]
impl LlmProvider for LlmRouter {
    fn name(&self) -> &str {
        "router"
    }
    async fn complete(&self, req: ModelRequest, deltas: mpsc::UnboundedSender<String>) -> anyhow::Result<AssistantTurn> {
        self.current().complete(req, deltas).await
    }
}

/// Plugin that fills the `llm` slot with a router.
pub struct LlmPlugin {
    router: Arc<LlmRouter>,
}

impl LlmPlugin {
    pub fn new(default: impl LlmProvider + 'static) -> Self {
        Self { router: Arc::new(LlmRouter::new(Arc::new(default))) }
    }
    pub fn with(self, p: impl LlmProvider + 'static) -> Self {
        self.router.add(Arc::new(p));
        self
    }
    pub fn router(&self) -> Arc<LlmRouter> {
        self.router.clone()
    }
}

#[async_trait]
impl Plugin for LlmPlugin {
    fn name(&self) -> &'static str {
        "llm"
    }
    fn provides(&self) -> &[&'static str] {
        &[slots::LLM]
    }
    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        cx.services.provide::<Arc<dyn LlmProvider>>(slots::LLM, self.router.clone())?;
        cx.services.provide::<Arc<LlmRouter>>("llm.router", self.router.clone())?;
        Ok(())
    }
}
