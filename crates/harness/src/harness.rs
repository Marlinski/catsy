//! The harness: a headless, event-driven runtime assembled from plugins.

use std::sync::Arc;

use anyhow::Context;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

use crate::agent::{AgentInfo, AgentManager};
use crate::approval::ApprovalBroker;
use crate::event::{Event, EventKind, MAIN_AGENT};
use crate::hooks::Hook;
use crate::llm::LlmProvider;
use crate::plugin::{HarnessConfig, Plugin, Services, SetupCx, order_plugins, slots};
use crate::projection::{DefaultProjector, Projector};
use crate::prompt::{BasePrompt, PromptContributor, TimePrompt};
use crate::store::{SqliteStorePlugin, Store};
use crate::tool::{Tool, ToolRegistry};

pub struct HarnessBuilder {
    config: HarnessConfig,
    plugins: Vec<Arc<dyn Plugin>>,
}

impl HarnessBuilder {
    pub fn config(mut self, f: impl FnOnce(&mut HarnessConfig)) -> Self {
        f(&mut self.config);
        self
    }

    pub fn plugin(mut self, p: impl Plugin) -> Self {
        self.plugins.push(Arc::new(p));
        self
    }

    pub fn plugin_arc(mut self, p: Arc<dyn Plugin>) -> Self {
        self.plugins.push(p);
        self
    }

    pub async fn build(mut self) -> anyhow::Result<Harness> {
        if !self.plugins.iter().any(|p| p.provides().contains(&slots::STORE)) {
            self.plugins.insert(0, Arc::new(SqliteStorePlugin));
        }
        let ordered = order_plugins(self.plugins, &[])?;

        let mut services = Services::default();
        let mut tools = ToolRegistry::default();
        let mut hooks: Vec<Arc<dyn Hook>> = vec![];
        let mut prompts: Vec<Arc<dyn PromptContributor>> = vec![Arc::new(BasePrompt), Arc::new(TimePrompt)];
        for p in &ordered {
            let mut cx = SetupCx {
                config: &self.config,
                services: &mut services,
                tools: &mut tools,
                hooks: &mut hooks,
                prompts: &mut prompts,
            };
            p.setup(&mut cx).await.with_context(|| format!("setting up plugin '{}'", p.name()))?;
        }
        if !services.has(slots::PROJECTION) {
            services.provide::<Arc<dyn Projector>>(slots::PROJECTION, Arc::new(DefaultProjector { max_chars: self.config.context_chars }))?;
        }
        let store: Arc<dyn Store> = services.get(slots::STORE)?;
        let llm: Arc<dyn LlmProvider> = services.get(slots::LLM)?;
        let projector: Arc<dyn Projector> = services.get(slots::PROJECTION)?;
        hooks.sort_by_key(|h| h.priority());
        prompts.sort_by_key(|p| p.order());

        let (bus, _) = broadcast::channel(4096);
        let h = Harness {
            inner: Arc::new(Inner {
                config: self.config,
                services,
                store,
                llm,
                projector,
                tools,
                hooks,
                prompts,
                bus,
                emit_lock: tokio::sync::Mutex::new(()),
                approvals: ApprovalBroker::default(),
                agents: AgentManager::default(),
                plugins: ordered,
                shutdown: CancellationToken::new(),
            }),
        };
        for p in &h.inner.plugins {
            p.start(&h).await.with_context(|| format!("starting plugin '{}'", p.name()))?;
        }
        h.inner.agents.start_main(&h).await?;
        Ok(h)
    }
}

struct Inner {
    config: HarnessConfig,
    services: Services,
    store: Arc<dyn Store>,
    llm: Arc<dyn LlmProvider>,
    projector: Arc<dyn Projector>,
    tools: ToolRegistry,
    hooks: Vec<Arc<dyn Hook>>,
    prompts: Vec<Arc<dyn PromptContributor>>,
    bus: broadcast::Sender<Arc<Event>>,
    emit_lock: tokio::sync::Mutex<()>,
    approvals: ApprovalBroker,
    agents: AgentManager,
    plugins: Vec<Arc<dyn Plugin>>,
    shutdown: CancellationToken,
}

#[derive(Clone)]
pub struct Harness {
    inner: Arc<Inner>,
}

impl Harness {
    pub fn builder(data_dir: impl Into<std::path::PathBuf>) -> HarnessBuilder {
        HarnessBuilder { config: HarnessConfig::new(data_dir), plugins: vec![] }
    }

    // ---- events -------------------------------------------------------------

    /// Persist (if persistent) and broadcast an event, in a total order.
    pub async fn emit(&self, agent: Option<&str>, kind: EventKind) -> anyhow::Result<Arc<Event>> {
        let _guard = self.inner.emit_lock.lock().await;
        let mut ev = Event::new(agent, kind);
        if ev.kind.is_persistent() {
            ev.seq = self.inner.store.append(&ev).await?;
        }
        let ev = Arc::new(ev);
        let _ = self.inner.bus.send(ev.clone());
        Ok(ev)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<Arc<Event>> {
        self.inner.bus.subscribe()
    }

    // ---- session API (what the UI calls) ------------------------------------

    /// The user said something to the companion.
    pub async fn send_user_message(&self, text: impl Into<String>) -> anyhow::Result<()> {
        self.emit(Some(MAIN_AGENT), EventKind::UserMessage { text: text.into() }).await?;
        self.inner.agents.wake(MAIN_AGENT);
        Ok(())
    }

    /// Inject a note into an agent's context, optionally waking it.
    pub async fn notify(&self, agent: &str, text: impl Into<String>, wake: bool) -> anyhow::Result<()> {
        self.emit(Some(agent), EventKind::Notice { text: text.into() }).await?;
        if wake {
            self.inner.agents.wake(agent);
        }
        Ok(())
    }

    /// A signal from the phone. Global by default (triggers see it); with
    /// `deliver` it also lands in the companion's context and wakes it.
    pub async fn external(&self, name: &str, data: serde_json::Value, deliver: bool) -> anyhow::Result<()> {
        let agent = if deliver { Some(MAIN_AGENT) } else { None };
        self.emit(agent, EventKind::External { name: name.into(), data }).await?;
        if deliver {
            self.inner.agents.wake(MAIN_AGENT);
        }
        Ok(())
    }

    /// Barge-in: stop whatever the companion is currently doing/saying.
    pub fn interrupt(&self) -> bool {
        self.inner.agents.interrupt(MAIN_AGENT)
    }

    /// The companion's session history (for the UI).
    pub async fn history(&self, limit: usize) -> anyhow::Result<Vec<Event>> {
        self.inner.store.agent_events(MAIN_AGENT, limit).await
    }

    pub async fn shutdown(&self) {
        self.inner.shutdown.cancel();
        self.inner.agents.shutdown();
        for p in self.inner.plugins.iter().rev() {
            if let Err(e) = p.stop(self).await {
                tracing::warn!("plugin {} stop failed: {e:#}", p.name());
            }
        }
    }

    // ---- accessors ----------------------------------------------------------

    pub fn config(&self) -> &HarnessConfig {
        &self.inner.config
    }
    pub fn store(&self) -> Arc<dyn Store> {
        self.inner.store.clone()
    }
    pub fn llm(&self) -> Arc<dyn LlmProvider> {
        self.inner.llm.clone()
    }
    pub fn projector(&self) -> Arc<dyn Projector> {
        self.inner.projector.clone()
    }
    pub fn agents(&self) -> &AgentManager {
        &self.inner.agents
    }
    pub fn approvals(&self) -> &ApprovalBroker {
        &self.inner.approvals
    }
    pub fn hooks(&self) -> &[Arc<dyn Hook>] {
        &self.inner.hooks
    }
    pub fn tools(&self) -> &ToolRegistry {
        &self.inner.tools
    }
    /// Fetch a service provided by a plugin.
    pub fn service<T: std::any::Any + Send + Sync + Clone>(&self, slot: &str) -> anyhow::Result<T> {
        self.inner.services.get(slot)
    }
    /// Cancelled when the harness shuts down; background tasks should select on it.
    pub fn shutdown_token(&self) -> CancellationToken {
        self.inner.shutdown.clone()
    }

    /// The whole system prompt (stable sections, then dynamic ones).
    pub async fn system_prompt(&self, agent: &AgentInfo) -> String {
        let (stable, tail, dynamic) = self.system_prompt_parts(agent).await;
        [stable, tail, dynamic].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n")
    }

    /// (stable, volatile, dynamic) parts of the system prompt; see
    /// [`PromptContributor::dynamic`] and [`PromptContributor::volatile`].
    pub async fn system_prompt_parts(&self, agent: &AgentInfo) -> (String, String, String) {
        let (mut stable, mut tail, mut dynamic) = (Vec::new(), Vec::new(), Vec::new());
        for p in &self.inner.prompts {
            if let Some(s) = p.contribute(self, agent).await {
                if !s.trim().is_empty() {
                    if p.dynamic() {
                        dynamic.push(s)
                    } else if p.volatile() {
                        tail.push(s)
                    } else {
                        stable.push(s)
                    }
                }
            }
        }
        (stable.join("\n\n"), tail.join("\n\n"), dynamic.join("\n\n"))
    }

    /// Tools visible to an agent (allowlist + depth rules).
    pub fn tools_for(&self, agent: &AgentInfo) -> Vec<Arc<dyn Tool>> {
        let at_max_depth = agent.depth >= self.inner.config.max_agent_depth;
        self.inner
            .tools
            .specs()
            .into_iter()
            .filter(|s| !(at_max_depth && s.tags.iter().any(|t| t == "spawn")))
            .filter(|s| !(s.tags.iter().any(|t| t == "main_only") && !agent.is_main()))
            .filter(|s| match &agent.tools {
                None => true,
                Some(allow) => allow.iter().any(|a| {
                    a == &s.name || a.strip_prefix("tag:").is_some_and(|t| s.tags.iter().any(|x| x == t))
                }),
            })
            .filter_map(|s| self.inner.tools.get(&s.name))
            .collect()
    }
}
