//! Triggers: "wake me when ..." rules judged by the decision model. Each rule
//! names an event (a phone signal like `notification`, or an event type like
//! `timer_fired`), an optional exact-match pre-filter on its data, and a yes/no
//! statement. When P(yes) passes the threshold, the companion is woken (or
//! notified, or a background agent is spawned). All rules matching one event are
//! asked in a single decision request.
//!
//! The companion creates rules itself from plain language:
//! "tell me if Maman texts something urgent" →
//! `{event: "notification", filter: {"app": "WhatsApp"}, statement: "The message is from the user's mother and is urgent"}`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::broadcast::error::RecvError;

use crate::agent::SpawnOptions;
use crate::decide::{DecisionRequest, Decider, Question};
use crate::event::{Event, EventKind, MAIN_AGENT};
use crate::harness::Harness;
use crate::plugin::{Plugin, SetupCx, slots};
use crate::tool::{FnTool, Risk, ToolOutput, ToolSpec, arg, opt_arg};

const NS: &str = "triggers";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum TriggerAction {
    /// Put a note in the companion's context and wake it up.
    #[default]
    Wake,
    /// Put a note in the context without waking (seen on next interaction).
    Notify,
    /// Start a background agent with `prompt` + the event.
    Spawn,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Trigger {
    pub id: String,
    pub name: String,
    /// External event name (e.g. "notification") or event type (e.g. "timer_fired").
    pub event: String,
    /// Cheap pre-filter: every key must equal the event data's value (strings compare case-insensitively).
    #[serde(default)]
    pub filter: BTreeMap<String, Value>,
    /// Yes/no statement judged on the event.
    pub statement: String,
    #[serde(default = "default_threshold")]
    pub threshold: f64,
    #[serde(default)]
    pub action: TriggerAction,
    /// What to do / tell the user when it fires.
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub cooldown_secs: u64,
    #[serde(default)]
    pub last_fired: Option<DateTime<Utc>>,
    #[serde(default = "yes")]
    pub enabled: bool,
}

fn default_threshold() -> f64 {
    0.7
}
fn yes() -> bool {
    true
}

impl Trigger {
    fn event_data(ev: &Event) -> Option<(String, Value)> {
        match &ev.kind {
            // Never react to our own output, or we could loop.
            EventKind::Notice { .. }
            | EventKind::AssistantDelta { .. }
            | EventKind::AssistantMessage { .. }
            | EventKind::ToolProgress { .. }
            | EventKind::Expression { .. }
            | EventKind::StateChanged { .. } => None,
            EventKind::External { name, data } => Some((name.clone(), data.clone())),
            other => Some((other.type_name().to_string(), serde_json::to_value(other).ok()?)),
        }
    }

    fn matches(&self, name: &str, data: &Value, now: DateTime<Utc>) -> bool {
        if !self.enabled || self.event != name {
            return false;
        }
        if let Some(last) = self.last_fired {
            if (now - last).num_seconds() < self.cooldown_secs as i64 {
                return false;
            }
        }
        self.filter.iter().all(|(k, want)| match (data.get(k), want) {
            (Some(Value::String(a)), Value::String(b)) => a.eq_ignore_ascii_case(b),
            (Some(a), b) => a == b,
            (None, _) => false,
        })
    }
}

#[derive(Clone)]
pub struct Triggers {
    pub timeout: Duration,
}

impl Default for Triggers {
    fn default() -> Self {
        Self { timeout: Duration::from_secs(5) }
    }
}

impl Triggers {
    pub async fn add(h: &Harness, t: &Trigger) -> anyhow::Result<()> {
        h.store().kv_set(NS, &t.id, &serde_json::to_value(t)?).await
    }

    pub async fn list(h: &Harness) -> anyhow::Result<Vec<Trigger>> {
        Ok(h.store().kv_list(NS).await?.into_iter().filter_map(|(_, v)| serde_json::from_value(v).ok()).collect())
    }

    pub async fn remove(h: &Harness, id: &str) -> anyhow::Result<bool> {
        h.store().kv_delete(NS, id).await
    }

    /// Evaluate all matching triggers for one event and run the ones that fire.
    pub async fn evaluate(&self, h: &Harness, ev: &Event) -> anyhow::Result<Vec<String>> {
        let Some((name, data)) = Trigger::event_data(ev) else { return Ok(vec![]) };
        let now = Utc::now();
        let candidates: Vec<Trigger> = Self::list(h).await?.into_iter().filter(|t| t.matches(&name, &data, now)).collect();
        if candidates.is_empty() {
            return Ok(vec![]);
        }
        let mut req = DecisionRequest::new(json!({"event": name, "data": data}));
        for t in &candidates {
            req = req.ask(t.id.clone(), Question::yes_no(t.statement.clone()));
        }
        let decider: Arc<dyn Decider> = h.service(slots::DECIDE)?;
        let resp = tokio::time::timeout(self.timeout, decider.decide(req)).await??;

        let mut fired = vec![];
        for mut t in candidates {
            let Some(p) = resp.yes(&t.id) else { continue };
            if p < t.threshold {
                continue;
            }
            t.last_fired = Some(now);
            Self::add(h, &t).await?;
            let summary: String = data.to_string().chars().take(1500).collect();
            let what = t.prompt.clone().unwrap_or_else(|| "Tell the user about it if it matters to them.".into());
            let note = format!("[Trigger '{}' fired (p={p:.2})] {what}\nEvent {name}: {summary}", t.name);
            match t.action {
                TriggerAction::Wake => h.notify(MAIN_AGENT, note, true).await?,
                TriggerAction::Notify => h.notify(MAIN_AGENT, note, false).await?,
                TriggerAction::Spawn => {
                    h.agents()
                        .spawn(h, MAIN_AGENT, SpawnOptions { task: note, label: t.name.clone(), ..Default::default() })
                        .await?;
                }
            }
            fired.push(t.id);
        }
        Ok(fired)
    }
}

#[async_trait]
impl Plugin for Triggers {
    fn name(&self) -> &'static str {
        "triggers"
    }
    fn requires(&self) -> &[&'static str] {
        &[slots::STORE, slots::DECIDE]
    }

    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        cx.services.provide("triggers", self.clone())?;

        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "trigger_create",
                "Watch for something and get woken up when it happens, judged by a fast classifier. \
                 `event` is a phone event name (e.g. \"notification\" with data {app, title, text}; \"call_incoming\"; \"battery\") \
                 or an event type (\"timer_fired\", \"agent_finished\"). `filter` is an optional exact match on the event data \
                 (e.g. {\"app\": \"WhatsApp\"}) to avoid useless checks. `statement` is a yes/no sentence about the event, \
                 e.g. \"The message is from the user's mother and is urgent\".",
                json!({"type": "object", "properties": {
                    "name": {"type": "string"},
                    "event": {"type": "string"},
                    "filter": {"type": "object"},
                    "statement": {"type": "string"},
                    "action": {"type": "string", "enum": ["wake", "notify", "spawn"]},
                    "prompt": {"type": "string", "description": "What to do when it fires"},
                    "threshold": {"type": "number", "description": "0-1, default 0.7"},
                    "cooldown_secs": {"type": "integer"}
                }, "required": ["name", "event", "statement"]}),
            )
            .tag("triggers")
            .risk(Risk::Sensitive),
            |args, cx| async move {
                let t = Trigger {
                    id: format!("tr-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]),
                    name: arg(&args, "name")?,
                    event: arg(&args, "event")?,
                    filter: opt_arg(&args, "filter")?.unwrap_or_default(),
                    statement: arg(&args, "statement")?,
                    threshold: opt_arg(&args, "threshold")?.unwrap_or(0.7f64).clamp(0.05, 0.99),
                    action: opt_arg(&args, "action")?.unwrap_or_default(),
                    prompt: opt_arg(&args, "prompt")?,
                    cooldown_secs: opt_arg(&args, "cooldown_secs")?.unwrap_or(0),
                    last_fired: None,
                    enabled: true,
                };
                Triggers::add(&cx.harness, &t).await?;
                Ok(ToolOutput::json(json!({"trigger_id": t.id, "active": true})))
            },
        ))?;

        cx.tools.register(FnTool::new(
            ToolSpec::new("trigger_list", "List active triggers.", json!({"type": "object", "properties": {}})).tag("triggers"),
            |_args, cx| async move { Ok(ToolOutput::json(serde_json::to_value(Triggers::list(&cx.harness).await?)?)) },
        ))?;

        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "trigger_delete",
                "Remove a trigger by id.",
                json!({"type": "object", "properties": {"trigger_id": {"type": "string"}}, "required": ["trigger_id"]}),
            )
            .tag("triggers"),
            |args, cx| async move {
                let id: String = arg(&args, "trigger_id")?;
                Ok(if Triggers::remove(&cx.harness, &id).await? { ToolOutput::text("deleted") } else { ToolOutput::error("no such trigger") })
            },
        ))?;
        Ok(())
    }

    async fn start(&self, h: &Harness) -> anyhow::Result<()> {
        let me = self.clone();
        let h2 = h.clone();
        let mut rx = h.subscribe();
        let stop = h.shutdown_token();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = stop.cancelled() => break,
                    r = rx.recv() => match r {
                        Ok(ev) => {
                            let (me, h) = (me.clone(), h2.clone());
                            tokio::spawn(async move {
                                if let Err(e) = me.evaluate(&h, &ev).await {
                                    tracing::warn!("trigger evaluation failed: {e:#}");
                                }
                            });
                        }
                        Err(RecvError::Lagged(n)) => tracing::warn!("triggers lagged by {n} events"),
                        Err(RecvError::Closed) => break,
                    }
                }
            }
        });
        Ok(())
    }
}
