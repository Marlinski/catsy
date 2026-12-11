//! Durable timers and reminders. Timers live in the store, survive restarts, and
//! fire `TimerFired` events into the companion's context.
//!
//! On Android the host should also arm an AlarmManager wakeup for `next_due()` so
//! the process is revived in time; this plugin handles the in-process part.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::Notify;

use crate::event::{EventKind, MAIN_AGENT};
use crate::harness::Harness;
use crate::plugin::{Plugin, SetupCx, slots};
use crate::tool::{FnTool, ToolOutput, ToolSpec, arg, opt_arg};

const NS: &str = "timers";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Timer {
    pub id: String,
    pub label: String,
    /// What the companion should do / say when it fires.
    pub prompt: Option<String>,
    pub due: DateTime<Utc>,
    /// Repeat interval in seconds.
    pub every_secs: Option<u64>,
    /// Wake the companion (true) or only emit the event for triggers/UI.
    pub wake: bool,
}

#[derive(Clone, Default)]
pub struct Scheduler {
    changed: Arc<Notify>,
}

impl Scheduler {
    pub async fn add(&self, h: &Harness, t: &Timer) -> anyhow::Result<()> {
        h.store().kv_set(NS, &t.id, &serde_json::to_value(t)?).await?;
        h.emit(None, EventKind::StateChanged { key: "timers".into(), value: json!({"added": t}) }).await?;
        self.changed.notify_one();
        Ok(())
    }

    pub async fn cancel(&self, h: &Harness, id: &str) -> anyhow::Result<bool> {
        let removed = h.store().kv_delete(NS, id).await?;
        self.changed.notify_one();
        Ok(removed)
    }

    pub async fn list(h: &Harness) -> anyhow::Result<Vec<Timer>> {
        let mut v: Vec<Timer> =
            h.store().kv_list(NS).await?.into_iter().filter_map(|(_, v)| serde_json::from_value(v).ok()).collect();
        v.sort_by_key(|t| t.due);
        Ok(v)
    }

    pub async fn next_due(h: &Harness) -> anyhow::Result<Option<DateTime<Utc>>> {
        Ok(Self::list(h).await?.first().map(|t| t.due))
    }

    /// Fire everything due at `now`. Public so hosts can call it on an OS alarm.
    pub async fn tick(&self, h: &Harness, now: DateTime<Utc>) -> anyhow::Result<usize> {
        let mut fired = 0;
        for mut t in Self::list(h).await? {
            if t.due > now {
                break;
            }
            fired += 1;
            let agent = if t.wake { Some(MAIN_AGENT) } else { None };
            h.emit(agent, EventKind::TimerFired { timer_id: t.id.clone(), label: t.label.clone(), prompt: t.prompt.clone() })
                .await?;
            if t.wake {
                h.agents().wake(MAIN_AGENT);
            }
            match t.every_secs {
                Some(every) if every > 0 => {
                    while t.due <= now {
                        t.due += chrono::Duration::seconds(every as i64);
                    }
                    h.store().kv_set(NS, &t.id, &serde_json::to_value(&t)?).await?;
                }
                _ => {
                    h.store().kv_delete(NS, &t.id).await?;
                }
            }
        }
        Ok(fired)
    }
}

#[async_trait]
impl Plugin for Scheduler {
    fn name(&self) -> &'static str {
        "scheduler"
    }
    fn requires(&self) -> &[&'static str] {
        &[slots::STORE]
    }

    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        cx.services.provide("scheduler", self.clone())?;

        let me = self.clone();
        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "timer_set",
                "Set a timer or reminder. Give either in_secs (relative) or at (RFC3339 / ISO date-time, local time if no offset). \
                 Optional every_secs repeats it. When it fires you receive the prompt as a message.",
                json!({"type": "object", "properties": {
                    "label": {"type": "string", "description": "Short name, e.g. 'pasta'"},
                    "in_secs": {"type": "integer"},
                    "at": {"type": "string"},
                    "every_secs": {"type": "integer"},
                    "prompt": {"type": "string", "description": "What to do or tell the user when it fires."}
                }, "required": ["label"]}),
            )
            .tag("time"),
            move |args, cx| {
                let me = me.clone();
                async move {
                    let label: String = arg(&args, "label")?;
                    let due = match (opt_arg::<i64>(&args, "in_secs")?, opt_arg::<String>(&args, "at")?) {
                        (Some(s), _) => Utc::now() + chrono::Duration::seconds(s.max(1)),
                        (None, Some(at)) => parse_when(&at)?,
                        (None, None) => anyhow::bail!("give in_secs or at"),
                    };
                    let t = Timer {
                        id: format!("t-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]),
                        label,
                        prompt: opt_arg(&args, "prompt")?,
                        due,
                        every_secs: opt_arg(&args, "every_secs")?,
                        wake: true,
                    };
                    me.add(&cx.harness, &t).await?;
                    Ok(ToolOutput::json(json!({"timer_id": t.id, "due_local": due.with_timezone(&chrono::Local).to_rfc3339()})))
                }
            },
        ))?;

        cx.tools.register(FnTool::new(
            ToolSpec::new("timer_list", "List pending timers and reminders.", json!({"type": "object", "properties": {}})).tag("time"),
            |_args, cx| async move {
                let list = Scheduler::list(&cx.harness).await?;
                Ok(ToolOutput::json(serde_json::to_value(list)?))
            },
        ))?;

        let me = self.clone();
        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "timer_cancel",
                "Cancel a timer by id.",
                json!({"type": "object", "properties": {"timer_id": {"type": "string"}}, "required": ["timer_id"]}),
            )
            .tag("time"),
            move |args, cx| {
                let me = me.clone();
                async move {
                    let id: String = arg(&args, "timer_id")?;
                    let ok = me.cancel(&cx.harness, &id).await?;
                    Ok(if ok { ToolOutput::text("cancelled") } else { ToolOutput::error("no such timer") })
                }
            },
        ))?;
        Ok(())
    }

    async fn start(&self, h: &Harness) -> anyhow::Result<()> {
        let me = self.clone();
        let h = h.clone();
        let stop = h.shutdown_token();
        tokio::spawn(async move {
            loop {
                if let Err(e) = me.tick(&h, Utc::now()).await {
                    tracing::warn!("scheduler tick failed: {e:#}");
                }
                let wait = match Scheduler::next_due(&h).await {
                    Ok(Some(due)) => (due - Utc::now()).to_std().unwrap_or(Duration::ZERO).min(Duration::from_secs(60)),
                    _ => Duration::from_secs(60),
                };
                tokio::select! {
                    _ = stop.cancelled() => break,
                    _ = me.changed.notified() => {}
                    _ = tokio::time::sleep(wait) => {}
                }
            }
        });
        Ok(())
    }
}

fn parse_when(s: &str) -> anyhow::Result<DateTime<Utc>> {
    if let Ok(d) = DateTime::parse_from_rfc3339(s) {
        return Ok(d.with_timezone(&Utc));
    }
    for fmt in ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"] {
        if let Ok(n) = chrono::NaiveDateTime::parse_from_str(s, fmt) {
            if let Some(l) = n.and_local_timezone(chrono::Local).earliest() {
                return Ok(l.with_timezone(&Utc));
            }
        }
    }
    anyhow::bail!("could not understand the date '{s}'; use e.g. 2026-12-24T18:30")
}
