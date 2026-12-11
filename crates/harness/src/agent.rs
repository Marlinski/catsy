//! Agents are event-driven loops. The main agent (the companion) lives forever
//! and wakes on input; background agents are spawned with a task, run until they
//! report, and can be steered or cancelled at any time.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

use crate::event::{AgentId, EventKind, MAIN_AGENT, TurnEnd};
use crate::harness::Harness;
use crate::hooks::{HookCx, ToolDecision};
use crate::llm::{ModelRequest, ToolCall};
use crate::projection::needs_response;
use crate::tool::{ToolCtx, ToolOutput};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentStatus {
    Idle,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl AgentStatus {
    pub fn is_terminal(self) -> bool {
        matches!(self, AgentStatus::Done | AgentStatus::Failed | AgentStatus::Cancelled)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentInfo {
    pub id: AgentId,
    pub parent: Option<AgentId>,
    pub label: String,
    pub task: Option<String>,
    pub depth: u32,
    pub status: AgentStatus,
    /// Final report / error / cancel reason.
    pub result: Option<String>,
    /// Allowed tools: names or `tag:<tag>`. None = all.
    pub tools: Option<Vec<String>>,
    pub model: String,
    pub created: DateTime<Utc>,
    pub updated: DateTime<Utc>,
}

impl AgentInfo {
    pub fn is_main(&self) -> bool {
        self.id == MAIN_AGENT
    }
}

pub(crate) struct AgentRuntime {
    info: watch::Sender<AgentInfo>,
    inbox: mpsc::UnboundedSender<()>,
    cancel: CancellationToken,
    turn: Mutex<Option<CancellationToken>>,
    cancel_reason: Mutex<Option<String>>,
    waiters: AtomicUsize,
}

impl AgentRuntime {
    fn info(&self) -> AgentInfo {
        self.info.borrow().clone()
    }
    fn update(&self, f: impl FnOnce(&mut AgentInfo)) {
        self.info.send_modify(|i| {
            f(i);
            i.updated = Utc::now();
        });
    }
}

#[derive(Default)]
pub struct AgentManager {
    agents: Mutex<HashMap<AgentId, Arc<AgentRuntime>>>,
}

#[derive(Debug, Clone, Default)]
pub struct SpawnOptions {
    pub label: String,
    pub task: String,
    pub tools: Option<Vec<String>>,
    pub model: Option<String>,
}

impl AgentManager {
    fn get(&self, id: &str) -> Option<Arc<AgentRuntime>> {
        self.agents.lock().unwrap().get(id).cloned()
    }

    fn insert(&self, info: AgentInfo) -> (Arc<AgentRuntime>, mpsc::UnboundedReceiver<()>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let rt = Arc::new(AgentRuntime {
            info: watch::Sender::new(info.clone()),
            inbox: tx,
            cancel: CancellationToken::new(),
            turn: Mutex::new(None),
            cancel_reason: Mutex::new(None),
            waiters: AtomicUsize::new(0),
        });
        self.agents.lock().unwrap().insert(info.id.clone(), rt.clone());
        (rt, rx)
    }

    pub(crate) async fn start_main(&self, h: &Harness) -> anyhow::Result<()> {
        let now = Utc::now();
        let info = AgentInfo {
            id: MAIN_AGENT.into(),
            parent: None,
            label: "companion".into(),
            task: None,
            depth: 0,
            status: AgentStatus::Idle,
            result: None,
            tools: None,
            model: String::new(),
            created: now,
            updated: now,
        };
        let (rt, rx) = self.insert(info);
        tokio::spawn(agent_loop(h.clone(), rt.clone(), rx, false));

        // Recover background agents that were alive when the process died.
        let store = h.store();
        for (id, v) in store.kv_list("agents").await? {
            let Ok(mut a) = serde_json::from_value::<AgentInfo>(v) else { continue };
            if !a.status.is_terminal() {
                a.status = AgentStatus::Cancelled;
                a.result = Some("interrupted: the app was restarted".into());
                store.kv_set("agents", &id, &serde_json::to_value(&a)?).await?;
                let parent = a.parent.clone().unwrap_or_else(|| MAIN_AGENT.into());
                h.emit(
                    Some(&parent),
                    EventKind::AgentCancelled { agent_id: id, label: a.label, reason: "interrupted: the app was restarted".into() },
                )
                .await?;
            }
        }

        // Pending user input from before a crash? Answer it.
        let last = store.agent_events(MAIN_AGENT, 1).await?;
        if matches!(last.last().map(|e| &e.kind), Some(EventKind::UserMessage { .. })) {
            let _ = rt.inbox.send(());
        }
        Ok(())
    }

    /// Spawn a background agent working on `task`. Returns immediately.
    pub async fn spawn(&self, h: &Harness, parent: &str, opts: SpawnOptions) -> anyhow::Result<AgentId> {
        let parent_info = self.info(parent).ok_or_else(|| anyhow::anyhow!("unknown parent agent {parent}"))?;
        let depth = parent_info.depth + 1;
        if depth > h.config().max_agent_depth {
            anyhow::bail!("maximum agent depth ({}) reached", h.config().max_agent_depth);
        }
        let running = self.list().iter().filter(|a| !a.is_main() && !a.status.is_terminal()).count();
        if running >= h.config().max_running_agents {
            anyhow::bail!("too many background agents running ({running}); wait for one to finish or cancel one");
        }
        let id = format!("ag-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let now = Utc::now();
        let label = if opts.label.is_empty() { opts.task.chars().take(40).collect() } else { opts.label };
        let info = AgentInfo {
            id: id.clone(),
            parent: Some(parent.into()),
            label: label.clone(),
            task: Some(opts.task.clone()),
            depth,
            status: AgentStatus::Idle,
            result: None,
            tools: opts.tools,
            model: opts.model.unwrap_or_else(|| h.config().subagent_model.clone()),
            created: now,
            updated: now,
        };
        h.store().kv_set("agents", &id, &serde_json::to_value(&info)?).await?;
        let (rt, rx) = self.insert(info);
        h.emit(None, EventKind::AgentSpawned { agent_id: id.clone(), parent: parent.into(), label, task: opts.task.clone() }).await?;
        h.emit(Some(&id), EventKind::UserMessage { text: opts.task }).await?;
        tokio::spawn(agent_loop(h.clone(), rt.clone(), rx, true));
        let _ = rt.inbox.send(());
        Ok(id)
    }

    /// Wake an agent so it processes new events in its context.
    pub fn wake(&self, id: &str) -> bool {
        self.get(id).map(|rt| rt.inbox.send(()).is_ok()).unwrap_or(false)
    }

    /// Give a running agent a new instruction; it sees it on its next step.
    pub async fn steer(&self, h: &Harness, id: &str, text: &str) -> anyhow::Result<()> {
        let rt = self.get(id).ok_or_else(|| anyhow::anyhow!("unknown agent {id}"))?;
        if rt.info().status.is_terminal() {
            anyhow::bail!("agent {id} has already stopped");
        }
        h.emit(Some(id), EventKind::AgentSteered { agent_id: id.into(), text: text.into() }).await?;
        let _ = rt.inbox.send(());
        Ok(())
    }

    /// Stop the current turn of an agent (e.g. the user starts talking).
    pub fn interrupt(&self, id: &str) -> bool {
        let Some(rt) = self.get(id) else { return false };
        let token = rt.turn.lock().unwrap().clone();
        match token {
            Some(t) => {
                t.cancel();
                true
            }
            None => false,
        }
    }

    /// Kill a background agent.
    pub fn cancel(&self, id: &str, reason: &str) -> anyhow::Result<()> {
        if id == MAIN_AGENT {
            anyhow::bail!("the main agent cannot be cancelled, only interrupted");
        }
        let rt = self.get(id).ok_or_else(|| anyhow::anyhow!("unknown agent {id}"))?;
        if rt.info().status.is_terminal() {
            anyhow::bail!("agent {id} has already stopped");
        }
        *rt.cancel_reason.lock().unwrap() = Some(reason.to_string());
        rt.cancel.cancel();
        Ok(())
    }

    pub fn info(&self, id: &str) -> Option<AgentInfo> {
        self.get(id).map(|rt| rt.info())
    }

    pub fn list(&self) -> Vec<AgentInfo> {
        let mut v: Vec<_> = self.agents.lock().unwrap().values().map(|rt| rt.info()).collect();
        v.sort_by_key(|a| a.created);
        v
    }

    /// Wait for an agent to reach a terminal state. While someone waits, its
    /// result is delivered to the waiter instead of waking the parent.
    pub async fn wait(&self, id: &str, timeout: Duration) -> anyhow::Result<AgentInfo> {
        let rt = self.get(id).ok_or_else(|| anyhow::anyhow!("unknown agent {id}"))?;
        rt.waiters.fetch_add(1, Ordering::SeqCst);
        let mut rx = rt.info.subscribe();
        let res = tokio::time::timeout(timeout, rx.wait_for(|i| i.status.is_terminal())).await;
        rt.waiters.fetch_sub(1, Ordering::SeqCst);
        Ok(match res {
            Ok(Ok(info)) => info.clone(),
            _ => rt.info(),
        })
    }

    pub(crate) fn shutdown(&self) {
        for rt in self.agents.lock().unwrap().values() {
            rt.cancel.cancel();
        }
    }
}

async fn agent_loop(h: Harness, rt: Arc<AgentRuntime>, mut inbox: mpsc::UnboundedReceiver<()>, oneshot: bool) {
    let id = rt.info().id;
    loop {
        tokio::select! {
            biased;
            _ = rt.cancel.cancelled() => break,
            m = inbox.recv() => if m.is_none() { break },
        }
        while inbox.try_recv().is_ok() {}

        let result = run_turn(&h, &rt).await;
        if oneshot {
            match result {
                Ok(Some((TurnEnd::Cancelled, _))) | Ok(None) if rt.cancel.is_cancelled() => break,
                Ok(Some((_, text))) => {
                    let report = if text.trim().is_empty() { "(finished without a report)".to_string() } else { text };
                    finish(&h, &rt, AgentStatus::Done, report).await;
                }
                Ok(None) => finish(&h, &rt, AgentStatus::Done, "(nothing to do)".into()).await,
                Err(e) => finish(&h, &rt, AgentStatus::Failed, format!("{e:#}")).await,
            }
            return;
        } else if let Err(e) = result {
            tracing::error!(agent = %id, "turn failed: {e:#}");
        }
    }
    if oneshot && !rt.info().status.is_terminal() {
        let reason = rt.cancel_reason.lock().unwrap().clone().unwrap_or_else(|| "cancelled".into());
        finish(&h, &rt, AgentStatus::Cancelled, reason).await;
    }
}

async fn finish(h: &Harness, rt: &AgentRuntime, status: AgentStatus, result: String) {
    rt.update(|i| {
        i.status = status;
        i.result = Some(result.clone());
    });
    let info = rt.info();
    if let Ok(v) = serde_json::to_value(&info) {
        let _ = h.store().kv_set("agents", &info.id, &v).await;
    }
    let parent = info.parent.clone().unwrap_or_else(|| MAIN_AGENT.into());
    let kind = match status {
        AgentStatus::Done => EventKind::AgentFinished { agent_id: info.id.clone(), label: info.label.clone(), result },
        AgentStatus::Failed => EventKind::AgentFailed { agent_id: info.id.clone(), label: info.label.clone(), error: result },
        _ => EventKind::AgentCancelled { agent_id: info.id.clone(), label: info.label.clone(), reason: result },
    };
    // If a tool is waiting on this agent, it delivers the result; otherwise the
    // result lands in the parent's context and wakes it up.
    let awaited = rt.waiters.load(Ordering::SeqCst) > 0;
    let target = if awaited { None } else { Some(parent.as_str()) };
    let _ = h.emit(target, kind).await;
    if !awaited {
        h.agents().wake(&parent);
    }
}

/// One turn: model call → tools → model call ... until the model stops calling tools.
/// Returns None if there was nothing to answer.
async fn run_turn(h: &Harness, rt: &AgentRuntime) -> anyhow::Result<Option<(TurnEnd, String)>> {
    let turn = rt.cancel.child_token();
    *rt.turn.lock().unwrap() = Some(turn.clone());
    let res = run_turn_inner(h, rt, &turn).await;
    *rt.turn.lock().unwrap() = None;
    let info = rt.info();
    if !info.status.is_terminal() {
        rt.update(|i| i.status = AgentStatus::Idle);
    }
    match &res {
        Ok(Some((end, _))) => {
            h.emit(Some(&info.id), EventKind::TurnEnded { reason: end.clone() }).await?;
        }
        Err(e) => {
            h.emit(Some(&info.id), EventKind::TurnEnded { reason: TurnEnd::Error(format!("{e:#}")) }).await?;
        }
        Ok(None) => {}
    }
    res
}

async fn run_turn_inner(h: &Harness, rt: &AgentRuntime, turn: &CancellationToken) -> anyhow::Result<Option<(TurnEnd, String)>> {
    let mut last_text = String::new();
    for step in 0..h.config().max_steps {
        if turn.is_cancelled() {
            return Ok(Some((TurnEnd::Cancelled, last_text)));
        }
        let info = rt.info();
        let projector = h.projector();
        let events = h.store().agent_events(&info.id, projector.window()).await?;
        let messages = projector.project(h, &info, &events).await?;
        if step == 0 {
            if !needs_response(&messages) {
                return Ok(None);
            }
            rt.update(|i| i.status = AgentStatus::Running);
            h.emit(Some(&info.id), EventKind::TurnStarted).await?;
        }

        let tools = h.tools_for(&info);
        let (system, system_tail, context) = h.system_prompt_parts(&info).await;
        let mut req = ModelRequest {
            model: info.model.clone(),
            system,
            system_tail,
            context,
            messages,
            tools: tools.iter().map(|t| t.spec().def()).collect(),
            temperature: h.config().temperature,
            max_tokens: None,
        };
        let cx = HookCx { harness: h, agent: &info };
        for hook in h.hooks() {
            hook.before_model(&cx, &mut req).await?;
        }

        // ---- the model call ------------------------------------------------
        let (dtx, mut drx) = mpsc::unbounded_channel::<String>();
        let llm = h.llm();
        let call = llm.complete(req, dtx);
        tokio::pin!(call);
        let mut streamed = String::new();
        let outcome = loop {
            tokio::select! {
                r = &mut call => break Some(r),
                Some(d) = drx.recv() => {
                    streamed.push_str(&d);
                    h.emit(Some(&info.id), EventKind::AssistantDelta { text: d }).await?;
                }
                _ = turn.cancelled() => break None,
            }
        };
        while let Ok(d) = drx.try_recv() {
            h.emit(Some(&info.id), EventKind::AssistantDelta { text: d }).await?;
        }
        let Some(result) = outcome else {
            // Interrupted mid-generation: keep what was already said.
            if !streamed.trim().is_empty() {
                h.emit(Some(&info.id), EventKind::AssistantMessage { text: format!("{streamed} …"), tool_calls: vec![] }).await?;
            }
            return Ok(Some((TurnEnd::Cancelled, streamed)));
        };
        let assistant = result?;
        h.emit(
            Some(&info.id),
            EventKind::AssistantMessage { text: assistant.text.clone(), tool_calls: assistant.tool_calls.clone() },
        )
        .await?;
        if !assistant.text.trim().is_empty() {
            last_text = assistant.text.clone();
        }
        if assistant.tool_calls.is_empty() {
            return Ok(Some((TurnEnd::Completed, last_text)));
        }

        // A round that only calls ambient tools (expressions) next to a reply
        // is finished: another model call would only narrate the gesture.
        let tools = h.tools_for(&info);
        let ambient_only = !assistant.text.trim().is_empty()
            && assistant.tool_calls.iter().all(|c| tools.iter().any(|t| t.spec().name == c.name && t.spec().tags.iter().any(|g| g == crate::tool::AMBIENT)));

        // ---- tools, in parallel ---------------------------------------------
        let runs = assistant.tool_calls.into_iter().map(|c| exec_tool(h, &info, c, turn));
        futures::future::join_all(runs).await;
        if turn.is_cancelled() {
            return Ok(Some((TurnEnd::Cancelled, last_text)));
        }
        if ambient_only {
            return Ok(Some((TurnEnd::Completed, last_text)));
        }
    }
    h.emit(Some(&rt.info().id), EventKind::Notice { text: "Step limit reached for this turn; stopped.".into() }).await?;
    Ok(Some((TurnEnd::StepLimit, last_text)))
}

async fn exec_tool(h: &Harness, info: &AgentInfo, mut call: ToolCall, turn: &CancellationToken) {
    let agent = info.id.as_str();
    let _ = h
        .emit(Some(agent), EventKind::ToolStarted { call_id: call.id.clone(), name: call.name.clone(), args: call.arguments.clone() })
        .await;

    let out = match h.tools_for(info).into_iter().find(|t| t.spec().name == call.name) {
        None => ToolOutput::error(format!("unknown tool '{}'", call.name)),
        Some(tool) => {
            let spec = tool.spec();
            let cx = HookCx { harness: h, agent: info };
            let mut decision = ToolDecision::Allow;
            for hook in h.hooks() {
                match hook.before_tool(&cx, &spec, &mut call).await {
                    Ok(ToolDecision::Allow) => {}
                    Ok(d @ ToolDecision::Deny(_)) => {
                        decision = d;
                        break;
                    }
                    Ok(d @ ToolDecision::Ask { .. }) => {
                        if decision == ToolDecision::Allow {
                            decision = d;
                        }
                    }
                    Err(e) => {
                        decision = ToolDecision::Deny(format!("policy '{}' failed: {e:#}", hook.name()));
                        break;
                    }
                }
            }
            let allowed = match decision {
                ToolDecision::Allow => Ok(()),
                ToolDecision::Deny(reason) => Err(reason),
                ToolDecision::Ask { title, detail } => {
                    match h.approvals().request(h, agent, &title, &detail, Some(&call.name), turn).await {
                        Ok(true) => Ok(()),
                        Ok(false) => Err("the user declined this action".to_string()),
                        Err(e) => Err(format!("approval failed: {e:#}")),
                    }
                }
            };
            match allowed {
                Err(reason) => {
                    let _ = h
                        .emit(Some(agent), EventKind::ToolBlocked { call_id: call.id.clone(), name: call.name.clone(), reason: reason.clone() })
                        .await;
                    ToolOutput::error(format!("blocked: {reason}"))
                }
                Ok(()) => {
                    let tcx = ToolCtx { harness: h.clone(), agent: agent.into(), call_id: call.id.clone(), cancel: turn.clone() };
                    let mut out = tokio::select! {
                        r = tool.call(call.arguments.clone(), tcx) => r.unwrap_or_else(|e| ToolOutput::error(format!("{e:#}"))),
                        _ = turn.cancelled() => ToolOutput::error("cancelled"),
                    };
                    for hook in h.hooks() {
                        if let Err(e) = hook.after_tool(&cx, &call, &mut out).await {
                            tracing::warn!("after_tool hook {} failed: {e:#}", hook.name());
                        }
                    }
                    out
                }
            }
        }
    };

    let _ = h
        .emit(
            Some(agent),
            EventKind::ToolFinished {
                call_id: call.id,
                name: call.name,
                content: out.content,
                data: out.data,
                is_error: out.is_error,
                images: out.images,
            },
        )
        .await;
}
