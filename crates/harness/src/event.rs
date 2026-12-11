//! Events are the backbone of the harness: every input, model output, tool call,
//! agent lifecycle change and phone signal is an [`Event`]. Persistent events are
//! appended to the store (the session log) and every event is broadcast on the bus.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::llm::ToolCall;

pub type AgentId = String;

/// The one continuous session belongs to this agent: the companion itself.
pub const MAIN_AGENT: &str = "main";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    /// Position in the persistent log (0 for transient events).
    pub seq: u64,
    pub id: String,
    pub ts: DateTime<Utc>,
    /// The agent whose context this event belongs to (None = global).
    pub agent: Option<AgentId>,
    pub kind: EventKind,
}

impl Event {
    pub fn new(agent: Option<&str>, kind: EventKind) -> Self {
        Self {
            seq: 0,
            id: uuid::Uuid::new_v4().to_string(),
            ts: Utc::now(),
            agent: agent.map(str::to_owned),
            kind,
        }
    }

    pub fn is_for(&self, agent: &str) -> bool {
        self.agent.as_deref() == Some(agent)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventKind {
    // ---- conversation -------------------------------------------------------
    /// Something the user said or typed (voice transcripts land here too).
    UserMessage { text: String },
    /// Streaming text from the model (transient).
    AssistantDelta { text: String },
    /// A complete model message, possibly requesting tool calls.
    AssistantMessage {
        text: String,
        #[serde(default)]
        tool_calls: Vec<ToolCall>,
    },
    /// A note injected into an agent's context (triggers, system).
    Notice { text: String },

    // ---- turns ---------------------------------------------------------------
    TurnStarted,
    TurnEnded { reason: TurnEnd },

    // ---- tools ---------------------------------------------------------------
    ToolStarted { call_id: String, name: String, args: Value },
    /// Transient progress report from a long-running tool.
    ToolProgress { call_id: String, message: String },
    ToolFinished {
        call_id: String,
        name: String,
        content: String,
        #[serde(default)]
        data: Option<Value>,
        is_error: bool,
        /// Images returned by the tool (data URLs or file paths), e.g. screenshots.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<String>,
    },
    /// A hook or policy refused the call (the model still gets a ToolFinished error).
    ToolBlocked { call_id: String, name: String, reason: String },

    // ---- approvals -----------------------------------------------------------
    ApprovalRequested {
        request_id: String,
        title: String,
        detail: String,
        #[serde(default)]
        tool: Option<String>,
    },
    ApprovalResolved { request_id: String, approved: bool },

    // ---- agents --------------------------------------------------------------
    AgentSpawned { agent_id: AgentId, parent: AgentId, label: String, task: String },
    /// Mid-flight instruction from a parent (or the user) to a running agent.
    AgentSteered { agent_id: AgentId, text: String },
    AgentFinished { agent_id: AgentId, label: String, result: String },
    AgentFailed { agent_id: AgentId, label: String, error: String },
    AgentCancelled { agent_id: AgentId, label: String, reason: String },

    // ---- world ---------------------------------------------------------------
    TimerFired {
        timer_id: String,
        label: String,
        #[serde(default)]
        prompt: Option<String>,
    },
    /// Signals from the host (phone): notification posted, battery low, app opened...
    External { name: String, data: Value },
    /// Durable state change other parts of the system may care about (UI, widget).
    StateChanged { key: String, value: Value },
    /// Embodiment cue for the UI: the character should show this emotion (transient).
    Expression { emotion: String, intensity: f32 },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TurnEnd {
    Completed,
    Cancelled,
    StepLimit,
    Error(String),
}

impl EventKind {
    pub fn type_name(&self) -> &'static str {
        match self {
            EventKind::UserMessage { .. } => "user_message",
            EventKind::AssistantDelta { .. } => "assistant_delta",
            EventKind::AssistantMessage { .. } => "assistant_message",
            EventKind::Notice { .. } => "notice",
            EventKind::TurnStarted => "turn_started",
            EventKind::TurnEnded { .. } => "turn_ended",
            EventKind::ToolStarted { .. } => "tool_started",
            EventKind::ToolProgress { .. } => "tool_progress",
            EventKind::ToolFinished { .. } => "tool_finished",
            EventKind::ToolBlocked { .. } => "tool_blocked",
            EventKind::ApprovalRequested { .. } => "approval_requested",
            EventKind::ApprovalResolved { .. } => "approval_resolved",
            EventKind::AgentSpawned { .. } => "agent_spawned",
            EventKind::AgentSteered { .. } => "agent_steered",
            EventKind::AgentFinished { .. } => "agent_finished",
            EventKind::AgentFailed { .. } => "agent_failed",
            EventKind::AgentCancelled { .. } => "agent_cancelled",
            EventKind::TimerFired { .. } => "timer_fired",
            EventKind::External { .. } => "external",
            EventKind::StateChanged { .. } => "state_changed",
            EventKind::Expression { .. } => "expression",
        }
    }

    /// Transient events are broadcast but never written to the log.
    pub fn is_persistent(&self) -> bool {
        !matches!(
            self,
            EventKind::AssistantDelta { .. }
                | EventKind::ToolProgress { .. }
                | EventKind::Expression { .. }
        )
    }
}
