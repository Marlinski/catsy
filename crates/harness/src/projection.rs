//! Projection turns the event log into model messages. The session is single and
//! endless, so this is where windowing (and later summarisation) happens. It is a
//! slot: swap it for a smarter projector without touching the loop.

use std::collections::HashSet;

use async_trait::async_trait;

use crate::agent::AgentInfo;
use crate::event::{Event, EventKind};
use crate::harness::Harness;
use crate::llm::{Message, Role};

#[async_trait]
pub trait Projector: Send + Sync {
    /// How many recent events to load for the projection.
    fn window(&self) -> usize {
        600
    }
    async fn project(&self, h: &Harness, agent: &AgentInfo, events: &[Event]) -> anyhow::Result<Vec<Message>>;
}

pub struct DefaultProjector {
    pub max_chars: usize,
}

#[async_trait]
impl Projector for DefaultProjector {
    async fn project(&self, _h: &Harness, agent: &AgentInfo, events: &[Event]) -> anyhow::Result<Vec<Message>> {
        Ok(project_events(&agent.id, events, self.max_chars))
    }
}

pub fn event_to_message(agent: &str, ev: &Event) -> Option<(Message, Vec<String>)> {
    let m = match &ev.kind {
        EventKind::UserMessage { text } => Message::user(text.clone()),
        EventKind::AssistantMessage { text, tool_calls } => {
            if text.is_empty() && tool_calls.is_empty() {
                return None;
            }
            Message::assistant(text.clone(), tool_calls.clone())
        }
        EventKind::ToolFinished { call_id, content, is_error, images, .. } => {
            let c = if *is_error { format!("ERROR: {content}") } else { content.clone() };
            return Some((Message::tool(call_id.clone(), c), images.clone()));
        }
        EventKind::Notice { text } => Message::user(format!("[Notice] {text}")),
        EventKind::AgentSteered { agent_id, text } if agent_id == agent => {
            Message::user(format!("[New instruction while you work] {text}"))
        }
        EventKind::AgentFinished { agent_id, label, result } => {
            Message::user(format!("[Background agent '{label}' ({agent_id}) finished]\n{result}"))
        }
        EventKind::AgentFailed { agent_id, label, error } => {
            Message::user(format!("[Background agent '{label}' ({agent_id}) failed] {error}"))
        }
        EventKind::AgentCancelled { agent_id, label, reason } => {
            Message::user(format!("[Background agent '{label}' ({agent_id}) was cancelled] {reason}"))
        }
        EventKind::TimerFired { label, prompt, .. } => match prompt {
            Some(p) => Message::user(format!("[Timer '{label}' fired] {p}")),
            None => Message::user(format!("[Timer '{label}' fired]")),
        },
        EventKind::External { name, data } => Message::user(format!("[Phone event: {name}] {data}")),
        _ => return None,
    };
    Some((m, vec![]))
}

pub fn project_events(agent: &str, events: &[Event], max_chars: usize) -> Vec<Message> {
    // 1. map
    let mut msgs: Vec<(Message, Vec<String>)> = events.iter().filter_map(|e| event_to_message(agent, e)).collect();

    // 2. repair tool-call pairing (interrupted turns, orphans)
    let mut fixed: Vec<(Message, Vec<String>)> = Vec::with_capacity(msgs.len());
    let mut i = 0;
    while i < msgs.len() {
        let (m, imgs) = msgs[i].clone();
        if m.role == Role::Tool {
            i += 1; // orphan tool result (its assistant message was not kept)
            continue;
        }
        let calls = m.tool_calls.clone();
        fixed.push((m, imgs));
        i += 1;
        if !calls.is_empty() {
            let wanted: HashSet<&str> = calls.iter().map(|c| c.id.as_str()).collect();
            let mut seen = HashSet::new();
            while i < msgs.len() && msgs[i].0.role == Role::Tool {
                let id = msgs[i].0.tool_call_id.clone().unwrap_or_default();
                if wanted.contains(id.as_str()) && seen.insert(id) {
                    fixed.push(msgs[i].clone());
                }
                i += 1;
            }
            for c in &calls {
                if !seen.contains(&c.id) {
                    fixed.push((Message::tool(c.id.clone(), "ERROR: no result (interrupted)"), vec![]));
                }
            }
        }
    }
    msgs = fixed;

    // 3. merge consecutive user messages (small local models need strict alternation)
    let mut merged: Vec<(Message, Vec<String>)> = Vec::with_capacity(msgs.len());
    for (m, imgs) in msgs {
        if let Some((last, _)) = merged.last_mut() {
            if last.role == Role::User && m.role == Role::User {
                last.content.push_str("\n\n");
                last.content.push_str(&m.content);
                last.images.extend(m.images);
                continue;
            }
        }
        merged.push((m, imgs));
    }

    // 4. window by character budget, starting on a user message.
    // The cut only moves in steps of half the budget, so the kept history
    // stays the same from one turn to the next (a local model then reuses its
    // cache instead of recomputing all of it every time one message drops).
    let size = |m: &Message| m.content.len() + m.tool_calls.iter().map(|c| c.arguments.to_string().len() + c.name.len()).sum::<usize>();
    let sizes: Vec<usize> = merged.iter().map(|(m, _)| size(m)).collect();
    let total: usize = sizes.iter().sum();
    let mut start = 0;
    if total > max_chars {
        let step = (max_chars / 2).max(1);
        let mut found = None;
        let (mut idx, mut before) = (0, 0); // `before`: chars before message idx
        for k in 1.. {
            while idx < sizes.len() && before < k * step {
                before += sizes[idx];
                idx += 1;
            }
            if idx >= sizes.len() {
                break;
            }
            if total - before <= max_chars {
                found = Some(idx);
                break;
            }
        }
        start = found.unwrap_or_else(|| {
            // one huge recent message: keep what fits, at least the last one
            let (mut t, mut st) = (0, merged.len());
            for (i, s) in sizes.iter().enumerate().rev() {
                if t + s > max_chars && st < merged.len() {
                    break;
                }
                t += s;
                st = i;
            }
            st
        });
    }
    while start < merged.len() && merged[start].0.role != Role::User {
        start += 1;
    }
    let mut window: Vec<(Message, Vec<String>)> = merged.split_off(start);

    // 5. images: only the trailing block of tool results shows its images
    let mut out: Vec<Message> = Vec::with_capacity(window.len() + 1);
    let trailing_tools = window.iter().rev().take_while(|(m, _)| m.role == Role::Tool).count();
    let n = window.len();
    let mut trailing_images = Vec::new();
    for (idx, (m, imgs)) in window.drain(..).enumerate() {
        if idx >= n - trailing_tools {
            trailing_images.extend(imgs);
        }
        out.push(m);
    }
    if !trailing_images.is_empty() {
        let mut m = Message::user("[Images returned by the tools above]");
        m.images = trailing_images;
        out.push(m);
    }
    out
}

/// True when the agent has unanswered input (last message isn't the assistant's).
pub fn needs_response(msgs: &[Message]) -> bool {
    matches!(msgs.last(), Some(m) if m.role != Role::Assistant || !m.tool_calls.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ToolCall;
    use serde_json::json;

    fn ev(agent: &str, kind: EventKind) -> Event {
        Event::new(Some(agent), kind)
    }

    #[test]
    fn history_window_moves_in_steps() {
        let mut events = vec![];
        let mut starts = vec![];
        for i in 0..60 {
            events.push(ev("main", EventKind::UserMessage { text: format!("question {i} {}", "x".repeat(80)) }));
            events.push(ev("main", EventKind::AssistantMessage { text: format!("answer {i} {}", "y".repeat(80)), tool_calls: vec![] }));
            let w = project_events("main", &events, 2000);
            let total: usize = w.iter().map(|m| m.content.len()).sum();
            assert!(total <= 2000, "{total}");
            assert_eq!(w[0].role, Role::User);
            starts.push(w[0].content.clone());
        }
        let changes = starts.windows(2).filter(|p| p[0] != p[1]).count();
        assert!(changes <= 60 * 2 * 95 / 1000 + 1, "window moved {changes} times");
        assert!(changes >= 2);
    }

    #[test]
    fn repairs_interrupted_tool_calls_and_merges_users() {
        let events = vec![
            ev("main", EventKind::UserMessage { text: "hi".into() }),
            ev("main", EventKind::Notice { text: "battery low".into() }),
            ev(
                "main",
                EventKind::AssistantMessage {
                    text: "".into(),
                    tool_calls: vec![ToolCall { id: "a".into(), name: "x".into(), arguments: json!({}) }],
                },
            ),
            ev("main", EventKind::UserMessage { text: "stop".into() }),
        ];
        let msgs = project_events("main", &events, 10_000);
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].content, "hi\n\n[Notice] battery low");
        assert_eq!(msgs[2].role, Role::Tool);
        assert!(msgs[2].content.contains("interrupted"));
        assert!(needs_response(&msgs));
    }

    #[test]
    fn window_starts_on_user_message() {
        let mut events = vec![];
        for i in 0..50 {
            events.push(ev("main", EventKind::UserMessage { text: format!("message number {i}") }));
            events.push(ev("main", EventKind::AssistantMessage { text: format!("reply {i}"), tool_calls: vec![] }));
        }
        let msgs = project_events("main", &events, 200);
        assert!(msgs.len() < 100);
        assert_eq!(msgs[0].role, Role::User);
        assert_eq!(msgs.last().unwrap().content, "reply 49");
        assert!(!needs_response(&msgs));
    }

    #[test]
    fn trailing_tool_images_are_attached() {
        let events = vec![
            ev("main", EventKind::UserMessage { text: "look".into() }),
            ev(
                "main",
                EventKind::AssistantMessage {
                    text: "".into(),
                    tool_calls: vec![ToolCall { id: "s".into(), name: "screenshot".into(), arguments: json!({}) }],
                },
            ),
            ev(
                "main",
                EventKind::ToolFinished {
                    call_id: "s".into(),
                    name: "screenshot".into(),
                    content: "ok".into(),
                    data: None,
                    is_error: false,
                    images: vec!["data:image/png;base64,AA".into()],
                },
            ),
        ];
        let msgs = project_events("main", &events, 10_000);
        assert_eq!(msgs.last().unwrap().images.len(), 1);
    }
}
