//! OpenAI-compatible chat completions provider. Works with online APIs and with
//! local servers (llama.cpp `llama-server`, Ollama, LM Studio, MLC...).

use std::collections::BTreeMap;

use anyhow::{Context, bail};
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::{AssistantTurn, LlmProvider, Message, ModelRequest, Role, ToolCall, Usage};

#[derive(Debug, Clone)]
pub struct OpenAiCompat {
    pub name: String,
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    client: reqwest::Client,
}

impl OpenAiCompat {
    pub fn new(name: impl Into<String>, base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: None,
            model: model.into(),
            client: reqwest::Client::new(),
        }
    }

    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    pub fn build_body(&self, req: &ModelRequest) -> Value {
        let mut messages = Vec::with_capacity(req.messages.len() + 1);
        let system = [req.system.as_str(), req.system_tail.as_str(), req.context.as_str()].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n");
        if !system.is_empty() {
            messages.push(json!({"role": "system", "content": system}));
        }
        for m in &req.messages {
            messages.push(encode_message(m));
        }
        let model = if req.model.is_empty() { &self.model } else { &req.model };
        let mut body = json!({
            "model": model,
            "messages": messages,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if !req.tools.is_empty() {
            body["tools"] = req
                .tools
                .iter()
                .map(|t| json!({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}))
                .collect();
        }
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(m) = req.max_tokens {
            body["max_tokens"] = json!(m);
        }
        body
    }
}

fn encode_message(m: &Message) -> Value {
    match m.role {
        Role::Tool => json!({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}),
        Role::Assistant => {
            let mut v = json!({"role": "assistant", "content": m.content});
            if !m.tool_calls.is_empty() {
                v["tool_calls"] = m
                    .tool_calls
                    .iter()
                    .map(|c| {
                        json!({"id": c.id, "type": "function",
                               "function": {"name": c.name, "arguments": c.arguments.to_string()}})
                    })
                    .collect();
            }
            v
        }
        Role::User | Role::System => {
            let role = if m.role == Role::User { "user" } else { "system" };
            if m.images.is_empty() {
                json!({"role": role, "content": m.content})
            } else {
                let mut parts = vec![json!({"type": "text", "text": m.content})];
                parts.extend(m.images.iter().map(|url| json!({"type": "image_url", "image_url": {"url": url}})));
                json!({"role": role, "content": parts})
            }
        }
    }
}

#[derive(Default)]
struct PartialCall {
    id: String,
    name: String,
    args: String,
}

/// Accumulates streamed chunks into a full turn.
#[derive(Default)]
pub(crate) struct StreamAccumulator {
    text: String,
    calls: BTreeMap<u64, PartialCall>,
    usage: Usage,
}

impl StreamAccumulator {
    /// Feed one decoded SSE `data:` JSON chunk; returns the text delta if any.
    pub(crate) fn feed(&mut self, chunk: &Value) -> Option<String> {
        if let Some(u) = chunk.get("usage").filter(|u| !u.is_null()) {
            self.usage.input_tokens = u["prompt_tokens"].as_u64().unwrap_or(0);
            self.usage.output_tokens = u["completion_tokens"].as_u64().unwrap_or(0);
        }
        let delta = chunk.get("choices")?.get(0)?.get("delta")?;
        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for (pos, c) in calls.iter().enumerate() {
                let idx = c["index"].as_u64().unwrap_or(pos as u64);
                let p = self.calls.entry(idx).or_default();
                if let Some(id) = c["id"].as_str() {
                    p.id = id.to_string();
                }
                if let Some(n) = c["function"]["name"].as_str() {
                    p.name.push_str(n);
                }
                match &c["function"]["arguments"] {
                    Value::String(s) => p.args.push_str(s),
                    Value::Null => {}
                    other => p.args.push_str(&other.to_string()),
                }
            }
        }
        match delta.get("content").and_then(Value::as_str) {
            Some(t) if !t.is_empty() => {
                self.text.push_str(t);
                Some(t.to_string())
            }
            _ => None,
        }
    }

    pub(crate) fn finish(self) -> AssistantTurn {
        let tool_calls = self
            .calls
            .into_values()
            .filter(|p| !p.name.is_empty())
            .map(|p| ToolCall {
                id: if p.id.is_empty() { format!("call_{}", uuid::Uuid::new_v4().simple()) } else { p.id },
                arguments: parse_args(&p.args),
                name: p.name,
            })
            .collect();
        AssistantTurn { text: self.text, tool_calls, usage: self.usage }
    }
}

fn parse_args(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return json!({});
    }
    serde_json::from_str(raw).unwrap_or_else(|_| json!({ "_unparsed_arguments": raw }))
}

#[async_trait]
impl LlmProvider for OpenAiCompat {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(&self, req: ModelRequest, deltas: mpsc::UnboundedSender<String>) -> anyhow::Result<AssistantTurn> {
        let body = self.build_body(&req);
        let mut http = self.client.post(format!("{}/chat/completions", self.base_url)).json(&body);
        if let Some(k) = &self.api_key {
            http = http.bearer_auth(k);
        }
        let resp = http.send().await.with_context(|| format!("calling {}", self.base_url))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("model server returned {status}: {}", text.chars().take(500).collect::<String>());
        }

        let mut acc = StreamAccumulator::default();
        let mut buf = String::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            buf.push_str(&String::from_utf8_lossy(&chunk?));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                let Some(data) = line.strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    return Ok(acc.finish());
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if let Some(err) = v.get("error") {
                        bail!("model error: {err}");
                    }
                    if let Some(t) = acc.feed(&v) {
                        let _ = deltas.send(t);
                    }
                }
            }
        }
        Ok(acc.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_streamed_tool_calls() {
        let mut acc = StreamAccumulator::default();
        acc.feed(&json!({"choices":[{"delta":{"content":"Let me "}}]}));
        acc.feed(&json!({"choices":[{"delta":{"content":"check."}}]}));
        acc.feed(&json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"timer_set","arguments":"{\"in_se"}}]}}]}));
        acc.feed(&json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"cs\": 60}"}}]}}]}));
        acc.feed(&json!({"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}));
        let t = acc.finish();
        assert_eq!(t.text, "Let me check.");
        assert_eq!(t.tool_calls.len(), 1);
        assert_eq!(t.tool_calls[0].name, "timer_set");
        assert_eq!(t.tool_calls[0].arguments, json!({"in_secs": 60}));
        assert_eq!(t.usage.output_tokens, 5);
    }

    #[test]
    fn encodes_images_as_parts() {
        let mut m = Message::user("what's on screen?");
        m.images.push("data:image/png;base64,AAA".into());
        let v = encode_message(&m);
        assert_eq!(v["content"][1]["type"], "image_url");
    }
}
