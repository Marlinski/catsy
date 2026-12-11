//! Tool calling for raw text-completion engines (on-device Gemma through
//! LiteRT-LM / llama.cpp, anything without a native tool API).
//!
//! The request is rendered into the model's chat template with the tool list
//! and a calling convention; the completion is parsed back into text +
//! tool calls. Text inside `<tool_call>` blocks is never streamed to the user.

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::mpsc;

use super::{AssistantTurn, LlmProvider, Message, ModelRequest, Role, ToolCall};

/// A raw text generator: prompt in, completion out (streamed through `deltas`).
#[async_trait]
pub trait TextGenerator: Send + Sync {
    fn name(&self) -> &str;
    async fn generate(&self, prompt: String, stop: Vec<String>, max_tokens: u32, deltas: mpsc::UnboundedSender<String>) -> anyhow::Result<String>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    /// `<start_of_turn>user … <end_of_turn>` (Gemma 2/3/3n). No system role:
    /// the system prompt goes at the top of the first user turn.
    Gemma,
    /// Gemma 4: `<|turn>system|user|model … <turn|>`, with a real system turn.
    Gemma4,
    /// No text template: the "prompt" is JSON `{system, turns:[{role,text}]}`
    /// and the engine applies the model's own chat template (LiteRT-LM
    /// Conversation). Tool calls still use the `<tool_call>` text convention.
    Conversation,
    /// `<|im_start|>role … <|im_end|>` (Qwen, many others).
    ChatMl,
}

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

pub struct TextToolsLlm<G> {
    pub generator: G,
    pub template: ChatTemplate,
    pub max_tokens: u32,
    memo: Memo,
    memo_file: Option<std::path::PathBuf>,
}

impl<G: TextGenerator> TextToolsLlm<G> {
    pub fn new(generator: G, template: ChatTemplate) -> Self {
        Self { generator, template, max_tokens: 1024, memo: Memo::default(), memo_file: None }
    }

    /// Keep the [`Memo`] in `path` so prompts still match a persisted KV cache
    /// after a restart.
    pub fn with_memo_file(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        let path = path.into();
        if let Some(m) = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice::<MemoData>(&b).ok()) {
            *self.memo.contexts.lock().unwrap() = m.contexts;
            *self.memo.raw.lock().unwrap() = m.raw;
        }
        self.memo_file = Some(path);
        self
    }

    fn save_memo(&self) {
        let Some(path) = &self.memo_file else { return };
        let data = MemoData { contexts: self.memo.contexts.lock().unwrap().clone(), raw: self.memo.raw.lock().unwrap().clone() };
        if let Ok(b) = serde_json::to_vec(&data) {
            let tmp = path.with_extension("tmp");
            if std::fs::write(&tmp, b).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            }
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct MemoData {
    contexts: std::collections::HashMap<String, String>,
    raw: std::collections::HashMap<String, String>,
}

/// Keeps re-rendered history byte-identical to what the model actually saw,
/// so a local engine's KV cache matches the new prompt up to the new turn:
/// - the per-turn context each user turn carried when it was the newest;
/// - the raw text the model generated for each assistant turn (the core
///   re-renders tool calls in its own format).
#[derive(Default)]
pub struct Memo {
    contexts: std::sync::Mutex<std::collections::HashMap<String, String>>,
    raw: std::sync::Mutex<std::collections::HashMap<String, String>>,
}

impl Memo {
    fn bound<V>(m: &mut std::collections::HashMap<String, V>) {
        if m.len() > 4096 {
            m.clear(); // safety net only: `retain` keeps it to what the prompt uses
        }
    }
    /// Drop entries the current prompt no longer uses (old history).
    fn retain(&self, users: &std::collections::HashSet<String>, assistants: &std::collections::HashSet<String>) {
        self.contexts.lock().unwrap().retain(|k, _| users.contains(k));
        self.raw.lock().unwrap().retain(|k, _| assistants.contains(k));
    }
    pub fn context_for(&self, turn: &str) -> Option<String> {
        self.contexts.lock().unwrap().get(turn).cloned()
    }
    pub fn set_context(&self, turn: &str, ctx: &str) {
        let mut m = self.contexts.lock().unwrap();
        Self::bound(&mut m);
        m.insert(turn.to_string(), ctx.to_string());
    }
    pub fn raw_for(&self, rendered: &str) -> Option<String> {
        self.raw.lock().unwrap().get(rendered).cloned()
    }
    pub fn set_raw(&self, rendered: &str, raw: &str) {
        let mut m = self.raw.lock().unwrap();
        Self::bound(&mut m);
        m.insert(rendered.to_string(), raw.to_string());
    }
}

fn tools_section(req: &ModelRequest) -> String {
    if req.tools.is_empty() {
        return String::new();
    }
    let mut s = String::from(
        "\n\n# Tools\nTo use a tool, write exactly one line per call:\n<tool_call>{\"name\": \"tool_name\", \"arguments\": {…}}</tool_call>\n\
         then stop and wait: the result comes back in the next message. You may call several tools at once. \
         Write normal text only when you are not calling a tool. `?` marks optional arguments.\nAvailable tools:\n",
    );
    for t in &req.tools {
        s.push_str(&format!("- {}({}): {}\n", t.name, signature(&t.parameters), first_sentence(&t.description)));
    }
    s
}

/// `to: string, body: string, when?: string` from a JSON schema. Small local
/// models need the tool list to fit their context; full schemas don't.
fn signature(schema: &serde_json::Value) -> String {
    let Some(props) = schema.get("properties").and_then(|p| p.as_object()) else { return String::new() };
    let required: Vec<&str> =
        schema.get("required").and_then(|r| r.as_array()).map(|r| r.iter().filter_map(|v| v.as_str()).collect()).unwrap_or_default();
    props
        .iter()
        .map(|(k, v)| {
            let ty = match v.get("enum").and_then(|e| e.as_array()) {
                Some(e) => e.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("|"),
                None => v.get("type").and_then(|t| t.as_str()).unwrap_or("any").to_string(),
            };
            let opt = if required.contains(&k.as_str()) { "" } else { "?" };
            format!("{k}{opt}: {ty}")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn first_sentence(d: &str) -> &str {
    let d = d.trim();
    match d.find(". ") {
        Some(i) if i < 160 => &d[..=i],
        _ => d,
    }
}

fn render_message(m: &Message) -> (Role, String) {
    match m.role {
        Role::Tool => {
            let imgs = if m.images.is_empty() { "" } else { " [screenshot attached but not visible to you]" };
            (Role::User, format!("<tool_result>\n{}{imgs}\n</tool_result>", m.content))
        }
        Role::Assistant => {
            let mut s = m.content.clone();
            for c in &m.tool_calls {
                if !s.is_empty() {
                    s.push('\n');
                }
                s.push_str(&format!("{OPEN}{}{CLOSE}", serde_json::json!({"name": c.name, "arguments": c.arguments})));
            }
            (Role::Assistant, s)
        }
        r => (r, m.content.clone()),
    }
}

/// Render the full prompt, ending with an open assistant turn.
pub fn render_prompt(req: &ModelRequest, template: ChatTemplate) -> String {
    render_prompt_with(req, template, &Memo::default())
}

/// FNV-1a: a hash that stays the same across builds (memo keys are saved to disk).
#[derive(Clone, Copy)]
struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    fn add(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ *b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// The per-turn context block, prepended to a user turn.
fn with_context(ctx: &str, text: &str) -> String {
    if ctx.is_empty() { text.to_string() } else { format!("<context>\n{ctx}\n</context>\n{text}") }
}

/// Render with a [`Memo`]: Gemma 4 keeps the system turn byte-identical and
/// carries the fresh context in the newest user turn (and the same context in
/// older turns), so only the new turn has to be computed.
pub fn render_prompt_with(req: &ModelRequest, template: ChatTemplate, memo: &Memo) -> String {
    let cached = template == ChatTemplate::Gemma4;
    let tail = if req.system_tail.is_empty() { String::new() } else { format!("\n\n{}", req.system_tail) };
    let system = if template == ChatTemplate::Conversation || cached || req.context.is_empty() {
        format!("{}{}{tail}", req.system, tools_section(req))
    } else {
        format!("{}\n\n{}{}{tail}", req.system, req.context, tools_section(req))
    };
    // Merge consecutive same-role turns (tool results become user turns).
    let mut turns: Vec<(Role, String)> = vec![];
    for m in &req.messages {
        let (role, text) = render_message(m);
        let role = if role == Role::System { Role::User } else { role };
        match turns.last_mut() {
            Some((r, t)) if *r == role => {
                t.push_str("\n\n");
                t.push_str(&text);
            }
            _ => turns.push((role, text)),
        }
    }
    if cached {
        let last_user = turns.iter().rposition(|(r, _)| *r == Role::User);
        // a user turn's context is keyed by the whole conversation up to it,
        // so a repeated question doesn't take the context of an older one
        let mut h = Fnv::default();
        let keys: Vec<String> = turns
            .iter()
            .map(|(r, t)| {
                h.add(&[*r as u8]);
                h.add(t.as_bytes());
                h.add(&[0]);
                format!("{:016x}", h.0)
            })
            .collect();
        let users: std::collections::HashSet<String> = turns.iter().zip(&keys).filter(|((r, _), _)| *r == Role::User).map(|(_, k)| k.clone()).collect();
        let assistants: std::collections::HashSet<String> = turns.iter().filter(|(r, _)| *r == Role::Assistant).map(|(_, t)| t.trim().to_string()).collect();
        memo.retain(&users, &assistants);
        for (i, (r, t)) in turns.iter_mut().enumerate() {
            match r {
                Role::User if Some(i) == last_user => {
                    memo.set_context(&keys[i], &req.context);
                    *t = with_context(&req.context, t);
                }
                Role::User => {
                    if let Some(c) = memo.context_for(&keys[i]) {
                        *t = with_context(&c, t);
                    }
                }
                Role::Assistant => {
                    if let Some(raw) = memo.raw_for(t.trim()) {
                        *t = raw;
                    }
                }
                _ => {}
            }
        }
    }
    let mut out = String::new();
    match template {
        ChatTemplate::Gemma => {
            if turns.first().map(|t| t.0) != Some(Role::User) {
                turns.insert(0, (Role::User, String::new()));
            }
            turns[0].1 = format!("{system}\n\n{}", turns[0].1).trim_end().to_string();
            for (r, t) in &turns {
                let who = if *r == Role::Assistant { "model" } else { "user" };
                out.push_str(&format!("<start_of_turn>{who}\n{t}<end_of_turn>\n"));
            }
            out.push_str("<start_of_turn>model\n");
        }
        ChatTemplate::Conversation => {
            let turns: Vec<_> = turns
                .iter()
                .map(|(r, t)| serde_json::json!({"role": if *r == Role::Assistant { "model" } else { "user" }, "text": t}))
                .collect();
            out = serde_json::json!({"system": system.trim(), "context": req.context, "turns": turns}).to_string();
        }
        ChatTemplate::Gemma4 => {
            out.push_str(&format!("<|turn>system\n{}<turn|>\n", system.trim()));
            for (r, t) in &turns {
                let who = if *r == Role::Assistant { "model" } else { "user" };
                out.push_str(&format!("<|turn>{who}\n{}<turn|>\n", t.trim()));
            }
            out.push_str("<|turn>model\n");
        }
        ChatTemplate::ChatMl => {
            out.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
            for (r, t) in &turns {
                let who = if *r == Role::Assistant { "assistant" } else { "user" };
                out.push_str(&format!("<|im_start|>{who}\n{t}<|im_end|>\n"));
            }
            out.push_str("<|im_start|>assistant\n");
        }
    }
    out
}

fn stops(template: ChatTemplate) -> Vec<String> {
    match template {
        ChatTemplate::Gemma => vec!["<end_of_turn>".into(), "<start_of_turn>".into(), "<tool_result>".into()],
        ChatTemplate::Conversation => vec!["<tool_result>".into()],
        ChatTemplate::Gemma4 => vec!["<turn|>".into(), "<|turn>".into(), "<tool_result>".into()],
        ChatTemplate::ChatMl => vec!["<|im_end|>".into(), "<|im_start|>".into(), "<tool_result>".into()],
    }
}

/// Split a completion into user-facing text and tool calls. Accepts a few
/// common deviations (```json fences, missing close tag, "parameters").
pub fn parse_completion(raw: &str) -> AssistantTurn {
    let mut text = String::new();
    let mut calls = vec![];
    let mut rest = raw;
    while let Some(start) = rest.find(OPEN) {
        text.push_str(&rest[..start]);
        let after = &rest[start + OPEN.len()..];
        let (body, next) = match after.find(CLOSE) {
            Some(end) => (&after[..end], &after[end + CLOSE.len()..]),
            None => (after, ""),
        };
        let body = body.trim().trim_start_matches("```json").trim_start_matches("```").trim_end_matches("```").trim();
        if let Ok(v) = serde_json::from_str::<Value>(body) {
            if let Some(name) = v["name"].as_str() {
                let args = v.get("arguments").or_else(|| v.get("parameters")).cloned().unwrap_or(Value::Object(Default::default()));
                let args = match args {
                    Value::String(s) => serde_json::from_str(&s).unwrap_or(Value::Object(Default::default())),
                    a => a,
                };
                calls.push(ToolCall { id: format!("call_{}", uuid::Uuid::new_v4().simple()), name: name.to_string(), arguments: args });
            }
        }
        rest = next;
    }
    text.push_str(rest);
    AssistantTurn { text: text.trim().to_string(), tool_calls: calls, usage: Default::default() }
}

/// Forwards deltas but holds back anything that may be (part of) a tool call:
/// `<tool_call>…</tool_call>` blocks and bare `tool_name(…)` calls.
struct DeltaFilter {
    out: mpsc::UnboundedSender<String>,
    pending: String,
    /// The closing marker we are waiting for while inside a call.
    closing: Option<String>,
    /// (opener, closer) pairs.
    markers: Vec<(String, String)>,
}

impl DeltaFilter {
    fn new(out: mpsc::UnboundedSender<String>, tools: &[&str]) -> Self {
        let mut markers = vec![(OPEN.to_string(), CLOSE.to_string())];
        markers.extend(tools.iter().map(|t| (format!("{t}("), ")".to_string())));
        Self { out, pending: String::new(), closing: None, markers }
    }

    fn push(&mut self, s: &str) {
        self.pending.push_str(s);
        loop {
            if let Some(close) = &self.closing {
                match self.pending.find(close.as_str()) {
                    Some(i) => {
                        let n = i + close.len();
                        self.pending.drain(..n);
                        self.closing = None;
                    }
                    None => return,
                }
                continue;
            }
            let hit = self.markers.iter().filter_map(|(o, c)| self.pending.find(o.as_str()).map(|i| (i, o.len(), c.clone()))).min_by_key(|h| h.0);
            if let Some((i, olen, close)) = hit {
                let before: String = self.pending.drain(..i).collect();
                if !before.is_empty() {
                    let _ = self.out.send(before);
                }
                self.pending.drain(..olen);
                self.closing = Some(close);
                continue;
            }
            // Emit all but a suffix that could start a marker.
            let keep = self
                .markers
                .iter()
                .filter_map(|(o, _)| (1..o.len()).rev().find(|&n| self.pending.ends_with(&o[..n])))
                .max()
                .unwrap_or(0);
            let cut = self.pending.len() - keep;
            if cut > 0 && self.pending.is_char_boundary(cut) {
                let s: String = self.pending.drain(..cut).collect();
                let _ = self.out.send(s);
            }
            return;
        }
    }

    fn finish(mut self) {
        if self.closing.is_none() && !self.pending.is_empty() {
            let _ = self.out.send(std::mem::take(&mut self.pending));
        }
    }
}

#[async_trait]
impl<G: TextGenerator> LlmProvider for TextToolsLlm<G> {
    fn name(&self) -> &str {
        self.generator.name()
    }

    async fn complete(&self, req: ModelRequest, deltas: mpsc::UnboundedSender<String>) -> anyhow::Result<AssistantTurn> {
        let prompt = render_prompt_with(&req, self.template, &self.memo);
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let max = req.max_tokens.unwrap_or(self.max_tokens);
        let names: Vec<&str> = req.tools.iter().map(|t| t.name.as_str()).collect();
        let pump = async {
            let mut f = DeltaFilter::new(deltas, &names);
            while let Some(d) = rx.recv().await {
                f.push(&d);
            }
            f.finish();
        };
        let (raw, ()) = tokio::join!(self.generator.generate(prompt, stops(self.template), max, tx), pump);
        let tools: Vec<(&str, &str)> = req
            .tools
            .iter()
            .map(|t| {
                let p = &t.parameters;
                let first = p["required"][0].as_str().or_else(|| p["properties"].as_object().and_then(|o| o.keys().next().map(|k| k.as_str())));
                (t.name.as_str(), first.unwrap_or(""))
            })
            .collect();
        let raw = raw?;
        let turn = bare_calls(parse_completion(&raw), &tools);
        // remember what the model really wrote, keyed by how the core will re-render it
        let rendered = render_message(&crate::llm::Message { role: Role::Assistant, content: turn.text.clone(), tool_calls: turn.tool_calls.clone(), tool_call_id: None, images: vec![] }).1;
        self.memo.set_raw(rendered.trim(), raw.trim());
        self.save_memo();
        Ok(turn)
    }
}

/// Small models sometimes write a call the way the tool list shows it,
/// `express(joy)` or `alarm_set(hour: 7, minute: 30)`, instead of a
/// `<tool_call>` block. Lift such lines into real calls when the name is a
/// known tool.
/// `tools` is (name, first parameter) so a positional argument has a key.
pub fn bare_calls(mut turn: AssistantTurn, tools: &[(&str, &str)]) -> AssistantTurn {
    let mut kept = vec![];
    for line in turn.text.lines() {
        let mut rest = line.trim_start();
        let mut lifted = false;
        loop {
            let Some(open) = rest.find('(') else { break };
            let name = &rest[..open];
            let Some(close) = rest[open..].find(')').map(|i| open + i) else { break };
            let Some(&(_, first)) = tools.iter().find(|(n, _)| *n == name) else { break };
            let inner = rest[open + 1..close].trim();
            let mut args = serde_json::Map::new();
            if inner.starts_with('{') {
                if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(inner) {
                    args = m;
                }
            } else if !inner.is_empty() {
                for (i, part) in inner.split(',').enumerate() {
                    let (k, v) = match part.split_once([':', '=']) {
                        Some((k, v)) => (k.trim().trim_matches('"').to_string(), v.trim()),
                        None if i == 0 => (first.to_string(), part.trim()),
                        None => continue,
                    };
                    let v = v.trim_matches('"').trim_matches('\'');
                    let val = serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.to_string()));
                    args.insert(k, val);
                }
            }
            turn.tool_calls.push(ToolCall { id: format!("call_{}", uuid::Uuid::new_v4().simple()), name: name.to_string(), arguments: Value::Object(args) });
            lifted = true;
            rest = rest[close + 1..].trim_start();
        }
        if lifted {
            if !rest.is_empty() {
                kept.push(rest.to_string());
            }
        } else {
            kept.push(line.to_string());
        }
    }
    turn.text = kept.join("\n").trim().to_string();
    turn
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ToolDef;
    use serde_json::json;

    fn req() -> ModelRequest {
        ModelRequest {
            model: String::new(),
            system: "You are Catsy.".into(),
            context: String::new(),
            system_tail: String::new(),
            messages: vec![
                Message::user("mets un réveil à 7h"),
                Message::assistant("", vec![ToolCall { id: "c1".into(), name: "alarm_set".into(), arguments: json!({"hour": 7, "minute": 0}) }]),
                Message::tool("c1", "ok"),
            ],
            tools: vec![ToolDef { name: "alarm_set".into(), description: "Set an alarm.".into(), parameters: json!({"type": "object"}) }],
            temperature: None,
            max_tokens: None,
        }
    }

    /// Turn N+1's prompt must start with turn N's prompt + what the model wrote,
    /// so a local engine only computes the new turn.
    #[test]
    fn gemma4_prompts_extend_each_other() {
        let memo = Memo::default();
        let mut r = req();
        r.messages = vec![Message::user("salut")];
        r.context = "time 09:00".into();
        let p1 = render_prompt_with(&r, ChatTemplate::Gemma4, &memo);
        assert!(p1.contains("<context>\ntime 09:00\n</context>\nsalut"));
        // the model wrote a tool call its own way; the core will re-render it
        let raw = "<tool_call>{ \"name\":\"alarm_set\", \"arguments\": {\"hour\":7} }</tool_call>";
        let turn = parse_completion(raw);
        let rendered = render_message(&Message { role: Role::Assistant, content: turn.text.clone(), tool_calls: turn.tool_calls.clone(), tool_call_id: None, images: vec![] }).1;
        memo.set_raw(rendered.trim(), raw);
        r.messages.push(Message::assistant(&turn.text, turn.tool_calls.clone()));
        r.messages.push(Message::tool("c1", "ok"));
        r.context = "time 09:01".into();
        let p2 = render_prompt_with(&r, ChatTemplate::Gemma4, &memo);
        let expected_prefix = format!("{p1}{raw}<turn|>\n");
        assert!(p2.starts_with(&expected_prefix), "\n{p1}\n---\n{p2}");
        assert!(p2.ends_with("<context>\ntime 09:01\n</context>\n<tool_result>\nok\n</tool_result><turn|>\n<|turn>model\n"));
        assert!(!p2.contains("<|turn>system\n<context>"), "system turn stays fixed");

        // asking the same thing again must not change the older turn
        r.messages.push(Message::assistant("c'est fait", vec![]));
        r.messages.push(Message::user("salut"));
        r.context = "time 09:02".into();
        let p3 = render_prompt_with(&r, ChatTemplate::Gemma4, &memo);
        let old = p2.trim_end_matches("<|turn>model\n");
        assert!(p3.starts_with(old), "\n{p2}\n---\n{p3}");
        assert!(p3.contains("time 09:00\n</context>\nsalut") && p3.contains("time 09:02\n</context>\nsalut"));
    }

    #[test]
    fn renders_gemma() {
        let p = render_prompt(&req(), ChatTemplate::Gemma);
        assert!(p.starts_with("<start_of_turn>user\nYou are Catsy.\n\n# Tools"));
        assert!(p.contains("mets un réveil à 7h<end_of_turn>\n<start_of_turn>model\n<tool_call>{"));
        assert!(p.contains("<start_of_turn>user\n<tool_result>\nok\n</tool_result><end_of_turn>"));
        assert!(p.ends_with("<start_of_turn>model\n"));
    }

    #[test]
    fn parses_calls_and_text() {
        let t = parse_completion("Je m'en occupe !\n<tool_call>{\"name\": \"alarm_set\", \"arguments\": {\"hour\": 7}}</tool_call>\n<tool_call>```json\n{\"name\":\"express\",\"parameters\":{\"emotion\":\"happy\"}}\n```");
        assert_eq!(t.text, "Je m'en occupe !");
        assert_eq!(t.tool_calls.len(), 2);
        assert_eq!(t.tool_calls[0].arguments["hour"], 7);
        assert_eq!(t.tool_calls[1].name, "express");
    }

    #[test]
    fn stream_hides_tool_calls() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut f = DeltaFilter::new(tx, &["express"]);
        for piece in ["Coucou ", "! <to", "ol_call>{\"name\"", ":\"x\"}</tool_", "call> fini. ", "expr", "ess(jo", "y) ", "Ça va ?"] {
            f.push(piece);
        }
        f.finish();
        let mut all = String::new();
        while let Ok(s) = rx.try_recv() {
            all.push_str(&s);
        }
        assert_eq!(all, "Coucou !  fini.  Ça va ?");
    }

    #[test]
    fn gemma4_template() {
        let p = render_prompt(&req(), ChatTemplate::Gemma4);
        assert!(p.starts_with("<|turn>system\n"), "{p}");
        assert!(p.contains("<turn|>\n<|turn>user\n"), "{p}");
        assert!(p.ends_with("<|turn>model\n"), "{p}");
        assert!(!p.contains("start_of_turn"));
    }

    #[test]
    fn conversation_template_is_json() {
        let p = render_prompt(&req(), ChatTemplate::Conversation);
        let v: serde_json::Value = serde_json::from_str(&p).unwrap();
        assert!(v["system"].as_str().unwrap().contains("# Tools"));
        assert_eq!(v["turns"].as_array().unwrap().last().unwrap()["role"], "user");
    }

    #[test]
    fn bare_calls_are_lifted() {
        let t = bare_calls(parse_completion("express(joy) Salut ! Ça va."), &[("express", "emotion")]);
        assert_eq!(t.text, "Salut ! Ça va.");
        assert_eq!(t.tool_calls.len(), 1);
        assert_eq!(t.tool_calls[0].arguments, serde_json::json!({"emotion": "joy"}));
        let t = bare_calls(parse_completion("alarm_set(hour: 7, minute: 30)"), &[("alarm_set", "hour")]);
        assert_eq!(t.tool_calls[0].arguments, serde_json::json!({"hour": 7, "minute": 30}));
        let t = bare_calls(parse_completion("je pense (un peu) donc"), &[("express", "emotion")]);
        assert!(t.tool_calls.is_empty());
    }
}
