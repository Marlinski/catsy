//! # catsy-phone
//!
//! Mobile-first tools for the Catsy harness. Tools live in Rust (schemas, risk,
//! validation, safety hooks) and call a [`HostBridge`] for the real capability:
//! the Android app in production, [`adb::AdbHost`] on a dev machine, or
//! [`fake::FakeHost`] in tests.
//!
//! ```no_run
//! # async fn demo(h: catsy_harness::HarnessBuilder, host: std::sync::Arc<dyn catsy_harness::host::HostBridge>) {
//! use catsy_harness::host::HostPlugin;
//! let builder = h.plugin(HostPlugin::new(host)).plugin(catsy_phone::PhonePlugin::default());
//! # }
//! ```

pub mod adb;
pub mod caps;
pub mod fake;
pub mod screen;
mod tools;
pub mod web;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use catsy_harness::agent::AgentInfo;
use catsy_harness::host::HostBridge;
use catsy_harness::llm::ToolCall;
use catsy_harness::prompt::PromptContributor;
use catsy_harness::{EventKind, Harness, Hook, HookCx, Plugin, SetupCx, ToolDecision, ToolSpec, slots};
use serde_json::{Value, json};
use tokio::sync::broadcast::error::RecvError;

use screen::{Screen, looks_committing};

pub use caps::events;

/// Shared state of the phone plugin: last screen seen, device status, GUI agent.
#[derive(Clone, Default)]
pub struct PhoneState {
    screen: Arc<Mutex<Option<Screen>>>,
    status: Arc<Mutex<Option<Value>>>,
    gui_agent: Arc<Mutex<Option<String>>>,
}

impl PhoneState {
    pub fn last_screen(&self) -> Option<Screen> {
        self.screen.lock().unwrap().clone()
    }

    pub fn status(&self) -> Option<Value> {
        self.status.lock().unwrap().clone()
    }

    fn gui_agent(&self) -> Option<String> {
        self.gui_agent.lock().unwrap().clone()
    }

    fn set_gui_agent(&self, id: Option<String>) {
        *self.gui_agent.lock().unwrap() = id;
    }

    async fn read_screen(&self, h: &Harness) -> anyhow::Result<Screen> {
        let v = tools::host(h)?.invoke(caps::SCREEN_READ, json!({})).await?;
        let s = tools::parse_screen(v)?;
        *self.screen.lock().unwrap() = Some(s.clone());
        Ok(s)
    }

    /// After an action: wait a moment and describe the new screen (or say we can't).
    async fn after_action(&self, h: &Harness, wait_ms: u64) -> String {
        let Ok(host) = tools::host(h) else { return String::new() };
        if !host.capabilities().iter().any(|c| c == caps::SCREEN_READ) {
            return String::new();
        }
        tokio::time::sleep(Duration::from_millis(wait_ms)).await;
        match self.read_screen(h).await {
            Ok(s) => format!("Screen now:\n{}", s.render(150)),
            Err(e) => format!("(could not read the screen: {e:#})"),
        }
    }
}

/// Resolve a contact name to a phone number through the host.
pub async fn resolve_number(host: &dyn HostBridge, to: &str) -> anyhow::Result<(String, Option<String>)> {
    let digits = to.chars().filter(|c| c.is_ascii_digit()).count();
    if digits >= 3 && to.chars().all(|c| c.is_ascii_digit() || " +-().".contains(c)) {
        return Ok((to.to_string(), None));
    }
    let res = host.invoke(caps::CONTACTS_SEARCH, json!({"query": to, "limit": 10})).await?;
    let contacts: Vec<&Value> = res["contacts"]
        .as_array()
        .map(|a| a.iter().filter(|c| c["phones"].as_array().is_some_and(|p| !p.is_empty())).collect())
        .unwrap_or_default();
    let exact: Vec<&&Value> =
        contacts.iter().filter(|c| c["name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case(to))).collect();
    let pick = match (exact.as_slice(), contacts.as_slice()) {
        ([one], _) => **one,
        (_, [one]) => *one,
        (_, []) => anyhow::bail!("no contact with a phone number matches '{to}'"),
        (_, many) => {
            let names: Vec<_> = many.iter().take(8).filter_map(|c| c["name"].as_str()).collect();
            anyhow::bail!("several contacts match '{to}': {}. Ask the user which one.", names.join(", "))
        }
    };
    let number = pick["phones"][0].as_str().unwrap_or_default().to_string();
    Ok((number, pick["name"].as_str().map(str::to_owned)))
}

/// Phone-specific safety: resolves recipients so approvals show who, protects
/// committing buttons and password fields during screen control.
struct PhoneHook(PhoneState);

#[async_trait]
impl Hook for PhoneHook {
    fn name(&self) -> &str {
        "phone"
    }
    fn priority(&self) -> i32 {
        // Before permissions (-100) so approval cards show the resolved values.
        -200
    }

    async fn before_tool(&self, cx: &HookCx<'_>, _spec: &ToolSpec, call: &mut ToolCall) -> anyhow::Result<ToolDecision> {
        match call.name.as_str() {
            "sms_send" | "call_place" | "message_draft" => {
                let Some(to) = call.arguments.get("to").and_then(Value::as_str).map(str::to_owned) else {
                    return Ok(ToolDecision::Allow);
                };
                if call.name == "message_draft" && (to.contains('@') || call.arguments["channel"] == "email") {
                    return Ok(ToolDecision::Allow);
                }
                let host = tools::host(cx.harness)?;
                match resolve_number(host.as_ref(), &to).await {
                    Ok((number, name)) => {
                        call.arguments["to"] = json!(number);
                        if let Some(n) = name {
                            call.arguments["_to_name"] = json!(n);
                        }
                        Ok(ToolDecision::Allow)
                    }
                    Err(e) => Ok(ToolDecision::Deny(format!("{e:#}"))),
                }
            }
            "screen_tap" => {
                let Some(id) = call.arguments.get("node_id").and_then(Value::as_u64) else {
                    return Ok(ToolDecision::Allow);
                };
                let Some(screen) = self.0.last_screen() else {
                    return Ok(ToolDecision::Deny("read the screen first (screen_read)".into()));
                };
                let Some(node) = screen.node(id as u32) else {
                    return Ok(ToolDecision::Deny(format!("no element [{id}] on the last screen; read it again")));
                };
                let label = node.label();
                call.arguments["_target"] = json!(format!("{} in {}", label, screen.package));
                if looks_committing(&label) {
                    return Ok(ToolDecision::Ask {
                        title: format!("Let Catsy tap “{}” in {}?", label, screen.package),
                        detail: "This button seems to send, buy, confirm or delete something.".into(),
                    });
                }
                Ok(ToolDecision::Allow)
            }
            "screen_type" => {
                let focused_or_target = self.0.last_screen().and_then(|s| {
                    let id = call.arguments.get("node_id").and_then(Value::as_u64).map(|i| i as u32);
                    s.nodes.iter().find(|n| id.map_or(n.focused, |i| n.id == i)).cloned()
                });
                if focused_or_target.is_some_and(|n| n.password) {
                    return Ok(ToolDecision::Deny("Catsy never types into password fields; ask the user to do it".into()));
                }
                Ok(ToolDecision::Allow)
            }
            _ => Ok(ToolDecision::Allow),
        }
    }
}

struct PhoneContext(PhoneState);

#[async_trait]
impl PromptContributor for PhoneContext {
    fn dynamic(&self) -> bool {
        true
    }
    fn order(&self) -> i32 {
        30
    }
    async fn contribute(&self, _h: &Harness, agent: &AgentInfo) -> Option<String> {
        if !agent.is_main() {
            return None;
        }
        let s = self.0.status()?;
        let mut parts = vec![];
        if let Some(b) = s["battery"].as_i64() {
            parts.push(format!("battery {b}%{}", if s["charging"] == true { " charging" } else { "" }));
        }
        if let Some(n) = s["network"].as_str() {
            parts.push(n.to_string());
        }
        if s["dnd"] == true {
            parts.push("do-not-disturb".into());
        }
        if let Some(a) = s["foreground_app"].as_str() {
            parts.push(format!("user is in {a}"));
        }
        if let Some(a) = s["next_alarm"].as_str() {
            parts.push(format!("next alarm {a}"));
        }
        (!parts.is_empty()).then(|| parts.join(" · "))
    }
}

/// Fixed: the user's language (changes only if the phone's language does).
struct LanguageRule(PhoneState);

#[async_trait]
impl PromptContributor for LanguageRule {
    fn order(&self) -> i32 {
        29
    }
    async fn contribute(&self, _h: &Harness, agent: &AgentInfo) -> Option<String> {
        if !agent.is_main() {
            return None;
        }
        let l = self.0.status()?["language"].as_str()?.to_string();
        let name = match l.split(['-', '_']).next().unwrap_or("") {
            "fr" => "French (français)",
            "en" => "English",
            "es" => "Spanish (español)",
            "de" => "German (Deutsch)",
            "it" => "Italian (italiano)",
            _ => l.as_str(),
        };
        Some(format!("The user's language is {name}: always answer in {name}, unless they write to you in another language."))
    }
}

/// Registers every phone tool the host supports, the phone safety hook, the
/// phone context prompt and the GUI agent tool.
#[derive(Clone)]
pub struct PhonePlugin {
    state: PhoneState,
    /// Also register web_fetch / web_search (run in Rust, no host needed).
    pub web: bool,
}

impl Default for PhonePlugin {
    fn default() -> Self {
        Self { state: PhoneState::default(), web: true }
    }
}

impl PhonePlugin {
    /// Without the web tools (offline / tests).
    pub fn without_web() -> Self {
        Self { web: false, ..Default::default() }
    }

    pub fn state(&self) -> PhoneState {
        self.state.clone()
    }
}

#[async_trait]
impl Plugin for PhonePlugin {
    fn name(&self) -> &'static str {
        "phone"
    }
    fn requires(&self) -> &[&'static str] {
        &[slots::HOST]
    }

    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        let host: Arc<dyn HostBridge> = cx.services.get(slots::HOST)?;
        let caps_list = host.capabilities();
        let has = |c: &str| caps_list.iter().any(|x| x == c);

        for t in tools::simple_tools() {
            if has(t.cap) {
                cx.tools.register(t)?;
            }
        }
        if has(caps::APP_LAUNCH) && has(caps::APPS_LIST) {
            cx.tools.register(tools::AppOpen(self.state.clone()))?;
        }
        if has(caps::SCREEN_READ) {
            cx.tools.register(tools::ScreenRead(self.state.clone()))?;
        }
        if has(caps::SCREEN_CAPTURE) {
            cx.tools.register(tools::ScreenShot)?;
        }
        for a in tools::screen_actions(&self.state) {
            if has(a.cap) {
                cx.tools.register(a)?;
            }
        }
        if has(caps::SCREEN_READ) && has(caps::SCREEN_TAP) {
            cx.tools.register(tools::PhoneUse(self.state.clone()))?;
        }
        if self.web {
            web::register(cx.tools)?;
        }
        cx.hooks.push(Arc::new(PhoneHook(self.state.clone())));
        cx.prompts.push(Arc::new(PhoneContext(self.state.clone())));
        cx.prompts.push(Arc::new(LanguageRule(self.state.clone())));
        cx.services.provide("phone", self.state.clone())?;
        Ok(())
    }

    async fn start(&self, h: &Harness) -> anyhow::Result<()> {
        let host: Arc<dyn HostBridge> = h.service(slots::HOST)?;
        if host.capabilities().iter().any(|c| c == caps::DEVICE_STATUS) {
            if let Ok(v) = host.invoke(caps::DEVICE_STATUS, json!({})).await {
                *self.state.status.lock().unwrap() = Some(v);
            }
        }
        // Keep the device status fresh from host events and tool results.
        let state = self.state.clone();
        let mut rx = h.subscribe();
        let stop = h.shutdown_token();
        tokio::spawn(async move {
            loop {
                let ev = tokio::select! {
                    _ = stop.cancelled() => break,
                    r = rx.recv() => match r {
                        Ok(ev) => ev,
                        Err(RecvError::Lagged(_)) => continue,
                        Err(RecvError::Closed) => break,
                    }
                };
                let mut st = state.status.lock().unwrap();
                let cur = st.get_or_insert_with(|| json!({}));
                match &ev.kind {
                    EventKind::External { name, data } if name == events::DEVICE_STATE => *cur = data.clone(),
                    EventKind::External { name, data } if name == events::BATTERY => {
                        cur["battery"] = data["level"].clone();
                        cur["charging"] = data["charging"].clone();
                    }
                    EventKind::External { name, data } if name == events::APP_OPENED => {
                        cur["foreground_app"] = data.get("app").cloned().unwrap_or_else(|| data["package"].clone());
                    }
                    EventKind::ToolFinished { name, data: Some(d), is_error: false, .. } if name == "device_status" => {
                        *cur = d.clone();
                    }
                    _ => {}
                }
            }
        });
        Ok(())
    }
}
