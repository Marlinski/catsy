//! Phone tools. Each one validates its arguments, declares its risk, and calls a
//! host capability. Tools whose capability the host lacks are not registered.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use catsy_harness::host::HostBridge;
use catsy_harness::tool::{arg, opt_arg};
use catsy_harness::{Harness, Risk, Tool, ToolCtx, ToolOutput, ToolSpec, slots};
use serde_json::{Value, json};

use crate::PhoneState;
use crate::caps;
use crate::screen::Screen;

pub(crate) fn host(h: &Harness) -> anyhow::Result<Arc<dyn HostBridge>> {
    h.service::<Arc<dyn HostBridge>>(slots::HOST)
}

fn spec(name: &str, desc: &str, params: Value, risk: Risk, tags: &[&str]) -> ToolSpec {
    let mut s = ToolSpec::new(name, desc, params).risk(risk).tag("phone");
    for t in tags {
        s = s.tag(t);
    }
    s
}

fn obj(props: Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": props, "required": required})
}

/// A tool that forwards its arguments to one capability and returns the JSON.
pub(crate) struct HostTool {
    pub spec: ToolSpec,
    pub cap: &'static str,
}

#[async_trait]
impl Tool for HostTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }
    async fn call(&self, args: Value, cx: ToolCtx) -> anyhow::Result<ToolOutput> {
        let mut args = args;
        if let Value::Object(m) = &mut args {
            m.retain(|k, _| !k.starts_with('_'));
        }
        let v = host(&cx.harness)?.invoke(self.cap, args).await?;
        Ok(ToolOutput::json(v))
    }
}

/// Simple pass-through tools: (capability, spec).
pub(crate) fn simple_tools() -> Vec<HostTool> {
    let t = |cap, spec| HostTool { cap, spec };
    vec![
        t(caps::ALARM_SET, spec("alarm_set", "Set an alarm in the phone's clock app.",
            obj(json!({"hour": {"type": "integer"}, "minute": {"type": "integer"}, "label": {"type": "string"},
                       "days": {"type": "array", "items": {"type": "integer"}, "description": "repeat days 1=Monday..7=Sunday"}}),
                &["hour", "minute"]), Risk::Safe, &["time"])),
        t(caps::TIMER_SET, spec("system_timer_set", "Start a countdown in the phone's clock app (rings even if Catsy is closed).",
            obj(json!({"seconds": {"type": "integer"}, "label": {"type": "string"}}), &["seconds"]), Risk::Safe, &["time"])),
        t(caps::VIEW, spec("open_url", "Open a web page or an app deep link (https://..., spotify:..., geo:...).",
            obj(json!({"url": {"type": "string"}}), &["url"]), Risk::Safe, &["apps"])),
        t(caps::NAVIGATE, spec("maps_navigate", "Start navigation to a destination in the maps app.",
            obj(json!({"destination": {"type": "string"}, "mode": {"type": "string", "enum": ["driving", "walking", "bicycling", "transit"]}}),
                &["destination"]), Risk::Safe, &["apps"])),
        t(caps::SHARE, spec("share_text", "Open the share sheet with some text.",
            obj(json!({"text": {"type": "string"}, "title": {"type": "string"}}), &["text"]), Risk::Safe, &["apps"])),
        t(caps::COMPOSE, spec("message_draft", "Open a pre-filled message draft (SMS, WhatsApp, email, Telegram) for the user to review and send.",
            obj(json!({"channel": {"type": "string", "enum": ["sms", "whatsapp", "email", "telegram"]},
                       "to": {"type": "string", "description": "number, email or contact name"},
                       "subject": {"type": "string"}, "text": {"type": "string"}}), &["channel", "text"]), Risk::Sensitive, &["messaging"])),
        t(caps::CALENDAR_LIST, spec("calendar_events", "List calendar events in a time range (default: next 7 days).",
            obj(json!({"from": {"type": "string", "description": "ISO date-time"}, "to": {"type": "string"},
                       "query": {"type": "string"}, "limit": {"type": "integer"}}), &[]), Risk::Sensitive, &["calendar"])),
        t(caps::CALENDAR_CREATE, spec("calendar_create", "Create a calendar event.",
            obj(json!({"title": {"type": "string"}, "start": {"type": "string", "description": "ISO date-time, local"},
                       "end": {"type": "string"}, "location": {"type": "string"}, "notes": {"type": "string"},
                       "all_day": {"type": "boolean"}}), &["title", "start"]), Risk::Sensitive, &["calendar"])),
        t(caps::CONTACTS_SEARCH, spec("contacts_search", "Find contacts by name, number or email.",
            obj(json!({"query": {"type": "string"}, "limit": {"type": "integer"}}), &["query"]), Risk::Sensitive, &["contacts"])),
        t(caps::SMS_LIST, spec("sms_list", "Read recent SMS (optionally from one person, or unread only).",
            obj(json!({"from": {"type": "string"}, "limit": {"type": "integer"}, "unread_only": {"type": "boolean"}}), &[]),
            Risk::Sensitive, &["messaging", "untrusted"])),
        t(caps::SMS_SEND, spec("sms_send", "Send an SMS right away. `to` can be a number or a contact name.",
            obj(json!({"to": {"type": "string"}, "text": {"type": "string"}}), &["to", "text"]), Risk::Dangerous, &["messaging"])),
        t(caps::CALL_PLACE, spec("call_place", "Start a phone call. `to` can be a number or a contact name.",
            obj(json!({"to": {"type": "string"}}), &["to"]), Risk::Dangerous, &["calls"])),
        t(caps::CALLS_LIST, spec("call_log", "Recent calls (incoming, outgoing, missed).",
            obj(json!({"limit": {"type": "integer"}}), &[]), Risk::Sensitive, &["calls"])),
        t(caps::NOTIFS_LIST, spec("notifications_list", "Current notifications on the phone (messages, apps...). Each has a key.",
            obj(json!({"app": {"type": "string"}, "limit": {"type": "integer"}}), &[]), Risk::Sensitive, &["notifications", "untrusted"])),
        t(caps::NOTIF_REPLY, spec("notification_reply", "Reply inline to a messaging notification (WhatsApp, Messenger, SMS...). Sends immediately.",
            obj(json!({"key": {"type": "string"}, "text": {"type": "string"}}), &["key", "text"]), Risk::Dangerous, &["notifications", "messaging"])),
        t(caps::NOTIF_DISMISS, spec("notification_dismiss", "Dismiss a notification.",
            obj(json!({"key": {"type": "string"}}), &["key"]), Risk::Safe, &["notifications"])),
        t(caps::APPS_LIST, spec("apps_list", "List installed apps (name and package), optionally filtered.",
            obj(json!({"query": {"type": "string"}}), &[]), Risk::Safe, &["apps"])),
        t(caps::DEVICE_STATUS, spec("device_status", "Battery, network, volume, do-not-disturb, foreground app, next alarm.",
            obj(json!({}), &[]), Risk::Safe, &["device"])),
        t(caps::DEVICE_SET, spec("device_setting", "Change a device setting: wifi, bluetooth, flashlight, dnd (do not disturb), volume (0-100), brightness (0-100), ringer (normal|vibrate|silent).",
            obj(json!({"setting": {"type": "string", "enum": ["wifi", "bluetooth", "flashlight", "dnd", "volume", "brightness", "ringer"]},
                       "value": {"description": "on/off, a number, or a ringer mode"}}), &["setting", "value"]), Risk::Sensitive, &["device"])),
        t(caps::MEDIA, spec("media_control", "Control music/video playback, or ask what is playing.",
            obj(json!({"action": {"type": "string", "enum": ["play", "pause", "toggle", "next", "previous", "now_playing"]}}), &["action"]),
            Risk::Safe, &["media"])),
        t(caps::LOCATION, spec("location_get", "Current location of the phone.", obj(json!({}), &[]), Risk::Sensitive, &["location"])),
        t(caps::CLIPBOARD, spec("clipboard", "Read or set the clipboard.",
            obj(json!({"action": {"type": "string", "enum": ["get", "set"]}, "text": {"type": "string"}}), &["action"]),
            Risk::Sensitive, &["device", "untrusted"])),
        t(caps::PHOTOS_RECENT, spec("photos_recent", "Most recent photos in the gallery.",
            obj(json!({"limit": {"type": "integer"}}), &[]), Risk::Sensitive, &["media"])),
    ]
}

// ---- apps -------------------------------------------------------------------

/// Launch an app by name or package (fuzzy), then return the new screen if readable.
pub(crate) struct AppOpen(pub PhoneState);

#[async_trait]
impl Tool for AppOpen {
    fn spec(&self) -> ToolSpec {
        spec("app_open", "Open an app by name (\"WhatsApp\", \"Spotify\") or package.",
            obj(json!({"app": {"type": "string"}}), &["app"]), Risk::Safe, &["apps"])
    }
    async fn call(&self, args: Value, cx: ToolCtx) -> anyhow::Result<ToolOutput> {
        let want: String = arg(&args, "app")?;
        let host = host(&cx.harness)?;
        let package = if want.contains('.') && !want.contains(' ') {
            want.clone()
        } else {
            let apps = host.invoke(caps::APPS_LIST, json!({"query": want})).await?;
            let list = apps["apps"].as_array().cloned().unwrap_or_default();
            let w = want.to_lowercase();
            let exact = list.iter().find(|a| a["name"].as_str().is_some_and(|n| n.to_lowercase() == w));
            let partial: Vec<_> = list
                .iter()
                .filter(|a| {
                    a["name"].as_str().is_some_and(|n| n.to_lowercase().contains(&w))
                        || a["package"].as_str().is_some_and(|p| p.to_lowercase().contains(&w))
                })
                .collect();
            match (exact, partial.as_slice()) {
                (Some(a), _) | (None, &[a]) => a["package"].as_str().unwrap_or_default().to_string(),
                (None, []) => anyhow::bail!("no installed app matches '{want}'"),
                (None, many) => {
                    let names: Vec<_> = many.iter().take(8).map(|a| format!("{} ({})", a["name"], a["package"])).collect();
                    anyhow::bail!("several apps match '{want}': {}", names.join(", "))
                }
            }
        };
        host.invoke(caps::APP_LAUNCH, json!({"package": package})).await?;
        let screen = self.0.after_action(&cx.harness, 1200).await;
        Ok(ToolOutput::text(format!("opened {package}\n{screen}")))
    }
}

// ---- screen -----------------------------------------------------------------

pub(crate) struct ScreenRead(pub PhoneState);

#[async_trait]
impl Tool for ScreenRead {
    fn spec(&self) -> ToolSpec {
        spec("screen_read", "Read what is on the phone screen right now: numbered elements you can tap or type into.",
            obj(json!({"wait_ms": {"type": "integer", "description": "wait before reading (page loading)"}}), &[]),
            Risk::Sensitive, &["screen", "untrusted"])
    }
    async fn call(&self, args: Value, cx: ToolCtx) -> anyhow::Result<ToolOutput> {
        let wait: u64 = opt_arg(&args, "wait_ms")?.unwrap_or(0).min(10_000);
        if wait > 0 {
            tokio::time::sleep(Duration::from_millis(wait)).await;
        }
        let screen = self.0.read_screen(&cx.harness).await?;
        Ok(ToolOutput { content: screen.render(150), data: Some(json!({"package": screen.package})), ..Default::default() })
    }
}

pub(crate) struct ScreenShot;

#[async_trait]
impl Tool for ScreenShot {
    fn spec(&self) -> ToolSpec {
        spec("screen_shot", "Take a screenshot to look at the screen (when elements are images or unclear).",
            obj(json!({}), &[]), Risk::Sensitive, &["screen", "untrusted"])
    }
    async fn call(&self, _args: Value, cx: ToolCtx) -> anyhow::Result<ToolOutput> {
        let v = host(&cx.harness)?.invoke(caps::SCREEN_CAPTURE, json!({"max_side": 1280})).await?;
        let b64 = v["png_base64"].as_str().ok_or_else(|| anyhow::anyhow!("host returned no image"))?;
        Ok(ToolOutput {
            content: format!("screenshot {}x{} attached", v["width"], v["height"]),
            images: vec![format!("data:image/png;base64,{b64}")],
            ..Default::default()
        })
    }
}

/// tap / type / scroll / key: act, then return the fresh screen.
pub(crate) struct ScreenAction {
    pub state: PhoneState,
    pub spec: ToolSpec,
    pub cap: &'static str,
}

#[async_trait]
impl Tool for ScreenAction {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }
    async fn call(&self, mut args: Value, cx: ToolCtx) -> anyhow::Result<ToolOutput> {
        let target = args.get("_target").and_then(Value::as_str).map(str::to_owned);
        if let Value::Object(m) = &mut args {
            m.retain(|k, _| !k.starts_with('_'));
        }
        if self.cap == caps::SCREEN_TAP && args.get("node_id").is_none() && (args.get("x").is_none() || args.get("y").is_none()) {
            anyhow::bail!("give node_id (from screen_read) or x and y");
        }
        host(&cx.harness)?.invoke(self.cap, args).await?;
        let what = match target {
            Some(t) => format!("done ({t})"),
            None => "done".into(),
        };
        let screen = self.state.after_action(&cx.harness, 700).await;
        Ok(ToolOutput::text(format!("{what}\n{screen}")))
    }
}

pub(crate) fn screen_actions(state: &PhoneState) -> Vec<ScreenAction> {
    let a = |name: &str, desc: &str, params: Value, risk, cap| ScreenAction {
        state: state.clone(),
        spec: spec(name, desc, params, risk, &["screen"]),
        cap,
    };
    vec![
        a("screen_tap", "Tap an element (node_id from screen_read) or a point (x, y). Returns the new screen.",
            obj(json!({"node_id": {"type": "integer"}, "x": {"type": "integer"}, "y": {"type": "integer"}}), &[]),
            Risk::Sensitive, caps::SCREEN_TAP),
        a("screen_type", "Type text into the focused field or into node_id; submit=true presses enter. Returns the new screen.",
            obj(json!({"text": {"type": "string"}, "node_id": {"type": "integer"}, "submit": {"type": "boolean"}}), &["text"]),
            Risk::Sensitive, caps::SCREEN_TYPE),
        a("screen_scroll", "Scroll the screen (or a scrollable node). Returns the new screen.",
            obj(json!({"direction": {"type": "string", "enum": ["up", "down", "left", "right"]}, "node_id": {"type": "integer"}}), &["direction"]),
            Risk::Safe, caps::SCREEN_SCROLL),
        a("screen_key", "Press a system key: back, home, recents, notifications, enter. Returns the new screen.",
            obj(json!({"key": {"type": "string", "enum": ["back", "home", "recents", "notifications", "enter"]}}), &["key"]),
            Risk::Safe, caps::SCREEN_KEY),
    ]
}

// ---- GUI agent ----------------------------------------------------------------

pub(crate) const GUI_AGENT_PROMPT: &str = "You operate the phone's screen to complete the task below. \
Work in a loop: look at the screen, do ONE action, check the screen your action returns. \
Use app_open or open_url to get to the right place quickly. Use screen_shot only when elements are unclear. \
Never type passwords, codes or card numbers. If a login, payment, captcha or anything you are unsure about \
appears, stop and report. Do not send, confirm, buy or delete anything unless the task explicitly says so. \
When done, or stuck after a few attempts, answer with a short report: what you did, what is on screen now, what is left.";

pub(crate) struct PhoneUse(pub PhoneState);

#[async_trait]
impl Tool for PhoneUse {
    fn spec(&self) -> ToolSpec {
        spec("phone_use",
            "Hand a task to a background agent that uses the phone's screen like a person (open apps, tap, type, scroll). \
             Use it for anything no dedicated tool covers (\"find the cheapest flight on X\", \"turn on dark mode in Instagram\"). \
             Only one runs at a time. You get its report when it is done.",
            obj(json!({"task": {"type": "string", "description": "precise goal, incl. what NOT to do (e.g. don't pay)"},
                       "app": {"type": "string", "description": "app to start in, optional"}}), &["task"]),
            Risk::Sensitive, &["spawn", "main_only"])
    }
    async fn call(&self, args: Value, cx: ToolCtx) -> anyhow::Result<ToolOutput> {
        let task: String = arg(&args, "task")?;
        let app: Option<String> = opt_arg(&args, "app")?;
        if let Some(id) = self.0.gui_agent() {
            if cx.harness.agents().info(&id).is_some_and(|a| !a.status.is_terminal()) {
                anyhow::bail!("a phone task is already running ({id}); wait for it, steer it with agent_steer, or cancel it");
            }
        }
        let start = app.map(|a| format!("\nStart by opening: {a}")).unwrap_or_default();
        let id = cx
            .harness
            .agents()
            .spawn(&cx.harness, &cx.agent, catsy_harness::SpawnOptions {
                label: format!("📱 {}", task.chars().take(40).collect::<String>()),
                task: format!("{GUI_AGENT_PROMPT}\n\nTask: {task}{start}"),
                tools: Some(vec!["tag:screen".into(), "app_open".into(), "apps_list".into(), "open_url".into()]),
                model: None,
            })
            .await?;
        self.0.set_gui_agent(Some(id.clone()));
        Ok(ToolOutput::json(json!({"agent_id": id, "status": "running"})))
    }
}

/// Parse the host's screen.read result.
pub(crate) fn parse_screen(v: Value) -> anyhow::Result<Screen> {
    Ok(serde_json::from_value(v)?)
}
