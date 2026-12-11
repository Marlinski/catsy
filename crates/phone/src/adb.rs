//! A development host that drives a real Android phone over ADB (USB or Wi-Fi):
//! intents through `am`, screen through `uiautomator` + `input`, data through
//! content providers, state through `dumpsys`. It lets the whole agent run from
//! a laptop against a real phone before the Android app exists.
//!
//! Limits (vs. the real app): SMS can only be drafted, notification replies are
//! not possible, `input text` cannot type non-ASCII characters, screenshots are
//! not downscaled, and some content providers need extra shell permissions.

use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, bail};
use async_trait::async_trait;
use base64::Engine;
use catsy_harness::Harness;
use catsy_harness::host::HostBridge;
use catsy_harness::tool::{arg, opt_arg};
use serde_json::{Value, json};
use tokio::process::Command;

use crate::caps;
use crate::events;
use crate::screen::{Screen, ScreenNode};
use crate::web::url_encode;

pub struct AdbHost {
    serial: Option<String>,
    screen: Mutex<Option<Screen>>,
    size: Mutex<Option<(i32, i32)>>,
}

impl AdbHost {
    /// `serial`: a device from `adb devices` (None = the only connected device).
    pub fn new(serial: Option<String>) -> Self {
        Self { serial, screen: Mutex::new(None), size: Mutex::new(None) }
    }

    /// Serials of connected, authorized devices.
    pub async fn devices() -> anyhow::Result<Vec<String>> {
        let out = Command::new("adb").arg("devices").output().await.context("running adb")?;
        Ok(String::from_utf8_lossy(&out.stdout)
            .lines()
            .skip(1)
            .filter_map(|l| l.split_once('\t'))
            .filter(|(_, state)| state.trim() == "device")
            .map(|(s, _)| s.to_string())
            .collect())
    }

    async fn adb_raw(&self, args: &[&str]) -> anyhow::Result<Vec<u8>> {
        let mut cmd = Command::new("adb");
        if let Some(s) = &self.serial {
            cmd.args(["-s", s]);
        }
        let out = tokio::time::timeout(Duration::from_secs(30), cmd.args(args).output()).await.context("adb timed out")??;
        if !out.status.success() {
            bail!("adb {:?} failed: {}", args.first(), String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(out.stdout)
    }

    async fn shell(&self, cmd: &str) -> anyhow::Result<String> {
        let out = self.adb_raw(&["shell", cmd]).await?;
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    /// Start an activity; fails if `am` reports an error.
    async fn am_start(&self, args: &str) -> anyhow::Result<Value> {
        let out = self.shell(&format!("am start {args}")).await?;
        if out.contains("Error") || out.contains("Exception") {
            bail!("{}", out.trim());
        }
        Ok(json!({"ok": true}))
    }

    async fn screen_size(&self) -> anyhow::Result<(i32, i32)> {
        if let Some(s) = *self.size.lock().unwrap() {
            return Ok(s);
        }
        let out = self.shell("wm size").await?;
        let line = out.lines().filter(|l| l.contains("size:")).last().unwrap_or("");
        let dims = line.rsplit(':').next().unwrap_or("").trim();
        let (w, h) = dims.split_once('x').ok_or_else(|| anyhow::anyhow!("unexpected wm size output: {out}"))?;
        let s = (w.trim().parse()?, h.trim().parse()?);
        *self.size.lock().unwrap() = Some(s);
        Ok(s)
    }

    async fn read_screen(&self) -> anyhow::Result<Screen> {
        let out = self.shell("uiautomator dump /sdcard/catsy_ui.xml >/dev/null && cat /sdcard/catsy_ui.xml").await?;
        let screen = parse_uiautomator(&out);
        *self.screen.lock().unwrap() = Some(screen.clone());
        Ok(screen)
    }

    fn node_center(&self, id: u64) -> anyhow::Result<(i32, i32)> {
        let g = self.screen.lock().unwrap();
        let s = g.as_ref().ok_or_else(|| anyhow::anyhow!("read the screen first"))?;
        Ok(s.node(id as u32).ok_or_else(|| anyhow::anyhow!("no element [{id}] on the last screen"))?.center())
    }

    async fn content_query(&self, uri: &str, keys: &[&str], where_: Option<String>, sort: Option<&str>) -> anyhow::Result<Vec<BTreeMap<String, String>>> {
        let mut cmd = format!("content query --uri {uri} --projection {}", keys.join(":"));
        if let Some(w) = where_ {
            cmd.push_str(&format!(" --where {}", sh_quote(&w)));
        }
        if let Some(s) = sort {
            cmd.push_str(&format!(" --sort {}", sh_quote(s)));
        }
        let out = self.shell(&cmd).await?;
        if out.contains("Exception") || out.contains("Permission Denial") {
            bail!("the phone refused this query over adb: {}", out.lines().next().unwrap_or(""));
        }
        Ok(parse_content_rows(&out, keys))
    }

    /// Poll notifications and battery, pushing `notification` / `battery` events
    /// into the harness like the real app does.
    pub fn spawn_event_poller(self: std::sync::Arc<Self>, h: Harness, every: Duration) {
        let stop = h.shutdown_token();
        tokio::spawn(async move {
            let mut seen: HashSet<String> = HashSet::new();
            let mut first = true;
            let mut last_battery: Option<i64> = None;
            loop {
                if let Ok(out) = self.shell("dumpsys notification --noredact").await {
                    let notifs = parse_notifications(&out);
                    let keys: HashSet<String> = notifs.iter().filter_map(|n| n["key"].as_str().map(str::to_owned)).collect();
                    if !first {
                        for n in notifs.iter().filter(|n| n["key"].as_str().is_some_and(|k| !seen.contains(k))) {
                            if n["title"].as_str().unwrap_or("").is_empty() && n["text"].as_str().unwrap_or("").is_empty() {
                                continue;
                            }
                            let _ = h.external(events::NOTIFICATION, n.clone(), false).await;
                        }
                    }
                    seen = keys;
                    first = false;
                }
                if let Ok(out) = self.shell("dumpsys battery").await {
                    let (level, charging) = parse_battery(&out);
                    if let Some(l) = level {
                        if last_battery.is_none_or(|b| (b - l).abs() >= 5 || (l <= 15 && b != l)) {
                            let _ = h.external(events::BATTERY, json!({"level": l, "charging": charging}), false).await;
                            last_battery = Some(l);
                        }
                    }
                }
                tokio::select! {
                    _ = stop.cancelled() => break,
                    _ = tokio::time::sleep(every) => {}
                }
            }
        });
    }
}

#[async_trait]
impl HostBridge for AdbHost {
    fn capabilities(&self) -> Vec<String> {
        [
            caps::ALARM_SET, caps::TIMER_SET, caps::VIEW, caps::NAVIGATE, caps::SHARE, caps::COMPOSE,
            caps::CALENDAR_LIST, caps::CALENDAR_CREATE, caps::CONTACTS_SEARCH, caps::SMS_LIST, caps::CALL_PLACE,
            caps::CALLS_LIST, caps::NOTIFS_LIST, caps::APPS_LIST, caps::APP_LAUNCH, caps::DEVICE_STATUS, caps::DEVICE_SET,
            caps::MEDIA, caps::SCREEN_READ, caps::SCREEN_CAPTURE, caps::SCREEN_TAP, caps::SCREEN_TYPE, caps::SCREEN_SCROLL,
            caps::SCREEN_KEY,
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    async fn invoke(&self, capability: &str, a: Value) -> anyhow::Result<Value> {
        match capability {
            caps::ALARM_SET => {
                let hour: i64 = arg(&a, "hour")?;
                let minute: i64 = arg(&a, "minute")?;
                let label: String = opt_arg(&a, "label")?.unwrap_or_default();
                let days: Vec<i64> = opt_arg(&a, "days")?.unwrap_or_default();
                // Our days are 1=Monday..7=Sunday; Android's Calendar uses 1=Sunday..7=Saturday.
                let android_days: Vec<String> = days.iter().map(|d| ((d % 7) + 1).to_string()).collect();
                let mut cmd = format!(
                    "-a android.intent.action.SET_ALARM --ei android.intent.extra.alarm.HOUR {hour} --ei android.intent.extra.alarm.MINUTES {minute} --ez android.intent.extra.alarm.SKIP_UI true --es android.intent.extra.alarm.MESSAGE {}",
                    sh_quote(&label)
                );
                if !android_days.is_empty() {
                    cmd.push_str(&format!(" --eial android.intent.extra.alarm.DAYS {}", android_days.join(",")));
                }
                self.am_start(&cmd).await
            }
            caps::TIMER_SET => {
                let secs: i64 = arg(&a, "seconds")?;
                let label: String = opt_arg(&a, "label")?.unwrap_or_default();
                self.am_start(&format!(
                    "-a android.intent.action.SET_TIMER --ei android.intent.extra.alarm.LENGTH {secs} --ez android.intent.extra.alarm.SKIP_UI true --es android.intent.extra.alarm.MESSAGE {}",
                    sh_quote(&label)
                ))
                .await
            }
            caps::VIEW => {
                let url: String = arg(&a, "url")?;
                self.am_start(&format!("-a android.intent.action.VIEW -d {}", sh_quote(&url))).await
            }
            caps::NAVIGATE => {
                let dest: String = arg(&a, "destination")?;
                let mode = match opt_arg::<String>(&a, "mode")?.as_deref() {
                    Some("walking") => "w",
                    Some("bicycling") => "b",
                    Some("transit") => "r",
                    _ => "d",
                };
                let uri = format!("google.navigation:q={}&mode={mode}", url_encode(&dest));
                self.am_start(&format!("-a android.intent.action.VIEW -d {}", sh_quote(&uri))).await
            }
            caps::SHARE => {
                let text: String = arg(&a, "text")?;
                self.am_start(&format!(
                    "-a android.intent.action.SEND -t text/plain --es android.intent.extra.TEXT {}",
                    sh_quote(&text)
                ))
                .await
            }
            caps::COMPOSE => {
                let channel: String = arg(&a, "channel")?;
                let text: String = arg(&a, "text")?;
                let to: String = opt_arg(&a, "to")?.unwrap_or_default();
                match channel.as_str() {
                    "sms" => self.am_start(&format!(
                        "-a android.intent.action.SENDTO -d {} --es sms_body {}",
                        sh_quote(&format!("sms:{to}")),
                        sh_quote(&text)
                    ))
                    .await,
                    "whatsapp" => {
                        let digits: String = to.chars().filter(char::is_ascii_digit).collect();
                        let url = format!("https://wa.me/{digits}?text={}", url_encode(&text));
                        self.am_start(&format!("-a android.intent.action.VIEW -d {}", sh_quote(&url))).await
                    }
                    "telegram" => {
                        let url = format!("tg://msg?text={}", url_encode(&text));
                        self.am_start(&format!("-a android.intent.action.VIEW -d {}", sh_quote(&url))).await
                    }
                    "email" => {
                        let subject: String = opt_arg(&a, "subject")?.unwrap_or_default();
                        let url = format!("mailto:{to}?subject={}&body={}", url_encode(&subject), url_encode(&text));
                        self.am_start(&format!("-a android.intent.action.SENDTO -d {}", sh_quote(&url))).await
                    }
                    other => bail!("unknown channel {other}"),
                }
            }
            caps::CALL_PLACE => {
                let to: String = arg(&a, "to")?;
                self.am_start(&format!("-a android.intent.action.CALL -d {}", sh_quote(&format!("tel:{to}")))).await
            }
            caps::CONTACTS_SEARCH => {
                let q: String = arg(&a, "query")?;
                let limit: usize = opt_arg(&a, "limit")?.unwrap_or(10);
                let q = sql_like(&q);
                let rows = self
                    .content_query(
                        "content://com.android.contacts/data",
                        &["display_name", "mimetype", "data1"],
                        Some(format!("display_name LIKE '%{q}%' OR data1 LIKE '%{q}%'")),
                        None,
                    )
                    .await?;
                let mut by_name: BTreeMap<String, (Vec<String>, Vec<String>)> = BTreeMap::new();
                for r in rows {
                    let name = r.get("display_name").cloned().unwrap_or_default();
                    let mime = r.get("mimetype").cloned().unwrap_or_default();
                    let data = r.get("data1").cloned().unwrap_or_default();
                    let e = by_name.entry(name).or_default();
                    if mime.ends_with("phone_v2") && !e.0.contains(&data) {
                        e.0.push(data);
                    } else if mime.ends_with("email_v2") && !e.1.contains(&data) {
                        e.1.push(data);
                    }
                }
                let contacts: Vec<Value> = by_name
                    .into_iter()
                    .filter(|(_, (p, e))| !p.is_empty() || !e.is_empty())
                    .take(limit)
                    .map(|(n, (p, e))| json!({"name": n, "phones": p, "emails": e}))
                    .collect();
                Ok(json!({"contacts": contacts}))
            }
            caps::SMS_LIST => {
                let limit: usize = opt_arg(&a, "limit")?.unwrap_or(10).min(50);
                let mut conds = vec![];
                if let Some(f) = opt_arg::<String>(&a, "from")? {
                    conds.push(format!("address LIKE '%{}%'", sql_like(&f)));
                }
                if opt_arg::<bool>(&a, "unread_only")?.unwrap_or(false) {
                    conds.push("read=0".into());
                }
                let where_ = (!conds.is_empty()).then(|| conds.join(" AND "));
                let rows = self.content_query("content://sms/inbox", &["address", "date", "read", "body"], where_, Some("date DESC")).await?;
                let msgs: Vec<Value> = rows
                    .into_iter()
                    .take(limit)
                    .map(|r| {
                        json!({"from": r.get("address"), "text": r.get("body"), "time": ms_to_rfc3339(r.get("date")),
                               "read": r.get("read").map(|v| v == "1")})
                    })
                    .collect();
                Ok(json!({"messages": msgs}))
            }
            caps::CALLS_LIST => {
                let limit: usize = opt_arg(&a, "limit")?.unwrap_or(10).min(50);
                let rows =
                    self.content_query("content://call_log/calls", &["number", "name", "type", "date", "duration"], None, Some("date DESC")).await?;
                let calls: Vec<Value> = rows
                    .into_iter()
                    .take(limit)
                    .map(|r| {
                        let kind = match r.get("type").map(String::as_str) {
                            Some("1") => "incoming",
                            Some("2") => "outgoing",
                            Some("3") => "missed",
                            Some("5") => "rejected",
                            _ => "other",
                        };
                        json!({"number": r.get("number"), "name": r.get("name").filter(|n| n.as_str() != "NULL"),
                               "type": kind, "time": ms_to_rfc3339(r.get("date")), "duration": r.get("duration")})
                    })
                    .collect();
                Ok(json!({"calls": calls}))
            }
            caps::CALENDAR_LIST => {
                let now = chrono::Utc::now();
                let from = opt_arg::<String>(&a, "from")?.and_then(|s| parse_time(&s)).unwrap_or(now);
                let to = opt_arg::<String>(&a, "to")?.and_then(|s| parse_time(&s)).unwrap_or(from + chrono::Duration::days(7));
                let limit: usize = opt_arg(&a, "limit")?.unwrap_or(20);
                let mut w = format!("dtstart>={} AND dtstart<={} AND deleted=0", from.timestamp_millis(), to.timestamp_millis());
                if let Some(q) = opt_arg::<String>(&a, "query")? {
                    w.push_str(&format!(" AND title LIKE '%{}%'", sql_like(&q)));
                }
                let rows = self
                    .content_query("content://com.android.calendar/events", &["_id", "dtstart", "dtend", "allDay", "title", "eventLocation"], Some(w), Some("dtstart ASC"))
                    .await?;
                let events: Vec<Value> = rows
                    .into_iter()
                    .take(limit)
                    .map(|r| {
                        json!({"id": r.get("_id"), "title": r.get("title"), "start": ms_to_rfc3339(r.get("dtstart")),
                               "end": ms_to_rfc3339(r.get("dtend")), "all_day": r.get("allDay").map(|v| v == "1"),
                               "location": r.get("eventLocation").filter(|l| l.as_str() != "NULL")})
                    })
                    .collect();
                Ok(json!({"events": events}))
            }
            caps::CALENDAR_CREATE => {
                let title: String = arg(&a, "title")?;
                let start = parse_time(&arg::<String>(&a, "start")?).ok_or_else(|| anyhow::anyhow!("bad start time"))?;
                let end = opt_arg::<String>(&a, "end")?.and_then(|s| parse_time(&s)).unwrap_or(start + chrono::Duration::hours(1));
                let mut cmd = format!(
                    "-a android.intent.action.INSERT -d content://com.android.calendar/events --es title {} --el beginTime {} --el endTime {}",
                    sh_quote(&title),
                    start.timestamp_millis(),
                    end.timestamp_millis()
                );
                if let Some(l) = opt_arg::<String>(&a, "location")? {
                    cmd.push_str(&format!(" --es eventLocation {}", sh_quote(&l)));
                }
                if let Some(n) = opt_arg::<String>(&a, "notes")? {
                    cmd.push_str(&format!(" --es description {}", sh_quote(&n)));
                }
                self.am_start(&cmd).await?;
                Ok(json!({"ok": true, "note": "the calendar editor is open; the user must tap save (adb dev host limitation)"}))
            }
            caps::NOTIFS_LIST => {
                let out = self.shell("dumpsys notification --noredact").await?;
                let app = opt_arg::<String>(&a, "app")?.map(|s| s.to_lowercase());
                let limit: usize = opt_arg(&a, "limit")?.unwrap_or(15);
                let list: Vec<Value> = parse_notifications(&out)
                    .into_iter()
                    .filter(|n| !(n["title"].as_str().unwrap_or("").is_empty() && n["text"].as_str().unwrap_or("").is_empty()))
                    .filter(|n| {
                        app.as_ref().is_none_or(|w| {
                            n["app"].as_str().unwrap_or("").to_lowercase().contains(w) || n["package"].as_str().unwrap_or("").contains(w.as_str())
                        })
                    })
                    .take(limit)
                    .collect();
                Ok(json!({"notifications": list}))
            }
            caps::APPS_LIST => {
                let out = self.shell("pm list packages").await?;
                let q = opt_arg::<String>(&a, "query")?.map(|s| s.to_lowercase());
                let apps: Vec<Value> = out
                    .lines()
                    .filter_map(|l| l.strip_prefix("package:"))
                    .map(|p| (app_name(p), p.trim().to_string()))
                    .filter(|(name, _)| !name.is_empty())
                    .filter(|(name, pkg)| q.as_ref().is_none_or(|q| name.to_lowercase().contains(q) || pkg.contains(q.as_str())))
                    .map(|(name, pkg)| json!({"name": name, "package": pkg}))
                    .collect();
                Ok(json!({"apps": apps}))
            }
            caps::APP_LAUNCH => {
                let pkg: String = arg(&a, "package")?;
                if !pkg.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_') {
                    bail!("invalid package name");
                }
                let out = self.shell(&format!("monkey -p {pkg} -c android.intent.category.LAUNCHER 1")).await?;
                if out.contains("No activities found") {
                    bail!("{pkg} has no launchable activity");
                }
                Ok(json!({"ok": true}))
            }
            caps::DEVICE_STATUS => {
                let battery = self.shell("dumpsys battery").await.unwrap_or_default();
                let (level, charging) = parse_battery(&battery);
                let focus = self.shell("dumpsys window | grep -E 'mCurrentFocus|mFocusedApp' | head -2").await.unwrap_or_default();
                let wifi = self.shell("dumpsys wifi | grep -m1 'Wi-Fi is'").await.unwrap_or_default();
                let dnd = self.shell("settings get global zen_mode").await.unwrap_or_default();
                Ok(json!({
                    "battery": level, "charging": charging,
                    "network": if wifi.contains("enabled") { "wifi" } else { "mobile or offline" },
                    "dnd": dnd.trim() != "0" && !dnd.trim().is_empty(),
                    "foreground_app": parse_focus(&focus).map(|p| app_name(&p)),
                }))
            }
            caps::DEVICE_SET => {
                let setting: String = arg(&a, "setting")?;
                let v = a.get("value").cloned().unwrap_or(Value::Null);
                let on = matches!(&v, Value::Bool(true)) || matches!(v.as_str(), Some("on" | "true" | "enable" | "1"));
                let pct = v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim_end_matches('%').parse().ok())).unwrap_or(50.0).clamp(0.0, 100.0);
                let cmd = match setting.as_str() {
                    "wifi" => format!("svc wifi {}", if on { "enable" } else { "disable" }),
                    "bluetooth" => format!("svc bluetooth {}", if on { "enable" } else { "disable" }),
                    "dnd" => format!("cmd notification set_dnd {}", if on { "on" } else { "off" }),
                    "volume" => format!("cmd media_session volume --stream 3 --set {}", (pct * 15.0 / 100.0).round() as i64),
                    "brightness" => format!(
                        "settings put system screen_brightness_mode 0; settings put system screen_brightness {}",
                        (pct * 255.0 / 100.0).round() as i64
                    ),
                    "ringer" => format!(
                        "cmd audio set-ringer-mode {}",
                        match v.as_str() {
                            Some("silent") => "SILENT",
                            Some("vibrate") => "VIBRATE",
                            _ => "NORMAL",
                        }
                    ),
                    "flashlight" => bail!("the flashlight cannot be controlled over adb"),
                    other => bail!("unknown setting {other}"),
                };
                self.shell(&cmd).await?;
                Ok(json!({"ok": true}))
            }
            caps::MEDIA => {
                let action: String = arg(&a, "action")?;
                if action == "now_playing" {
                    let out = self.shell("dumpsys media_session | grep -m1 'metadata:'").await?;
                    let desc = out.split("description=").nth(1).unwrap_or("").trim().to_string();
                    return Ok(json!({"ok": true, "now_playing": if desc.is_empty() { Value::Null } else { json!(desc) }}));
                }
                let key = match action.as_str() {
                    "play" => "play",
                    "pause" => "pause",
                    "toggle" => "play-pause",
                    "next" => "next",
                    "previous" => "previous",
                    other => bail!("unknown media action {other}"),
                };
                self.shell(&format!("cmd media_session dispatch {key}")).await?;
                Ok(json!({"ok": true}))
            }
            caps::SCREEN_READ => Ok(serde_json::to_value(self.read_screen().await?)?),
            caps::SCREEN_CAPTURE => {
                let png = self.adb_raw(&["exec-out", "screencap", "-p"]).await?;
                let (w, h) = png_size(&png).unwrap_or((0, 0));
                Ok(json!({"png_base64": base64::engine::general_purpose::STANDARD.encode(&png), "width": w, "height": h}))
            }
            caps::SCREEN_TAP => {
                let (x, y) = match a.get("node_id").and_then(Value::as_u64) {
                    Some(id) => self.node_center(id)?,
                    None => (arg(&a, "x")?, arg(&a, "y")?),
                };
                self.shell(&format!("input tap {x} {y}")).await?;
                Ok(json!({"ok": true}))
            }
            caps::SCREEN_TYPE => {
                let text: String = arg(&a, "text")?;
                if let Some(id) = a.get("node_id").and_then(Value::as_u64) {
                    let (x, y) = self.node_center(id)?;
                    self.shell(&format!("input tap {x} {y}")).await?;
                    tokio::time::sleep(Duration::from_millis(300)).await;
                }
                if !text.is_ascii() {
                    bail!("the adb dev host can only type ASCII text (Android `input text` limitation)");
                }
                self.shell(&format!("input text {}", sh_quote(&text.replace(' ', "%s")))).await?;
                if opt_arg::<bool>(&a, "submit")?.unwrap_or(false) {
                    self.shell("input keyevent KEYCODE_ENTER").await?;
                }
                Ok(json!({"ok": true}))
            }
            caps::SCREEN_SCROLL => {
                let dir: String = arg(&a, "direction")?;
                let (w, h) = self.screen_size().await?;
                let (cx, cy) = match a.get("node_id").and_then(Value::as_u64) {
                    Some(id) => self.node_center(id)?,
                    None => (w / 2, h / 2),
                };
                let (dx, dy) = (w / 3, h / 4);
                // "down" = see what's below = finger moves up.
                let (x1, y1, x2, y2) = match dir.as_str() {
                    "down" => (cx, cy + dy, cx, cy - dy),
                    "up" => (cx, cy - dy, cx, cy + dy),
                    "right" => (cx + dx, cy, cx - dx, cy),
                    "left" => (cx - dx, cy, cx + dx, cy),
                    other => bail!("unknown direction {other}"),
                };
                self.shell(&format!("input swipe {x1} {y1} {x2} {y2} 300")).await?;
                Ok(json!({"ok": true}))
            }
            caps::SCREEN_KEY => {
                let key: String = arg(&a, "key")?;
                let cmd = match key.as_str() {
                    "back" => "input keyevent KEYCODE_BACK",
                    "home" => "input keyevent KEYCODE_HOME",
                    "recents" => "input keyevent KEYCODE_APP_SWITCH",
                    "enter" => "input keyevent KEYCODE_ENTER",
                    "notifications" => "cmd statusbar expand-notifications",
                    other => bail!("unknown key {other}"),
                };
                self.shell(cmd).await?;
                Ok(json!({"ok": true}))
            }
            other => bail!("capability {other} is not supported by the adb host"),
        }
    }
}

// ---- helpers (pure, unit-tested) ------------------------------------------------

/// Quote for the remote POSIX shell.
pub fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

fn sql_like(s: &str) -> String {
    s.chars().filter(|c| !"%_\\;".contains(*c)).collect::<String>().replace('\'', "''")
}

fn parse_time(s: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    if let Ok(d) = chrono::DateTime::parse_from_rfc3339(s) {
        return Some(d.with_timezone(&chrono::Utc));
    }
    for f in ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M"] {
        if let Ok(n) = chrono::NaiveDateTime::parse_from_str(s, f) {
            return n.and_local_timezone(chrono::Local).earliest().map(|d| d.with_timezone(&chrono::Utc));
        }
    }
    chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d")
        .ok()
        .and_then(|d| d.and_hms_opt(0, 0, 0))
        .and_then(|n| n.and_local_timezone(chrono::Local).earliest())
        .map(|d| d.with_timezone(&chrono::Utc))
}

fn ms_to_rfc3339(ms: Option<&String>) -> Value {
    ms.and_then(|m| m.parse::<i64>().ok())
        .and_then(chrono::DateTime::from_timestamp_millis)
        .map(|d| json!(d.with_timezone(&chrono::Local).to_rfc3339()))
        .unwrap_or(Value::Null)
}

/// Parse `content query` output: `Row: 0 key1=v1, key2=v2, body=text, with, commas`.
/// Keys must be given in projection order; the last key takes the rest of the line.
pub fn parse_content_rows(out: &str, keys: &[&str]) -> Vec<BTreeMap<String, String>> {
    let mut rows = vec![];
    let mut current = String::new();
    let flush = |line: &str, rows: &mut Vec<BTreeMap<String, String>>| {
        let Some(rest) = line.strip_prefix("Row: ") else { return };
        let rest = rest.split_once(' ').map(|(_, r)| r).unwrap_or("");
        let mut row = BTreeMap::new();
        let mut positions = vec![];
        let mut from = 0;
        for (i, k) in keys.iter().enumerate() {
            let pat = if i == 0 { format!("{k}=") } else { format!(", {k}=") };
            if let Some(p) = rest[from..].find(&pat) {
                positions.push((k, from + p, from + p + pat.len()));
                from = from + p + pat.len();
            }
        }
        for (i, (k, _, vstart)) in positions.iter().enumerate() {
            let vend = positions.get(i + 1).map(|(_, s, _)| *s).unwrap_or(rest.len());
            row.insert(k.to_string(), rest[*vstart..vend].trim_end().to_string());
        }
        rows.push(row);
    };
    for line in out.lines() {
        if line.starts_with("Row: ") {
            if !current.is_empty() {
                flush(&current, &mut rows);
            }
            current = line.to_string();
        } else if !current.is_empty() {
            // multi-line values (SMS bodies)
            current.push('\n');
            current.push_str(line);
        }
    }
    if !current.is_empty() {
        flush(&current, &mut rows);
    }
    rows
}

/// Parse a `uiautomator dump` XML into a Screen.
pub fn parse_uiautomator(xml: &str) -> Screen {
    let mut screen = Screen::default();
    let mut id = 0;
    for chunk in xml.split("<node ").skip(1) {
        let attrs_end = chunk.find('>').unwrap_or(chunk.len());
        let attrs = parse_attrs(&chunk[..attrs_end]);
        let get = |k: &str| attrs.get(k).cloned().unwrap_or_default();
        let bounds = parse_bounds(&get("bounds"));
        if bounds[2] <= bounds[0] || bounds[3] <= bounds[1] {
            continue;
        }
        if screen.package.is_empty() {
            screen.package = get("package");
        }
        id += 1;
        screen.nodes.push(ScreenNode {
            id,
            text: get("text"),
            desc: get("content-desc"),
            res_id: get("resource-id"),
            class: get("class"),
            bounds,
            clickable: get("clickable") == "true" || get("long-clickable") == "true",
            editable: get("class").ends_with("EditText"),
            scrollable: get("scrollable") == "true",
            checked: (get("checkable") == "true").then(|| get("checked") == "true"),
            focused: get("focused") == "true",
            password: get("password") == "true",
        });
    }
    screen
}

fn parse_attrs(s: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut rest = s;
    while let Some(eq) = rest.find("=\"") {
        let key = rest[..eq].trim().rsplit(' ').next().unwrap_or("").to_string();
        let after = &rest[eq + 2..];
        let Some(end) = after.find('"') else { break };
        out.insert(key, xml_unescape(&after[..end]));
        rest = &after[end + 1..];
    }
    out
}

fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&#10;", "\n").replace("&amp;", "&")
}

fn parse_bounds(b: &str) -> [i32; 4] {
    let nums: Vec<i32> = b.split(|c: char| !c.is_ascii_digit() && c != '-').filter(|s| !s.is_empty()).filter_map(|s| s.parse().ok()).collect();
    if nums.len() == 4 { [nums[0], nums[1], nums[2], nums[3]] } else { [0; 4] }
}

/// Parse `dumpsys notification --noredact` into notification records.
pub fn parse_notifications(out: &str) -> Vec<Value> {
    let mut list = vec![];
    for chunk in out.split("NotificationRecord(").skip(1) {
        let head = chunk.lines().next().unwrap_or("");
        let pkg = head.split("pkg=").nth(1).and_then(|r| r.split_whitespace().next()).unwrap_or("").to_string();
        let key = chunk.split("key=").nth(1).and_then(|r| r.split_whitespace().next()).unwrap_or("").trim_end_matches(':').to_string();
        let extra = |name: &str| -> String {
            chunk
                .lines()
                .find(|l| l.trim_start().starts_with(&format!("{name}=")))
                .map(|l| {
                    let v = l.trim_start()[name.len() + 1..].trim();
                    let v = v.strip_prefix("String (").or_else(|| v.strip_prefix("SpannableString (")).map(|x| x.trim_end_matches(')')).unwrap_or(v);
                    if v == "null" { String::new() } else { v.to_string() }
                })
                .unwrap_or_default()
        };
        if pkg.is_empty() || key.is_empty() {
            continue;
        }
        let title = extra("android.title");
        let text = {
            let big = extra("android.bigText");
            if big.is_empty() { extra("android.text") } else { big }
        };
        list.push(json!({"key": key, "package": pkg, "app": app_name(&pkg), "title": title, "text": text,
                         "can_reply": chunk.contains("RemoteInput") || chunk.contains("remoteInputs")}));
    }
    list
}

fn parse_battery(out: &str) -> (Option<i64>, bool) {
    let mut level = None;
    let mut charging = false;
    for l in out.lines().map(str::trim) {
        if let Some(v) = l.strip_prefix("level:") {
            level = v.trim().parse().ok();
        }
        if (l.starts_with("AC powered:") || l.starts_with("USB powered:") || l.starts_with("Wireless powered:")) && l.ends_with("true") {
            charging = true;
        }
    }
    (level, charging)
}

fn parse_focus(out: &str) -> Option<String> {
    let l = out.lines().find(|l| l.contains("mCurrentFocus") || l.contains("mFocusedApp"))?;
    let pkg = l.split_whitespace().find_map(|t| t.split_once('/').map(|(p, _)| p.trim_start_matches('{').to_string()))?;
    Some(pkg)
}

fn png_size(png: &[u8]) -> Option<(u32, u32)> {
    if png.len() < 24 || &png[1..4] != b"PNG" {
        return None;
    }
    Some((u32::from_be_bytes(png[16..20].try_into().ok()?), u32::from_be_bytes(png[20..24].try_into().ok()?)))
}

/// Human name for a package (known apps, else the last meaningful component).
pub fn app_name(pkg: &str) -> String {
    const KNOWN: &[(&str, &str)] = &[
        ("com.whatsapp", "WhatsApp"), ("org.telegram.messenger", "Telegram"), ("com.instagram.android", "Instagram"),
        ("com.facebook.katana", "Facebook"), ("com.facebook.orca", "Messenger"), ("com.spotify.music", "Spotify"),
        ("com.google.android.youtube", "YouTube"), ("com.google.android.gm", "Gmail"), ("com.google.android.apps.maps", "Maps"),
        ("com.android.chrome", "Chrome"), ("com.google.android.apps.messaging", "Messages"), ("com.google.android.dialer", "Phone"),
        ("com.google.android.deskclock", "Clock"), ("com.google.android.calendar", "Calendar"), ("com.google.android.apps.photos", "Photos"),
        ("com.android.settings", "Settings"), ("com.google.android.contacts", "Contacts"), ("com.google.android.GoogleCamera", "Camera"),
        ("com.netflix.mediaclient", "Netflix"), ("com.ubercab", "Uber"), ("com.snapchat.android", "Snapchat"),
        ("com.zhiliaoapp.musically", "TikTok"), ("com.twitter.android", "X"), ("com.discord", "Discord"), ("com.slack", "Slack"),
        ("com.android.vending", "Play Store"), ("fr.sncf.oui", "SNCF Connect"), ("com.deliveroo.orderapp", "Deliveroo"),
        ("com.ubercab.eats", "Uber Eats"), ("com.airbnb.android", "Airbnb"), ("com.google.android.keep", "Keep"),
        ("com.samsung.android.messaging", "Messages"), ("com.sec.android.app.clockpackage", "Clock"),
    ];
    let pkg = pkg.trim();
    if let Some((_, n)) = KNOWN.iter().find(|(p, _)| *p == pkg) {
        return n.to_string();
    }
    let skip = ["com", "android", "google", "apps", "app", "org", "net", "fr", "io", "mobile", "client"];
    let part = pkg.split('.').rev().find(|p| !skip.contains(p) && p.len() > 1).unwrap_or(pkg);
    let mut c = part.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_content_rows_with_commas_and_newlines() {
        let out = "Row: 0 address=+33612345678, date=1765370000000, read=0, body=Coucou, tu viens ce soir ?\nBisous\nRow: 1 address=SNCF, date=1765360000000, read=1, body=Votre train, voiture 12";
        let rows = parse_content_rows(out, &["address", "date", "read", "body"]);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["address"], "+33612345678");
        assert_eq!(rows[0]["body"], "Coucou, tu viens ce soir ?\nBisous");
        assert_eq!(rows[1]["body"], "Votre train, voiture 12");
    }

    #[test]
    fn parses_uiautomator_dump() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8' standalone='yes' ?><hierarchy rotation="0"><node index="0" text="" resource-id="" class="android.widget.FrameLayout" package="com.whatsapp" content-desc="" checkable="false" checked="false" clickable="false" enabled="true" focusable="false" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[0,0][1080,2400]"><node index="0" text="Maman &amp; Papa" resource-id="com.whatsapp:id/conversations_row_contact_name" class="android.widget.TextView" package="com.whatsapp" content-desc="" checkable="false" checked="false" clickable="true" enabled="true" focusable="true" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[200,300][800,360]" /><node index="1" text="" resource-id="com.whatsapp:id/send" class="android.widget.ImageButton" package="com.whatsapp" content-desc="Envoyer" checkable="false" checked="false" clickable="true" enabled="true" focusable="true" focused="false" scrollable="false" long-clickable="false" password="false" selected="false" bounds="[950,2200][1050,2300]" /><node index="2" text="" class="android.view.View" package="com.whatsapp" bounds="[0,0][0,0]" /></node></hierarchy>"#;
        let s = parse_uiautomator(xml);
        assert_eq!(s.package, "com.whatsapp");
        assert_eq!(s.nodes.len(), 3, "zero-size nodes are dropped");
        assert_eq!(s.nodes[1].text, "Maman & Papa");
        assert_eq!(s.nodes[2].desc, "Envoyer");
        assert_eq!(s.nodes[2].center(), (1000, 2250));
    }

    #[test]
    fn parses_notifications() {
        let out = "  NotificationRecord(0x0abc: pkg=com.whatsapp user=UserHandle{0} id=1 tag=null importance=4 key=0|com.whatsapp|1|null|10123: Notification(channel=msg))\n      uid=10123 userId=0\n      extras={\n        android.title=String (Maman)\n        android.text=String (Tu manges ce soir ?)\n      }\n      remoteInputs\n  NotificationRecord(0x0def: pkg=android user=UserHandle{0} id=2 tag=null key=0|android|2|null|1000: Notification())\n        android.title=null\n";
        let n = parse_notifications(out);
        assert_eq!(n[0]["key"], "0|com.whatsapp|1|null|10123");
        assert_eq!(n[0]["app"], "WhatsApp");
        assert_eq!(n[0]["title"], "Maman");
        assert_eq!(n[0]["text"], "Tu manges ce soir ?");
        assert_eq!(n[0]["can_reply"], true);
        assert_eq!(n[1]["title"], "");
    }

    #[test]
    fn small_parsers() {
        assert_eq!(parse_battery("  AC powered: false\n  USB powered: true\n  level: 57\n"), (Some(57), true));
        assert_eq!(
            parse_focus("  mCurrentFocus=Window{1a2b u0 com.spotify.music/com.spotify.music.MainActivity}").as_deref(),
            Some("com.spotify.music")
        );
        assert_eq!(app_name("com.whatsapp"), "WhatsApp");
        assert_eq!(app_name("com.revolut.revolut"), "Revolut");
        assert_eq!(sh_quote("it's"), r#"'it'"'"'s'"#);
        assert_eq!(sql_like("O'Neil%"), "O''Neil");
    }
}
