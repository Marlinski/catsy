//! The host contract: capability names, their arguments and results. Every host
//! (Kotlin app, ADB dev host, fake) implements a subset of these; the phone
//! plugin only registers tools whose capability the host reports.
//!
//! Arguments and results are JSON. Times are RFC3339 strings, durations seconds.

/// `{hour, minute, label?, days?: [1-7]}` → `{ok}`
pub const ALARM_SET: &str = "intent.alarm.set";
/// `{seconds, label?}` → `{ok}`
pub const TIMER_SET: &str = "intent.timer.set";
/// `{url}` → `{ok}` (web pages and deep links)
pub const VIEW: &str = "intent.view";
/// `{destination, mode?: driving|walking|bicycling|transit}` → `{ok}`
pub const NAVIGATE: &str = "intent.navigate";
/// `{text, title?}` → `{ok}` (share sheet)
pub const SHARE: &str = "intent.share";
/// `{channel: sms|whatsapp|email|telegram, to?, subject?, text}` → `{ok}`: opens a pre-filled draft
pub const COMPOSE: &str = "intent.compose";

/// `{from?, to?, query?, limit?}` → `{events: [{id, title, start, end, location, all_day, calendar}]}`
pub const CALENDAR_LIST: &str = "calendar.list";
/// `{title, start, end?, location?, notes?, all_day?}` → `{id}`
pub const CALENDAR_CREATE: &str = "calendar.create";

/// `{query, limit?}` → `{contacts: [{name, phones: [..], emails: [..]}]}`
pub const CONTACTS_SEARCH: &str = "contacts.search";

/// `{from?, limit?, unread_only?}` → `{messages: [{from, name?, text, time, read, thread}]}`
pub const SMS_LIST: &str = "sms.list";
/// `{to: number, text}` → `{ok}`
pub const SMS_SEND: &str = "sms.send";
/// `{to: number}` → `{ok}`
pub const CALL_PLACE: &str = "call.place";
/// `{limit?}` → `{calls: [{number, name?, type: incoming|outgoing|missed, time, duration}]}`
pub const CALLS_LIST: &str = "calls.list";

/// `{app?, limit?}` → `{notifications: [{key, app, package, title, text, time, can_reply}]}`
pub const NOTIFS_LIST: &str = "notifications.list";
/// `{key, text}` → `{ok}` (inline reply through the notification's RemoteInput)
pub const NOTIF_REPLY: &str = "notifications.reply";
/// `{key}` → `{ok}`
pub const NOTIF_DISMISS: &str = "notifications.dismiss";

/// `{query?}` → `{apps: [{name, package}]}`
pub const APPS_LIST: &str = "apps.list";
/// `{package}` → `{ok}`
pub const APP_LAUNCH: &str = "apps.launch";

/// `{}` → `{battery, charging, network, volume, dnd, screen_on, foreground_app, next_alarm?}`
pub const DEVICE_STATUS: &str = "device.status";
/// `{setting: wifi|bluetooth|flashlight|dnd|volume|brightness|ringer, value}` → `{ok, note?}`
pub const DEVICE_SET: &str = "device.set";
/// `{action: play|pause|toggle|next|previous|now_playing}` → `{ok, now_playing?}`
pub const MEDIA: &str = "media.control";
/// `{}` → `{lat, lon, accuracy_m, address?}`
pub const LOCATION: &str = "location.get";
/// `{action: get|set, text?}` → `{text?}`
pub const CLIPBOARD: &str = "clipboard";
/// `{limit?}` → `{photos: [{uri, time, width, height}]}`
pub const PHOTOS_RECENT: &str = "media.photos";

/// `{}` → `{package, nodes: [ScreenNode]}` (accessibility tree of the foreground window)
pub const SCREEN_READ: &str = "screen.read";
/// `{max_side?}` → `{png_base64, width, height}`
pub const SCREEN_CAPTURE: &str = "screen.capture";
/// `{x, y}` or `{node_id}` (node ids from the last screen.read) → `{ok}`
pub const SCREEN_TAP: &str = "screen.tap";
/// `{text, node_id?, submit?}` → `{ok}`
pub const SCREEN_TYPE: &str = "screen.type";
/// `{direction: up|down|left|right, node_id?}` → `{ok}`
pub const SCREEN_SCROLL: &str = "screen.scroll";
/// `{key: back|home|recents|notifications|enter}` → `{ok}`
pub const SCREEN_KEY: &str = "screen.key";

/// Events the host pushes with `Harness::external(name, data, deliver)`.
pub mod events {
    /// `{key, app, package, title, text, time, can_reply}`
    pub const NOTIFICATION: &str = "notification";
    pub const NOTIFICATION_REMOVED: &str = "notification_removed";
    /// `{from, name?, text}`
    pub const SMS_RECEIVED: &str = "sms_received";
    /// `{number, name?}`
    pub const CALL_INCOMING: &str = "call_incoming";
    pub const CALL_ENDED: &str = "call_ended";
    /// `{level, charging}`
    pub const BATTERY: &str = "battery";
    /// `{on}`
    pub const SCREEN: &str = "screen";
    /// `{package, app}`
    pub const APP_OPENED: &str = "app_opened";
    /// `{status...}` same shape as DEVICE_STATUS
    pub const DEVICE_STATE: &str = "device_state";
}
