use std::sync::Arc;
use std::time::Duration;

use catsy_harness::host::HostPlugin;
use catsy_harness::llm::{AssistantTurn, LlmPlugin, ModelRequest, Role, ScriptedLlm};
use catsy_harness::plugins::{AgentTools, Permissions};
use catsy_harness::{Event, EventKind, Harness, MAIN_AGENT};
use catsy_phone::fake::FakeHost;
use catsy_phone::{PhonePlugin, caps};
use serde_json::{Value, json};
use tokio::sync::broadcast;

fn last(req: &ModelRequest) -> (Role, String) {
    req.messages.last().map(|m| (m.role, m.content.clone())).unwrap_or((Role::User, String::new()))
}

fn host() -> FakeHost {
    FakeHost::new()
        .reply(caps::CONTACTS_SEARCH, json!({"contacts": [
            {"name": "Maman", "phones": ["+33611111111"], "emails": []},
            {"name": "Maman Chloé", "phones": ["+33622222222"], "emails": []},
            {"name": "Paul Martin", "phones": ["+33633333333"], "emails": []},
            {"name": "Paul Durand", "phones": ["+33644444444"], "emails": []}
        ]}))
        .on(caps::CONTACTS_SEARCH, |a| {
            let q = a["query"].as_str().unwrap_or("").to_lowercase();
            let all = [("Maman", "+33611111111"), ("Maman Chloé", "+33622222222"), ("Paul Martin", "+33633333333"), ("Paul Durand", "+33644444444")];
            let hits: Vec<Value> = all
                .iter()
                .filter(|(n, _)| n.to_lowercase().contains(&q))
                .map(|(n, p)| json!({"name": n, "phones": [p], "emails": []}))
                .collect();
            Ok(json!({"contacts": hits}))
        })
        .ok(&[caps::SMS_SEND, caps::SCREEN_TAP, caps::SCREEN_TYPE, caps::APP_LAUNCH])
        .reply(caps::DEVICE_STATUS, json!({"battery": 42, "charging": false, "network": "wifi", "foreground_app": "Spotify"}))
        .reply(caps::APPS_LIST, json!({"apps": [{"name": "WhatsApp", "package": "com.whatsapp"}, {"name": "Spotify", "package": "com.spotify.music"}]}))
        .reply(caps::SCREEN_READ, json!({"package": "com.whatsapp", "nodes": [
            {"id": 1, "text": "Maman", "class": "android.widget.TextView", "clickable": true, "bounds": [0, 100, 500, 200]},
            {"id": 2, "text": "", "class": "android.widget.EditText", "editable": true, "focused": true, "bounds": [0, 2200, 900, 2300]},
            {"id": 3, "desc": "Envoyer", "class": "android.widget.ImageButton", "clickable": true, "bounds": [950, 2200, 1050, 2300]},
            {"id": 4, "text": "", "class": "android.widget.EditText", "editable": true, "password": true, "bounds": [0, 500, 900, 600]}
        ]}))
}

async fn build(dir: &std::path::Path, host: Arc<FakeHost>, llm: ScriptedLlm) -> Harness {
    Harness::builder(dir)
        .plugin(LlmPlugin::new(llm))
        .plugin(Permissions::default())
        .plugin(AgentTools)
        .plugin(HostPlugin::new(host))
        .plugin(PhonePlugin::without_web())
        .build()
        .await
        .unwrap()
}

async fn wait_for(rx: &mut broadcast::Receiver<Arc<Event>>, what: &str, pred: impl Fn(&Event) -> bool) -> Arc<Event> {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let ev = rx.recv().await.unwrap();
            if pred(&ev) {
                return ev;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"))
}

fn reply(ev: &Event) -> Option<String> {
    match &ev.kind {
        EventKind::AssistantMessage { text, tool_calls } if ev.is_for(MAIN_AGENT) && tool_calls.is_empty() => Some(text.clone()),
        _ => None,
    }
}

/// Model: call `tool(args)` once, then echo the tool result.
fn one_call(tool: &'static str, args: Value) -> ScriptedLlm {
    ScriptedLlm::new(move |req| match last(req) {
        (Role::Tool, c) => AssistantTurn::text(c),
        _ => AssistantTurn::call(tool, args.clone()),
    })
}

#[tokio::test]
async fn only_supported_capabilities_become_tools_and_context_is_in_the_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let llm = ScriptedLlm::new(|req| {
        assert!(req.context.contains("battery 42%"), "{}", req.context);
        assert!(req.context.contains("user is in Spotify"));
        let names: Vec<_> = req.tools.iter().map(|t| t.name.as_str()).collect();
        assert!(names.contains(&"sms_send") && names.contains(&"screen_tap") && names.contains(&"phone_use"));
        assert!(!names.contains(&"call_place"), "host has no call.place");
        assert!(!names.contains(&"screen_shot"), "host has no screen.capture");
        AssistantTurn::text("ok")
    });
    let h = build(dir.path(), Arc::new(host()), llm).await;
    let mut rx = h.subscribe();
    h.send_user_message("hi").await.unwrap();
    assert_eq!(reply(&*wait_for(&mut rx, "reply", |e| reply(e).is_some()).await).unwrap(), "ok");
}

#[tokio::test]
async fn sms_to_a_contact_name_shows_the_resolved_number_before_sending() {
    let dir = tempfile::tempdir().unwrap();
    let fake = Arc::new(host());
    let h = build(dir.path(), fake.clone(), one_call("sms_send", json!({"to": "maman", "text": "j'arrive"}))).await;
    let mut rx = h.subscribe();
    h.send_user_message("dis à maman que j'arrive").await.unwrap();
    let ev = wait_for(&mut rx, "approval", |e| matches!(e.kind, EventKind::ApprovalRequested { .. })).await;
    let EventKind::ApprovalRequested { request_id, detail, .. } = &ev.kind else { unreachable!() };
    assert!(detail.contains("+33611111111") && detail.contains("Maman"), "{detail}");
    assert!(fake.invoked(caps::SMS_SEND).is_empty(), "nothing sent before approval");
    h.approvals().resolve(&h, request_id, true).await.unwrap();
    wait_for(&mut rx, "reply", |e| reply(e).is_some()).await;
    let sent = fake.invoked(caps::SMS_SEND);
    assert_eq!(sent, vec![json!({"to": "+33611111111", "text": "j'arrive"})], "internal fields are stripped");
}

#[tokio::test]
async fn ambiguous_contacts_are_sent_back_to_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let fake = Arc::new(host());
    let h = build(dir.path(), fake.clone(), one_call("sms_send", json!({"to": "Paul", "text": "salut"}))).await;
    let mut rx = h.subscribe();
    h.send_user_message("écris à Paul").await.unwrap();
    let r = reply(&*wait_for(&mut rx, "reply", |e| reply(e).is_some()).await).unwrap();
    assert!(r.contains("Paul Martin") && r.contains("Paul Durand"), "{r}");
    assert!(fake.invoked(caps::SMS_SEND).is_empty());
}

#[tokio::test]
async fn tapping_a_send_button_needs_approval_but_other_taps_do_not() {
    let dir = tempfile::tempdir().unwrap();
    let fake = Arc::new(host());
    let llm = ScriptedLlm::new(|req| {
        let tools_done = req.messages.iter().filter(|m| m.role == Role::Tool).count();
        match tools_done {
            0 => AssistantTurn::call("screen_read", json!({})),
            1 => AssistantTurn::call("screen_tap", json!({"node_id": 1})),
            2 => AssistantTurn::call("screen_tap", json!({"node_id": 3})),
            _ => AssistantTurn::text(last(req).1),
        }
    });
    let h = build(dir.path(), fake.clone(), llm).await;
    let mut rx = h.subscribe();
    h.send_user_message("open maman's chat and send").await.unwrap();
    let ev = wait_for(&mut rx, "approval", |e| matches!(e.kind, EventKind::ApprovalRequested { .. })).await;
    let EventKind::ApprovalRequested { request_id, title, .. } = &ev.kind else { unreachable!() };
    assert_eq!(title, "Let Catsy tap “Envoyer” in com.whatsapp?");
    assert_eq!(fake.invoked(caps::SCREEN_TAP), vec![json!({"node_id": 1})], "the harmless tap went through");
    h.approvals().resolve(&h, request_id, false).await.unwrap();
    let r = reply(&*wait_for(&mut rx, "reply", |e| reply(e).is_some()).await).unwrap();
    assert!(r.contains("declined"));
    assert_eq!(fake.invoked(caps::SCREEN_TAP).len(), 1);
}

#[tokio::test]
async fn never_types_into_password_fields() {
    let dir = tempfile::tempdir().unwrap();
    let fake = Arc::new(host());
    let llm = ScriptedLlm::new(|req| match req.messages.iter().filter(|m| m.role == Role::Tool).count() {
        0 => AssistantTurn::call("screen_read", json!({})),
        1 => AssistantTurn::call("screen_type", json!({"node_id": 4, "text": "hunter2"})),
        _ => AssistantTurn::text(last(req).1),
    });
    let h = build(dir.path(), fake.clone(), llm).await;
    let mut rx = h.subscribe();
    h.send_user_message("log me in").await.unwrap();
    let r = reply(&*wait_for(&mut rx, "reply", |e| reply(e).is_some()).await).unwrap();
    assert!(r.contains("password"), "{r}");
    assert!(fake.invoked(caps::SCREEN_TYPE).is_empty());
}

#[tokio::test]
async fn app_open_matches_names_and_returns_the_new_screen() {
    let dir = tempfile::tempdir().unwrap();
    let fake = Arc::new(host());
    let h = build(dir.path(), fake.clone(), one_call("app_open", json!({"app": "whatsapp"}))).await;
    let mut rx = h.subscribe();
    h.send_user_message("ouvre whatsapp").await.unwrap();
    let r = reply(&*wait_for(&mut rx, "reply", |e| reply(e).is_some()).await).unwrap();
    assert!(r.starts_with("opened com.whatsapp"));
    assert!(r.contains("[3] Button \"Envoyer\" tap"), "{r}");
    assert_eq!(fake.invoked(caps::APP_LAUNCH), vec![json!({"package": "com.whatsapp"})]);
}

#[tokio::test]
async fn phone_use_runs_one_gui_agent_with_only_screen_tools() {
    let dir = tempfile::tempdir().unwrap();
    let fake = Arc::new(host());
    let llm = ScriptedLlm::new(|req| {
        if req.system.contains("background worker") {
            let names: Vec<_> = req.tools.iter().map(|t| t.name.as_str()).collect();
            assert!(names.iter().all(|n| n.starts_with("screen_") || ["app_open", "apps_list", "open_url"].contains(n)), "{names:?}");
            assert!(req.messages[0].content.contains("Never type passwords"));
            return match last(req) {
                (Role::Tool, _) => AssistantTurn::text("Dark mode is now on in WhatsApp."),
                _ => AssistantTurn::call("screen_read", json!({})),
            };
        }
        match last(req) {
            (Role::User, t) if t.contains("[Background agent") => AssistantTurn::text("C'est fait, mode sombre activé !"),
            (Role::Tool, t) => AssistantTurn::text(format!("started {t}")),
            _ => AssistantTurn::call("phone_use", json!({"task": "turn on dark mode in WhatsApp", "app": "WhatsApp"})),
        }
    });
    let h = build(dir.path(), fake.clone(), llm).await;
    let mut rx = h.subscribe();
    h.send_user_message("mets whatsapp en mode sombre").await.unwrap();
    let r = reply(&*wait_for(&mut rx, "final", |e| reply(e).is_some_and(|t| t.contains("mode sombre"))).await).unwrap();
    assert_eq!(r, "C'est fait, mode sombre activé !");
    assert!(h.agents().list().iter().any(|a| a.label.starts_with("📱")));
}
