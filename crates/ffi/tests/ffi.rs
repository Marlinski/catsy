use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use catsy_ffi::*;

struct Host(Mutex<Vec<String>>);
impl PhoneHost for Host {
    fn capabilities(&self) -> Vec<String> {
        vec!["intent.alarm.set".into()]
    }
    fn invoke(&self, capability: String, args_json: String) -> Result<String, CatsyError> {
        self.0.lock().unwrap().push(format!("{capability} {args_json}"));
        Ok(r#"{"ok":true}"#.into())
    }
}

/// A "Gemma" that calls alarm_set the first time and then answers.
struct Model;
impl LocalModel for Model {
    fn generate(&self, prompt: String, stop: Vec<String>, _max: u32, sink: Arc<TokenSink>) -> Result<String, CatsyError> {
        assert!(prompt.starts_with("<start_of_turn>user\n"));
        assert!(stop.contains(&"<end_of_turn>".to_string()));
        let out = if prompt.contains("<tool_result>") {
            "Voilà, réveil à 7h ! 😺".to_string()
        } else {
            "Je m'en occupe ! <tool_call>{\"name\": \"alarm_set\", \"arguments\": {\"hour\": 7, \"minute\": 0}}</tool_call>".to_string()
        };
        for piece in out.split_inclusive(' ') {
            sink.push(piece.to_string());
        }
        Ok(out)
    }
}

struct Sink(Mutex<Vec<String>>);
impl EventSink for Sink {
    fn on_event(&self, e: String) {
        self.0.lock().unwrap().push(e);
    }
}

#[test]
fn local_model_drives_phone_tools_through_ffi() {
    let dir = tempfile::tempdir().unwrap();
    let host = Arc::new(Host(Mutex::new(vec![])));
    let sink = Arc::new(Sink(Mutex::new(vec![])));
    let c = Catsy::new(
        CatsyConfig {
            data_dir: dir.path().to_string_lossy().into(),
            local_template: Template::Gemma,
            online_url: None, online_model: None, online_api_key: None,
            prefer: "local".into(),
            decide_url: None, typesafe_api_key: None,
            context_chars: 12000,
            local_gguf: None,
        },
        Some(host.clone()),
        Some(Arc::new(Model)),
        sink.clone(),
    )
    .unwrap();
    assert_eq!(c.active_model(), "local");
    c.send_message("réveille-moi à 7h".into()).unwrap();
    let t = Instant::now();
    while !sink.0.lock().unwrap().iter().any(|e| e.contains("Voilà, réveil")) {
        assert!(t.elapsed() < Duration::from_secs(10), "{:#?}", sink.0.lock().unwrap());
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(host.0.lock().unwrap().as_slice(), [r#"intent.alarm.set {"hour":7,"minute":0}"#]);
    let evs = sink.0.lock().unwrap();
    let deltas: String = evs
        .iter()
        .filter_map(|e| serde_json::from_str::<serde_json::Value>(e).ok())
        .filter(|v| v["kind"]["type"] == "assistant_delta" || v["type"] == "assistant_delta")
        .map(|v| v["kind"]["text"].as_str().or(v["text"].as_str()).unwrap_or("").to_string())
        .collect();
    assert!(!deltas.contains("tool_call"), "tool calls never reach the speech stream: {deltas}");
    assert!(c.vitals_json().contains("mood"));
    assert!(c.tools_json().contains("alarm_set"));
    c.shutdown();
}
