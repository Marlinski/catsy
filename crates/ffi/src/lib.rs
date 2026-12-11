//! Kotlin/Swift bindings for Catsy (UniFFI).
//!
//! The app implements three small interfaces:
//! - [`PhoneHost`]: the phone capabilities (intents, accessibility, providers…)
//! - [`LocalModel`]: raw text generation for on-device Gemma (optional)
//! - [`EventSink`]: receives every harness event as JSON (UI, voice, widget)
//!
//! and drives the companion through [`Catsy`]. All callbacks are synchronous
//! on the Kotlin side; Rust runs them on blocking threads.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use catsy_harness::decide::{DecidePlugin, SystemOneClient};
use catsy_harness::host::{HostBridge, HostPlugin};
use catsy_harness::llm::{ChatTemplate, LlmPlugin, LlmRouter, OpenAiCompat, TextGenerator, TextToolsLlm};
use catsy_harness::plugins::{AgentTools, Companion, Gate, Memory, PermissionMode, Permissions, Persona, Scheduler, Triggers};
use catsy_harness::Harness;
use catsy_phone::PhonePlugin;
use tokio::sync::mpsc;

uniffi::setup_scaffolding!();

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum CatsyError {
    #[error("{msg}")]
    Failed { msg: String },
}

impl From<anyhow::Error> for CatsyError {
    fn from(e: anyhow::Error) -> Self {
        CatsyError::Failed { msg: format!("{e:#}") }
    }
}

impl From<uniffi::UnexpectedUniFFICallbackError> for CatsyError {
    fn from(e: uniffi::UnexpectedUniFFICallbackError) -> Self {
        CatsyError::Failed { msg: e.reason }
    }
}

/// Phone capabilities implemented by the app. `args_json` / result are JSON
/// objects whose shapes are documented in `catsy_phone::caps`.
#[uniffi::export(with_foreign)]
pub trait PhoneHost: Send + Sync {
    fn capabilities(&self) -> Vec<String>;
    fn invoke(&self, capability: String, args_json: String) -> Result<String, CatsyError>;
}

/// Receives every event (persistent and transient) as JSON, in order.
#[uniffi::export(with_foreign)]
pub trait EventSink: Send + Sync {
    fn on_event(&self, event_json: String);
}

/// On-device text generation. Push tokens to `sink` as they come, stop early
/// when `sink.is_cancelled()` or a stop string appears, return the full text.
#[uniffi::export(with_foreign)]
pub trait LocalModel: Send + Sync {
    fn generate(&self, prompt: String, stop: Vec<String>, max_tokens: u32, sink: Arc<TokenSink>) -> Result<String, CatsyError>;
}

#[derive(uniffi::Object)]
pub struct TokenSink {
    tx: mpsc::UnboundedSender<String>,
    cancelled: Arc<AtomicBool>,
}

#[uniffi::export]
impl TokenSink {
    pub fn push(&self, text: String) {
        let _ = self.tx.send(text);
    }
    /// True once the turn was interrupted (barge-in, /stop): stop generating.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

#[derive(uniffi::Enum, Clone, Copy)]
pub enum Template {
    Gemma,
    Gemma4,
    Conversation,
    ChatMl,
}

#[derive(uniffi::Record)]
pub struct CatsyConfig {
    pub data_dir: String,
    /// Name the local model registers as ("local").
    pub local_template: Template,
    /// OpenAI-compatible online model (any of these may be empty).
    pub online_url: Option<String>,
    pub online_model: Option<String>,
    pub online_api_key: Option<String>,
    /// Which model to start on: "local" or "online".
    pub prefer: String,
    /// System One decision model: a laya-serve URL, or a TypeSafe key for Jev.
    pub decide_url: Option<String>,
    pub typesafe_api_key: Option<String>,
    /// Characters of history in the model context (small for local models).
    pub context_chars: u32,
    /// A GGUF model run by Catsy's own Rust engine (takes precedence over `local`).
    pub local_gguf: Option<String>,
}

// ---- adapters ---------------------------------------------------------------

struct HostAdapter(Arc<dyn PhoneHost>);

#[async_trait]
impl HostBridge for HostAdapter {
    fn capabilities(&self) -> Vec<String> {
        self.0.capabilities()
    }
    async fn invoke(&self, capability: &str, args: serde_json::Value) -> anyhow::Result<serde_json::Value> {
        let host = self.0.clone();
        let cap = capability.to_string();
        let out = tokio::task::spawn_blocking(move || host.invoke(cap, args.to_string())).await?;
        let s = out.map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(if s.trim().is_empty() { serde_json::json!({"ok": true}) } else { serde_json::from_str(&s)? })
    }
}

struct LocalAdapter(Arc<dyn LocalModel>);

/// Sets the cancel flag when the turn's future is dropped (interrupt).
struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[async_trait]
impl TextGenerator for LocalAdapter {
    fn name(&self) -> &str {
        "local"
    }
    async fn generate(&self, prompt: String, stop: Vec<String>, max_tokens: u32, deltas: mpsc::UnboundedSender<String>) -> anyhow::Result<String> {
        let cancelled = Arc::new(AtomicBool::new(false));
        let _guard = CancelOnDrop(cancelled.clone());
        let sink = Arc::new(TokenSink { tx: deltas, cancelled });
        let model = self.0.clone();
        let out = tokio::task::spawn_blocking(move || model.generate(prompt, stop, max_tokens, sink)).await?;
        out.map_err(|e| anyhow::anyhow!("{e}"))
    }
}

/// Info line to logcat (tag "catsy-core") on Android, stderr elsewhere.
fn log_info(msg: &str) {
    #[cfg(target_os = "android")]
    {
        #[link(name = "log")]
        unsafe extern "C" {
            fn __android_log_write(prio: i32, tag: *const std::ffi::c_char, text: *const std::ffi::c_char) -> i32;
        }
        let text = std::ffi::CString::new(msg.replace('\0', " ")).unwrap_or_default();
        // SAFETY: both pointers are valid NUL-terminated strings for the call.
        unsafe { __android_log_write(4, c"catsy-core".as_ptr(), text.as_ptr()) };
    }
    #[cfg(not(target_os = "android"))]
    eprintln!("{msg}");
}

/// Catsy's own engine: one long-lived Gemma session whose KV cache is kept in
/// memory between turns and saved to disk after each one.
struct NativeLocal {
    engine: Arc<std::sync::Mutex<catsy_infer::session::Engine>>,
    state_dir: std::path::PathBuf,
    model_id: u64,
    /// Previous prompt, to report where a new one stops matching (cache misses).
    last_prompt: Arc<std::sync::Mutex<String>>,
}

impl NativeLocal {
    fn open(path: &str, data_dir: &str) -> anyhow::Result<Self> {
        let p = std::path::Path::new(path);
        let t = std::time::Instant::now();
        let mut engine = catsy_infer::session::Engine::open(p, CONTEXT_TOKENS)?;
        let model_id = catsy_infer::session::Engine::model_id(p);
        let state_dir = std::path::Path::new(data_dir).join("kv");
        let restored = engine.session().restore(&state_dir, model_id).unwrap_or(0);
        log_info(&format!("native model loaded in {} ms, {restored} cached tokens restored", t.elapsed().as_millis()));
        Ok(NativeLocal { engine: Arc::new(std::sync::Mutex::new(engine)), state_dir, model_id, last_prompt: Default::default() })
    }
}

/// KV cache size in tokens (system prompt + tools ≈ 3k, the rest is history).
const CONTEXT_TOKENS: usize = 8192;

#[async_trait]
impl TextGenerator for NativeLocal {
    fn name(&self) -> &str {
        "local"
    }
    async fn generate(&self, prompt: String, stop: Vec<String>, max_tokens: u32, deltas: mpsc::UnboundedSender<String>) -> anyhow::Result<String> {
        let cancelled = Arc::new(AtomicBool::new(false));
        let _guard = CancelOnDrop(cancelled.clone());
        {
            let mut last = self.last_prompt.lock().unwrap();
            let common = last.char_indices().zip(prompt.chars()).take_while(|((_, a), b)| a == b).count();
            if !last.is_empty() && common < last.chars().count() {
                let around = |s: &str| s.chars().skip(common.saturating_sub(40)).take(100).collect::<String>().replace('\n', "⏎");
                log_info(&format!("prompt diverges at char {common}/{}:\n  was: {}\n  now: {}", prompt.chars().count(), around(&last), around(&prompt)));
            }
            *last = prompt.clone();
            // debugging cache misses: `touch <data>/kv/debug` keeps every prompt
            if self.state_dir.join("debug").exists() {
                let n = std::fs::read_dir(&self.state_dir).map(|d| d.count()).unwrap_or(0);
                let _ = std::fs::write(self.state_dir.join(format!("prompt-{n:04}.txt")), &prompt);
            }
        }
        let (engine, dir, id) = (self.engine.clone(), self.state_dir.clone(), self.model_id);
        tokio::task::spawn_blocking(move || {
            let mut e = engine.lock().map_err(|_| anyhow::anyhow!("engine poisoned"))?;
            let stops: Vec<&str> = stop.iter().map(String::as_str).collect();
            let sampling = catsy_infer::session::Sampling { temperature: 0.3, ..Default::default() };
            let s = e.session();
            let res = s.generate(&prompt, &stops, max_tokens as usize, &sampling, |d| {
                let _ = deltas.send(d.to_string());
                !cancelled.load(Ordering::Relaxed)
            });
            let (text, st) = match res {
                Ok(v) => v,
                Err(err) => {
                    // context full or similar: start over from an empty cache next time
                    s.reset();
                    return Err(err);
                }
            };
            let t = std::time::Instant::now();
            let saved = s.persist(&dir, id);
            log_info(&format!(
                "native: {} prompt tokens ({} cached), prefill {} ms, {} tokens in {} ms, saved in {} ms{}",
                st.prompt_tokens,
                st.reused_tokens,
                st.prefill_ms,
                st.generated_tokens,
                st.decode_ms,
                t.elapsed().as_millis(),
                saved.err().map(|e| format!(" (save failed: {e})")).unwrap_or_default()
            ));
            Ok(text)
        })
        .await?
    }
}

// ---- speech to text -----------------------------------------------------------

/// Catsy's own Whisper (GGUF from `whisper_convert`).
#[derive(uniffi::Object)]
pub struct SpeechToText(catsy_infer::whisper::Stt);

#[uniffi::export]
impl SpeechToText {
    #[uniffi::constructor]
    pub fn open(path: String) -> Result<Arc<Self>, CatsyError> {
        let t = std::time::Instant::now();
        let s = catsy_infer::whisper::Stt::open(std::path::Path::new(&path))?;
        log_info(&format!("whisper loaded in {} ms", t.elapsed().as_millis()));
        Ok(Arc::new(SpeechToText(s)))
    }

    /// `pcm16`: 16 kHz mono, little-endian i16. `language`: "fr", "en"… or None to detect.
    pub fn transcribe(&self, pcm16: Vec<u8>, language: Option<String>) -> Result<String, CatsyError> {
        let pcm: Vec<f32> = pcm16.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect();
        let opt = catsy_infer::whisper::Options { language: language.filter(|l| !l.is_empty()), ..Default::default() };
        let (text, tm) = self.0.transcribe(&pcm, &opt)?;
        log_info(&format!(
            "stt: {:.2} s audio → {} ms (mel {:.0}, encoder {:.0} over {} frames, decoder {:.0} for {} tokens)",
            pcm.len() as f64 / 16000.0,
            (tm.mel_ms + tm.encoder_ms + tm.decoder_ms) as u64,
            tm.mel_ms,
            tm.encoder_ms,
            tm.frames,
            tm.decoder_ms,
            tm.tokens
        ));
        Ok(text)
    }
}

// ---- the companion ----------------------------------------------------------

#[derive(uniffi::Object)]
pub struct Catsy {
    rt: tokio::runtime::Runtime,
    h: Harness,
    router: Arc<LlmRouter>,
}

impl Catsy {
    fn run<T>(&self, f: impl std::future::Future<Output = anyhow::Result<T>>) -> Result<T, CatsyError> {
        Ok(self.rt.block_on(f)?)
    }
}

#[uniffi::export]
impl Catsy {
    /// Build and start the harness. Call once, from a background thread.
    #[uniffi::constructor]
    pub fn new(
        config: CatsyConfig,
        host: Option<Arc<dyn PhoneHost>>,
        local: Option<Arc<dyn LocalModel>>,
        sink: Arc<dyn EventSink>,
    ) -> Result<Arc<Self>, CatsyError> {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().thread_name("catsy").build().map_err(anyhow::Error::from)?;
        let template = match config.local_template {
            Template::Gemma => ChatTemplate::Gemma,
            Template::Gemma4 => ChatTemplate::Gemma4,
            Template::Conversation => ChatTemplate::Conversation,
            Template::ChatMl => ChatTemplate::ChatMl,
        };
        let online = config.online_url.clone().filter(|u| !u.is_empty()).map(|url| {
            let mut p = OpenAiCompat::new("online", url, config.online_model.clone().unwrap_or_default());
            if let Some(k) = config.online_api_key.clone().filter(|k| !k.is_empty()) {
                p = p.with_api_key(k);
            }
            p
        });
        let native = match config.local_gguf.as_deref().filter(|p| !p.is_empty()) {
            Some(p) => Some(NativeLocal::open(p, &config.data_dir)?),
            None => None,
        };
        let memo_file = std::path::Path::new(&config.data_dir).join("kv").join("prompt-memo.json");
        let llm = match (native, local, online) {
            (Some(n), _, Some(o)) => LlmPlugin::new(TextToolsLlm::new(n, ChatTemplate::Gemma4).with_memo_file(memo_file)).with(o),
            (Some(n), _, None) => LlmPlugin::new(TextToolsLlm::new(n, ChatTemplate::Gemma4).with_memo_file(memo_file)),
            (None, Some(l), Some(o)) => LlmPlugin::new(TextToolsLlm::new(LocalAdapter(l), template)).with(o),
            (None, Some(l), None) => LlmPlugin::new(TextToolsLlm::new(LocalAdapter(l), template)),
            (None, None, Some(o)) => LlmPlugin::new(o),
            (None, None, None) => return Err(CatsyError::Failed { msg: "no model: give a local model or an online URL".into() }),
        };
        let router = llm.router();
        if router.names().iter().any(|n| *n == config.prefer) {
            router.set_active(&config.prefer)?;
        }

        let h = rt.block_on(async {
            let mut b = Harness::builder(&config.data_dir)
                .config(|c| {
                    if config.context_chars > 0 {
                        c.context_chars = config.context_chars as usize;
                    }
                })
                .plugin(llm)
                .plugin(Persona::default())
                .plugin(Permissions::default())
                .plugin(AgentTools)
                .plugin(Scheduler::default())
                .plugin(Memory::default())
                .plugin(Companion::default());
            let decider = match (config.decide_url.filter(|u| !u.is_empty()), config.typesafe_api_key.filter(|k| !k.is_empty())) {
                (Some(u), _) => Some(SystemOneClient::laya(u)),
                (_, Some(k)) => Some(SystemOneClient::jev(k)),
                _ => None,
            };
            if let Some(d) = decider {
                b = b.plugin(DecidePlugin::new(d)).plugin(Gate::default()).plugin(Triggers::default());
            }
            if let Some(host) = host {
                b = b.plugin(HostPlugin::new(Arc::new(HostAdapter(host)))).plugin(PhonePlugin::default());
            }
            let h = b.build().await?;
            // Event pump: one task, in order.
            let mut rx = h.subscribe();
            tokio::spawn(async move {
                use tokio::sync::broadcast::error::RecvError;
                loop {
                    match rx.recv().await {
                        Ok(ev) => {
                            if let Ok(js) = serde_json::to_string(&*ev) {
                                sink.on_event(js);
                            }
                        }
                        Err(RecvError::Lagged(n)) => sink.on_event(format!(r#"{{"type":"lagged","missed":{n}}}"#)),
                        Err(RecvError::Closed) => break,
                    }
                }
            });
            anyhow::Ok(h)
        })?;
        Ok(Arc::new(Self { rt, h, router }))
    }

    /// The user said or typed something (barge-in: interrupts the current turn).
    pub fn send_message(&self, text: String) -> Result<(), CatsyError> {
        self.run(self.h.send_user_message(text))
    }

    /// Stop what the main agent is doing right now.
    pub fn interrupt(&self) -> bool {
        self.h.interrupt()
    }

    pub fn resolve_approval(&self, request_id: String, approved: bool) -> Result<bool, CatsyError> {
        self.run(self.h.approvals().resolve(&self.h, &request_id, approved))
    }

    /// A phone event (see `catsy_phone::caps::events`). `deliver` = wake Catsy.
    pub fn external_event(&self, name: String, data_json: String, deliver: bool) -> Result<(), CatsyError> {
        let data = serde_json::from_str(&data_json).map_err(anyhow::Error::from)?;
        self.run(self.h.external(&name, data, deliver))
    }

    /// Vitals + mood as JSON (for the widget and the cat's idle state).
    pub fn vitals_json(&self) -> String {
        let c: Option<Companion> = self.h.service("companion").ok();
        let v = c.and_then(|c| c.vitals());
        match v {
            Some(v) => serde_json::json!({"vitals": v, "mood": format!("{:?}", v.mood()).to_lowercase(), "idle": v.mood().idle_expression()}).to_string(),
            None => "{}".into(),
        }
    }

    pub fn agents_json(&self) -> String {
        serde_json::to_string(&self.h.agents().list()).unwrap_or_else(|_| "[]".into())
    }

    pub fn cancel_agent(&self, agent_id: String) -> Result<(), CatsyError> {
        Ok(self.h.agents().cancel(&agent_id, "cancelled by the user")?)
    }

    /// Last `limit` persisted events, oldest first, as a JSON array.
    pub fn history_json(&self, limit: u32) -> Result<String, CatsyError> {
        let evs = self.run(self.h.history(limit as usize))?;
        Ok(serde_json::to_string(&evs).map_err(anyhow::Error::from)?)
    }

    pub fn models(&self) -> Vec<String> {
        self.router.names()
    }

    pub fn active_model(&self) -> String {
        self.router.active()
    }

    pub fn set_model(&self, name: String) -> Result<(), CatsyError> {
        Ok(self.router.set_active(&name)?)
    }

    /// Per-tool override from settings: "allow" | "ask" | "deny" | null (default).
    pub fn set_permission(&self, tool: String, mode: Option<String>) -> Result<(), CatsyError> {
        let p: Permissions = self.h.service("permissions")?;
        let mode = match mode.as_deref() {
            None | Some("") | Some("default") => None,
            Some("allow") => Some(PermissionMode::Allow),
            Some("ask") => Some(PermissionMode::Ask),
            Some("deny") => Some(PermissionMode::Deny),
            Some(o) => return Err(CatsyError::Failed { msg: format!("unknown mode {o}") }),
        };
        self.run(p.set(&self.h, &tool, mode))
    }

    /// Tool names and descriptions (settings screen).
    pub fn tools_json(&self) -> String {
        let list: Vec<_> = self
            .h
            .tools()
            .specs()
            .into_iter()
            .map(|s| {
                serde_json::json!({"name": s.name, "description": s.description, "risk": format!("{:?}", s.risk).to_lowercase()})
            })
            .collect();
        serde_json::to_string(&list).unwrap_or_default()
    }

    pub fn shutdown(&self) {
        self.rt.block_on(self.h.shutdown());
    }
}
