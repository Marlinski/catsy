//! Talk to Catsy from the terminal against any OpenAI-compatible server.
//!
//!   # e.g. a local Gemma with llama.cpp:
//!   llama-server -hf ggml-org/gemma-3-4b-it-GGUF --jinja -c 16384 --port 8080
//!   cargo run --example chat
//!
//! Env: CATSY_LLM_URL (default http://127.0.0.1:8080/v1), CATSY_MODEL, CATSY_API_KEY,
//! CATSY_DATA (default ./.catsy-dev).
//! Decision model (optional, enables the safety gate and triggers):
//!   CATSY_DECIDE_URL=http://127.0.0.1:8000  (a `laya-serve`)  or  TYPESAFE_API_KEY=... (Jev).
//! Commands: /stop (barge-in), /agents, /vitals, /timers, /quit. Answer approvals with y/n.

use std::io::Write;

use catsy_harness::llm::{LlmPlugin, OpenAiCompat};
use catsy_harness::decide::{DecidePlugin, SystemOneClient};
use catsy_harness::plugins::{AgentTools, Companion, Gate, Memory, Permissions, Persona, Scheduler, Triggers};
use catsy_harness::{EventKind, Harness, MAIN_AGENT};
use tokio::io::{AsyncBufReadExt, BufReader};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().with_env_filter(std::env::var("RUST_LOG").unwrap_or_else(|_| "warn".into())).init();
    let url = std::env::var("CATSY_LLM_URL").unwrap_or_else(|_| "http://127.0.0.1:8080/v1".into());
    let model = std::env::var("CATSY_MODEL").unwrap_or_default();
    let data = std::env::var("CATSY_DATA").unwrap_or_else(|_| ".catsy-dev".into());
    let mut llm = OpenAiCompat::new("default", url.clone(), model);
    if let Ok(k) = std::env::var("CATSY_API_KEY") {
        llm = llm.with_api_key(k);
    }

    let mut b = Harness::builder(&data)
        .config(|c| c.context_chars = 24_000)
        .plugin(LlmPlugin::new(llm))
        .plugin(Persona::default())
        .plugin(Permissions::default())
        .plugin(AgentTools)
        .plugin(Scheduler::default())
        .plugin(Memory::default())
        .plugin(Companion::default());
    let decider = match (std::env::var("CATSY_DECIDE_URL"), std::env::var("TYPESAFE_API_KEY")) {
        (Ok(u), _) => Some(SystemOneClient::laya(u)),
        (_, Ok(k)) => Some(SystemOneClient::jev(k)),
        _ => None,
    };
    let decide_name = decider.as_ref().map(|d| d.name.clone()).unwrap_or_else(|| "none".into());
    if let Some(d) = decider {
        b = b.plugin(DecidePlugin::new(d)).plugin(Gate::default()).plugin(Triggers::default());
    }
    let h = b.build().await?;
    eprintln!("🐱 Catsy — model server {url}, decision model {decide_name}, data in {data}. Type to talk.\n");

    let mut rx = h.subscribe();
    let pending = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let p2 = pending.clone();
    tokio::spawn(async move {
        while let Ok(ev) = rx.recv().await {
            let main = ev.agent.as_deref() == Some(MAIN_AGENT);
            match &ev.kind {
                EventKind::AssistantDelta { text } if main => {
                    print!("{text}");
                    let _ = std::io::stdout().flush();
                }
                EventKind::AssistantMessage { .. } if main => println!(),
                EventKind::ToolStarted { name, args, .. } => {
                    println!("  ⚙ [{}] {name} {args}", ev.agent.as_deref().unwrap_or("-"))
                }
                EventKind::ToolFinished { name, content, is_error, .. } => {
                    let c: String = content.chars().take(160).collect();
                    println!("  {} {name}: {c}", if *is_error { "✗" } else { "✓" })
                }
                EventKind::ApprovalRequested { request_id, title, detail, .. } => {
                    p2.lock().unwrap().push(request_id.clone());
                    println!("\n  ❓ {title}\n{detail}\n  (y/n) ");
                }
                EventKind::AgentSpawned { agent_id, label, .. } => println!("  ↳ helper {agent_id} '{label}' started"),
                EventKind::AgentFinished { agent_id, .. } => println!("  ↳ helper {agent_id} finished"),
                EventKind::Expression { emotion, .. } => println!("  ({emotion})"),
                EventKind::TurnEnded { reason } if main => {
                    if !matches!(reason, catsy_harness::TurnEnd::Completed) {
                        println!("  [turn ended: {reason:?}]")
                    }
                }
                _ => {}
            }
        }
    });

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Some(line) = lines.next_line().await? {
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        let req = pending.lock().unwrap().pop();
        if let Some(id) = req {
            let yes = matches!(line.as_str(), "y" | "yes" | "o" | "oui");
            h.approvals().resolve(&h, &id, yes).await?;
            continue;
        }
        match line.as_str() {
            "/quit" => break,
            "/stop" => {
                h.interrupt();
            }
            "/agents" => println!("{:#?}", h.agents().list()),
            "/vitals" => {
                let c: Companion = h.service("companion")?;
                println!("{:#?} mood={:?}", c.vitals(), c.vitals().map(|v| v.mood()));
            }
            "/timers" => println!("{:#?}", Scheduler::list(&h).await?),
            _ => h.send_user_message(line).await?,
        }
    }
    h.shutdown().await;
    Ok(())
}
