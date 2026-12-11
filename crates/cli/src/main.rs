//! `catsy` — run the full companion from a terminal, optionally driving a real
//! phone over ADB.
//!
//!   catsy                      # chat, no phone
//!   catsy --adb                # control the USB-connected phone
//!   catsy --adb --serial XYZ   # a specific device
//!
//! Env:
//!   CATSY_LLM_URL   OpenAI-compatible endpoint (default http://127.0.0.1:8080/v1, e.g. llama-server)
//!   CATSY_MODEL     model name; CATSY_API_KEY for online providers
//!   CATSY_DECIDE_URL a laya-serve endpoint, or TYPESAFE_API_KEY for Jev (enables gate + triggers)
//!   CATSY_DATA      data dir (default ./.catsy-dev)
//!
//! Commands: /stop /agents /vitals /timers /triggers /quit — answer approvals with y/n.

use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use catsy_harness::decide::{DecidePlugin, SystemOneClient};
use catsy_harness::host::{HostBridge, HostPlugin};
use catsy_harness::llm::{LlmPlugin, OpenAiCompat};
use catsy_harness::plugins::{AgentTools, Companion, Gate, Memory, Permissions, Persona, Scheduler, Triggers};
use catsy_harness::{EventKind, Harness, MAIN_AGENT, TurnEnd};
use catsy_phone::PhonePlugin;
use catsy_phone::adb::AdbHost;
use tokio::io::{AsyncBufReadExt, BufReader};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().with_env_filter(std::env::var("RUST_LOG").unwrap_or_else(|_| "warn".into())).init();
    let args: Vec<String> = std::env::args().collect();
    let use_adb = args.iter().any(|a| a == "--adb");
    let serial = args.iter().position(|a| a == "--serial").and_then(|i| args.get(i + 1)).cloned();

    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let url = env("CATSY_LLM_URL").unwrap_or_else(|| "http://127.0.0.1:8080/v1".into());
    let data = env("CATSY_DATA").unwrap_or_else(|| ".catsy-dev".into());
    let mut llm = OpenAiCompat::new("default", url.clone(), env("CATSY_MODEL").unwrap_or_default());
    if let Some(k) = env("CATSY_API_KEY") {
        llm = llm.with_api_key(k);
    }

    let mut b = Harness::builder(&data)
        .config(|c| c.context_chars = 32_000)
        .plugin(LlmPlugin::new(llm))
        .plugin(Persona::default())
        .plugin(Permissions::default())
        .plugin(AgentTools)
        .plugin(Scheduler::default())
        .plugin(Memory::default())
        .plugin(Companion::default());

    let decider = match (env("CATSY_DECIDE_URL"), env("TYPESAFE_API_KEY")) {
        (Some(u), _) => Some(SystemOneClient::laya(u)),
        (_, Some(k)) => Some(SystemOneClient::jev(k)),
        _ => None,
    };
    let decide_name = decider.as_ref().map(|d| d.name.clone()).unwrap_or_else(|| "none".into());
    if let Some(d) = decider {
        b = b.plugin(DecidePlugin::new(d)).plugin(Gate::default()).plugin(Triggers::default());
    }

    let mut adb: Option<Arc<AdbHost>> = None;
    if use_adb {
        let devices = AdbHost::devices().await?;
        if devices.is_empty() {
            anyhow::bail!("no authorized device in `adb devices` (enable USB debugging and accept the prompt)");
        }
        let host = Arc::new(AdbHost::new(serial.or_else(|| devices.first().cloned())));
        b = b.plugin(HostPlugin::new(host.clone() as Arc<dyn HostBridge>)).plugin(PhonePlugin::default());
        adb = Some(host);
    }

    let h = b.build().await?;
    if let Some(host) = adb {
        host.spawn_event_poller(h.clone(), Duration::from_secs(5));
    }
    eprintln!(
        "🐱 Catsy — model {url} · decision model {decide_name} · phone {} · data {data}\n",
        if use_adb { "adb" } else { "none" }
    );

    let pending = Arc::new(Mutex::new(Vec::<String>::new()));
    let p2 = pending.clone();
    let mut rx = h.subscribe();
    tokio::spawn(async move {
        while let Ok(ev) = rx.recv().await {
            let main = ev.agent.as_deref() == Some(MAIN_AGENT);
            let who = ev.agent.clone().unwrap_or_default();
            match &ev.kind {
                EventKind::AssistantDelta { text } if main => {
                    print!("{text}");
                    let _ = std::io::stdout().flush();
                }
                EventKind::AssistantMessage { .. } if main => println!(),
                EventKind::ToolStarted { name, args, .. } => {
                    let a: String = args.to_string().chars().take(140).collect();
                    println!("  ⚙ [{who}] {name} {a}")
                }
                EventKind::ToolFinished { name, content, is_error, .. } => {
                    let c: String = content.chars().take(200).collect::<String>().replace('\n', " ⏎ ");
                    println!("  {} [{who}] {name}: {c}", if *is_error { "✗" } else { "✓" })
                }
                EventKind::ApprovalRequested { request_id, title, detail, .. } => {
                    p2.lock().unwrap().push(request_id.clone());
                    println!("\n  ❓ {title}\n{detail}\n  (y/n) ");
                }
                EventKind::AgentSpawned { agent_id, label, .. } => println!("  ↳ helper {agent_id} '{label}' started"),
                EventKind::AgentFinished { agent_id, .. } => println!("  ↳ helper {agent_id} finished"),
                EventKind::External { name, data } => println!("  📳 {name}: {}", data.to_string().chars().take(120).collect::<String>()),
                EventKind::Expression { emotion, .. } => println!("  ({emotion})"),
                EventKind::TurnEnded { reason } if main && !matches!(reason, TurnEnd::Completed) => println!("  [turn ended: {reason:?}]"),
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
            "/triggers" => println!("{:#?}", Triggers::list(&h).await.unwrap_or_default()),
            _ => h.send_user_message(line).await?,
        }
    }
    h.shutdown().await;
    Ok(())
}
