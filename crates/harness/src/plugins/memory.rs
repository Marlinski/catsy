//! Long-term memory. Two layers:
//! - core memory: a small markdown file always in the prompt (who the user is,
//!   key preferences, relationships) that the companion edits itself;
//! - recall memory: many small facts in SQLite FTS5, searched on demand.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rusqlite::{Connection, params};
use serde_json::json;

use crate::agent::AgentInfo;
use crate::harness::Harness;
use crate::plugin::{Plugin, SetupCx, slots};
use crate::prompt::PromptContributor;
use crate::store::{read_or_init, write_file};
use crate::tool::{FnTool, Risk, ToolOutput, ToolSpec, arg, opt_arg};

const CORE_FILE: &str = "memory/core.md";
const CORE_LIMIT: usize = 3000;

#[derive(Clone, Default)]
pub struct Memory {
    db: Arc<Mutex<Option<Connection>>>,
}

impl Memory {
    fn open(path: PathBuf) -> anyhow::Result<Connection> {
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memories USING fts5(text, tags, created UNINDEXED);",
        )?;
        Ok(conn)
    }

    fn with<T>(&self, f: impl FnOnce(&Connection) -> anyhow::Result<T>) -> anyhow::Result<T> {
        let g = self.db.lock().unwrap();
        let c = g.as_ref().ok_or_else(|| anyhow::anyhow!("memory not started"))?;
        f(c)
    }

    pub fn remember(&self, text: &str, tags: &str) -> anyhow::Result<i64> {
        self.with(|c| {
            c.execute(
                "INSERT INTO memories(text, tags, created) VALUES (?1, ?2, datetime('now'))",
                params![text, tags],
            )?;
            Ok(c.last_insert_rowid())
        })
    }

    pub fn search(&self, query: &str, limit: usize) -> anyhow::Result<Vec<(i64, String, String, String)>> {
        // Turn free text into an OR query of quoted terms so punctuation can't break FTS syntax.
        let terms: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.chars().count() > 1)
            .map(|t| format!("\"{}\"", t.to_lowercase()))
            .collect();
        if terms.is_empty() {
            return Ok(vec![]);
        }
        let q = terms.join(" OR ");
        self.with(|c| {
            let mut stmt = c.prepare(
                "SELECT rowid, text, tags, created FROM memories WHERE memories MATCH ?1 ORDER BY rank LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![q, limit as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
            Ok(rows.collect::<Result<Vec<_>, _>>()?)
        })
    }

    pub fn forget(&self, id: i64) -> anyhow::Result<bool> {
        self.with(|c| Ok(c.execute("DELETE FROM memories WHERE rowid = ?1", params![id])? > 0))
    }
}

struct CorePrompt;

#[async_trait]
impl PromptContributor for CorePrompt {
    fn order(&self) -> i32 {
        20
    }
    fn volatile(&self) -> bool {
        true
    }
    async fn contribute(&self, h: &Harness, agent: &AgentInfo) -> Option<String> {
        if !agent.is_main() {
            return None;
        }
        let core = read_or_init(h.store().as_ref(), CORE_FILE, "").ok()?;
        let body = if core.trim().is_empty() { "(empty — learn about your human and write it down)".to_string() } else { core };
        Some(format!(
            "## Core memory (always visible; edit with core_memory_write)\n{body}\n\n\
             Use memory_remember for details worth recalling later and memory_search before saying you don't know something personal."
        ))
    }
}

#[async_trait]
impl Plugin for Memory {
    fn name(&self) -> &'static str {
        "memory"
    }
    fn requires(&self) -> &[&'static str] {
        &[slots::STORE]
    }

    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        std::fs::create_dir_all(&cx.config.data_dir)?;
        *self.db.lock().unwrap() = Some(Self::open(cx.config.data_dir.join("memory.db"))?);
        cx.prompts.push(Arc::new(CorePrompt));
        cx.services.provide("memory", self.clone())?;

        let me = self.clone();
        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "memory_remember",
                "Save a fact for the long term (preferences, people, plans, things the user told you).",
                json!({"type": "object", "properties": {
                    "text": {"type": "string"},
                    "tags": {"type": "string", "description": "space-separated keywords"}
                }, "required": ["text"]}),
            )
            .tag("memory"),
            move |args, _cx| {
                let me = me.clone();
                async move {
                    let text: String = arg(&args, "text")?;
                    let tags: String = opt_arg(&args, "tags")?.unwrap_or_default();
                    let id = me.remember(&text, &tags)?;
                    Ok(ToolOutput::json(json!({"memory_id": id})))
                }
            },
        ))?;

        let me = self.clone();
        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "memory_search",
                "Search long-term memories by keywords.",
                json!({"type": "object", "properties": {
                    "query": {"type": "string"}, "limit": {"type": "integer"}
                }, "required": ["query"]}),
            )
            .tag("memory"),
            move |args, _cx| {
                let me = me.clone();
                async move {
                    let q: String = arg(&args, "query")?;
                    let limit: usize = opt_arg(&args, "limit")?.unwrap_or(8);
                    let hits: Vec<_> = me
                        .search(&q, limit)?
                        .into_iter()
                        .map(|(id, text, tags, created)| json!({"id": id, "text": text, "tags": tags, "created": created}))
                        .collect();
                    if hits.is_empty() {
                        return Ok(ToolOutput::text("no matching memories"));
                    }
                    Ok(ToolOutput::json(json!(hits)))
                }
            },
        ))?;

        let me = self.clone();
        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "memory_forget",
                "Delete a memory by id (when it is wrong or the user asks).",
                json!({"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}),
            )
            .tag("memory")
            .risk(Risk::Sensitive),
            move |args, _cx| {
                let me = me.clone();
                async move {
                    let id: i64 = arg(&args, "id")?;
                    Ok(if me.forget(id)? { ToolOutput::text("forgotten") } else { ToolOutput::error("no such memory") })
                }
            },
        ))?;

        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "core_memory_write",
                "Replace your core memory (markdown, max 3000 chars). Keep it a tidy summary of who your human is.",
                json!({"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}),
            )
            .tag("memory")
            .tag("main_only"),
            |args, cx| async move {
                let content: String = arg(&args, "content")?;
                if content.chars().count() > CORE_LIMIT {
                    anyhow::bail!("core memory is limited to {CORE_LIMIT} characters; summarise and move details to memory_remember");
                }
                write_file(cx.harness.store().as_ref(), CORE_FILE, &content)?;
                Ok(ToolOutput::text("core memory updated"))
            },
        ))?;
        Ok(())
    }
}
