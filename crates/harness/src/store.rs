//! The `store` slot: append-only event log + namespaced JSON key/value state in
//! SQLite, plus a plain files directory for human-readable state (persona, core
//! memory, companion vitals).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::Context;
use async_trait::async_trait;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;

use crate::event::{Event, EventKind};
use crate::plugin::{Plugin, SetupCx, slots};

#[async_trait]
pub trait Store: Send + Sync {
    /// Append a persistent event; returns its sequence number.
    async fn append(&self, ev: &Event) -> anyhow::Result<u64>;
    /// The last `limit` events in an agent's context, oldest first.
    async fn agent_events(&self, agent: &str, limit: usize) -> anyhow::Result<Vec<Event>>;
    /// Events after `seq` (all agents), oldest first.
    async fn events_since(&self, seq: u64, limit: usize) -> anyhow::Result<Vec<Event>>;

    async fn kv_get(&self, ns: &str, key: &str) -> anyhow::Result<Option<Value>>;
    async fn kv_set(&self, ns: &str, key: &str, value: &Value) -> anyhow::Result<()>;
    async fn kv_delete(&self, ns: &str, key: &str) -> anyhow::Result<bool>;
    async fn kv_list(&self, ns: &str) -> anyhow::Result<Vec<(String, Value)>>;

    /// Root directory for file-based state.
    fn files_dir(&self) -> &Path;
}

pub struct SqliteStore {
    conn: Mutex<Connection>,
    files: PathBuf,
}

impl SqliteStore {
    pub fn open(dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let files = dir.join("files");
        std::fs::create_dir_all(&files)?;
        let conn = Connection::open(dir.join("catsy.db"))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS events(
                seq   INTEGER PRIMARY KEY AUTOINCREMENT,
                id    TEXT NOT NULL,
                ts    TEXT NOT NULL,
                agent TEXT,
                type  TEXT NOT NULL,
                data  TEXT NOT NULL);
             CREATE INDEX IF NOT EXISTS events_agent ON events(agent, seq);
             CREATE TABLE IF NOT EXISTS kv(
                ns    TEXT NOT NULL,
                key   TEXT NOT NULL,
                value TEXT NOT NULL,
                updated TEXT NOT NULL DEFAULT (datetime('now')),
                PRIMARY KEY(ns, key));",
        )?;
        Ok(Self { conn: Mutex::new(conn), files })
    }

    fn row_to_event(seq: i64, id: String, ts: String, agent: Option<String>, data: String) -> anyhow::Result<Event> {
        let kind: EventKind = serde_json::from_str(&data)?;
        Ok(Event { seq: seq as u64, id, ts: ts.parse()?, agent, kind })
    }

    fn query_events(&self, sql: &str, p: impl rusqlite::Params) -> anyhow::Result<Vec<Event>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(sql)?;
        let rows = stmt.query_map(p, |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, Option<String>>(3)?, r.get::<_, String>(4)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (seq, id, ts, agent, data) = row?;
            match Self::row_to_event(seq, id, ts, agent, data) {
                Ok(e) => out.push(e),
                Err(e) => tracing::warn!("skipping unreadable event {seq}: {e}"),
            }
        }
        Ok(out)
    }
}

#[async_trait]
impl Store for SqliteStore {
    async fn append(&self, ev: &Event) -> anyhow::Result<u64> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO events(id, ts, agent, type, data) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![ev.id, ev.ts.to_rfc3339(), ev.agent, ev.kind.type_name(), serde_json::to_string(&ev.kind)?],
        )?;
        Ok(conn.last_insert_rowid() as u64)
    }

    async fn agent_events(&self, agent: &str, limit: usize) -> anyhow::Result<Vec<Event>> {
        let mut v = self.query_events(
            "SELECT seq, id, ts, agent, data FROM events WHERE agent = ?1 ORDER BY seq DESC LIMIT ?2",
            params![agent, limit as i64],
        )?;
        v.reverse();
        Ok(v)
    }

    async fn events_since(&self, seq: u64, limit: usize) -> anyhow::Result<Vec<Event>> {
        self.query_events(
            "SELECT seq, id, ts, agent, data FROM events WHERE seq > ?1 ORDER BY seq ASC LIMIT ?2",
            params![seq as i64, limit as i64],
        )
    }

    async fn kv_get(&self, ns: &str, key: &str) -> anyhow::Result<Option<Value>> {
        let conn = self.conn.lock().unwrap();
        let s: Option<String> = conn
            .query_row("SELECT value FROM kv WHERE ns=?1 AND key=?2", params![ns, key], |r| r.get(0))
            .optional()?;
        Ok(s.map(|s| serde_json::from_str(&s)).transpose()?)
    }

    async fn kv_set(&self, ns: &str, key: &str, value: &Value) -> anyhow::Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO kv(ns, key, value, updated) VALUES (?1, ?2, ?3, datetime('now'))
             ON CONFLICT(ns, key) DO UPDATE SET value=excluded.value, updated=excluded.updated",
            params![ns, key, value.to_string()],
        )?;
        Ok(())
    }

    async fn kv_delete(&self, ns: &str, key: &str) -> anyhow::Result<bool> {
        let conn = self.conn.lock().unwrap();
        Ok(conn.execute("DELETE FROM kv WHERE ns=?1 AND key=?2", params![ns, key])? > 0)
    }

    async fn kv_list(&self, ns: &str) -> anyhow::Result<Vec<(String, Value)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT key, value FROM kv WHERE ns=?1 ORDER BY key")?;
        let rows = stmt.query_map(params![ns], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        let mut out = Vec::new();
        for row in rows {
            let (k, v) = row?;
            out.push((k, serde_json::from_str(&v)?));
        }
        Ok(out)
    }

    fn files_dir(&self) -> &Path {
        &self.files
    }
}

/// Plugin providing the default SQLite + files store in the harness data dir.
#[derive(Default)]
pub struct SqliteStorePlugin;

#[async_trait]
impl Plugin for SqliteStorePlugin {
    fn name(&self) -> &'static str {
        "sqlite-store"
    }
    fn provides(&self) -> &[&'static str] {
        &[slots::STORE]
    }
    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        let store = SqliteStore::open(&cx.config.data_dir)?;
        cx.services.provide::<Arc<dyn Store>>(slots::STORE, Arc::new(store))
    }
}

/// Read a text file from the store's files dir, creating it with `default` if missing.
pub fn read_or_init(store: &dyn Store, rel: &str, default: &str) -> anyhow::Result<String> {
    let path = store.files_dir().join(rel);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    match std::fs::read_to_string(&path) {
        Ok(s) => Ok(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            std::fs::write(&path, default)?;
            Ok(default.to_string())
        }
        Err(e) => Err(e.into()),
    }
}

/// Atomically write a file in the store's files dir.
pub fn write_file(store: &dyn Store, rel: &str, content: &str) -> anyhow::Result<()> {
    let path = store.files_dir().join(rel);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, content)?;
    std::fs::rename(tmp, path)?;
    Ok(())
}
