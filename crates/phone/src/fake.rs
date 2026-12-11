//! A scriptable in-memory host for tests and UI development.

use std::collections::BTreeMap;
use std::sync::Mutex;

use async_trait::async_trait;
use catsy_harness::host::HostBridge;
use serde_json::{Value, json};

type Handler = Box<dyn Fn(&Value) -> anyhow::Result<Value> + Send + Sync>;

#[derive(Default)]
pub struct FakeHost {
    handlers: BTreeMap<String, Handler>,
    /// Every (capability, args) invoked, in order.
    pub calls: Mutex<Vec<(String, Value)>>,
}

impl FakeHost {
    pub fn new() -> Self {
        Self::default()
    }

    /// Answer `cap` with a closure.
    pub fn on(mut self, cap: &str, f: impl Fn(&Value) -> anyhow::Result<Value> + Send + Sync + 'static) -> Self {
        self.handlers.insert(cap.to_string(), Box::new(f));
        self
    }

    /// Answer `cap` with a constant.
    pub fn reply(self, cap: &str, v: Value) -> Self {
        self.on(cap, move |_| Ok(v.clone()))
    }

    /// Support `caps` with a plain `{"ok": true}`.
    pub fn ok(mut self, caps: &[&str]) -> Self {
        for c in caps {
            self = self.reply(c, json!({"ok": true}));
        }
        self
    }

    pub fn invoked(&self, cap: &str) -> Vec<Value> {
        self.calls.lock().unwrap().iter().filter(|(c, _)| c == cap).map(|(_, a)| a.clone()).collect()
    }
}

#[async_trait]
impl HostBridge for FakeHost {
    fn capabilities(&self) -> Vec<String> {
        self.handlers.keys().cloned().collect()
    }
    async fn invoke(&self, capability: &str, args: Value) -> anyhow::Result<Value> {
        self.calls.lock().unwrap().push((capability.to_string(), args.clone()));
        let h = self.handlers.get(capability).ok_or_else(|| anyhow::anyhow!("capability {capability} not supported"))?;
        h(&args)
    }
}
