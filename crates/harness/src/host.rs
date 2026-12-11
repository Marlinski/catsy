//! The `host` slot: the bridge to the device. Phone tools are written in Rust
//! (schemas, policies, validation) and call the host for the actual capability.
//! On Android the host is Kotlin (intents, notification listener, accessibility
//! service, AlarmManager...) exposed through UniFFI; on a dev machine it can be
//! an ADB-backed host or a fake.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use crate::plugin::{Plugin, SetupCx, slots};

#[async_trait]
pub trait HostBridge: Send + Sync {
    /// Capabilities this host supports, e.g. ["intent.alarm.set", "sms.send", "screen.read"].
    fn capabilities(&self) -> Vec<String>;
    /// Run a capability with JSON arguments; returns JSON.
    async fn invoke(&self, capability: &str, args: Value) -> anyhow::Result<Value>;
}

/// Fills the `host` slot.
pub struct HostPlugin {
    host: Arc<dyn HostBridge>,
}

impl HostPlugin {
    pub fn new(host: Arc<dyn HostBridge>) -> Self {
        Self { host }
    }
}

#[async_trait]
impl Plugin for HostPlugin {
    fn name(&self) -> &'static str {
        "host"
    }
    fn provides(&self) -> &[&'static str] {
        &[slots::HOST]
    }
    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        cx.services.provide::<Arc<dyn HostBridge>>(slots::HOST, self.host.clone())
    }
}
