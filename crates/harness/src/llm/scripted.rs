//! Deterministic provider for tests and demos: a closure decides each reply.

use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::mpsc;

use super::{AssistantTurn, LlmProvider, ModelRequest};

type Handler = Box<dyn Fn(&ModelRequest) -> AssistantTurn + Send + Sync>;

pub struct ScriptedLlm {
    handler: Handler,
    delay: Duration,
    pub requests: Mutex<Vec<ModelRequest>>,
}

impl ScriptedLlm {
    pub fn new(handler: impl Fn(&ModelRequest) -> AssistantTurn + Send + Sync + 'static) -> Self {
        Self { handler: Box::new(handler), delay: Duration::ZERO, requests: Mutex::new(vec![]) }
    }

    /// Simulate a slow model (useful to test cancellation).
    pub fn with_delay(mut self, d: Duration) -> Self {
        self.delay = d;
        self
    }
}

#[async_trait]
impl LlmProvider for ScriptedLlm {
    fn name(&self) -> &str {
        "scripted"
    }
    async fn complete(&self, req: ModelRequest, deltas: mpsc::UnboundedSender<String>) -> anyhow::Result<AssistantTurn> {
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        let turn = (self.handler)(&req);
        self.requests.lock().unwrap().push(req);
        if !turn.text.is_empty() {
            let _ = deltas.send(turn.text.clone());
        }
        Ok(turn)
    }
}
