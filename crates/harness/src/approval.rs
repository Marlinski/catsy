//! Approvals pause a loop until the user answers (UI button, voice "yes"...).

use std::collections::HashMap;
use std::sync::Mutex;

use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::event::EventKind;
use crate::harness::Harness;

#[derive(Default)]
pub struct ApprovalBroker {
    pending: Mutex<HashMap<String, oneshot::Sender<bool>>>,
}

impl ApprovalBroker {
    /// Emit an approval request and wait for the answer. Returns false if the
    /// wait is cancelled.
    pub async fn request(
        &self,
        h: &Harness,
        agent: &str,
        title: &str,
        detail: &str,
        tool: Option<&str>,
        cancel: &CancellationToken,
    ) -> anyhow::Result<bool> {
        let request_id = uuid::Uuid::new_v4().to_string();
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(request_id.clone(), tx);
        h.emit(
            Some(agent),
            EventKind::ApprovalRequested {
                request_id: request_id.clone(),
                title: title.into(),
                detail: detail.into(),
                tool: tool.map(str::to_owned),
            },
        )
        .await?;
        tokio::select! {
            r = rx => Ok(r.unwrap_or(false)),
            _ = cancel.cancelled() => {
                self.pending.lock().unwrap().remove(&request_id);
                h.emit(Some(agent), EventKind::ApprovalResolved { request_id, approved: false }).await?;
                Ok(false)
            }
        }
    }

    /// Answer a pending request. Returns false if it no longer exists.
    pub async fn resolve(&self, h: &Harness, request_id: &str, approved: bool) -> anyhow::Result<bool> {
        let Some(tx) = self.pending.lock().unwrap().remove(request_id) else { return Ok(false) };
        h.emit(Some(crate::MAIN_AGENT), EventKind::ApprovalResolved { request_id: request_id.into(), approved }).await?;
        let _ = tx.send(approved);
        Ok(true)
    }

    pub fn pending_ids(&self) -> Vec<String> {
        self.pending.lock().unwrap().keys().cloned().collect()
    }
}
