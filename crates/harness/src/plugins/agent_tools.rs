//! Tools that let an agent manage background agents: spawn, list, wait, steer, cancel.

use std::time::Duration;

use async_trait::async_trait;
use serde_json::json;

use crate::agent::SpawnOptions;
use crate::plugin::{Plugin, SetupCx};
use crate::tool::{FnTool, ToolOutput, ToolSpec, arg, opt_arg};

pub struct AgentTools;

#[async_trait]
impl Plugin for AgentTools {
    fn name(&self) -> &'static str {
        "agent-tools"
    }

    async fn setup(&self, cx: &mut SetupCx<'_>) -> anyhow::Result<()> {
        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "agent_spawn",
                "Start a background agent on a self-contained task. Returns its id immediately; \
                 you are notified with its report when it finishes. Use for long or multi-step jobs \
                 so you stay available to the user.",
                json!({"type": "object", "properties": {
                    "task": {"type": "string", "description": "Complete instructions; the agent sees nothing else."},
                    "label": {"type": "string", "description": "Short name shown to the user."},
                    "tools": {"type": "array", "items": {"type": "string"},
                              "description": "Optional allowlist of tool names or 'tag:<tag>'."}
                }, "required": ["task"]}),
            )
            .tag("agents")
            .tag("spawn"),
            |args, cx| async move {
                let opts = SpawnOptions {
                    task: arg(&args, "task")?,
                    label: opt_arg(&args, "label")?.unwrap_or_default(),
                    tools: opt_arg(&args, "tools")?,
                    model: None,
                };
                let id = cx.harness.agents().spawn(&cx.harness, &cx.agent, opts).await?;
                Ok(ToolOutput::json(json!({"agent_id": id, "status": "running"})))
            },
        ))?;

        cx.tools.register(FnTool::new(
            ToolSpec::new("agent_list", "List background agents and their status.", json!({"type": "object", "properties": {}}))
                .tag("agents"),
            |_args, cx| async move {
                let list: Vec<_> = cx
                    .harness
                    .agents()
                    .list()
                    .into_iter()
                    .filter(|a| !a.is_main())
                    .map(|a| json!({"id": a.id, "label": a.label, "status": a.status, "result": a.result}))
                    .collect();
                Ok(ToolOutput::json(json!(list)))
            },
        ))?;

        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "agent_wait",
                "Wait (up to timeout_secs, default 60) for a background agent to finish and return its report.",
                json!({"type": "object", "properties": {
                    "agent_id": {"type": "string"},
                    "timeout_secs": {"type": "integer"}
                }, "required": ["agent_id"]}),
            )
            .tag("agents"),
            |args, cx| async move {
                let id: String = arg(&args, "agent_id")?;
                let secs: u64 = opt_arg(&args, "timeout_secs")?.unwrap_or(60).min(600);
                let info = cx.harness.agents().wait(&id, Duration::from_secs(secs)).await?;
                Ok(ToolOutput::json(json!({"agent_id": info.id, "status": info.status, "result": info.result})))
            },
        ))?;

        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "agent_steer",
                "Send an extra instruction to a running background agent (change of plan, more info).",
                json!({"type": "object", "properties": {
                    "agent_id": {"type": "string"}, "instruction": {"type": "string"}
                }, "required": ["agent_id", "instruction"]}),
            )
            .tag("agents"),
            |args, cx| async move {
                let id: String = arg(&args, "agent_id")?;
                let text: String = arg(&args, "instruction")?;
                cx.harness.agents().steer(&cx.harness, &id, &text).await?;
                Ok(ToolOutput::text("instruction delivered"))
            },
        ))?;

        cx.tools.register(FnTool::new(
            ToolSpec::new(
                "agent_cancel",
                "Stop a running background agent.",
                json!({"type": "object", "properties": {
                    "agent_id": {"type": "string"}, "reason": {"type": "string"}
                }, "required": ["agent_id"]}),
            )
            .tag("agents"),
            |args, cx| async move {
                let id: String = arg(&args, "agent_id")?;
                let reason: String = opt_arg(&args, "reason")?.unwrap_or_else(|| "cancelled by request".into());
                cx.harness.agents().cancel(&id, &reason)?;
                Ok(ToolOutput::text("cancellation requested"))
            },
        ))?;
        Ok(())
    }
}
