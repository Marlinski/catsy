//! Built-in plugins. Each one is optional and replaceable.

mod agent_tools;
mod companion;
mod gate;
mod memory;
mod permissions;
mod persona;
mod scheduler;
mod triggers;

pub use agent_tools::AgentTools;
pub use companion::{Companion, Mood, Vitals};
pub use gate::{Gate, GateAction, GateRule, InjectionGuard, ToolMatch};
pub use memory::Memory;
pub use permissions::{PermissionMode, Permissions};
pub use persona::Persona;
pub use scheduler::{Scheduler, Timer};
pub use triggers::{Trigger, TriggerAction, Triggers};
