//! In-process `TrainToolSet` backed by `Arc<dyn JobController>` (`#8662` PR 12, `F-MCP-001..005`).
//!
//! Exposes underscore primary tool names (`apr_train_start`, `apr_train_status`,
//! `apr_train_cancel`, `apr_train_events`) plus `apr.*` compatibility aliases until `0.79`
//! with zero subprocess spawning.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::sync::Arc;

/// Snapshot of a managed training job returned by [`JobController`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobStatusView {
    pub job_id: String,
    pub state: String,
    pub step: u64,
    pub message: Option<String>,
}

/// Request to start a managed training job in-process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartJobRequest {
    pub recipe_path: String,
    #[serde(default)]
    pub dry_run: bool,
}

/// In-process job controller trait (zero subprocess spawning).
pub trait JobController: Send + Sync {
    fn start_job(&self, req: StartJobRequest) -> Result<JobStatusView, String>;
    fn job_status(&self, job_id: &str) -> Result<JobStatusView, String>;
    fn cancel_job(&self, job_id: &str) -> Result<JobStatusView, String>;
    fn list_events(&self, job_id: &str, limit: usize) -> Result<Vec<Value>, String>;
}

/// Canonical primary MCP tool names (underscore form) and their `apr.*` aliases (deprecated in `0.79`).
pub const PRIMARY_TOOLS: [&str; 4] = [
    "apr_train_start",
    "apr_train_status",
    "apr_train_cancel",
    "apr_train_events",
];

/// Resolves an underscore primary name or `apr.*` alias to the canonical tool name.
#[must_use]
pub fn resolve_tool_name(name: &str) -> Option<&'static str> {
    match name {
        "apr_train_start" | "apr.train.start" => Some("apr_train_start"),
        "apr_train_status" | "apr.train.status" => Some("apr_train_status"),
        "apr_train_cancel" | "apr.train.cancel" => Some("apr_train_cancel"),
        "apr_train_events" | "apr.train.events" => Some("apr_train_events"),
        _ => None,
    }
}

/// In-process MCP toolset dispatching directly onto `Arc<dyn JobController>`.
pub struct TrainToolSet {
    controller: Arc<dyn JobController>,
}

impl TrainToolSet {
    #[must_use]
    pub fn new(controller: Arc<dyn JobController>) -> Self {
        Self { controller }
    }

    /// Returns the 4 canonical primary tool names.
    #[must_use]
    pub fn tool_names(&self) -> &'static [&'static str] {
        &PRIMARY_TOOLS
    }

    /// Dispatches a tool call by primary name or `apr.*` alias with strict argument validation.
    pub fn call(&self, tool_name: &str, args: &Value) -> Result<Value, String> {
        let canonical = resolve_tool_name(tool_name)
            .ok_or_else(|| format!("unknown training tool: '{tool_name}'"))?;
        match canonical {
            "apr_train_start" => {
                let req: StartJobRequest = serde_json::from_value(args.clone())
                    .map_err(|e| format!("invalid apr_train_start args: {e}"))?;
                if req.recipe_path.trim().is_empty() || req.recipe_path.contains('\0') {
                    return Err("recipe_path must be non-empty and NUL-free".into());
                }
                let st = self.controller.start_job(req)?;
                serde_json::to_value(st).map_err(|e| e.to_string())
            }
            "apr_train_status" => {
                let id = req_job_id(args)?;
                let st = self.controller.job_status(id)?;
                serde_json::to_value(st).map_err(|e| e.to_string())
            }
            "apr_train_cancel" => {
                let id = req_job_id(args)?;
                let st = self.controller.cancel_job(id)?;
                serde_json::to_value(st).map_err(|e| e.to_string())
            }
            "apr_train_events" => {
                let id = req_job_id(args)?;
                let limit = args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .map_or(50, |n| (n as usize).clamp(1, 500));
                let events = self.controller.list_events(id, limit)?;
                let mut obj = Map::new();
                obj.insert("job_id".into(), Value::String(id.to_string()));
                obj.insert("events".into(), Value::Array(events));
                Ok(Value::Object(obj))
            }
            _ => Err(format!("unhandled tool: '{canonical}'")),
        }
    }
}

fn req_job_id(args: &Value) -> Result<&str, String> {
    let id = args
        .get("job_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing or empty 'job_id'".to_string())?;
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(format!("invalid job_id '{id}': allowed [A-Za-z0-9_-]"));
    }
    Ok(id)
}
