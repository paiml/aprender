//! CRUX Magnitude U-2 (#8150): `apr connect <agent>` config patcher & dry-run planner.
//!
//! Generates non-destructive JSON config updates for Claude Code, Codex,
//! OpenCode, and Cline pointing at a running `apr serve` endpoint. Refuses
//! without writing when no server is running, and preserves all unrelated keys
//! in existing config files untouched.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::fmt;

/// Supported coding-agent targets for `apr connect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentTarget {
    /// Anthropic Claude Code CLI.
    ClaudeCode,
    /// OpenAI Codex CLI.
    Codex,
    /// OpenCode CLI.
    OpenCode,
    /// Cline editor extension.
    Cline,
}

impl AgentTarget {
    /// Top-level config key owned by this agent integration.
    #[must_use]
    pub const fn endpoint_key(self) -> &'static str {
        match self {
            Self::ClaudeCode => "anthropicBaseUrl",
            Self::Codex => "openaiBaseUrl",
            Self::OpenCode => "providerBaseUrl",
            Self::Cline => "openAiBaseUrl",
        }
    }
}

/// Refusal reasons for `apr connect`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectError {
    /// No `apr serve` instance is reachable; nothing may be written.
    ServerNotRunning(String),
    /// Existing config JSON is not a JSON object.
    ConfigNotObject,
}

impl fmt::Display for ConnectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ServerNotRunning(url) => {
                write!(f, "no apr serve instance running at {url}; nothing written")
            },
            Self::ConfigNotObject => write!(f, "existing agent config root must be a JSON object"),
        }
    }
}

impl std::error::Error for ConnectError {}

/// Planned config update for `apr connect` (supports `--dry-run` inspection).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectPlan {
    /// Target agent.
    pub agent: AgentTarget,
    /// Base URL written into the agent config.
    pub base_url: String,
    /// Updated JSON document with all unrelated keys preserved.
    pub updated_config: Value,
    /// Recommended CLI run command printed for the user.
    pub run_command: String,
}

/// Plan a non-destructive JSON config update for `agent` pointing at `base_url`.
///
/// Refuses with [`ConnectError::ServerNotRunning`] if `server_reachable` is `false`.
pub fn plan_agent_connect(
    agent: AgentTarget,
    base_url: &str,
    server_reachable: bool,
    existing_config: Option<Value>,
) -> Result<ConnectPlan, ConnectError> {
    if !server_reachable {
        return Err(ConnectError::ServerNotRunning(base_url.to_string()));
    }
    let mut obj: Map<String, Value> = match existing_config {
        None => Map::new(),
        Some(Value::Object(m)) => m,
        Some(_) => return Err(ConnectError::ConfigNotObject),
    };
    obj.insert(
        agent.endpoint_key().to_string(),
        Value::String(base_url.to_string()),
    );
    let run_command = match agent {
        AgentTarget::ClaudeCode => format!("ANTHROPIC_BASE_URL={base_url} claude"),
        AgentTarget::Codex => format!("OPENAI_BASE_URL={base_url} codex"),
        AgentTarget::OpenCode => format!("OPENCODE_BASE_URL={base_url} opencode"),
        AgentTarget::Cline => format!("apr serve status --url {base_url}"),
    };
    Ok(ConnectPlan {
        agent,
        base_url: base_url.to_string(),
        updated_config: Value::Object(obj),
        run_command,
    })
}

#[cfg(test)]
#[path = "agent_connect_tests.rs"]
mod tests;
