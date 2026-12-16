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

    /// Config key storing the pre-connect endpoint value for reversible disconnect.
    #[must_use]
    pub const fn backup_key(self) -> &'static str {
        match self {
            Self::ClaudeCode => "_aprBackupAnthropicBaseUrl",
            Self::Codex => "_aprBackupOpenaiBaseUrl",
            Self::OpenCode => "_aprBackupProviderBaseUrl",
            Self::Cline => "_aprBackupOpenAiBaseUrl",
        }
    }

    /// HTTP route that `apr serve` must advertise before configuring this agent.
    #[must_use]
    pub const fn required_route(self) -> &'static str {
        match self {
            Self::ClaudeCode => "/v1/messages",
            Self::Codex | Self::OpenCode | Self::Cline => "/v1/chat/completions",
        }
    }
}

/// Configuration write scope for `apr connect` (defaults to project-local).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ConnectScope {
    /// Write only to a project-local configuration file (default).
    #[default]
    ProjectLocal,
    /// Print environment variable lines only; do not write any config file.
    EnvOnly,
    /// Explicitly modify a global user config file with a recorded backup path.
    Global {
        /// Path where the original global config is backed up before writing.
        backup_path: String,
    },
}

/// Refusal reasons for `apr connect`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectError {
    /// No `apr serve` instance is reachable; nothing may be written.
    ServerNotRunning(String),
    /// Server is reachable but does not advertise the agent's required route.
    MissingRoute {
        /// Target agent whose required route is missing.
        agent: AgentTarget,
        /// Required HTTP route path that the server did not advertise.
        route: &'static str,
    },
    /// Global scope was requested without a non-empty backup path.
    GlobalBackupRequired,
    /// Existing config JSON is not a JSON object.
    ConfigNotObject,
    /// Embedded `_aprBackup*` metadata is malformed; refusing to mutate endpoint.
    MalformedBackup,
}

impl fmt::Display for ConnectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ServerNotRunning(url) => {
                write!(f, "no apr serve instance running at {url}; nothing written")
            },
            Self::MissingRoute { agent, route } => write!(
                f,
                "apr serve does not advertise required route {route} for {agent:?}; nothing written"
            ),
            Self::GlobalBackupRequired => write!(
                f,
                "global agent config write requires a non-empty backup_path; nothing written"
            ),
            Self::ConfigNotObject => write!(f, "existing agent config root must be a JSON object"),
            Self::MalformedBackup => {
                write!(
                    f,
                    "malformed _aprBackup metadata; refusing to mutate endpoint"
                )
            },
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
    /// Effective write scope for this plan.
    pub scope: ConnectScope,
    /// Updated JSON document with all unrelated keys preserved.
    pub updated_config: Value,
    /// Previous value of `agent.endpoint_key()` before connecting, if any (for reversible disconnect).
    /// `None` when the key was unset or already pointed at `base_url` (idempotent re-connect).
    pub previous_endpoint_value: Option<Value>,
    /// True when `agent.endpoint_key()` already equaled `base_url` before this call.
    pub already_connected: bool,
    /// Recommended CLI run command printed for the user.
    pub run_command: String,
}

impl ConnectPlan {
    /// Whether applying this plan writes a configuration file on disk.
    #[must_use]
    pub fn writes_file(&self) -> bool {
        !matches!(self.scope, ConnectScope::EnvOnly)
    }

    /// Preserve an earlier backup when re-connecting an already-connected config so
    /// repeated `connect` calls never overwrite a pre-existing third-party endpoint.
    #[must_use]
    pub fn preserved_backup(&self, prior_backup: Option<Value>) -> Option<Value> {
        if self.already_connected {
            prior_backup
        } else {
            self.previous_endpoint_value.clone()
        }
    }
}

/// Plan a non-destructive project-local JSON config update for `agent` pointing at `base_url`.
///
/// Refuses with [`ConnectError::ServerNotRunning`] if `server_reachable` is `false`, or
/// [`ConnectError::MissingRoute`] if `agent.required_route()` is absent from `advertised_routes`.
pub fn plan_agent_connect(
    agent: AgentTarget,
    base_url: &str,
    server_reachable: bool,
    advertised_routes: &[&str],
    existing_config: Option<Value>,
) -> Result<ConnectPlan, ConnectError> {
    plan_agent_connect_with_scope(
        agent,
        base_url,
        server_reachable,
        advertised_routes,
        ConnectScope::default(),
        existing_config,
    )
}

fn decode_backup(val: &Value) -> Result<Option<Value>, ConnectError> {
    let obj = val.as_object().ok_or(ConnectError::MalformedBackup)?;
    match obj.get("present").and_then(Value::as_bool) {
        Some(false) if obj.len() == 1 => Ok(None),
        Some(true) if obj.len() == 2 => match obj.get("value") {
            Some(v @ Value::String(_)) => Ok(Some(v.clone())),
            _ => Err(ConnectError::MalformedBackup),
        },
        _ => Err(ConnectError::MalformedBackup),
    }
}

fn apply_connect_write(
    obj: &mut Map<String, Value>,
    agent: AgentTarget,
    scope: &ConnectScope,
    target_val: Value,
) -> Result<Option<Value>, ConnectError> {
    let endpoint_key = agent.endpoint_key();
    if matches!(scope, ConnectScope::EnvOnly) {
        return Ok(obj.get(endpoint_key).cloned());
    }
    let backup_key = agent.backup_key();
    if !obj.contains_key(backup_key) {
        let entry = match obj.get(endpoint_key) {
            None => serde_json::json!({"present": false}),
            Some(v @ Value::String(_)) => serde_json::json!({"present": true, "value": v}),
            Some(_) => return Err(ConnectError::MalformedBackup),
        };
        obj.insert(backup_key.to_string(), entry);
    }
    obj.insert(endpoint_key.to_string(), target_val);
    obj.get(backup_key)
        .map(decode_backup)
        .transpose()
        .map(Option::flatten)
}

/// Plan an `apr connect` update with an explicit [`ConnectScope`].
pub fn plan_agent_connect_with_scope(
    agent: AgentTarget,
    base_url: &str,
    server_reachable: bool,
    advertised_routes: &[&str],
    scope: ConnectScope,
    existing_config: Option<Value>,
) -> Result<ConnectPlan, ConnectError> {
    if !server_reachable {
        return Err(ConnectError::ServerNotRunning(base_url.to_string()));
    }
    let required = agent.required_route();
    if !advertised_routes
        .iter()
        .any(|route| route.trim_end_matches('/') == required)
    {
        return Err(ConnectError::MissingRoute {
            agent,
            route: required,
        });
    }
    if let ConnectScope::Global { ref backup_path } = scope {
        if backup_path.trim().is_empty() {
            return Err(ConnectError::GlobalBackupRequired);
        }
    }
    let mut obj: Map<String, Value> = match existing_config {
        None => Map::new(),
        Some(Value::Object(m)) => m,
        Some(_) => return Err(ConnectError::ConfigNotObject),
    };
    let target_val = Value::String(base_url.to_string());
    let already_connected = obj.get(agent.endpoint_key()) == Some(&target_val);
    let previous_endpoint_value = apply_connect_write(&mut obj, agent, &scope, target_val)?;
    let run_command = match agent {
        AgentTarget::ClaudeCode => format!("ANTHROPIC_BASE_URL={base_url} claude"),
        AgentTarget::Codex => format!("OPENAI_BASE_URL={base_url} codex"),
        AgentTarget::OpenCode => format!("OPENCODE_BASE_URL={base_url} opencode"),
        AgentTarget::Cline => format!("apr serve status --url {base_url}"),
    };
    Ok(ConnectPlan {
        agent,
        base_url: base_url.to_string(),
        scope,
        updated_config: Value::Object(obj),
        previous_endpoint_value,
        already_connected,
        run_command,
    })
}

/// Reverse an `apr connect` write on `existing_config`: restores the embedded
/// backup key when present (removing the endpoint key only when originally
/// unset) and strips the backup key. When no backup key is present, returns
/// `existing_config` unchanged so unconnected user endpoints are never deleted.
pub fn disconnect_agent_config(
    agent: AgentTarget,
    existing_config: Value,
    previous_value: Option<Value>,
) -> Result<Value, ConnectError> {
    let Value::Object(mut obj) = existing_config else {
        return Err(ConnectError::ConfigNotObject);
    };
    let Some(backup) = obj.get(agent.backup_key()) else {
        if let Some(prev) = previous_value {
            obj.insert(agent.endpoint_key().to_string(), prev);
        }
        return Ok(Value::Object(obj));
    };
    let restored = decode_backup(backup)?;
    obj.remove(agent.backup_key());
    match restored {
        Some(prev) => {
            obj.insert(agent.endpoint_key().to_string(), prev);
        },
        None => {
            obj.remove(agent.endpoint_key());
        },
    }
    Ok(Value::Object(obj))
}

#[cfg(test)]
#[path = "agent_connect_tests.rs"]
mod tests;
