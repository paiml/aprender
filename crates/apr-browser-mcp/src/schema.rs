//! Canonical 12-tool MCP browser schema registry (`APR-BROWSER-001` PR-3/3).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Exact 12 canonical MCP browser tool names exposed by `apr mcp --browser` & `apr code`.
pub const MCP_BROWSER_TOOL_NAMES: [&str; 12] = [
    "browser_open_session",
    "browser_goto",
    "browser_a11y_snapshot",
    "browser_click",
    "browser_type",
    "browser_screenshot",
    "browser_handle_dialog",
    "browser_upload_file",
    "browser_publish",
    "browser_eval",
    "browser_webmcp_call",
    "browser_audit_log",
];

/// MCP tool descriptor compatible with JSON-RPC `tools/list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolSpec {
    /// Canonical tool identifier.
    pub name: String,
    /// Concise human-readable description.
    pub description: String,
    /// JSON Schema (`type: "object"`) for tool input parameters.
    pub input_schema: Value,
}

fn object_schema(required: &[&str]) -> Value {
    let mut props = Map::new();
    let mut req_vals = Vec::with_capacity(required.len());
    for &field in required {
        let mut f = Map::new();
        f.insert("type".to_string(), Value::String("string".to_string()));
        props.insert(field.to_string(), Value::Object(f));
        req_vals.push(Value::String(field.to_string()));
    }
    let mut root = Map::new();
    root.insert("type".to_string(), Value::String("object".to_string()));
    root.insert("properties".to_string(), Value::Object(props));
    root.insert("required".to_string(), Value::Array(req_vals));
    Value::Object(root)
}

fn spec(name: &str, description: &str, required: &[&str]) -> McpToolSpec {
    McpToolSpec {
        name: name.to_string(),
        description: description.to_string(),
        input_schema: object_schema(required),
    }
}

/// Return all 12 canonical MCP browser tool descriptors.
#[must_use]
pub fn list_browser_tools() -> Vec<McpToolSpec> {
    vec![
        spec(
            "browser_open_session",
            "Open a profile-pinned daemon session bound to Unix socket peer_cred",
            &["profile"],
        ),
        spec(
            "browser_goto",
            "Navigate active session with Fetch.enable policy gating and load-time dialog race",
            &["session_id", "url"],
        ),
        spec(
            "browser_a11y_snapshot",
            "Capture priority-pruned byte-budgeted A11y tree with nonce-wrapped untrusted text",
            &["session_id"],
        ),
        spec(
            "browser_click",
            "Click an epoch-validated element after anti-clickjacking DOM.getNodeForLocation check",
            &["session_id", "backend_node_id", "nav_epoch"],
        ),
        spec(
            "browser_type",
            "Type plaintext or origin-keyed OS keyring credential (returns typed_chars only)",
            &["session_id", "backend_node_id", "nav_epoch"],
        ),
        spec(
            "browser_screenshot",
            "Capture viewport-only annotated screenshot with explicit scale factor and overlays",
            &["session_id"],
        ),
        spec(
            "browser_handle_dialog",
            "Accept or dismiss active JS dialog and return redacted dialog message",
            &["session_id", "accept"],
        ),
        spec(
            "browser_upload_file",
            "Stream-hash and verify file SHA256 into sealed staging file before upload",
            &["session_id", "src_path", "expected_sha256"],
        ),
        spec(
            "browser_publish",
            "Verify Ed25519 PUBLISH FREE receipt and consume single-use nonce before publishing",
            &["session_id", "item_id", "receipt", "signature"],
        ),
        spec(
            "browser_eval",
            "Evaluate JavaScript on dev ephemeral profiles only (structurally denied on auth profiles)",
            &["session_id", "expression"],
        ),
        spec(
            "browser_webmcp_call",
            "Invoke an operator-allowlisted read-only WebMCP tool (unknown = mutating = denied)",
            &["session_id", "tool_name"],
        ),
        spec(
            "browser_audit_log",
            "Verify SHA256 hash chain and return redacted daemon audit ledger entries",
            &["session_id"],
        ),
    ]
}
