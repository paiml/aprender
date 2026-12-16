//! Falsification tests for CRUX Magnitude U-2 (#8150) `apr connect <agent>` planner.

use realizar::agent_connect::{plan_agent_connect, AgentTarget, ConnectError};
use serde_json::json;

#[test]
fn u2_negative_control_no_server_running_refuses_and_writes_nothing() {
    let existing = json!({"theme": "dark", "telemetry": false});
    let err = plan_agent_connect(
        AgentTarget::ClaudeCode,
        "http://127.0.0.1:8080",
        false,
        Some(existing),
    )
    .expect_err("unreachable server must be refused");
    assert_eq!(
        err,
        ConnectError::ServerNotRunning("http://127.0.0.1:8080".to_string())
    );
    assert!(err.to_string().contains("nothing written"));
}

#[test]
fn u2_negative_control_preserves_unrelated_keys_identically() {
    let existing = json!({
        "theme": "solarized",
        "customFlags": [1, 2, 3],
        "nested": {"keep": true}
    });
    let plan = plan_agent_connect(
        AgentTarget::ClaudeCode,
        "http://127.0.0.1:8080",
        true,
        Some(existing),
    )
    .expect("valid connect plan");

    assert_eq!(plan.updated_config["theme"], json!("solarized"));
    assert_eq!(plan.updated_config["customFlags"], json!([1, 2, 3]));
    assert_eq!(plan.updated_config["nested"], json!({"keep": true}));
    assert_eq!(
        plan.updated_config["anthropicBaseUrl"],
        json!("http://127.0.0.1:8080")
    );
    assert!(plan
        .run_command
        .contains("ANTHROPIC_BASE_URL=http://127.0.0.1:8080"));
}

#[test]
fn u2_supports_all_four_agents_and_refuses_non_object_config() {
    for agent in [
        AgentTarget::ClaudeCode,
        AgentTarget::Codex,
        AgentTarget::OpenCode,
        AgentTarget::Cline,
    ] {
        let plan = plan_agent_connect(agent, "http://127.0.0.1:8080", true, None)
            .expect("empty config should succeed");
        assert_eq!(
            plan.updated_config[agent.endpoint_key()],
            json!("http://127.0.0.1:8080")
        );
    }
    assert_eq!(
        plan_agent_connect(
            AgentTarget::Codex,
            "http://127.0.0.1:8080",
            true,
            Some(json!(["not-an-object"]))
        ),
        Err(ConnectError::ConfigNotObject)
    );
}
