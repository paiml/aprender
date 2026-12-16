//! Falsification tests for CRUX Magnitude U-2 (#8150) `apr connect <agent>` planner.

use crate::agent_connect::{
    disconnect_agent_config, plan_agent_connect, plan_agent_connect_with_scope, AgentTarget,
    ConnectError, ConnectScope,
};
use serde_json::json;

const ALL: &[&str] = &["/v1/messages", "/v1/chat/completions"];
const URL: &str = "http://127.0.0.1:8080";

#[test]
fn u2_negative_control_no_server_running_refuses_and_writes_nothing() {
    let existing = json!({"theme": "dark", "telemetry": false});
    let err = plan_agent_connect(
        AgentTarget::ClaudeCode,
        "http://127.0.0.1:8080",
        false,
        ALL,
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
        ALL,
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
        let plan = plan_agent_connect(agent, "http://127.0.0.1:8080", true, ALL, None)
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
            ALL,
            Some(json!(["not-an-object"]))
        ),
        Err(ConnectError::ConfigNotObject)
    );
}

#[test]
fn d16_chat_completions_only_server_refuses_claude_code_naming_messages_route() {
    let chat = &["/v1/chat/completions"];
    let err = plan_agent_connect(AgentTarget::ClaudeCode, URL, true, chat, None)
        .expect_err("ClaudeCode must refuse when /v1/messages is not advertised");
    assert_eq!(
        err,
        ConnectError::MissingRoute {
            agent: AgentTarget::ClaudeCode,
            route: "/v1/messages",
        }
    );
    assert!(err.to_string().contains("/v1/messages"));
    assert!(err.to_string().contains("nothing written"));
    assert!(plan_agent_connect(AgentTarget::Codex, URL, true, chat, None).is_ok());
}

#[test]
fn d16_defaults_to_project_local_and_reversible_disconnect_round_trips() {
    let existing = json!({"theme": "nord", "nested": {"keep": true}});
    let plan = plan_agent_connect(
        AgentTarget::ClaudeCode,
        URL,
        true,
        ALL,
        Some(existing.clone()),
    )
    .expect("project-local connect plan");
    assert_eq!(plan.scope, ConnectScope::ProjectLocal);
    assert!(plan.writes_file());
    assert_eq!(plan.previous_endpoint_value, None);
    assert_eq!(
        disconnect_agent_config(
            AgentTarget::ClaudeCode,
            plan.updated_config,
            plan.previous_endpoint_value,
        ),
        Ok(existing.clone())
    );

    // Pre-set anthropicBaseUrl must be recorded and restored on disconnect (never deleted).
    let preset = json!({
        "theme": "nord",
        "anthropicBaseUrl": "https://api.anthropic.com"
    });
    let preset_plan = plan_agent_connect(
        AgentTarget::ClaudeCode,
        URL,
        true,
        ALL,
        Some(preset.clone()),
    )
    .expect("preset connect plan");
    assert_eq!(
        preset_plan.previous_endpoint_value,
        Some(json!("https://api.anthropic.com"))
    );
    assert_eq!(preset_plan.updated_config["anthropicBaseUrl"], json!(URL));
    assert_eq!(
        disconnect_agent_config(
            AgentTarget::ClaudeCode,
            preset_plan.updated_config,
            preset_plan.previous_endpoint_value,
        ),
        Ok(preset)
    );

    let env_plan = plan_agent_connect_with_scope(
        AgentTarget::Codex,
        URL,
        true,
        ALL,
        ConnectScope::EnvOnly,
        Some(existing.clone()),
    )
    .expect("env-only plan");
    assert!(!env_plan.writes_file());
    assert_eq!(env_plan.updated_config, existing);

    let bad = ConnectScope::Global {
        backup_path: "  ".into(),
    };
    let ok = ConnectScope::Global {
        backup_path: ".apr/backup.json".into(),
    };
    assert_eq!(
        plan_agent_connect_with_scope(AgentTarget::Codex, URL, true, ALL, bad, None),
        Err(ConnectError::GlobalBackupRequired)
    );
    assert!(plan_agent_connect_with_scope(AgentTarget::Codex, URL, true, ALL, ok, None).is_ok());
    assert_eq!(
        disconnect_agent_config(AgentTarget::Codex, json!(["bad"]), None),
        Err(ConnectError::ConfigNotObject)
    );
}

#[test]
fn d16_idempotent_reconnect_then_disconnect_preserves_original_state() {
    let url_b = "http://127.0.0.1:9090";

    // Case 1: unset -> connect(A) -> connect(B) -> disconnect removes endpoint & backup key.
    let empty = json!({"theme": "nord"});
    let first = plan_agent_connect(AgentTarget::ClaudeCode, URL, true, ALL, Some(empty.clone()))
        .expect("first connect");
    assert_eq!(first.previous_endpoint_value, None);
    let second = plan_agent_connect(
        AgentTarget::ClaudeCode,
        url_b,
        true,
        ALL,
        Some(first.updated_config),
    )
    .expect("second connect to B");
    assert_eq!(second.previous_endpoint_value, None);
    assert_eq!(
        disconnect_agent_config(AgentTarget::ClaudeCode, second.updated_config, None),
        Ok(empty)
    );

    // Case 2: pre-existing custom -> connect(A) -> connect(B) -> disconnect restores custom.
    let custom = json!({
        "theme": "nord",
        "anthropicBaseUrl": "https://custom.example.com"
    });
    let first_c = plan_agent_connect(
        AgentTarget::ClaudeCode,
        URL,
        true,
        ALL,
        Some(custom.clone()),
    )
    .expect("first connect with custom URL");
    let second_c = plan_agent_connect(
        AgentTarget::ClaudeCode,
        url_b,
        true,
        ALL,
        Some(first_c.updated_config),
    )
    .expect("second connect to B preserves original custom backup");
    assert_eq!(
        second_c.previous_endpoint_value,
        Some(json!("https://custom.example.com"))
    );
    assert_eq!(
        disconnect_agent_config(AgentTarget::ClaudeCode, second_c.updated_config, None),
        Ok(custom)
    );

    // Case 3: pre-existing A (already equal to base_url) -> connect(A) -> disconnect preserves A!
    let preset_same = json!({
        "theme": "nord",
        "anthropicBaseUrl": URL
    });
    let same_plan = plan_agent_connect(
        AgentTarget::ClaudeCode,
        URL,
        true,
        ALL,
        Some(preset_same.clone()),
    )
    .expect("connect when already set to A");
    assert_eq!(same_plan.previous_endpoint_value, Some(json!(URL)));
    assert_eq!(
        disconnect_agent_config(AgentTarget::ClaudeCode, same_plan.updated_config, None),
        Ok(preset_same)
    );

    // Case 4: non-string pre-existing endpoint (null/number) fails closed on connect (nothing written).
    for bad_existing in [
        json!({"anthropicBaseUrl": null, "theme": "dark"}),
        json!({"anthropicBaseUrl": 123, "theme": "dark"}),
    ] {
        assert_eq!(
            plan_agent_connect(AgentTarget::ClaudeCode, URL, true, ALL, Some(bad_existing)),
            Err(ConnectError::MalformedBackup)
        );
    }

    // Case 5: unconnected config (no backup key) -> disconnect leaves user endpoint untouched
    // even if a caller passes Some(null) as previous_value.
    let unconnected = json!({"anthropicBaseUrl": "https://api.anthropic.com"});
    assert_eq!(
        disconnect_agent_config(
            AgentTarget::ClaudeCode,
            unconnected.clone(),
            Some(json!(null)),
        ),
        Ok(unconnected)
    );

    // Case 6: non-string live endpoint fails closed on BOTH connect and disconnect even when
    // a valid backup key is already present.
    let non_string_live = json!({
        "anthropicBaseUrl": 5,
        "_aprBackupAnthropicBaseUrl": {"present": false}
    });
    assert_eq!(
        plan_agent_connect(
            AgentTarget::ClaudeCode,
            URL,
            true,
            ALL,
            Some(non_string_live.clone()),
        ),
        Err(ConnectError::MalformedBackup)
    );
    assert_eq!(
        disconnect_agent_config(AgentTarget::ClaudeCode, non_string_live, None),
        Err(ConnectError::MalformedBackup)
    );

    // Case 7: malformed or non-string backup metadata fails closed and never mutates the live endpoint.
    for bad_backup in [
        json!("junk"),
        json!({"present": true}),
        json!({"present": true, "value": null}),
        json!({"present": true, "value": 123}),
        json!({"present": true, "value": {"nested": true}}),
    ] {
        let cfg = json!({
            "anthropicBaseUrl": "https://api.anthropic.com",
            "_aprBackupAnthropicBaseUrl": bad_backup
        });
        assert_eq!(
            disconnect_agent_config(AgentTarget::ClaudeCode, cfg, None),
            Err(ConnectError::MalformedBackup)
        );
    }
}
