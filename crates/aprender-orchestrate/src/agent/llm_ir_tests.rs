//! Unit and falsification tests for `ConversationIr`, alias table, split budgets, and `/model`.

use super::*;

#[test]
fn wire_protocol_parses_canonical_and_short_prefixes() {
    assert_eq!(
        WireProtocol::parse_prefix("chat_completions").expect("chat_completions"),
        WireProtocol::ChatCompletions
    );
    assert_eq!(
        WireProtocol::parse_prefix("openai").expect("openai"),
        WireProtocol::ChatCompletions
    );
    assert_eq!(
        WireProtocol::parse_prefix("responses").expect("responses"),
        WireProtocol::OpenAiResponses
    );
    assert_eq!(
        WireProtocol::parse_prefix("anthropic").expect("anthropic"),
        WireProtocol::AnthropicMessages
    );
    assert!(matches!(
        WireProtocol::parse_prefix("unknown_proto"),
        Err(IrError::UnknownProtocol(_))
    ));
}

#[test]
fn stop_reason_parser_fails_closed_on_unknown_values() {
    assert_eq!(
        parse_wire_stop_reason(WireProtocol::ChatCompletions, "tool_calls").expect("tool_calls"),
        WireStopReason::ToolUse
    );
    assert_eq!(
        parse_wire_stop_reason(WireProtocol::AnthropicMessages, "end_turn").expect("end_turn"),
        WireStopReason::EndTurn
    );
    assert_eq!(
        parse_wire_stop_reason(WireProtocol::OpenAiResponses, "incomplete").expect("incomplete"),
        WireStopReason::MaxTokens
    );
    assert!(matches!(
        parse_wire_stop_reason(WireProtocol::ChatCompletions, "mystery_reason"),
        Err(IrError::UnknownStopReason { .. })
    ));
}

#[test]
fn tool_name_alias_table_sanitizes_mcp_names_and_disambiguates_collisions() {
    let table = ToolNameAliasTable::build(["mcp.docs/search", "mcp_docs_search", "read_file"])
        .expect("build alias table");
    let w1 = table.to_wire("mcp.docs/search");
    let w2 = table.to_wire("mcp_docs_search");
    // Already-valid wire name must be preserved verbatim (not renamed by MCP tool).
    assert_eq!(w2.as_ref(), "mcp_docs_search");
    assert_ne!(w1.as_ref(), w2.as_ref(), "colliding sanitized names must disambiguate");
    assert!(w1.len() <= MAX_WIRE_TOOL_NAME_LEN);
    assert!(w2.len() <= MAX_WIRE_TOOL_NAME_LEN);
    assert_eq!(table.to_canonical(&w1), "mcp.docs/search");
    assert_eq!(table.to_canonical(&w2), "mcp_docs_search");
    assert_eq!(table.to_wire("read_file").as_ref(), "read_file");

    assert!(matches!(ToolNameAliasTable::build(["bad\nname"]), Err(IrError::InvalidToolName(_))));
}

#[test]
fn tool_name_alias_table_resolves_secondary_collisions_and_long_name_truncations() {
    // First find what "mcp.docs/search" disambiguates to when "mcp_docs_search" is taken.
    let base_table =
        ToolNameAliasTable::build(["mcp.docs/search", "mcp_docs_search"]).expect("base");
    let first_disambig = base_table.to_wire("mcp.docs/search").into_owned();

    // Now pre-occupy that exact disambiguated name as a valid tool; build must probe again.
    let names = ["mcp_docs_search", "mcp.docs/search", first_disambig.as_str()];
    let table = ToolNameAliasTable::build(names).expect("secondary collision table");

    let w_valid = table.to_wire("mcp_docs_search");
    let w_preoccupied = table.to_wire(&first_disambig);
    let w_mcp = table.to_wire("mcp.docs/search");

    assert_eq!(w_valid.as_ref(), "mcp_docs_search");
    assert_eq!(w_preoccupied.as_ref(), first_disambig.as_str());
    assert_ne!(w_mcp.as_ref(), w_valid.as_ref());
    assert_ne!(w_mcp.as_ref(), w_preoccupied.as_ref());
    assert!(w_mcp.len() <= MAX_WIRE_TOOL_NAME_LEN);

    for canonical in names {
        let w = table.to_wire(canonical);
        assert_eq!(table.to_canonical(&w), canonical, "bijection failed for {canonical}");
    }

    // >64-char truncation collision: two long names with identical 64-char prefix.
    let prefix = "a".repeat(64);
    let long_a = format!("{prefix}_one");
    let long_b = format!("{prefix}_two");
    let long_table = ToolNameAliasTable::build([long_a.as_str(), long_b.as_str()]).expect("long");
    let wa = long_table.to_wire(&long_a);
    let wb = long_table.to_wire(&long_b);
    assert_ne!(wa.as_ref(), wb.as_ref());
    assert!(wa.len() <= MAX_WIRE_TOOL_NAME_LEN);
    assert!(wb.len() <= MAX_WIRE_TOOL_NAME_LEN);
    assert_eq!(long_table.to_canonical(&wa), long_a);
    assert_eq!(long_table.to_canonical(&wb), long_b);
}

#[test]
fn to_wire_sanitizes_unknown_historical_names_and_anthropic_tool_call_ids() {
    let table = ToolNameAliasTable::build(["mcp_old_tool"]).expect("table");
    let unknown = table.to_wire("mcp.old/tool");
    assert!(unknown.len() <= MAX_WIRE_TOOL_NAME_LEN);
    assert!(unknown.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'));
    assert_ne!(unknown.as_ref(), "mcp_old_tool", "must not collide with registered tool");

    assert_eq!(sanitize_anthropic_tool_call_id("toolu_01ABC-9").expect("valid"), "toolu_01ABC-9");
    let s1 = sanitize_anthropic_tool_call_id("call.foo/bar:1").expect("sanitized");
    let s2 = sanitize_anthropic_tool_call_id("call.foo/bar:1").expect("deterministic");
    let s3 = sanitize_anthropic_tool_call_id("call_foo_bar_1").expect("distinct");
    assert_eq!(s1, s2);
    assert_ne!(s1, s3);
    assert!(s1.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'));
    assert!(sanitize_anthropic_tool_call_id("").is_err());
    assert!(sanitize_anthropic_tool_call_id("   ").is_err());
}

#[test]
fn target_model_rejects_invalid_empty_whitespace_and_control_ids() {
    for bad in ["", "   ", " gpt-4o", "gpt-4o ", "gpt-4o --extra", "gpt-4o\t1", "gpt-4o\n"] {
        assert!(
            matches!(
                TargetModel::new(WireProtocol::ChatCompletions, bad),
                Err(IrError::InvalidModelId(_))
            ),
            "expected InvalidModelId for {bad:?}"
        );
    }
    let ok = TargetModel::new(WireProtocol::ChatCompletions, "qwen2.5-coder:7b").expect("ok");
    assert_eq!(ok.model_id, "qwen2.5-coder:7b");
}

#[test]
fn split_budgets_bound_transport_retries_and_exhaust_validation_budget() {
    let policy = TransportRetryPolicy {
        max_attempts: 3,
        base_backoff_ms: 100,
        max_backoff_ms: 1_000,
        max_retry_after_ms: 5_000,
        deadline_ms: 10_000,
    };
    assert_eq!(policy.next_delay_ms(0, 0, None), Err(IrError::TransportRetryExhausted));
    assert_eq!(policy.next_delay_ms(1, 0, None).expect("attempt 1"), 100);
    assert_eq!(policy.next_delay_ms(2, 100, Some(2_000)).expect("retry-after"), 2_000);
    assert_eq!(policy.next_delay_ms(2, 100, Some(99_000)).expect("capped retry-after"), 5_000);
    assert_eq!(policy.next_delay_ms(3, 100, None), Err(IrError::TransportRetryExhausted));
    assert_eq!(policy.next_delay_ms(1, 9_950, None), Err(IrError::TransportRetryExhausted));
    // Exact deadline boundary: desired == remaining_deadline must fail closed.
    assert_eq!(policy.next_delay_ms(1, 9_900, None), Err(IrError::TransportRetryExhausted));
    assert_eq!(policy.next_delay_ms(1, 9_899, None).expect("1ms before deadline"), 100);
    assert_eq!(policy.next_delay_ms(1, 10_000, None), Err(IrError::TransportRetryExhausted));

    let mut val = ValidationRetryBudget::new(2);
    assert_eq!(val.remaining(), 2);
    assert_eq!(val.consume_one().expect("1st"), 1);
    assert_eq!(val.remaining(), 1);
    assert_eq!(val.consume_one().expect("2nd"), 0);
    assert_eq!(val.remaining(), 0);
    assert_eq!(val.consume_one(), Err(IrError::ValidationBudgetExhausted));
}

#[test]
fn quiescent_model_switch_refuses_in_flight_and_tracks_cache_reset() {
    let current = TargetModel::new(WireProtocol::ChatCompletions, "qwen2.5-coder-7b").expect("cur");
    let same = current.clone();
    let other = TargetModel::new(WireProtocol::AnthropicMessages, "claude-sonnet-4-20250514")
        .expect("other");

    assert_eq!(
        switch_model_quiescent(true, &current, other.clone()),
        Err(IrError::ModelSwitchWhileInFlight)
    );
    let unchanged = switch_model_quiescent(false, &current, same).expect("same");
    assert!(!unchanged.cache_reset);

    let switched = switch_model_quiescent(false, &current, other.clone()).expect("switch");
    assert!(switched.cache_reset);
    assert_eq!(switched.target, other);
}
