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
    assert_ne!(w1, w2, "colliding sanitized names must disambiguate");
    assert!(w1.len() <= MAX_WIRE_TOOL_NAME_LEN);
    assert!(w2.len() <= MAX_WIRE_TOOL_NAME_LEN);
    assert_eq!(table.to_canonical(w1), "mcp.docs/search");
    assert_eq!(table.to_canonical(w2), "mcp_docs_search");
    assert_eq!(table.to_wire("read_file"), "read_file");

    assert!(matches!(ToolNameAliasTable::build(["bad\nname"]), Err(IrError::InvalidToolName(_))));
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
    assert_eq!(policy.next_delay_ms(1, 0, None).expect("attempt 1"), 100);
    assert_eq!(policy.next_delay_ms(2, 100, Some(2_000)).expect("retry-after"), 2_000);
    assert_eq!(policy.next_delay_ms(2, 100, Some(99_000)).expect("capped retry-after"), 5_000);
    assert_eq!(policy.next_delay_ms(3, 100, None), Err(IrError::TransportRetryExhausted));
    assert_eq!(policy.next_delay_ms(1, 9_950, None), Err(IrError::TransportRetryExhausted));

    let mut val = ValidationRetryBudget::new(2);
    assert_eq!(val.consume_one().expect("1st"), 1);
    assert_eq!(val.consume_one().expect("2nd"), 0);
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
