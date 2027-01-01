//! Golden prefix-cache stability, cross-provider switching, and streaming parser tests.

use super::*;
use crate::agent::driver::ToolDefinition;
use serde_json::json;

fn sample_tools() -> (Vec<ToolDefinition>, ToolNameAliasTable) {
    let tools = vec![
        ToolDefinition {
            name: "mcp.docs/search".to_string(),
            description: "Search docs".to_string(),
            input_schema: json!({
                "properties": { "z": { "type": "string" }, "a": { "type": "integer" } },
                "required": ["a"],
                "type": "object"
            }),
        },
        ToolDefinition {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            input_schema: json!({ "type": "object" }),
        },
    ];
    let aliases = ToolNameAliasTable::build(tools.iter().map(|t| t.name.as_str())).expect("alias");
    (tools, aliases)
}

fn sample_history_anthropic() -> Vec<ConversationItem> {
    vec![
        ConversationItem::System("Be precise.".to_string()),
        ConversationItem::User { parts: vec![ContentPart::Text("Find docs".to_string())] },
        ConversationItem::Assistant(AssistantTurn {
            provider: WireProtocol::AnthropicMessages,
            resolved_model_id: "claude-sonnet-4-20250514".to_string(),
            blocks: vec![
                AssistantBlock::Reasoning {
                    text: Some("checking docs".to_string()),
                    opaque_signature: Some("sig_abc123".to_string()),
                    redacted: false,
                },
                AssistantBlock::ToolCall(IrToolCall {
                    id: "call_1".to_string(),
                    name: "mcp.docs/search".to_string(),
                    arguments: json!({ "a": 1, "z": "hi" }),
                }),
            ],
        }),
        ConversationItem::ToolOutput {
            tool_call_id: "call_1".to_string(),
            tool_name: "mcp.docs/search".to_string(),
            content: "doc hit".to_string(),
            is_error: false,
        },
    ]
}

#[test]
fn anthropic_prefix_stays_byte_identical_when_appending_next_turn() {
    let (tools, aliases) = sample_tools();
    let target =
        TargetModel::new(WireProtocol::AnthropicMessages, "claude-sonnet-4-20250514").expect("t");

    let h1 = sample_history_anthropic();
    let c1 = compile_anthropic_messages(&h1, &target, &tools, &aliases).expect("c1");

    let mut h2 = h1;
    h2.push(ConversationItem::User { parts: vec![ContentPart::Text("Summarize".to_string())] });
    let c2 = compile_anthropic_messages(&h2, &target, &tools, &aliases).expect("c2");

    // First 2 messages (user + assistant with thinking signature) must be byte-identical.
    let m1 = c1["messages"].as_array().expect("m1");
    let m2 = c2["messages"].as_array().expect("m2");
    assert_eq!(
        serde_json::to_string(&m1[0]).expect("s"),
        serde_json::to_string(&m2[0]).expect("s")
    );
    assert_eq!(
        serde_json::to_string(&m1[1]).expect("s"),
        serde_json::to_string(&m2[1]).expect("s")
    );
    // Opaque signature is preserved on same-model turn.
    assert_eq!(m1[1]["content"][0]["signature"], "sig_abc123");
    // MCP tool name was aliased to Anthropic-safe format.
    assert_eq!(m1[1]["content"][1]["name"], "mcp_docs_search");
}

#[test]
fn cross_provider_switch_strips_opaque_signatures_without_mutating_tool_outputs() {
    let (tools, aliases) = sample_tools();
    let history = sample_history_anthropic();
    let openai_target =
        TargetModel::new(WireProtocol::ChatCompletions, "qwen2.5-coder-7b").expect("o");

    let compiled = compile_chat_completions(&history, &openai_target, &tools, &aliases).expect("c");
    let json_str = serde_json::to_string(&compiled).expect("str");
    assert!(
        !json_str.contains("sig_abc123"),
        "opaque Anthropic signature must be stripped on OpenAI switch"
    );
    assert!(json_str.contains("doc hit"), "earlier ToolOutput must remain intact");
}

#[test]
fn all_three_response_parsers_round_trip_aliased_tools_and_fail_closed() {
    let (_tools, aliases) = sample_tools();

    let chat_resp = json!({
        "model": "qwen2.5-coder-7b",
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "reasoning_content": "plan",
                "tool_calls": [{
                    "id": "tc_1",
                    "type": "function",
                    "function": { "name": "mcp_docs_search", "arguments": "{\"a\":2}" }
                }]
            }
        }]
    });
    let parsed = parse_chat_completions_response(&chat_resp, &aliases).expect("chat parse");
    assert_eq!(parsed.stop_reason, WireStopReason::ToolUse);
    assert!(matches!(
        &parsed.turn.blocks[1],
        AssistantBlock::ToolCall(tc) if tc.name == "mcp.docs/search"
    ));

    let resp_api = json!({
        "model": "gpt-5.2",
        "status": "completed",
        "output": [
            { "type": "reasoning", "encrypted_content": "enc_xyz", "summary": [{ "text": "thought" }] },
            { "type": "function_call", "call_id": "fc_1", "name": "mcp_docs_search", "arguments": "{\"a\":3}" }
        ]
    });
    let parsed_r = parse_openai_responses_response(&resp_api, &aliases).expect("responses parse");
    assert_eq!(parsed_r.stop_reason, WireStopReason::ToolUse);
    assert_eq!(parsed_r.turn.blocks.len(), 2);

    let anth_resp = json!({
        "model": "claude-sonnet-4-20250514",
        "stop_reason": "end_turn",
        "content": [
            { "type": "redacted_thinking", "data": "opaque_blob" },
            { "type": "text", "text": "Done." }
        ]
    });
    let parsed_a = parse_anthropic_messages_response(&anth_resp, &aliases).expect("anth parse");
    assert_eq!(parsed_a.stop_reason, WireStopReason::EndTurn);
    assert!(matches!(
        &parsed_a.turn.blocks[0],
        AssistantBlock::Reasoning { redacted: true, opaque_signature: Some(s), .. } if s == "opaque_blob"
    ));
}

#[test]
fn stream_accumulator_handles_interleaved_deltas_and_duplicate_done() {
    let (_tools, aliases) = sample_tools();
    let mut acc = WireStreamAccumulator::new(WireProtocol::AnthropicMessages);
    acc.push(WireStreamDelta::ReasoningDelta("step 1".to_string())).expect("r");
    acc.push(WireStreamDelta::ReasoningSignature("sig_9".to_string())).expect("sig");
    acc.push(WireStreamDelta::TextDelta("Hello ".to_string())).expect("t1");
    acc.push(WireStreamDelta::ToolCallStart {
        index: 0,
        id: "tu_1".to_string(),
        wire_name: "mcp_docs_search".to_string(),
    })
    .expect("start");
    acc.push(WireStreamDelta::ToolCallArgsDelta { index: 0, fragment: "{\"a\":".to_string() })
        .expect("a1");
    acc.push(WireStreamDelta::ToolCallArgsDelta { index: 0, fragment: "7}".to_string() })
        .expect("a2");
    acc.push(WireStreamDelta::Done {
        resolved_model_id: "claude-sonnet-4-20250514".to_string(),
        raw_stop_reason: "tool_use".to_string(),
    })
    .expect("done1");
    // Duplicate terminal frame must be ignored.
    acc.push(WireStreamDelta::Done {
        resolved_model_id: "wrong-model".to_string(),
        raw_stop_reason: "bad_reason".to_string(),
    })
    .expect("dup done ignored");

    let out = acc.finish(&aliases).expect("finish");
    assert_eq!(out.turn.resolved_model_id, "claude-sonnet-4-20250514");
    assert_eq!(out.stop_reason, WireStopReason::ToolUse);
    assert_eq!(out.turn.blocks.len(), 3);
}
