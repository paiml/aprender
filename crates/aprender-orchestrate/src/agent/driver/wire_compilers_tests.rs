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

#[test]
fn openai_responses_compiler_prefix_stability_reasoning_replay_and_cross_switch() {
    let (tools, aliases) = sample_tools();
    let resp_target = TargetModel::new(WireProtocol::OpenAiResponses, "gpt-5.2").expect("t");

    let mut h1 = vec![
        ConversationItem::System("Stay terse.".to_string()),
        ConversationItem::User { parts: vec![ContentPart::Text("Inspect".to_string())] },
        ConversationItem::Assistant(AssistantTurn {
            provider: WireProtocol::OpenAiResponses,
            resolved_model_id: "gpt-5.2".to_string(),
            blocks: vec![
                AssistantBlock::Reasoning {
                    text: Some("plan A".to_string()),
                    opaque_signature: Some("enc_1".to_string()),
                    redacted: false,
                },
                // Redacted reasoning with encrypted_content must emit required empty summary array.
                AssistantBlock::Reasoning {
                    text: None,
                    opaque_signature: Some("enc_redacted".to_string()),
                    redacted: true,
                },
                // Empty reasoning with no summary and no encrypted_content must be omitted.
                AssistantBlock::Reasoning { text: None, opaque_signature: None, redacted: false },
                AssistantBlock::ToolCall(IrToolCall {
                    id: "fc_1".to_string(),
                    name: "mcp.docs/search".to_string(),
                    arguments: json!({ "z": "q", "a": 1 }),
                }),
            ],
        }),
        ConversationItem::ToolOutput {
            tool_call_id: "fc_1".to_string(),
            tool_name: "mcp.docs/search".to_string(),
            content: "ok".to_string(),
            is_error: false,
        },
    ];

    let c1 = compile_openai_responses(&h1, &resp_target, &tools, &aliases).expect("c1");
    let inp1 = c1["input"].as_array().expect("input1");
    // user + reasoning(plan A) + reasoning(redacted with summary:[]) + function_call + output = 5
    assert_eq!(inp1.len(), 5, "bare empty reasoning item must be omitted");
    assert_eq!(inp1[1]["type"], "reasoning");
    assert_eq!(inp1[1]["encrypted_content"], "enc_1");
    assert_eq!(inp1[1]["summary"][0]["text"], "plan A");
    assert_eq!(inp1[2]["type"], "reasoning");
    assert_eq!(inp1[2]["encrypted_content"], "enc_redacted");
    assert_eq!(inp1[2]["summary"], json!([]));

    // Appending next turn keeps earlier input items byte-identical.
    h1.push(ConversationItem::User { parts: vec![ContentPart::Text("Next".to_string())] });
    let c2 = compile_openai_responses(&h1, &resp_target, &tools, &aliases).expect("c2");
    let inp2 = c2["input"].as_array().expect("input2");
    for i in 0..5 {
        assert_eq!(
            serde_json::to_string(&inp1[i]).expect("s1"),
            serde_json::to_string(&inp2[i]).expect("s2"),
            "prefix item {i} drifted"
        );
    }

    // Switching to another model strips incompatible reasoning items without losing ToolOutput.
    let other_resp = TargetModel::new(WireProtocol::OpenAiResponses, "gpt-5.3").expect("t2");
    let switched = compile_openai_responses(&h1, &other_resp, &tools, &aliases).expect("sw");
    let sw_str = serde_json::to_string(&switched).expect("sw_str");
    assert!(!sw_str.contains("enc_1"));
    assert!(!sw_str.contains("enc_redacted"));
    assert!(sw_str.contains("function_call_output"));
}

#[test]
fn images_tool_rejected_and_tool_output_is_error_compile_across_all_three_providers() {
    let (tools, aliases) = sample_tools();
    let history = vec![
        ConversationItem::User {
            parts: vec![
                ContentPart::Text("Look at this".to_string()),
                ContentPart::Image {
                    media_type: "image/png".to_string(),
                    base64_data: "iVBORw0KGgo=".to_string(),
                },
            ],
        },
        ConversationItem::ToolOutput {
            tool_call_id: "call_err".to_string(),
            tool_name: "read_file".to_string(),
            content: "permission denied".to_string(),
            is_error: true,
        },
        ConversationItem::ToolOutput {
            tool_call_id: "call_ok".to_string(),
            tool_name: "read_file".to_string(),
            content: "file contents".to_string(),
            is_error: false,
        },
        ConversationItem::ToolRejected {
            tool_call_id: "call_rej".to_string(),
            tool_name: "read_file".to_string(),
            reason: "blocked by policy".to_string(),
        },
    ];

    // Chat Completions
    let chat_t = TargetModel::new(WireProtocol::ChatCompletions, "gpt-4o").expect("c");
    let chat = compile_chat_completions(&history, &chat_t, &tools, &aliases).expect("chat");
    let msgs = chat["messages"].as_array().expect("msgs");
    assert_eq!(msgs[0]["content"][1]["type"], "image_url");
    assert_eq!(msgs[0]["content"][1]["image_url"]["url"], "data:image/png;base64,iVBORw0KGgo=");
    assert_eq!(msgs[1]["content"], "ERROR: permission denied");
    assert_eq!(msgs[2]["content"], "file contents");
    assert_eq!(msgs[3]["content"], "ERROR: blocked by policy");

    // OpenAI Responses
    let resp_t = TargetModel::new(WireProtocol::OpenAiResponses, "gpt-5.2").expect("r");
    let resp = compile_openai_responses(&history, &resp_t, &tools, &aliases).expect("resp");
    let inp = resp["input"].as_array().expect("inp");
    assert_eq!(inp[0]["content"][1]["type"], "input_image");
    assert_eq!(inp[0]["content"][1]["image_url"], "data:image/png;base64,iVBORw0KGgo=");
    assert_eq!(inp[1]["output"], "ERROR: permission denied");
    assert_eq!(inp[2]["output"], "file contents");
    assert_eq!(inp[3]["output"], "ERROR: blocked by policy");

    // Anthropic Messages
    let anth_t =
        TargetModel::new(WireProtocol::AnthropicMessages, "claude-sonnet-4-20250514").expect("a");
    let anth = compile_anthropic_messages(&history, &anth_t, &tools, &aliases).expect("anth");
    let a_blocks = anth["messages"][0]["content"].as_array().expect("a_blocks");
    assert_eq!(a_blocks[1]["type"], "image");
    assert_eq!(a_blocks[1]["source"]["media_type"], "image/png");
    assert_eq!(a_blocks[2]["type"], "tool_result");
    assert_eq!(a_blocks[2]["is_error"], true);
    assert_eq!(a_blocks[3]["is_error"], false);
    assert_eq!(a_blocks[4]["is_error"], true);
    assert_eq!(a_blocks[4]["content"], "blocked by policy");
}

#[test]
fn anthropic_redacted_thinking_empty_text_adjacent_merge_and_id_sanitization() {
    let (tools, aliases) = sample_tools();
    let anth_t =
        TargetModel::new(WireProtocol::AnthropicMessages, "claude-sonnet-4-20250514").expect("a");
    let other_t =
        TargetModel::new(WireProtocol::AnthropicMessages, "claude-opus-4-20250514").expect("o");

    let history = vec![
        ConversationItem::User {
            parts: vec![ContentPart::Text(String::new()), ContentPart::Text("Hi".to_string())],
        },
        ConversationItem::Assistant(AssistantTurn {
            provider: WireProtocol::AnthropicMessages,
            resolved_model_id: "claude-sonnet-4-20250514".to_string(),
            blocks: vec![
                AssistantBlock::Reasoning {
                    text: None,
                    opaque_signature: Some("redacted_payload".to_string()),
                    redacted: true,
                },
                AssistantBlock::Text(String::new()),
                AssistantBlock::Text("Part 1".to_string()),
            ],
        }),
        // Adjacent assistant turn with thinking block: merging must NOT place thinking after text.
        ConversationItem::Assistant(AssistantTurn {
            provider: WireProtocol::AnthropicMessages,
            resolved_model_id: "claude-sonnet-4-20250514".to_string(),
            blocks: vec![
                AssistantBlock::Reasoning {
                    text: Some("late thought".to_string()),
                    opaque_signature: Some("sig_late".to_string()),
                    redacted: false,
                },
                AssistantBlock::ToolCall(IrToolCall {
                    id: "call.bad/id:1".to_string(),
                    name: "read_file".to_string(),
                    arguments: json!({}),
                }),
            ],
        }),
        ConversationItem::ToolOutput {
            tool_call_id: "call.bad/id:1".to_string(),
            tool_name: "read_file".to_string(),
            content: "ok".to_string(),
            is_error: false,
        },
    ];

    // Same model preserves redacted_thinking, omits empty text, drops late thinking after text,
    // and sanitizes tool_use.id & tool_result.tool_use_id identically.
    let compiled = compile_anthropic_messages(&history, &anth_t, &tools, &aliases).expect("same");
    let msgs = compiled["messages"].as_array().expect("msgs");
    assert_eq!(msgs[0]["content"].as_array().expect("u").len(), 1, "empty user text omitted");
    let asst = msgs[1]["content"].as_array().expect("asst");
    assert_eq!(asst.len(), 3);
    assert_eq!(asst[0]["type"], "redacted_thinking");
    assert_eq!(asst[0]["data"], "redacted_payload");
    assert_eq!(asst[1]["type"], "text");
    assert_eq!(asst[1]["text"], "Part 1");
    assert_eq!(asst[2]["type"], "tool_use");
    let tool_use_id = asst[2]["id"].as_str().expect("id");
    assert!(tool_use_id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'));
    assert_eq!(msgs[2]["content"][0]["tool_use_id"].as_str(), Some(tool_use_id));

    // Cross-model strips redacted_thinking.
    let cross = compile_anthropic_messages(&history, &other_t, &tools, &aliases).expect("cross");
    let cross_str = serde_json::to_string(&cross).expect("s");
    assert!(!cross_str.contains("redacted_payload"));

    // Empty user parts in OpenAI Chat & Responses must emit "" instead of [].
    let empty_user = vec![ConversationItem::User { parts: vec![] }];
    let chat_t = TargetModel::new(WireProtocol::ChatCompletions, "gpt-4o").expect("c");
    let chat_empty = compile_chat_completions(&empty_user, &chat_t, &tools, &aliases).expect("ce");
    assert_eq!(chat_empty["messages"][0]["content"], Value::String(String::new()));
    let resp_t = TargetModel::new(WireProtocol::OpenAiResponses, "gpt-5.2").expect("r");
    let resp_empty = compile_openai_responses(&empty_user, &resp_t, &tools, &aliases).expect("re");
    assert_eq!(resp_empty["input"][0]["content"], Value::String(String::new()));
}

#[test]
fn responses_parser_handles_refusals_incomplete_details_and_multi_summary() {
    let (_tools, aliases) = sample_tools();

    // Refusal part with status: "completed" must produce WireStopReason::Refusal and preserve text.
    let refusal = json!({
        "model": "gpt-5.2",
        "status": "completed",
        "output": [{
            "type": "message",
            "content": [{ "type": "refusal", "refusal": "I cannot assist with that." }]
        }]
    });
    let parsed_ref = parse_openai_responses_response(&refusal, &aliases).expect("refusal");
    assert_eq!(parsed_ref.stop_reason, WireStopReason::Refusal);
    assert_eq!(
        parsed_ref.turn.blocks,
        vec![AssistantBlock::Text("I cannot assist with that.".to_string())]
    );

    // incomplete_details.reason == "content_filter" -> ContentFilter; "max_output_tokens" -> MaxTokens.
    let cf = json!({
        "model": "gpt-5.2",
        "status": "incomplete",
        "incomplete_details": { "reason": "content_filter" },
        "output": []
    });
    assert_eq!(
        parse_openai_responses_response(&cf, &aliases).expect("cf").stop_reason,
        WireStopReason::ContentFilter
    );
    let max_tok = json!({
        "model": "gpt-5.2",
        "status": "incomplete",
        "incomplete_details": { "reason": "max_output_tokens" },
        "output": []
    });
    assert_eq!(
        parse_openai_responses_response(&max_tok, &aliases).expect("mt").stop_reason,
        WireStopReason::MaxTokens
    );
    let bad_inc = json!({
        "model": "gpt-5.2",
        "status": "incomplete",
        "incomplete_details": { "reason": "solar_flare" },
        "output": []
    });
    assert!(matches!(
        parse_openai_responses_response(&bad_inc, &aliases),
        Err(IrError::UnknownStopReason { .. })
    ));

    // Multiple summary items must all be concatenated.
    let multi_sum = json!({
        "model": "gpt-5.2",
        "status": "completed",
        "output": [{
            "type": "reasoning",
            "encrypted_content": "enc_m",
            "summary": [
                { "type": "summary_text", "text": "part one" },
                { "type": "summary_text", "text": "part two" }
            ]
        }]
    });
    let parsed_ms = parse_openai_responses_response(&multi_sum, &aliases).expect("ms");
    assert!(matches!(
        &parsed_ms.turn.blocks[0],
        AssistantBlock::Reasoning { text: Some(t), .. } if t == "part one\npart two"
    ));
}

#[test]
fn parsers_fail_closed_on_missing_ids_non_object_args_and_malformed_payloads() {
    let (_tools, aliases) = sample_tools();

    // Missing model
    assert!(parse_chat_completions_response(&json!({}), &aliases).is_err());
    assert!(parse_anthropic_messages_response(&json!({}), &aliases).is_err());
    assert!(parse_openai_responses_response(&json!({}), &aliases).is_err());

    // Chat Completions: empty tool_call id
    let chat_empty_id = json!({
        "model": "gpt-4o",
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "tool_calls": [{
                    "id": "",
                    "function": { "name": "read_file", "arguments": "{}" }
                }]
            }
        }]
    });
    assert!(parse_chat_completions_response(&chat_empty_id, &aliases).is_err());

    // Chat Completions: non-object arguments
    let chat_non_obj = json!({
        "model": "gpt-4o",
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "tool_calls": [{
                    "id": "tc_1",
                    "function": { "name": "read_file", "arguments": "[1, 2]" }
                }]
            }
        }]
    });
    assert!(parse_chat_completions_response(&chat_non_obj, &aliases).is_err());

    // OpenAI Responses: missing call_id and non-object arguments
    let resp_no_id = json!({
        "model": "gpt-5.2",
        "status": "completed",
        "output": [{ "type": "function_call", "name": "read_file", "arguments": "{}" }]
    });
    assert!(parse_openai_responses_response(&resp_no_id, &aliases).is_err());

    let resp_non_obj = json!({
        "model": "gpt-5.2",
        "status": "completed",
        "output": [{ "type": "function_call", "call_id": "fc_1", "name": "read_file", "arguments": "123" }]
    });
    assert!(parse_openai_responses_response(&resp_non_obj, &aliases).is_err());

    // Anthropic: non-object input and empty id
    let anth_non_obj = json!({
        "model": "claude-sonnet-4-20250514",
        "stop_reason": "tool_use",
        "content": [{ "type": "tool_use", "id": "tu_1", "name": "read_file", "input": null }]
    });
    assert!(parse_anthropic_messages_response(&anth_non_obj, &aliases).is_err());

    let anth_empty_id = json!({
        "model": "claude-sonnet-4-20250514",
        "stop_reason": "tool_use",
        "content": [{ "type": "tool_use", "id": "  ", "name": "read_file", "input": {} }]
    });
    assert!(parse_anthropic_messages_response(&anth_empty_id, &aliases).is_err());
}

#[test]
fn stream_accumulator_edge_cases_ordering_signatures_redacted_and_fail_closed() {
    let (_tools, aliases) = sample_tools();

    // 1. OpenAI Responses stream promotes "completed" -> ToolUse when tool calls are present.
    let mut resp_acc = WireStreamAccumulator::new(WireProtocol::OpenAiResponses);
    resp_acc
        .push(WireStreamDelta::ToolCallStart {
            index: 0,
            id: "fc_9".to_string(),
            wire_name: "mcp_docs_search".to_string(),
        })
        .expect("start");
    resp_acc
        .push(WireStreamDelta::ToolCallArgsDelta { index: 0, fragment: "{\"a\":1}".to_string() })
        .expect("args");
    resp_acc
        .push(WireStreamDelta::Done {
            resolved_model_id: "gpt-5.2".to_string(),
            raw_stop_reason: "completed".to_string(),
        })
        .expect("done");
    let resp_out = resp_acc.finish(&aliases).expect("finish");
    assert_eq!(resp_out.stop_reason, WireStopReason::ToolUse);

    // 2. Chunked signatures, multiple thinking blocks, redacted_thinking, and preserved block order.
    let mut acc = WireStreamAccumulator::new(WireProtocol::AnthropicMessages);
    acc.push(WireStreamDelta::ReasoningDelta("think 1".to_string())).expect("r1");
    acc.push(WireStreamDelta::ReasoningSignature("sig_".to_string())).expect("s1a");
    acc.push(WireStreamDelta::ReasoningSignature("part1".to_string())).expect("s1b");
    acc.push(WireStreamDelta::TextDelta("middle".to_string())).expect("t1");
    acc.push(WireStreamDelta::RedactedReasoning("opaque_99".to_string())).expect("red");
    acc.push(WireStreamDelta::ReasoningDelta("think 2".to_string())).expect("r2");
    acc.push(WireStreamDelta::ReasoningSignature("sig_2".to_string())).expect("s2");
    acc.push(WireStreamDelta::ToolCallStart {
        index: 0,
        id: "tu_1".to_string(),
        wire_name: "read_file".to_string(),
    })
    .expect("tc");
    acc.push(WireStreamDelta::Done {
        resolved_model_id: "claude-sonnet-4-20250514".to_string(),
        raw_stop_reason: "tool_use".to_string(),
    })
    .expect("done");
    let out = acc.finish(&aliases).expect("finish");
    assert_eq!(out.turn.blocks.len(), 5);
    assert!(matches!(
        &out.turn.blocks[0],
        AssistantBlock::Reasoning {
            text: Some(t),
            opaque_signature: Some(s),
            redacted: false
        } if t == "think 1" && s == "sig_part1"
    ));
    assert_eq!(out.turn.blocks[1], AssistantBlock::Text("middle".to_string()));
    assert!(matches!(
        &out.turn.blocks[2],
        AssistantBlock::Reasoning {
            text: None,
            opaque_signature: Some(s),
            redacted: true
        } if s == "opaque_99"
    ));
    assert!(matches!(
        &out.turn.blocks[3],
        AssistantBlock::Reasoning {
            text: Some(t),
            opaque_signature: Some(s),
            redacted: false
        } if t == "think 2" && s == "sig_2"
    ));
    assert!(matches!(&out.turn.blocks[4], AssistantBlock::ToolCall(tc) if tc.id == "tu_1"));

    // 3. Orphan ToolCallArgsDelta fails closed.
    let mut orphan = WireStreamAccumulator::new(WireProtocol::ChatCompletions);
    assert!(orphan
        .push(WireStreamDelta::ToolCallArgsDelta { index: 0, fragment: "{}".to_string() })
        .is_err());

    // 4. Duplicate ToolCallStart for same index fails closed.
    let mut dup = WireStreamAccumulator::new(WireProtocol::ChatCompletions);
    dup.push(WireStreamDelta::ToolCallStart {
        index: 0,
        id: "c1".to_string(),
        wire_name: "read_file".to_string(),
    })
    .expect("first");
    assert!(dup
        .push(WireStreamDelta::ToolCallStart {
            index: 0,
            id: "c2".to_string(),
            wire_name: "read_file".to_string(),
        })
        .is_err());

    // 5. Missing Done fails closed.
    let no_done = WireStreamAccumulator::new(WireProtocol::ChatCompletions);
    assert!(no_done.finish(&aliases).is_err());

    // 6. Non-object streamed tool JSON fails closed.
    let mut bad_args = WireStreamAccumulator::new(WireProtocol::ChatCompletions);
    bad_args
        .push(WireStreamDelta::ToolCallStart {
            index: 0,
            id: "c1".to_string(),
            wire_name: "read_file".to_string(),
        })
        .expect("start");
    bad_args
        .push(WireStreamDelta::ToolCallArgsDelta { index: 0, fragment: "42".to_string() })
        .expect("args");
    bad_args
        .push(WireStreamDelta::Done {
            resolved_model_id: "gpt-4o".to_string(),
            raw_stop_reason: "tool_calls".to_string(),
        })
        .expect("done");
    assert!(bad_args.finish(&aliases).is_err());
}

#[test]
fn canonicalize_json_and_sorted_tools_are_order_independent() {
    let a = json!({ "z": 1, "nested": { "b": true, "a": [ { "y": 2, "x": 1 } ] }, "a": 0 });
    let b = json!({ "a": 0, "nested": { "a": [ { "x": 1, "y": 2 } ], "b": true }, "z": 1 });
    assert_eq!(
        serde_json::to_string(&canonicalize_json(&a)).expect("a"),
        serde_json::to_string(&canonicalize_json(&b)).expect("b")
    );

    let (tools, aliases) = sample_tools();
    let mut reversed_tools = tools.clone();
    reversed_tools.reverse();
    let history = vec![ConversationItem::User { parts: vec![ContentPart::Text("hi".to_string())] }];
    let target = TargetModel::new(WireProtocol::ChatCompletions, "gpt-4o").expect("t");
    let c1 = compile_chat_completions(&history, &target, &tools, &aliases).expect("c1");
    let c2 = compile_chat_completions(&history, &target, &reversed_tools, &aliases).expect("c2");
    assert_eq!(serde_json::to_string(&c1).expect("s1"), serde_json::to_string(&c2).expect("s2"));
}
