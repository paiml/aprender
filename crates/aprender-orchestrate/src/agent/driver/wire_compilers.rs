//! Deterministic wire compilers and response/stream parsers for `ConversationIr`.
//!
//! Lowers provider-agnostic [`ConversationItem`] history to:
//! - OpenAI Chat Completions (`/v1/chat/completions`)
//! - OpenAI Responses (`/v1/responses`)
//! - Anthropic Messages (`/v1/messages`)
//!
//! Guarantees canonical sorted serialization (`BTreeMap`) for KV prefix-cache
//! stability and strips incompatible opaque reasoning signatures across
//! model/provider switches without mutating earlier tool outputs.

use crate::agent::driver::ToolDefinition;
use crate::agent::llm_ir::{
    parse_wire_stop_reason, AssistantBlock, AssistantTurn, ContentPart, ConversationItem, IrError,
    IrToolCall, TargetModel, ToolNameAliasTable, WireProtocol, WireStopReason,
};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// Parsed wire response normalized into `ConversationIr`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedWireResponse {
    /// Assistant turn with ordered blocks and resolved model provenance.
    pub turn: AssistantTurn,
    /// Unified fail-closed stop reason.
    pub stop_reason: WireStopReason,
}

/// Recursively canonicalize JSON object keys into sorted order for prefix-cache stability.
#[must_use]
pub fn canonicalize_json(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, Value> =
                map.iter().map(|(k, v)| (k, canonicalize_json(v))).collect();
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k.clone(), v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

fn sorted_tools(tools: &[ToolDefinition]) -> Vec<&ToolDefinition> {
    let mut out: Vec<&ToolDefinition> = tools.iter().collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn compile_user_parts_openai(parts: &[ContentPart]) -> Value {
    if parts.len() == 1 {
        if let ContentPart::Text(t) = &parts[0] {
            return Value::String(t.clone());
        }
    }
    let arr: Vec<Value> = parts
        .iter()
        .map(|p| match p {
            ContentPart::Text(t) => json!({ "text": t, "type": "text" }),
            ContentPart::Image { media_type, base64_data } => json!({
                "image_url": { "url": format!("data:{media_type};base64,{base64_data}") },
                "type": "image_url"
            }),
        })
        .collect();
    Value::Array(arr)
}

fn compile_assistant_chat(
    turn: &AssistantTurn,
    target: &TargetModel,
    aliases: &ToolNameAliasTable,
) -> Value {
    let mut text_parts = Vec::new();
    let mut reasoning_parts = Vec::new();
    let mut tool_calls = Vec::new();
    let same_model = turn.matches_target(target);

    for block in &turn.blocks {
        match block {
            AssistantBlock::Reasoning { text, redacted, .. } => {
                if same_model && !redacted {
                    if let Some(t) = text {
                        reasoning_parts.push(t.as_str());
                    }
                }
            }
            AssistantBlock::Text(t) => text_parts.push(t.as_str()),
            AssistantBlock::ToolCall(tc) => {
                let args_str = serde_json::to_string(&canonicalize_json(&tc.arguments))
                    .unwrap_or_else(|_| "{}".to_string());
                tool_calls.push(json!({
                    "function": {
                        "arguments": args_str,
                        "name": aliases.to_wire(&tc.name),
                    },
                    "id": tc.id,
                    "type": "function",
                }));
            }
        }
    }

    let mut obj = Map::new();
    obj.insert("content".to_string(), Value::String(text_parts.join("")));
    if !reasoning_parts.is_empty() {
        obj.insert("reasoning_content".to_string(), Value::String(reasoning_parts.join("")));
    }
    obj.insert("role".to_string(), Value::String("assistant".to_string()));
    if !tool_calls.is_empty() {
        obj.insert("tool_calls".to_string(), Value::Array(tool_calls));
    }
    Value::Object(obj)
}

/// Compile `ConversationIr` to an OpenAI Chat Completions request body.
pub fn compile_chat_completions(
    items: &[ConversationItem],
    target: &TargetModel,
    tools: &[ToolDefinition],
    aliases: &ToolNameAliasTable,
) -> Result<Value, IrError> {
    let mut system_buf = Vec::new();
    let mut messages = Vec::new();

    for item in items {
        match item {
            ConversationItem::System(s) => system_buf.push(s.as_str()),
            ConversationItem::User { parts } => {
                messages.push(json!({
                    "content": compile_user_parts_openai(parts),
                    "role": "user",
                }));
            }
            ConversationItem::Assistant(turn) => {
                messages.push(compile_assistant_chat(turn, target, aliases));
            }
            ConversationItem::ToolOutput { tool_call_id, content, .. } => {
                messages.push(json!({
                    "content": content,
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                }));
            }
            ConversationItem::ToolRejected { tool_call_id, reason, .. } => {
                messages.push(json!({
                    "content": format!("ERROR: {reason}"),
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                }));
            }
        }
    }

    if !system_buf.is_empty() {
        messages.insert(
            0,
            json!({
                "content": system_buf.join("\n\n"),
                "role": "system",
            }),
        );
    }

    let mut body = Map::new();
    body.insert("messages".to_string(), Value::Array(messages));
    body.insert("model".to_string(), Value::String(target.model_id.clone()));
    if !tools.is_empty() {
        let compiled_tools: Vec<Value> = sorted_tools(tools)
            .into_iter()
            .map(|t| {
                json!({
                    "function": {
                        "description": t.description,
                        "name": aliases.to_wire(&t.name),
                        "parameters": canonicalize_json(&t.input_schema),
                    },
                    "type": "function",
                })
            })
            .collect();
        body.insert("tools".to_string(), Value::Array(compiled_tools));
    }
    Ok(canonicalize_json(&Value::Object(body)))
}

fn push_assistant_responses_items(
    turn: &AssistantTurn,
    target: &TargetModel,
    aliases: &ToolNameAliasTable,
    input: &mut Vec<Value>,
) {
    let same_model = turn.matches_target(target);
    for block in &turn.blocks {
        match block {
            AssistantBlock::Reasoning { text, opaque_signature, redacted } => {
                if same_model {
                    let mut item = Map::new();
                    if let Some(sig) = opaque_signature {
                        item.insert("encrypted_content".to_string(), Value::String(sig.clone()));
                    }
                    if !redacted {
                        if let Some(t) = text {
                            item.insert(
                                "summary".to_string(),
                                json!([{ "text": t, "type": "summary_text" }]),
                            );
                        }
                    }
                    item.insert("type".to_string(), Value::String("reasoning".to_string()));
                    input.push(Value::Object(item));
                }
            }
            AssistantBlock::Text(t) => {
                input.push(json!({
                    "content": [{ "text": t, "type": "output_text" }],
                    "role": "assistant",
                    "type": "message",
                }));
            }
            AssistantBlock::ToolCall(tc) => {
                let args_str = serde_json::to_string(&canonicalize_json(&tc.arguments))
                    .unwrap_or_else(|_| "{}".to_string());
                input.push(json!({
                    "arguments": args_str,
                    "call_id": tc.id,
                    "name": aliases.to_wire(&tc.name),
                    "type": "function_call",
                }));
            }
        }
    }
}

/// Compile `ConversationIr` to an OpenAI Responses API request body.
pub fn compile_openai_responses(
    items: &[ConversationItem],
    target: &TargetModel,
    tools: &[ToolDefinition],
    aliases: &ToolNameAliasTable,
) -> Result<Value, IrError> {
    let mut instructions = Vec::new();
    let mut input = Vec::new();

    for item in items {
        match item {
            ConversationItem::System(s) => instructions.push(s.as_str()),
            ConversationItem::User { parts } => {
                let content: Vec<Value> = parts
                    .iter()
                    .map(|p| match p {
                        ContentPart::Text(t) => json!({ "text": t, "type": "input_text" }),
                        ContentPart::Image { media_type, base64_data } => json!({
                            "image_url": format!("data:{media_type};base64,{base64_data}"),
                            "type": "input_image",
                        }),
                    })
                    .collect();
                input.push(json!({
                    "content": content,
                    "role": "user",
                    "type": "message",
                }));
            }
            ConversationItem::Assistant(turn) => {
                push_assistant_responses_items(turn, target, aliases, &mut input);
            }
            ConversationItem::ToolOutput { tool_call_id, content, .. } => {
                input.push(json!({
                    "call_id": tool_call_id,
                    "output": content,
                    "type": "function_call_output",
                }));
            }
            ConversationItem::ToolRejected { tool_call_id, reason, .. } => {
                input.push(json!({
                    "call_id": tool_call_id,
                    "output": format!("ERROR: {reason}"),
                    "type": "function_call_output",
                }));
            }
        }
    }

    let mut body = Map::new();
    body.insert("input".to_string(), Value::Array(input));
    if !instructions.is_empty() {
        body.insert("instructions".to_string(), Value::String(instructions.join("\n\n")));
    }
    body.insert("model".to_string(), Value::String(target.model_id.clone()));
    if !tools.is_empty() {
        let compiled_tools: Vec<Value> = sorted_tools(tools)
            .into_iter()
            .map(|t| {
                json!({
                    "description": t.description,
                    "name": aliases.to_wire(&t.name),
                    "parameters": canonicalize_json(&t.input_schema),
                    "type": "function",
                })
            })
            .collect();
        body.insert("tools".to_string(), Value::Array(compiled_tools));
    }
    Ok(canonicalize_json(&Value::Object(body)))
}

fn push_anthropic_role_blocks(
    messages: &mut Vec<(String, Vec<Value>)>,
    role: &str,
    blocks: Vec<Value>,
) {
    if blocks.is_empty() {
        return;
    }
    if let Some((last_role, last_blocks)) = messages.last_mut() {
        if last_role == role {
            last_blocks.extend(blocks);
            return;
        }
    }
    messages.push((role.to_string(), blocks));
}

fn compile_assistant_anthropic_blocks(
    turn: &AssistantTurn,
    target: &TargetModel,
    aliases: &ToolNameAliasTable,
) -> Vec<Value> {
    let same_model = turn.matches_target(target);
    let mut blocks = Vec::new();
    for block in &turn.blocks {
        match block {
            AssistantBlock::Reasoning { text, opaque_signature, redacted } => {
                if !same_model {
                    continue;
                }
                if *redacted {
                    if let Some(sig) = opaque_signature {
                        blocks.push(json!({ "data": sig, "type": "redacted_thinking" }));
                    }
                } else if let (Some(t), Some(sig)) = (text, opaque_signature) {
                    blocks.push(json!({ "signature": sig, "thinking": t, "type": "thinking" }));
                }
            }
            AssistantBlock::Text(t) => {
                blocks.push(json!({ "text": t, "type": "text" }));
            }
            AssistantBlock::ToolCall(tc) => {
                blocks.push(json!({
                    "id": tc.id,
                    "input": canonicalize_json(&tc.arguments),
                    "name": aliases.to_wire(&tc.name),
                    "type": "tool_use",
                }));
            }
        }
    }
    blocks
}

/// Compile `ConversationIr` to an Anthropic Messages request body (merging adjacent
/// same-role turns and nesting `tool_result` blocks inside `user` messages).
pub fn compile_anthropic_messages(
    items: &[ConversationItem],
    target: &TargetModel,
    tools: &[ToolDefinition],
    aliases: &ToolNameAliasTable,
) -> Result<Value, IrError> {
    let mut system_buf = Vec::new();
    let mut grouped: Vec<(String, Vec<Value>)> = Vec::new();

    for item in items {
        match item {
            ConversationItem::System(s) => system_buf.push(s.as_str()),
            ConversationItem::User { parts } => {
                let blocks: Vec<Value> = parts
                    .iter()
                    .map(|p| match p {
                        ContentPart::Text(t) => json!({ "text": t, "type": "text" }),
                        ContentPart::Image { media_type, base64_data } => json!({
                            "source": {
                                "data": base64_data,
                                "media_type": media_type,
                                "type": "base64",
                            },
                            "type": "image",
                        }),
                    })
                    .collect();
                push_anthropic_role_blocks(&mut grouped, "user", blocks);
            }
            ConversationItem::Assistant(turn) => {
                let blocks = compile_assistant_anthropic_blocks(turn, target, aliases);
                push_anthropic_role_blocks(&mut grouped, "assistant", blocks);
            }
            ConversationItem::ToolOutput { tool_call_id, content, is_error, .. } => {
                push_anthropic_role_blocks(
                    &mut grouped,
                    "user",
                    vec![json!({
                        "content": content,
                        "is_error": is_error,
                        "tool_use_id": tool_call_id,
                        "type": "tool_result",
                    })],
                );
            }
            ConversationItem::ToolRejected { tool_call_id, reason, .. } => {
                push_anthropic_role_blocks(
                    &mut grouped,
                    "user",
                    vec![json!({
                        "content": reason,
                        "is_error": true,
                        "tool_use_id": tool_call_id,
                        "type": "tool_result",
                    })],
                );
            }
        }
    }

    let messages: Vec<Value> = grouped
        .into_iter()
        .map(|(role, content)| json!({ "content": content, "role": role }))
        .collect();

    let mut body = Map::new();
    body.insert("messages".to_string(), Value::Array(messages));
    body.insert("model".to_string(), Value::String(target.model_id.clone()));
    if !system_buf.is_empty() {
        body.insert("system".to_string(), Value::String(system_buf.join("\n\n")));
    }
    if !tools.is_empty() {
        let compiled_tools: Vec<Value> = sorted_tools(tools)
            .into_iter()
            .map(|t| {
                json!({
                    "description": t.description,
                    "input_schema": canonicalize_json(&t.input_schema),
                    "name": aliases.to_wire(&t.name),
                })
            })
            .collect();
        body.insert("tools".to_string(), Value::Array(compiled_tools));
    }
    Ok(canonicalize_json(&Value::Object(body)))
}

/// Parse an OpenAI Chat Completions JSON response into [`ParsedWireResponse`].
pub fn parse_chat_completions_response(
    raw: &Value,
    aliases: &ToolNameAliasTable,
) -> Result<ParsedWireResponse, IrError> {
    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| IrError::WireError("missing response model".to_string()))?;
    let choice = raw
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .ok_or_else(|| IrError::WireError("missing choices[0]".to_string()))?;
    let finish = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .ok_or_else(|| IrError::WireError("missing finish_reason".to_string()))?;
    let stop_reason = parse_wire_stop_reason(WireProtocol::ChatCompletions, finish)?;
    let msg = choice
        .get("message")
        .ok_or_else(|| IrError::WireError("missing choices[0].message".to_string()))?;

    let mut blocks = Vec::new();
    if let Some(reasoning) = msg.get("reasoning_content").and_then(Value::as_str) {
        if !reasoning.is_empty() {
            blocks.push(AssistantBlock::Reasoning {
                text: Some(reasoning.to_string()),
                opaque_signature: None,
                redacted: false,
            });
        }
    }
    if let Some(content) = msg.get("content").and_then(Value::as_str) {
        if !content.is_empty() {
            blocks.push(AssistantBlock::Text(content.to_string()));
        }
    }
    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
        for tc in tcs {
            let id = tc.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
            let wire_name = tc
                .pointer("/function/name")
                .and_then(Value::as_str)
                .ok_or_else(|| IrError::WireError("missing tool_call function.name".to_string()))?;
            let args_raw =
                tc.pointer("/function/arguments").and_then(Value::as_str).unwrap_or("{}");
            let arguments: Value = serde_json::from_str(args_raw).map_err(|e| {
                IrError::WireError(format!("invalid tool_call arguments JSON: {e}"))
            })?;
            blocks.push(AssistantBlock::ToolCall(IrToolCall {
                id,
                name: aliases.to_canonical(wire_name).to_string(),
                arguments,
            }));
        }
    }

    Ok(ParsedWireResponse {
        turn: AssistantTurn {
            provider: WireProtocol::ChatCompletions,
            resolved_model_id: model.to_string(),
            blocks,
        },
        stop_reason,
    })
}

/// Parse an Anthropic Messages JSON response into [`ParsedWireResponse`].
pub fn parse_anthropic_messages_response(
    raw: &Value,
    aliases: &ToolNameAliasTable,
) -> Result<ParsedWireResponse, IrError> {
    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| IrError::WireError("missing response model".to_string()))?;
    let stop_str = raw
        .get("stop_reason")
        .and_then(Value::as_str)
        .ok_or_else(|| IrError::WireError("missing stop_reason".to_string()))?;
    let stop_reason = parse_wire_stop_reason(WireProtocol::AnthropicMessages, stop_str)?;
    let content = raw
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| IrError::WireError("missing content array".to_string()))?;

    let mut blocks = Vec::new();
    for item in content {
        match item.get("type").and_then(Value::as_str) {
            Some("thinking") => {
                blocks.push(AssistantBlock::Reasoning {
                    text: item.get("thinking").and_then(Value::as_str).map(String::from),
                    opaque_signature: item
                        .get("signature")
                        .and_then(Value::as_str)
                        .map(String::from),
                    redacted: false,
                });
            }
            Some("redacted_thinking") => {
                blocks.push(AssistantBlock::Reasoning {
                    text: None,
                    opaque_signature: item.get("data").and_then(Value::as_str).map(String::from),
                    redacted: true,
                });
            }
            Some("text") => {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    blocks.push(AssistantBlock::Text(t.to_string()));
                }
            }
            Some("tool_use") => {
                let id = item
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| IrError::WireError("missing tool_use id".to_string()))?
                    .to_string();
                let wire_name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| IrError::WireError("missing tool_use name".to_string()))?;
                let arguments = item.get("input").cloned().unwrap_or_else(|| json!({}));
                blocks.push(AssistantBlock::ToolCall(IrToolCall {
                    id,
                    name: aliases.to_canonical(wire_name).to_string(),
                    arguments,
                }));
            }
            _ => {}
        }
    }

    Ok(ParsedWireResponse {
        turn: AssistantTurn {
            provider: WireProtocol::AnthropicMessages,
            resolved_model_id: model.to_string(),
            blocks,
        },
        stop_reason,
    })
}

fn parse_responses_output_item(
    item: &Value,
    aliases: &ToolNameAliasTable,
    blocks: &mut Vec<AssistantBlock>,
) -> Result<bool, IrError> {
    match item.get("type").and_then(Value::as_str) {
        Some("reasoning") => {
            blocks.push(AssistantBlock::Reasoning {
                text: item.pointer("/summary/0/text").and_then(Value::as_str).map(String::from),
                opaque_signature: item
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .map(String::from),
                redacted: false,
            });
            Ok(false)
        }
        Some("message") => {
            if let Some(parts) = item.get("content").and_then(Value::as_array) {
                for p in parts {
                    if p.get("type").and_then(Value::as_str) == Some("output_text") {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            blocks.push(AssistantBlock::Text(t.to_string()));
                        }
                    }
                }
            }
            Ok(false)
        }
        Some("function_call") => {
            let id = item.get("call_id").and_then(Value::as_str).unwrap_or_default().to_string();
            let wire_name = item
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| IrError::WireError("missing function_call name".to_string()))?;
            let args_raw = item.get("arguments").and_then(Value::as_str).unwrap_or("{}");
            let arguments: Value = serde_json::from_str(args_raw)
                .map_err(|e| IrError::WireError(format!("invalid function_call JSON: {e}")))?;
            blocks.push(AssistantBlock::ToolCall(IrToolCall {
                id,
                name: aliases.to_canonical(wire_name).to_string(),
                arguments,
            }));
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Parse an OpenAI Responses JSON response into [`ParsedWireResponse`].
pub fn parse_openai_responses_response(
    raw: &Value,
    aliases: &ToolNameAliasTable,
) -> Result<ParsedWireResponse, IrError> {
    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| IrError::WireError("missing response model".to_string()))?;
    let status = raw
        .get("status")
        .and_then(Value::as_str)
        .ok_or_else(|| IrError::WireError("missing status".to_string()))?;
    let mut stop_reason = parse_wire_stop_reason(WireProtocol::OpenAiResponses, status)?;
    let output = raw
        .get("output")
        .and_then(Value::as_array)
        .ok_or_else(|| IrError::WireError("missing output array".to_string()))?;

    let mut blocks = Vec::new();
    let mut saw_tool_call = false;
    for item in output {
        saw_tool_call |= parse_responses_output_item(item, aliases, &mut blocks)?;
    }
    if saw_tool_call && stop_reason == WireStopReason::EndTurn {
        stop_reason = WireStopReason::ToolUse;
    }

    Ok(ParsedWireResponse {
        turn: AssistantTurn {
            provider: WireProtocol::OpenAiResponses,
            resolved_model_id: model.to_string(),
            blocks,
        },
        stop_reason,
    })
}

/// Streaming delta event fed into [`WireStreamAccumulator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireStreamDelta {
    /// Incremental reasoning text delta.
    ReasoningDelta(String),
    /// Reasoning signature attached to current reasoning block.
    ReasoningSignature(String),
    /// Incremental assistant text delta.
    TextDelta(String),
    /// Start of a streamed tool call.
    ToolCallStart {
        /// Tool call index in the turn.
        index: usize,
        /// Provider tool call ID.
        id: String,
        /// Wire tool name.
        wire_name: String,
    },
    /// Incremental JSON argument fragment for tool call `index`.
    ToolCallArgsDelta {
        /// Tool call index.
        index: usize,
        /// Raw JSON fragment.
        fragment: String,
    },
    /// Terminal stop event (duplicate terminal events after the first are ignored).
    Done {
        /// Resolved model ID.
        resolved_model_id: String,
        /// Raw provider stop reason.
        raw_stop_reason: String,
    },
}

#[derive(Debug, Default)]
struct PendingToolCall {
    id: String,
    wire_name: String,
    args_buf: String,
}

/// Deterministic streaming accumulator for interleaved text/reasoning/tool deltas.
#[derive(Debug)]
pub struct WireStreamAccumulator {
    protocol: WireProtocol,
    reasoning_buf: String,
    reasoning_sig: Option<String>,
    text_buf: String,
    tool_calls: BTreeMap<usize, PendingToolCall>,
    finalized: Option<(String, WireStopReason)>,
}

impl WireStreamAccumulator {
    /// Create a new accumulator for `protocol`.
    #[must_use]
    pub fn new(protocol: WireProtocol) -> Self {
        Self {
            protocol,
            reasoning_buf: String::new(),
            reasoning_sig: None,
            text_buf: String::new(),
            tool_calls: BTreeMap::new(),
            finalized: None,
        }
    }

    /// Feed one delta event; ignores duplicate `Done` frames after finalization.
    pub fn push(&mut self, delta: WireStreamDelta) -> Result<(), IrError> {
        if self.finalized.is_some() {
            return Ok(());
        }
        match delta {
            WireStreamDelta::ReasoningDelta(s) => self.reasoning_buf.push_str(&s),
            WireStreamDelta::ReasoningSignature(sig) => self.reasoning_sig = Some(sig),
            WireStreamDelta::TextDelta(s) => self.text_buf.push_str(&s),
            WireStreamDelta::ToolCallStart { index, id, wire_name } => {
                self.tool_calls
                    .insert(index, PendingToolCall { id, wire_name, args_buf: String::new() });
            }
            WireStreamDelta::ToolCallArgsDelta { index, fragment } => {
                let entry = self.tool_calls.entry(index).or_default();
                entry.args_buf.push_str(&fragment);
            }
            WireStreamDelta::Done { resolved_model_id, raw_stop_reason } => {
                let stop = parse_wire_stop_reason(self.protocol, &raw_stop_reason)?;
                self.finalized = Some((resolved_model_id, stop));
            }
        }
        Ok(())
    }

    /// Finalize accumulated deltas into a [`ParsedWireResponse`].
    pub fn finish(self, aliases: &ToolNameAliasTable) -> Result<ParsedWireResponse, IrError> {
        let (resolved_model_id, stop_reason) = self.finalized.ok_or_else(|| {
            IrError::WireError("stream ended before terminal Done frame".to_string())
        })?;
        let mut blocks = Vec::new();
        if !self.reasoning_buf.is_empty() || self.reasoning_sig.is_some() {
            blocks.push(AssistantBlock::Reasoning {
                text: (!self.reasoning_buf.is_empty()).then_some(self.reasoning_buf),
                opaque_signature: self.reasoning_sig,
                redacted: false,
            });
        }
        if !self.text_buf.is_empty() {
            blocks.push(AssistantBlock::Text(self.text_buf));
        }
        for (_, tc) in self.tool_calls {
            let raw = if tc.args_buf.trim().is_empty() { "{}" } else { tc.args_buf.as_str() };
            let arguments: Value = serde_json::from_str(raw)
                .map_err(|e| IrError::WireError(format!("invalid streamed tool JSON: {e}")))?;
            blocks.push(AssistantBlock::ToolCall(IrToolCall {
                id: tc.id,
                name: aliases.to_canonical(&tc.wire_name).to_string(),
                arguments,
            }));
        }
        Ok(ParsedWireResponse {
            turn: AssistantTurn { provider: self.protocol, resolved_model_id, blocks },
            stop_reason,
        })
    }
}

#[cfg(test)]
#[path = "wire_compilers_tests.rs"]
mod tests;
