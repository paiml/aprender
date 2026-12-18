//! AG-02 (#8991): Unified internal tool-call IR and 4-protocol wire adapters.

use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProtocolKind {
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
    OllamaChat,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Value,
}

fn req_str(v: &Value, key: &str) -> Result<String, String> {
    v.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("missing or non-string field '{key}'"))
}

/// Zero-arg calls must encode `"{}"`; empty string `""` is invalid JSON and rejected.
fn parse_args_str(v: &Value) -> Result<Value, String> {
    serde_json::from_str(&req_str(v, "arguments")?).map_err(|e| format!("bad arguments JSON: {e}"))
}

impl ToolDef {
    pub(crate) fn from_wire(kind: ProtocolKind, v: &Value) -> Result<Self, String> {
        let (obj, pkey) = match kind {
            ProtocolKind::OpenAiChat | ProtocolKind::OllamaChat => {
                if v.get("type").and_then(Value::as_str) != Some("function") {
                    return Err("expected tool.type == 'function'".into());
                }
                (
                    v.get("function").ok_or("missing tool.function")?,
                    "parameters",
                )
            },
            ProtocolKind::OpenAiResponses => {
                if v.get("type").and_then(Value::as_str) != Some("function") {
                    return Err("expected tool.type == 'function'".into());
                }
                (v, "parameters")
            },
            ProtocolKind::AnthropicMessages => (v, "input_schema"),
        };
        let description = obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        Ok(Self {
            name: req_str(obj, "name")?,
            description,
            parameters: obj.get(pkey).cloned().ok_or("missing tool schema")?,
        })
    }

    pub(crate) fn to_wire(&self, kind: ProtocolKind) -> Value {
        match kind {
            ProtocolKind::OpenAiChat | ProtocolKind::OllamaChat => json!({
                "type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}
            }),
            ProtocolKind::OpenAiResponses => json!({
                "type": "function", "name": self.name, "description": self.description, "parameters": self.parameters
            }),
            ProtocolKind::AnthropicMessages => json!({
                "name": self.name, "description": self.description, "input_schema": self.parameters
            }),
        }
    }
}

impl ToolCall {
    pub(crate) fn from_wire(kind: ProtocolKind, v: &Value) -> Result<Self, String> {
        match kind {
            ProtocolKind::OpenAiChat => {
                let f = v.get("function").ok_or("missing tool_call.function")?;
                Ok(Self {
                    id: Some(req_str(v, "id")?),
                    name: req_str(f, "name")?,
                    arguments: parse_args_str(f)?,
                })
            },
            ProtocolKind::OpenAiResponses => Ok(Self {
                id: Some(req_str(v, "call_id")?),
                name: req_str(v, "name")?,
                arguments: parse_args_str(v)?,
            }),
            ProtocolKind::AnthropicMessages => Ok(Self {
                id: Some(req_str(v, "id")?),
                name: req_str(v, "name")?,
                arguments: v.get("input").cloned().ok_or("missing tool_use.input")?,
            }),
            ProtocolKind::OllamaChat => {
                let f = v
                    .get("function")
                    .ok_or("missing ollama tool_call.function")?;
                let arguments = f
                    .get("arguments")
                    .cloned()
                    .ok_or("missing function.arguments")?;
                Ok(Self {
                    id: None,
                    name: req_str(f, "name")?,
                    arguments,
                })
            },
        }
    }

    pub(crate) fn to_wire(&self, kind: ProtocolKind) -> Result<Value, String> {
        let id = self.id.as_deref().unwrap_or("");
        let args_str =
            serde_json::to_string(&self.arguments).map_err(|e| format!("encode args: {e}"))?;
        Ok(match kind {
            ProtocolKind::OpenAiChat => {
                json!({"id": id, "type": "function", "function": {"name": self.name, "arguments": args_str}})
            },
            ProtocolKind::OpenAiResponses => {
                json!({"type": "function_call", "call_id": id, "name": self.name, "arguments": args_str})
            },
            ProtocolKind::AnthropicMessages => {
                json!({"type": "tool_use", "id": id, "name": self.name, "input": self.arguments})
            },
            ProtocolKind::OllamaChat => {
                json!({"function": {"name": self.name, "arguments": self.arguments}})
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{ChatCompletionRequest, ChatCompletionResponse};

    #[test]
    fn ag02_literal_wire_json_roundtrips_exactly_per_protocol() {
        let params = json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
        let defs = [
            (
                ProtocolKind::OpenAiChat,
                json!({"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": params}}),
            ),
            (
                ProtocolKind::OpenAiResponses,
                json!({"type": "function", "name": "get_weather", "description": "Get weather", "parameters": params}),
            ),
            (
                ProtocolKind::AnthropicMessages,
                json!({"name": "get_weather", "description": "Get weather", "input_schema": params}),
            ),
            (
                ProtocolKind::OllamaChat,
                json!({"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": params}}),
            ),
        ];
        for (kind, wire) in defs {
            let ir = ToolDef::from_wire(kind, &wire).unwrap();
            assert_eq!(ir.name, "get_weather");
            assert_eq!(ir.to_wire(kind), wire);
        }

        let calls = [
            (
                ProtocolKind::OpenAiChat,
                json!({"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"NYC\"}"}}),
            ),
            (
                ProtocolKind::OpenAiResponses,
                json!({"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"NYC\"}"}),
            ),
            (
                ProtocolKind::AnthropicMessages,
                json!({"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "NYC"}}),
            ),
            (
                ProtocolKind::OllamaChat,
                json!({"function": {"name": "get_weather", "arguments": {"city": "NYC"}}}),
            ),
        ];
        for (kind, wire) in calls {
            let ir = ToolCall::from_wire(kind, &wire).unwrap();
            assert_eq!(ir.name, "get_weather");
            assert_eq!(ir.id.is_some(), kind != ProtocolKind::OllamaChat);
            assert_eq!(ir.to_wire(kind).unwrap(), wire);
        }

        // Also round-trip through real aprender-serve OpenAI crate types
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "qwen2.5-coder", "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": params}}]
        })).unwrap();
        let tool_val = serde_json::to_value(&req.tools.unwrap()[0]).unwrap();
        assert_eq!(
            ToolDef::from_wire(ProtocolKind::OpenAiChat, &tool_val)
                .unwrap()
                .to_wire(ProtocolKind::OpenAiChat),
            tool_val
        );

        let resp: ChatCompletionResponse = serde_json::from_value(json!({
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "qwen2.5-coder",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })).unwrap();
        let call_val =
            serde_json::to_value(&resp.choices[0].message.tool_calls.as_ref().unwrap()[0]).unwrap();
        let zero_arg = ToolCall::from_wire(ProtocolKind::OpenAiChat, &call_val).unwrap();
        assert_eq!(zero_arg.arguments, json!({}));
        assert_eq!(
            zero_arg.to_wire(ProtocolKind::OpenAiChat).unwrap(),
            call_val
        );
    }

    #[test]
    fn ag02_refuses_malformed_and_empty_string_arguments() {
        assert!(ToolDef::from_wire(ProtocolKind::OpenAiChat, &json!({"type": "bad"})).is_err());
        assert!(
            ToolDef::from_wire(ProtocolKind::AnthropicMessages, &json!({"name": "x"})).is_err()
        );
        assert!(ToolCall::from_wire(
            ProtocolKind::OpenAiChat,
            &json!({"id": "1", "function": {"name": "x", "arguments": ""}})
        )
        .is_err());
        assert!(ToolCall::from_wire(
            ProtocolKind::OpenAiChat,
            &json!({"id": "1", "function": {"name": "x", "arguments": "{bad"}})
        )
        .is_err());
    }
}
