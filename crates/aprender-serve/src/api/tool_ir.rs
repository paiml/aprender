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

fn require_fn_type(v: &Value) -> Result<(), String> {
    if v.get("type").and_then(Value::as_str) == Some("function") {
        Ok(())
    } else {
        Err("expected type == 'function'".into())
    }
}

/// Zero-arg calls encode `"{}"`; empty string `""` is invalid JSON and rejected.
fn parse_args(v: &Value) -> Result<Value, String> {
    serde_json::from_str(&req_str(v, "arguments")?).map_err(|e| format!("bad arguments JSON: {e}"))
}

impl ToolDef {
    pub(crate) fn from_wire(kind: ProtocolKind, v: &Value) -> Result<Self, String> {
        let (obj, pkey) = match kind {
            ProtocolKind::OpenAiChat | ProtocolKind::OllamaChat => {
                require_fn_type(v)?;
                (
                    v.get("function").ok_or("missing tool.function")?,
                    "parameters",
                )
            },
            ProtocolKind::OpenAiResponses => {
                require_fn_type(v)?;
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
        let (n, d, p) = (&self.name, &self.description, &self.parameters);
        match kind {
            ProtocolKind::OpenAiChat | ProtocolKind::OllamaChat => {
                json!({"type": "function", "function": {"name": n, "description": d, "parameters": p}})
            },
            ProtocolKind::OpenAiResponses => {
                json!({"type": "function", "name": n, "description": d, "parameters": p})
            },
            ProtocolKind::AnthropicMessages => {
                json!({"name": n, "description": d, "input_schema": p})
            },
        }
    }
}

impl ToolCall {
    pub(crate) fn from_wire(kind: ProtocolKind, v: &Value) -> Result<Self, String> {
        match kind {
            ProtocolKind::OpenAiChat => {
                require_fn_type(v)?;
                let f = v.get("function").ok_or("missing tool_call.function")?;
                Ok(Self {
                    id: Some(req_str(v, "id")?),
                    name: req_str(f, "name")?,
                    arguments: parse_args(f)?,
                })
            },
            ProtocolKind::OpenAiResponses => Ok(Self {
                id: Some(req_str(v, "call_id")?),
                name: req_str(v, "name")?,
                arguments: parse_args(v)?,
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
        if kind == ProtocolKind::OllamaChat {
            return Ok(json!({"function": {"name": self.name, "arguments": self.arguments}}));
        }
        let id = self
            .id
            .as_deref()
            .filter(|s| !s.is_empty())
            .ok_or("missing tool_call id")?;
        let args =
            serde_json::to_string(&self.arguments).map_err(|e| format!("encode args: {e}"))?;
        Ok(match kind {
            ProtocolKind::OpenAiChat => {
                json!({"id": id, "type": "function", "function": {"name": self.name, "arguments": args}})
            },
            ProtocolKind::OpenAiResponses => {
                json!({"type": "function_call", "call_id": id, "name": self.name, "arguments": args})
            },
            ProtocolKind::AnthropicMessages => {
                json!({"type": "tool_use", "id": id, "name": self.name, "input": self.arguments})
            },
            ProtocolKind::OllamaChat => unreachable!(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{ChatCompletionRequest, ChatCompletionResponse};

    #[test]
    fn ag02_literal_wire_json_and_crate_types_roundtrip() {
        let p = json!({"type": "object", "properties": {"city": {"type": "string"}}});
        for (k, w) in [
            (
                ProtocolKind::OpenAiChat,
                json!({"type": "function", "function": {"name": "w", "description": "d", "parameters": p}}),
            ),
            (
                ProtocolKind::OpenAiResponses,
                json!({"type": "function", "name": "w", "description": "d", "parameters": p}),
            ),
            (
                ProtocolKind::AnthropicMessages,
                json!({"name": "w", "description": "d", "input_schema": p}),
            ),
            (
                ProtocolKind::OllamaChat,
                json!({"type": "function", "function": {"name": "w", "description": "d", "parameters": p}}),
            ),
        ] {
            assert_eq!(ToolDef::from_wire(k, &w).unwrap().to_wire(k), w);
        }
        for (k, w) in [
            (
                ProtocolKind::OpenAiChat,
                json!({"id": "c1", "type": "function", "function": {"name": "w", "arguments": "{\"city\":\"NYC\"}"}}),
            ),
            (
                ProtocolKind::OpenAiResponses,
                json!({"type": "function_call", "call_id": "c1", "name": "w", "arguments": "{\"city\":\"NYC\"}"}),
            ),
            (
                ProtocolKind::AnthropicMessages,
                json!({"type": "tool_use", "id": "t1", "name": "w", "input": {"city": "NYC"}}),
            ),
            (
                ProtocolKind::OllamaChat,
                json!({"function": {"name": "w", "arguments": {"city": "NYC"}}}),
            ),
        ] {
            let ir = ToolCall::from_wire(k, &w).unwrap();
            assert_eq!(ir.id.is_some(), k != ProtocolKind::OllamaChat);
            assert_eq!(ir.to_wire(k).unwrap(), w);
        }
        let req: ChatCompletionRequest = serde_json::from_value(json!({"model": "q", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "w", "description": "d", "parameters": p}}]})).unwrap();
        let tv = serde_json::to_value(&req.tools.unwrap()[0]).unwrap();
        assert_eq!(
            ToolDef::from_wire(ProtocolKind::OpenAiChat, &tv)
                .unwrap()
                .to_wire(ProtocolKind::OpenAiChat),
            tv
        );
        let resp: ChatCompletionResponse = serde_json::from_value(json!({"id": "1", "object": "chat.completion", "created": 1, "model": "q", "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "w", "arguments": "{}"}}]}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})).unwrap();
        let cv =
            serde_json::to_value(&resp.choices[0].message.tool_calls.as_ref().unwrap()[0]).unwrap();
        assert_eq!(
            ToolCall::from_wire(ProtocolKind::OpenAiChat, &cv)
                .unwrap()
                .to_wire(ProtocolKind::OpenAiChat)
                .unwrap(),
            cv
        );
    }

    #[test]
    fn ag02_refuses_malformed_and_missing_id() {
        assert!(ToolDef::from_wire(ProtocolKind::OpenAiChat, &json!({"type": "bad"})).is_err());
        assert!(
            ToolDef::from_wire(ProtocolKind::AnthropicMessages, &json!({"name": "x"})).is_err()
        );
        assert!(ToolCall::from_wire(
            ProtocolKind::OpenAiChat,
            &json!({"id": "1", "type": "bad", "function": {"name": "x", "arguments": "{}"}})
        )
        .is_err());
        assert!(ToolCall::from_wire(
            ProtocolKind::OpenAiChat,
            &json!({"id": "1", "type": "function", "function": {"name": "x", "arguments": ""}})
        )
        .is_err());
        let no_id = ToolCall {
            id: None,
            name: "w".into(),
            arguments: json!({}),
        };
        assert!(no_id.to_wire(ProtocolKind::OpenAiChat).is_err());
    }
}
