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
    pub id: String,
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

fn desc(v: &Value) -> String {
    v.get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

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
        Ok(Self {
            name: req_str(obj, "name")?,
            description: desc(obj),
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
                    id: req_str(v, "id")?,
                    name: req_str(f, "name")?,
                    arguments: parse_args_str(f)?,
                })
            },
            ProtocolKind::OpenAiResponses => Ok(Self {
                id: req_str(v, "call_id")?,
                name: req_str(v, "name")?,
                arguments: parse_args_str(v)?,
            }),
            ProtocolKind::AnthropicMessages => Ok(Self {
                id: req_str(v, "id")?,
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
                    id: String::new(),
                    name: req_str(f, "name")?,
                    arguments,
                })
            },
        }
    }

    pub(crate) fn to_wire(&self, kind: ProtocolKind) -> Value {
        let a = serde_json::to_string(&self.arguments).unwrap_or_else(|_| "{}".into());
        match kind {
            ProtocolKind::OpenAiChat => {
                json!({"id": self.id, "type": "function", "function": {"name": self.name, "arguments": a}})
            },
            ProtocolKind::OpenAiResponses => {
                json!({"type": "function_call", "call_id": self.id, "name": self.name, "arguments": a})
            },
            ProtocolKind::AnthropicMessages => {
                json!({"type": "tool_use", "id": self.id, "name": self.name, "input": self.arguments})
            },
            ProtocolKind::OllamaChat => {
                json!({"function": {"name": self.name, "arguments": self.arguments}})
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ag02_roundtrip_all_four_protocols() {
        let def = ToolDef {
            name: "get_weather".into(),
            description: "Get weather".into(),
            parameters: json!({"type": "object", "required": ["city"]}),
        };
        let call = ToolCall {
            id: "call_1".into(),
            name: "get_weather".into(),
            arguments: json!({"city": "NYC"}),
        };
        let all = [
            ProtocolKind::OpenAiChat,
            ProtocolKind::OpenAiResponses,
            ProtocolKind::AnthropicMessages,
            ProtocolKind::OllamaChat,
        ];
        for kind in all {
            assert_eq!(ToolDef::from_wire(kind, &def.to_wire(kind)).unwrap(), def);
            let mut got = ToolCall::from_wire(kind, &call.to_wire(kind)).unwrap();
            if kind == ProtocolKind::OllamaChat {
                got.id = "call_1".into();
            }
            assert_eq!(got, call);
        }
    }

    #[test]
    fn ag02_refuses_malformed_wire_objects() {
        assert!(ToolDef::from_wire(ProtocolKind::OpenAiChat, &json!({"type": "bad"})).is_err());
        assert!(
            ToolDef::from_wire(ProtocolKind::AnthropicMessages, &json!({"name": "x"})).is_err()
        );
        let bad = json!({"id": "1", "function": {"name": "x", "arguments": "{bad"}});
        assert!(ToolCall::from_wire(ProtocolKind::OpenAiChat, &bad).is_err());
    }
}
