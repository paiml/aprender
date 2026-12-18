//! AG-02a (#8991): Unified internal `ToolDef` IR and 4-protocol wire adapters.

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

fn req_str(v: &Value, k: &str) -> Result<String, String> {
    match v.get(k).and_then(Value::as_str) {
        Some(s) if !s.is_empty() => Ok(s.into()),
        _ => Err(format!("missing or non-string field '{k}'")),
    }
}

fn require_fn(v: &Value) -> Result<(), String> {
    if v.get("type").and_then(Value::as_str) == Some("function") {
        return Ok(());
    }
    Err("expected type == 'function'".into())
}

impl ToolDef {
    pub(crate) fn from_wire(kind: ProtocolKind, v: &Value) -> Result<Self, String> {
        use ProtocolKind::{AnthropicMessages, OllamaChat, OpenAiChat, OpenAiResponses};
        let (obj, pkey) = match kind {
            OpenAiChat | OllamaChat => {
                require_fn(v)?;
                (
                    v.get("function").ok_or("missing tool.function")?,
                    "parameters",
                )
            },
            OpenAiResponses => {
                require_fn(v)?;
                (v, "parameters")
            },
            AnthropicMessages => (v, "input_schema"),
        };
        let description = match obj.get("description") {
            None => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(_) => return Err("description must be a string".into()),
        };
        let parameters = obj.get(pkey).cloned().ok_or("missing tool schema")?;
        Ok(Self {
            name: req_str(obj, "name")?,
            description,
            parameters,
        })
    }

    pub(crate) fn to_wire(&self, kind: ProtocolKind) -> Value {
        use ProtocolKind::{AnthropicMessages, OllamaChat, OpenAiChat, OpenAiResponses};
        let (n, d, p) = (&self.name, &self.description, &self.parameters);
        match kind {
            OpenAiChat | OllamaChat => {
                json!({"type": "function", "function": {"name": n, "description": d, "parameters": p}})
            },
            OpenAiResponses => {
                json!({"type": "function", "name": n, "description": d, "parameters": p})
            },
            AnthropicMessages => json!({"name": n, "description": d, "input_schema": p}),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ProtocolKind::{AnthropicMessages, OllamaChat, OpenAiChat, OpenAiResponses};
    use super::*;
    use crate::api::ChatCompletionRequest;

    fn j(s: &str) -> Value {
        serde_json::from_str(s).expect("valid fixture json")
    }

    #[test]
    fn ag02_tool_def_literal_wire_and_crate_roundtrip() {
        let openai_wire = r#"{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","required":["city"]}}}"#;
        let responses_wire = r#"{"type":"function","name":"get_weather","description":"Get weather","parameters":{"type":"object","required":["city"]}}"#;
        let anthropic_wire = r#"{"name":"get_weather","description":"Get weather","input_schema":{"type":"object","required":["city"]}}"#;
        for (kind, raw) in [
            (OpenAiChat, openai_wire),
            (OpenAiResponses, responses_wire),
            (AnthropicMessages, anthropic_wire),
            (OllamaChat, openai_wire),
        ] {
            let wire = j(raw);
            let ir = ToolDef::from_wire(kind, &wire).unwrap();
            assert_eq!(ir.name, "get_weather");
            assert_eq!(ir.to_wire(kind), wire);
        }
        let req_raw = r#"{"model":"qwen2.5-coder","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","required":["city"]}}}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(req_raw).unwrap();
        let tool_val = serde_json::to_value(&req.tools.unwrap()[0]).unwrap();
        assert_eq!(
            ToolDef::from_wire(OpenAiChat, &tool_val)
                .unwrap()
                .to_wire(OpenAiChat),
            tool_val
        );
    }

    #[test]
    fn ag02_tool_def_refuses_malformed_wire_objects() {
        assert!(ToolDef::from_wire(OpenAiChat, &j(r#"{"type":"bad"}"#)).is_err());
        assert!(ToolDef::from_wire(OpenAiResponses, &j(r#"{"type":"bad","name":"x"}"#)).is_err());
        assert!(ToolDef::from_wire(AnthropicMessages, &j(r#"{"name":"x"}"#)).is_err());
        assert!(
            ToolDef::from_wire(OpenAiChat, &j(r#"{"type":"function","function":{}}"#)).is_err()
        );
        let bad_desc =
            r#"{"type":"function","function":{"name":"x","description":5,"parameters":{}}}"#;
        assert!(ToolDef::from_wire(OpenAiChat, &j(bad_desc)).is_err());
        let null_desc =
            r#"{"type":"function","function":{"name":"x","description":null,"parameters":{}}}"#;
        assert!(ToolDef::from_wire(OpenAiChat, &j(null_desc)).is_err());
    }
}
