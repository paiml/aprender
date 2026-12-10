/// Create a demo APR v2 model for testing
pub(crate) fn create_demo_apr_model(_input_dim: usize) -> Result<AprModel, RealizarError> {
    use crate::apr::TensorEntry;

    // Create minimal APR v2 file
    let metadata = r#"{"model_type":"demo","name":"demo-model"}"#;
    let tensor_index: Vec<TensorEntry> = vec![TensorEntry {
        name: "weight".to_string(),
        dtype: "F32".to_string(),
        shape: vec![4],
        offset: 0,
        size: 16,
    }];
    let tensor_index_json = serde_json::to_vec(&tensor_index).unwrap_or_default();
    let tensor_data: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    let tensor_bytes: Vec<u8> = tensor_data.iter().flat_map(|f| f.to_le_bytes()).collect();

    // Calculate offsets (64-byte aligned)
    let metadata_offset = HEADER_SIZE as u64;
    let metadata_size = metadata.len() as u32;
    let tensor_index_offset =
        ((metadata_offset as usize + metadata.len()).div_ceil(64) * 64) as u64;
    let data_offset =
        ((tensor_index_offset as usize + tensor_index_json.len()).div_ceil(64) * 64) as u64;

    let mut data = vec![0u8; data_offset as usize + tensor_bytes.len()];

    // Header (64 bytes)
    data[0..4].copy_from_slice(&MAGIC);
    data[4] = 2; // Version major
    data[5] = 0; // Version minor
    data[6..8].copy_from_slice(&0u16.to_le_bytes()); // Flags
    data[8..12].copy_from_slice(&1u32.to_le_bytes()); // Tensor count
    data[12..20].copy_from_slice(&metadata_offset.to_le_bytes());
    data[20..24].copy_from_slice(&metadata_size.to_le_bytes());
    data[24..32].copy_from_slice(&tensor_index_offset.to_le_bytes());
    data[32..40].copy_from_slice(&data_offset.to_le_bytes());
    // Checksum at 40..44 (leave as 0 for now)

    // Metadata
    data[metadata_offset as usize..metadata_offset as usize + metadata.len()]
        .copy_from_slice(metadata.as_bytes());

    // Tensor index
    data[tensor_index_offset as usize..tensor_index_offset as usize + tensor_index_json.len()]
        .copy_from_slice(&tensor_index_json);

    // Tensor data
    data[data_offset as usize..data_offset as usize + tensor_bytes.len()]
        .copy_from_slice(&tensor_bytes);

    AprModel::from_bytes(data)
}

// Basic API types moved to types.rs (PMAT-COMPLY)

// ============================================================================
// OpenAI-Compatible API Types (per spec §5.4)
// ============================================================================

/// OpenAI-compatible chat completion request
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    /// Model ID to use
    pub model: String,
    /// Chat messages
    pub messages: Vec<ChatMessage>,
    /// Maximum tokens to generate.
    ///
    /// `max_completion_tokens` is accepted as an alias: it is the newer OpenAI
    /// name for the same cap (sent by OpenAI SDK >= 1.40 clients). A body that
    /// carries BOTH names is refused by serde with a `duplicate field` error
    /// rather than silently preferring one.
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    /// Sampling temperature.
    ///
    /// A temperature outside `[0, ∞)` finite is rejected at deserialization
    /// (aprender#2375) — see `types::deserialize_temperature_f32`. `/api/chat`
    /// and `/api/generate` build this struct in Rust rather than deserializing
    /// it, so their own `options.temperature` carries the same guard.
    #[serde(
        default,
        deserialize_with = "crate::api::types::deserialize_temperature_f32"
    )]
    pub temperature: Option<f32>,
    /// Nucleus sampling
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-k sampling (aprender extension; NOT OpenAI standard but llama-style APIs include it).
    /// qwen3-moe-sampling-v1 V1_001: top_k=1 forces greedy regardless of temperature.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Repetition penalty (aprender extension; mirrors Candle's apply_repeat_penalty).
    /// qwen3-moe-repetition-penalty-v1: 1.0 = no penalty; 1.1-1.3 = standard chat presets.
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// Repetition penalty window (how many recent tokens get penalized).
    /// qwen3-moe-repetition-penalty-v1: 0 = no penalty; 64-128 = standard.
    #[serde(default)]
    pub repeat_last_n: Option<usize>,
    /// Random seed for reproducible sampling.
    /// qwen3-moe-sampling-v1 V1_002: same seed → same tokens.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Suppress end-of-sequence stopping, so a request generates exactly
    /// `max_tokens` regardless of when the model would have stopped.
    ///
    /// **Not an OpenAI field.** vLLM, SGLang and llama.cpp's server all carry
    /// it as an extension, and APR-PERF-GATE-001 v2.2 §4.3.1 requires it: with
    /// EOS live, the tokens generated per band are whatever the model decides,
    /// so an Arm A ratchet floor committed over that work drifts with the
    /// model's stopping behaviour rather than with the server's throughput.
    ///
    /// **Not every chat backend honours it, and the ones that cannot REFUSE
    /// the request rather than serving it with EOS still live** — a silently
    /// dropped `ignore_eos` is worse than an absent one, because the harness
    /// would then record a pinned token budget it never got. See
    /// `chat_stop_tokens` for the backends that honour it and
    /// `reject_unsupported_ignore_eos` for the ones that refuse.
    #[serde(default)]
    pub ignore_eos: Option<bool>,
    /// Number of completions to generate.
    ///
    /// Only `1` is supported; any other value is rejected at deserialization
    /// (see [`ChoiceCount`]) rather than silently ignored.
    #[serde(default)]
    pub n: ChoiceCount,
    /// Stream responses
    #[serde(default)]
    pub stream: bool,
    /// OpenAI `stream_options`, accepted so a client that sends
    /// `{"include_usage": true}` is not rejected as malformed.
    ///
    /// PP-27: `usage` and `stream_mode` are emitted on EVERY stream regardless
    /// of this field. A receipt needs the token counts of every request, and an
    /// opt-in flag would mean a run recorded without it has no counts at all —
    /// llama-server emits its `timings` block unconditionally for the same
    /// reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    /// Stop sequences
    #[serde(default)]
    pub stop: Option<Vec<String>>,
    /// User identifier
    #[serde(default)]
    pub user: Option<String>,
    /// PMAT-801: OpenAI tool/function definitions the model may call.
    /// When `Some`, the non-streaming chat handler runs the generated text
    /// through `grammar::ToolCallParser` and populates `tool_calls` on the
    /// response. When `None`, the response is byte-identical to pre-PMAT-801
    /// behavior (the whole tool-calling path is gated on `tools.is_some()`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<OpenAiTool>>,
    /// PMAT-801: OpenAI `tool_choice` ("auto" | "none" | "required" |
    /// `{"type":"function","function":{"name":"..."}}`). `"none"` skips parsing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<OpenAiToolChoice>,
    /// #3723: the per-request thinking toggle, in the form vLLM and SGLang accept
    /// (`"chat_template_kwargs": {"enable_thinking": true}`). It is passed to the model's
    /// OWN chat template as `enable_thinking`. Only that key is read, and any other key is
    /// refused at deserialization rather than silently dropped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// #3723: apr's own spelling of the same toggle, and Ollama's `/api/chat` field (`"think"`).
    /// Absent on both = thinking OFF, production's default since #3801.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think: Option<bool>,
    /// #3568 PR 4: OpenAI's structured output. `json_schema` and `json_object` run the turn
    /// under a constraint and a second reader; `text` (or absent) is today's turn. A `type`
    /// apr does not know is refused at deserialization, never dropped, with a message that
    /// names the field and the types apr serves.
    #[serde(
        default,
        deserialize_with = "response_format_of_known_type",
        skip_serializing_if = "Option::is_none"
    )]
    pub response_format: Option<ResponseFormat>,
    /// #4971: OpenAI's `logprobs`. When true the reply carries
    /// `choices[0].logprobs`, one entry per generated token, or the backend
    /// answers 501 (ASOC-INV-021).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    /// #4971: OpenAI's `top_logprobs`, 0 to 20 alternatives per entry. Only
    /// with `logprobs: true`; alone it is refused with 400.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<TopLogprobs>,
}

#[cfg(test)]
#[path = "tests/max_completion_tokens_alias.rs"]
mod max_completion_tokens_alias_tests;

/// OpenAI's `response_format` (#3568 PR 4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Free text: no constraint.
    Text,
    /// Any JSON object: the schema `{"type": "object"}`.
    JsonObject,
    /// A JSON Schema the output must satisfy.
    JsonSchema {
        /// The schema and its name.
        json_schema: JsonSchemaFormat,
    },
}

/// The `type`s [`ResponseFormat`] serves, in the order a refusal lists them.
const RESPONSE_FORMAT_TYPES: [&str; 3] = ["text", "json_object", "json_schema"];

/// `deserialize_with` for `response_format` (#3568): a `type` apr does not serve is refused
/// with a client-visible reason naming the field, where serde's own "unknown variant" text is
/// hidden by the rejection sanitizer and the caller read only "Invalid request body".
fn response_format_of_known_type<'de, D>(
    deserializer: D,
) -> Result<Option<ResponseFormat>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let value = serde_json::Value::deserialize(deserializer)?;
    if value.is_null() {
        return Ok(None);
    }
    let kind = value.get("type").and_then(serde_json::Value::as_str);
    if !kind.is_some_and(|k| RESPONSE_FORMAT_TYPES.contains(&k)) {
        return Err(D::Error::custom(format!(
            "{}response_format.type must be one of {}, got {}",
            crate::api::CLIENT_VISIBLE_MARKER,
            RESPONSE_FORMAT_TYPES.join(", "),
            // Unquoted: the sanitizer trims a trailing `"` off a client-visible reason
            match kind {
                Some(k) => k.to_string(),
                None => value
                    .get("type")
                    .map_or_else(|| "no type".to_string(), ToString::to_string),
            }
        )));
    }
    ResponseFormat::deserialize(value)
        .map(Some)
        .map_err(D::Error::custom)
}

/// The `json_schema` object of a `response_format` (#3568 PR 4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonSchemaFormat {
    /// The schema's name, echoed by OpenAI; apr reads none of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// What the schema is for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The JSON Schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<serde_json::Value>,
    /// OpenAI's opt-in to enforcement. apr enforces every schema it accepts, so `false`
    /// loosens nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

impl ResponseFormat {
    /// The constraint this format asks for: `None` for `text`.
    ///
    /// # Errors
    /// `SchemaInvalid` for a `json_schema` with no schema, or one that is not an object or a
    /// boolean.
    pub fn constraint(
        &self,
    ) -> Result<Option<crate::constrain::ConstraintRequest>, crate::constrain::ConstraintError>
    {
        use crate::constrain::{ConstraintError, ConstraintRequest};
        let schema = match self {
            Self::Text => return Ok(None),
            Self::JsonObject => serde_json::json!({"type": "object"}),
            Self::JsonSchema { json_schema } => match &json_schema.schema {
                Some(s) if s.is_object() || s.is_boolean() => s.clone(),
                Some(_) => {
                    return Err(ConstraintError::SchemaInvalid(
                        "response_format.json_schema.schema is JSON but not a schema: a JSON \
                         Schema is an object or a boolean"
                            .to_string(),
                    ))
                },
                None => {
                    return Err(ConstraintError::SchemaInvalid(
                        "response_format.json_schema has no `schema`".to_string(),
                    ))
                },
            },
        };
        Ok(Some(ConstraintRequest::JsonSchema(schema)))
    }
}

/// The `chat_template_kwargs` apr honours (#3723).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ChatTemplateKwargs {
    /// Rendered as the template's `enable_thinking` variable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
}

impl ChatCompletionRequest {
    /// The requested thinking mode (#3723): `chat_template_kwargs.enable_thinking`, else
    /// `think`, else `None` (OFF). Two different answers are refused by
    /// [`Self::thinking_conflict`] at the handler entry, so this never has to choose.
    #[must_use]
    pub fn thinking(&self) -> Option<bool> {
        self.chat_template_kwargs
            .and_then(|k| k.enable_thinking)
            .or(self.think)
    }

    /// `Some(reason)` when the two spellings of the toggle disagree (#3723).
    #[must_use]
    pub fn thinking_conflict(&self) -> Option<String> {
        match (
            self.chat_template_kwargs.and_then(|k| k.enable_thinking),
            self.think,
        ) {
            (Some(a), Some(b)) if a != b => Some(format!(
                "chat_template_kwargs.enable_thinking={a} contradicts think={b}; send one (#3723)"
            )),
            _ => None,
        }
    }
}

/// OpenAI `stream_options` object.
///
/// Parsed and accepted; see [`ChatCompletionRequest::stream_options`] for why
/// `include_usage` does not gate the emission.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct StreamOptions {
    /// OpenAI's opt-in for usage on the terminal chunk.
    #[serde(default)]
    pub include_usage: bool,
}

/// Chat message
///
/// Deserialization goes through [`ChatMessageWire`] (`try_from`) so that the
/// `content` rule can depend on the sibling `role` field; serialization is the
/// plain derive and its bytes are a contract (PMAT-801).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(try_from = "ChatMessageWire")]
pub struct ChatMessage {
    /// Role: "system", "user", "assistant", "tool"
    pub role: String,
    /// Message content.
    ///
    /// PMAT-801 follow-up: on the REQUEST side an ASSISTANT message whose
    /// `content` key is absent or `null` reads as the empty string. OpenAI-
    /// compatible clients (e.g. the `pmcp-agent` SDK loop) omit `content` on the
    /// assistant tool-call turn they echo back, which the OpenAI API itself
    /// permits; this used to be answered with HTTP 422. Every other role
    /// (system, user, tool) still REQUIRES `content` (refused with serde's
    /// "missing field" error as before), and a non-string `content` is still a
    /// type error.
    /// The response side is unchanged: the assistant tool-call message sets
    /// `content: String::new()` directly in Rust and serializes `"content":""`
    /// exactly as before, so the field stays a plain `String` for every reader.
    pub content: String,
    /// Optional name
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// PMAT-801: tool calls emitted by the assistant (response side) — and
    /// echoed back by clients on a follow-up turn (request round-trip).
    /// Serialized only when present so non-tool messages are byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ResponseToolCall>>,
    /// PMAT-801: when this message carries a tool RESULT (role "tool"), the id
    /// of the `tool_call` it answers. Lets tool results round-trip through the API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Request-side wire shape of [`ChatMessage`].
///
/// `content` is an `Option` under `#[serde(default)]` so an absent key and a
/// JSON `null` both read as `None` (a number or any other non-string is still a
/// type error). The `TryFrom` conversion then decides, per role, whether `None`
/// is acceptable.
#[derive(Debug, Deserialize)]
struct ChatMessageWire {
    role: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ResponseToolCall>>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

impl TryFrom<ChatMessageWire> for ChatMessage {
    type Error = String;

    fn try_from(wire: ChatMessageWire) -> std::result::Result<Self, Self::Error> {
        let content = match wire.content {
            Some(text) => text,
            // An assistant tool-call history turn legitimately has no text.
            None if wire.role == "assistant" => String::new(),
            None => return Err("missing field `content`".to_string()),
        };
        Ok(Self {
            role: wire.role,
            content,
            name: wire.name,
            tool_calls: wire.tool_calls,
            tool_call_id: wire.tool_call_id,
        })
    }
}

// ============================================================================
// PMAT-801: OpenAI tool-calling wire types (request in, response out)
// ============================================================================

/// OpenAI request tool entry: `{"type":"function","function":{...}}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiTool {
    /// Always "function" in the OpenAI spec.
    #[serde(rename = "type", default = "default_function_type")]
    pub tool_type: String,
    /// The function definition.
    pub function: OpenAiFunctionDef,
}

/// OpenAI function definition inside a tool entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiFunctionDef {
    /// Function name (valid identifier).
    pub name: String,
    /// Human-readable description.
    #[serde(default)]
    pub description: String,
    /// JSON Schema for the parameters (opaque — we only need the names for the
    /// `ToolCallParser`; full schema-constrained decoding is a follow-up).
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

fn default_function_type() -> String {
    "function".to_string()
}

/// OpenAI `tool_choice`: a string mode or a specific-function object.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiToolChoice {
    /// "auto" | "none" | "required"
    Mode(String),
    /// `{"type":"function","function":{"name":"..."}}`
    Specific {
        /// Always "function".
        #[serde(rename = "type")]
        choice_type: String,
        /// The chosen function (only `name` is used).
        function: OpenAiToolChoiceFunction,
    },
}

/// The `function` object inside a specific `tool_choice`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiToolChoiceFunction {
    /// Name of the function the model must call.
    pub name: String,
}

impl OpenAiToolChoice {
    /// Map to the `grammar::ToolChoice` library type.
    #[must_use]
    pub fn to_grammar(&self) -> crate::grammar::ToolChoice {
        use crate::grammar::ToolChoice;
        match self {
            Self::Mode(m) => match m.as_str() {
                "none" => ToolChoice::None,
                "required" => ToolChoice::Required,
                _ => ToolChoice::Auto,
            },
            Self::Specific { function, .. } => ToolChoice::Specific(function.name.clone()),
        }
    }
}

/// Tool call as it appears in the OpenAI response message:
/// `{"id":"call_0","type":"function","function":{"name":"...","arguments":"<json-string>"}}`.
///
/// `arguments` is a JSON STRING (not a nested object) per the OpenAI spec — the
/// `grammar::ToolCall` library already stores arguments as a string, so this
/// passes through unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseToolCall {
    /// Unique tool-call id, e.g. "call_0".
    pub id: String,
    /// Always "function".
    #[serde(rename = "type")]
    pub call_type: String,
    /// The called function (name + arguments-as-string).
    pub function: ResponseFunctionCall,
}

/// The `function` payload inside a response tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseFunctionCall {
    /// Function name.
    pub name: String,
    /// Arguments as a JSON-encoded STRING (OpenAI wire format).
    pub arguments: String,
}

impl From<crate::grammar::ToolCall> for ResponseToolCall {
    fn from(tc: crate::grammar::ToolCall) -> Self {
        Self {
            id: tc.id,
            call_type: "function".to_string(),
            function: ResponseFunctionCall {
                name: tc.name,
                arguments: tc.arguments,
            },
        }
    }
}

impl OpenAiTool {
    /// Map this OpenAI tool to the `grammar::ToolDefinition` library type.
    ///
    /// The parser only needs the tool NAME to recognise a tool call in the
    /// generated text; parameter schema is preserved opaquely but not used for
    /// constrained decoding (a follow-up). We extract top-level property names
    /// from the JSON Schema when present so `required_params` is non-empty.
    #[must_use]
    pub fn to_grammar(&self) -> crate::grammar::ToolDefinition {
        crate::grammar::ToolDefinition {
            name: self.function.name.clone(),
            description: self.function.description.clone(),
            parameters: extract_tool_parameters(self.function.parameters.as_ref()),
        }
    }
}

/// Extract `ToolParameter`s from an OpenAI JSON-Schema `parameters` object.
/// Best-effort: maps top-level `properties` keys to string params and marks
/// those listed in `required` as required. Returns empty on absent/invalid schema.
fn extract_tool_parameters(
    schema: Option<&serde_json::Value>,
) -> Vec<crate::grammar::ToolParameter> {
    use crate::grammar::{ToolParameter, ToolParameterType};
    let Some(schema) = schema else {
        return Vec::new();
    };
    let Some(props) = schema.get("properties").and_then(|p| p.as_object()) else {
        return Vec::new();
    };
    let required: std::collections::HashSet<&str> = schema
        .get("required")
        .and_then(|r| r.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    props
        .iter()
        .map(|(name, spec)| {
            let description = spec
                .get("description")
                .and_then(|d| d.as_str())
                .unwrap_or_default()
                .to_string();
            // #4650: the scalar JSON-Schema type, so a call parsed from text (Qwen XML)
            // types its value as declared. Anything else stays String, as before.
            let param_type = match spec.get("type").and_then(|t| t.as_str()) {
                Some("integer") => ToolParameterType::Integer,
                Some("number") => ToolParameterType::Number,
                Some("boolean") => ToolParameterType::Boolean,
                Some("array") => ToolParameterType::Array {
                    items: Box::new(ToolParameterType::String),
                },
                Some("object") => ToolParameterType::Object {
                    properties: Vec::new(),
                },
                _ => ToolParameterType::String,
            };
            ToolParameter {
                name: name.clone(),
                description,
                param_type,
                required: required.contains(name.as_str()),
                default: None,
            }
        })
        .collect()
}

/// OpenAI-compatible chat completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    /// Unique request ID
    pub id: String,
    /// Object type
    pub object: String,
    /// Creation timestamp
    pub created: i64,
    /// Model used
    pub model: String,
    /// Choices array
    pub choices: Vec<ChatChoice>,
    /// Token usage statistics
    pub usage: Usage,
    /// Brick-level trace data (tensor operations) - only present when X-Trace-Level: brick
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brick_trace: Option<TraceData>,
    /// Step-level trace data (forward pass steps) - only present when X-Trace-Level: step
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step_trace: Option<TraceData>,
    /// Layer-level trace data (attention, MLP) - only present when X-Trace-Level: layer
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layer_trace: Option<TraceData>,
    /// PP-LLAMA-001 §3: server-measured phase timings, when the backend that
    /// served this request measured them. Absent — never zero — otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<Timings>,
    /// #3987: which backend served this reply, when the serving path knows it.
    /// Absent (not `false`) on paths that do not record it, so every existing response
    /// is byte-identical; the qwen3moe path sets it from the dispatch's own report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_gpu: Option<bool>,
}

/// Provenance of trace timing data (GH-92: truth-in-reporting)
///
/// Distinguishes measured data from estimates to prevent fabricated trace output.
/// Every `TraceData` instance MUST declare its provenance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceProvenance {
    /// Real per-operation timing from BrickProfiler instrumentation
    Measured,
    /// Only the wall-clock total is real; no per-op breakdown available
    WallClockTotal,
    /// Values are statistical estimates (e.g., from sampling or heuristics)
    #[default]
    Estimated,
}

/// Trace data for debugging inference
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceData {
    /// Trace level that was requested
    pub level: String,
    /// Number of operations traced
    pub operations: usize,
    /// Total time in microseconds
    pub total_time_us: u64,
    /// Per-operation timing breakdown
    pub breakdown: Vec<TraceOperation>,
    /// Data provenance — how these values were obtained (GH-92)
    #[serde(default)]
    pub provenance: TraceProvenance,
}

/// Individual traced operation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceOperation {
    /// Operation name
    pub name: String,
    /// Time in microseconds
    pub time_us: u64,
    /// Additional details
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
}

/// Build trace data based on X-Trace-Level header
///
/// Returns (brick_trace, step_trace, layer_trace) tuple based on requested level.
/// Only reports wall-clock totals — per-operation breakdown requires `apr profile`
/// with BrickProfiler instrumentation. We refuse to fabricate per-op estimates.
#[must_use]
pub fn build_trace_data(
    trace_level: Option<&str>,
    latency_us: u64,
    prompt_tokens: usize,
    completion_tokens: usize,
    num_layers: usize,
) -> (Option<TraceData>, Option<TraceData>, Option<TraceData>) {
    match trace_level {
        Some("brick") => (
            Some(TraceData {
                level: "brick".to_string(),
                operations: completion_tokens,
                total_time_us: latency_us,
                breakdown: vec![
                    TraceOperation {
                        name: "total_inference".to_string(),
                        time_us: latency_us,
                        details: Some(format!(
                            "{} prompt + {} completion tokens, {} layers. \
                             Per-op breakdown not available — use `apr profile` for real brick-level telemetry",
                            prompt_tokens, completion_tokens, num_layers
                        )),
                    },
                ],
                provenance: TraceProvenance::WallClockTotal,
            }),
            None,
            None,
        ),
        Some("step") => (
            None,
            Some(TraceData {
                level: "step".to_string(),
                operations: completion_tokens,
                total_time_us: latency_us,
                breakdown: vec![
                    TraceOperation {
                        name: "total_inference".to_string(),
                        time_us: latency_us,
                        details: Some(format!(
                            "{} prompt + {} completion tokens, {} layers. \
                             Step-level breakdown not instrumented — use `apr profile` for real timing",
                            prompt_tokens, completion_tokens, num_layers
                        )),
                    },
                ],
                provenance: TraceProvenance::WallClockTotal,
            }),
            None,
        ),
        Some("layer") => (
            None,
            None,
            Some(TraceData {
                level: "layer".to_string(),
                operations: num_layers,
                total_time_us: latency_us,
                breakdown: vec![
                    TraceOperation {
                        name: "total_inference".to_string(),
                        time_us: latency_us,
                        details: Some(format!(
                            "{} layers, {} tokens. \
                             Per-layer breakdown not instrumented — use `apr profile --granular` for real per-layer timing",
                            num_layers, prompt_tokens + completion_tokens
                        )),
                    },
                ],
                provenance: TraceProvenance::WallClockTotal,
            }),
        ),
        _ => (None, None, None),
    }
}

/// Chat completion choice
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    /// Choice index
    pub index: usize,
    /// Generated message
    pub message: ChatMessage,
    /// Finish reason
    pub finish_reason: String,
}

/// Token usage statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens
    pub prompt_tokens: usize,
    /// Completion tokens
    pub completion_tokens: usize,
    /// Total tokens
    pub total_tokens: usize,
}

/// OpenAI-compatible models list response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIModelsResponse {
    /// Object type
    pub object: String,
    /// Model list
    pub data: Vec<OpenAIModel>,
}

/// OpenAI model info
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIModel {
    /// Model ID
    pub id: String,
    /// Object type
    pub object: String,
    /// Created timestamp
    pub created: i64,
    /// Owner
    pub owned_by: String,
}

// ============================================================================
// PP-LLAMA-001 §3 / PP-2: server-reported phase timings
// ============================================================================

/// Phase timings the SERVER measured, in llama.cpp's `timings` key names.
///
/// PP-LLAMA-001 §3 gates `prefill_ratio` at c=1, and a ratio needs a numerator
/// from each lane. llama-server already emits
/// `timings{prompt_n, prompt_ms, prompt_per_second, predicted_n, predicted_ms,
/// predicted_per_second}`, and this crate's comparator client already parses
/// that shape (`http_client::LlamaCppTimings`) — so the apr lane mirrors the key
/// names exactly and ONE client parser serves both lanes.
///
/// Every field is measured or the whole block is absent. A backend that cannot
/// separate prefill from decode reports `None`, never `0.0`: a zero would be
/// read as "prefill took no time", which is a claim, and a fast one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Timings {
    /// Prompt tokens processed in the prefill phase.
    pub prompt_n: usize,
    /// Wall-clock milliseconds spent in prefill.
    pub prompt_ms: f64,
    /// `prompt_n / prompt_ms`, absent when `prompt_ms` is not positive.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_per_second: Option<f64>,
    /// Tokens produced in the decode phase.
    pub predicted_n: usize,
    /// Wall-clock milliseconds spent decoding.
    pub predicted_ms: f64,
    /// `predicted_n / predicted_ms`, absent when `predicted_ms` is not positive.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predicted_per_second: Option<f64>,
    /// Which clock produced the two durations.
    pub clock: String,
    /// Milliseconds from the handler's start to the engine starting prefill:
    /// template, tokenize, the session lock (#4954). Not a llama.cpp key;
    /// absent when the engine did not mark prefill's start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_ms: Option<f64>,
    /// Milliseconds from prefill choosing the first token to the first content
    /// chunk being handed to the stream (#4954). Not a llama.cpp key; absent
    /// outside a stream, or when the engine did not mark prefill's end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_token_ms: Option<f64>,
    /// Leading prompt tokens an earlier turn's state already held, out of
    /// `prompt_n` (SP-13, #6570): llama.cpp's key. Absent when the engine does
    /// not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_n: Option<usize>,
}

/// The clock [`Timings`] is measured on.
pub const TIMINGS_CLOCK: &str = "server std::time::Instant (CLOCK_MONOTONIC)";

/// What an engine measured for one request, on its way to the handler.
///
/// [`Timings`] is the wire shape and needs token COUNTS the handler owns; this
/// is the DURATION half, which only the engine can measure. Kept out of the
/// `cuda` feature gate on purpose: the handler that receives it compiles in
/// every build, so the channel type has to as well.
///
/// Every field is `Option`: an engine that timed prefill but not decode
/// reports exactly that.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PhaseTimings {
    /// Wall-clock milliseconds spent in prefill.
    pub prefill_ms: Option<f64>,
    /// Wall-clock milliseconds spent decoding.
    pub decode_ms: Option<f64>,
    /// When prefill started (#4954): the handler's anchor for `load_ms`.
    pub prefill_started: Option<std::time::Instant>,
    /// When prefill had chosen the first token (#4954): the handler's anchor
    /// for `first_token_ms`.
    pub prefill_ended: Option<std::time::Instant>,
    /// Prompt tokens the engine reused instead of prefilling them.
    pub reused: Option<usize>,
}

impl PhaseTimings {
    /// The split an engine that marked its phase edges reports (#4954):
    /// prefill from `prefill_started` to `prefill_ended`, decode from there to
    /// `decode_ended`, and both marks kept for the handler. A mark out of
    /// order leaves its duration `None` rather than a zero.
    #[must_use]
    pub fn from_marks(
        prefill_started: std::time::Instant,
        prefill_ended: std::time::Instant,
        decode_ended: std::time::Instant,
    ) -> Self {
        Self {
            prefill_ms: elapsed_ms(prefill_started, prefill_ended),
            decode_ms: elapsed_ms(prefill_ended, decode_ended),
            prefill_started: Some(prefill_started),
            prefill_ended: Some(prefill_ended),
            reused: None,
        }
    }

    /// These timings, with how many prompt tokens the engine reused.
    #[must_use]
    pub fn with_reused(mut self, reused: usize) -> Self {
        self.reused = Some(reused);
        self
    }

    /// The split of a session turn whose decode ended at `decode_ended`, with
    /// the prompt tokens it reused.
    #[must_use]
    pub fn from_turn(turn: &crate::session::Turn, decode_ended: std::time::Instant) -> Self {
        Self::from_marks(turn.prefill_started, turn.prefill_ended, decode_ended)
            .with_reused(turn.reused)
    }

    /// [`Self::to_timings`] plus the two TTFT edges only the handler can
    /// close (#4954): `load_ms` from `request_start` to prefill's start, and
    /// `first_token_ms` from prefill's end to `first_content`, the instant the
    /// first content chunk was handed to the stream. An edge with a missing or
    /// out-of-order mark stays `None`.
    #[must_use]
    pub fn to_timings_at(
        self,
        prompt_n: usize,
        predicted_n: usize,
        request_start: std::time::Instant,
        first_content: Option<std::time::Instant>,
    ) -> Option<Timings> {
        let mut timings = self.to_timings(prompt_n, predicted_n)?;
        timings.load_ms = self
            .prefill_started
            .and_then(|started| elapsed_ms(request_start, started));
        timings.first_token_ms = self
            .prefill_ended
            .zip(first_content)
            .and_then(|(ended, first)| elapsed_ms(ended, first));
        Some(timings)
    }

    /// Pair the measured durations with the token counts the handler knows.
    ///
    /// Returns `None` unless BOTH phases were measured. A `timings` block whose
    /// `prompt_ms` or `predicted_ms` is invented is worse than an absent one:
    /// §3 gates `prefill_ratio` on exactly those numbers, and a zero would be
    /// read as a measurement.
    #[must_use]
    pub fn to_timings(self, prompt_n: usize, predicted_n: usize) -> Option<Timings> {
        let mut timings =
            Timings::from_phases(prompt_n, self.prefill_ms?, predicted_n, self.decode_ms?);
        timings.cache_n = self.reused;
        Some(timings)
    }
}

impl Timings {
    /// Build from measured phase durations.
    ///
    /// `*_per_second` is `None` — not `0.0` — when the corresponding duration is
    /// not strictly positive, because a rate over a zero interval is undefined
    /// and `0.0` would be read as "infinitely slow".
    #[must_use]
    pub fn from_phases(
        prompt_n: usize,
        prompt_ms: f64,
        predicted_n: usize,
        predicted_ms: f64,
    ) -> Self {
        Self {
            prompt_n,
            prompt_ms,
            prompt_per_second: rate_per_second(prompt_n, prompt_ms),
            predicted_n,
            predicted_ms,
            predicted_per_second: rate_per_second(predicted_n, predicted_ms),
            clock: TIMINGS_CLOCK.to_string(),
            load_ms: None,
            first_token_ms: None,
            cache_n: None,
        }
    }
}

/// Milliseconds from `earlier` to `later`, or `None` when `later` is earlier.
#[must_use]
fn elapsed_ms(earlier: std::time::Instant, later: std::time::Instant) -> Option<f64> {
    later
        .checked_duration_since(earlier)
        .map(|d| d.as_secs_f64() * 1000.0)
}

/// Tokens per second over a millisecond duration, or `None` when undefined.
#[must_use]
fn rate_per_second(n: usize, ms: f64) -> Option<f64> {
    if ms > 0.0 && ms.is_finite() {
        Some(n as f64 * 1000.0 / ms)
    } else {
        None
    }
}

// ============================================================================
// OpenAI Streaming Types (SSE)
// ============================================================================

/// Which SSE mechanism produced a stream (PP-27).
///
/// The two builders in this crate already embody the distinction; neither said
/// which it was. A receipt that records `ttft` and `itl_p95` off a REPLAYED
/// stream is recording the tokenizer's pace, not the model's — the whole
/// generation finished before the first delta was written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamMode {
    /// Deltas are emitted as the decode loop produces tokens.
    Live,
    /// Generation completed first; the deltas are a replay of the result.
    Replayed,
}

impl StreamMode {
    /// The wire token.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Replayed => "replayed",
        }
    }
}

/// Streaming chat completion chunk (SSE format)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    /// Unique request ID
    pub id: String,
    /// Object type (always "chat.completion.chunk")
    pub object: String,
    /// Creation timestamp
    pub created: i64,
    /// Model used
    pub model: String,
    /// Choices array with deltas
    pub choices: Vec<ChatChunkChoice>,
    /// PP-27: how this stream is produced, declared on the FIRST chunk.
    ///
    /// Absent on every later chunk, and absent entirely on a server that does
    /// not declare it — which the harness records as `stream_mode: null`
    /// rather than assuming `live`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_mode: Option<StreamMode>,
    /// PP-27: token usage, carried on the TERMINAL chunk.
    ///
    /// OpenAI puts this behind `stream_options.include_usage`; it is emitted
    /// unconditionally here (as llama-server does) because a receipt needs the
    /// token count of every request, and a harness cannot retro-fit a flag onto
    /// a run that already happened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// §3: server-measured phase timings, on the TERMINAL chunk, when the
    /// backend measured them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<Timings>,
}

/// Streaming choice with delta
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    /// Choice index
    pub index: usize,
    /// Delta content (partial message)
    pub delta: ChatDelta,
    /// Finish reason (None until done)
    pub finish_reason: Option<String>,
}

/// Delta content for streaming
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatDelta {
    /// Role (only in first chunk)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Content chunk
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// #4918: the tool calls a streamed turn made, on one chunk before the
    /// terminal one. Absent from the JSON when there are none, so a stream
    /// without tools reads exactly as it did before the field existed.
    #[serde(default, skip_serializing_if = "no_delta_tool_calls")]
    pub tool_calls: Option<Vec<ChatDeltaToolCall>>,
}

fn no_delta_tool_calls(calls: &Option<Vec<ChatDeltaToolCall>>) -> bool {
    calls.as_ref().is_none_or(Vec::is_empty)
}

/// One entry of `delta.tool_calls`: a [`ResponseToolCall`] plus the `index`
/// OpenAI streaming clients key their accumulation on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatDeltaToolCall {
    /// Position of this call in the turn's list of calls.
    pub index: usize,
    /// Unique tool-call id, e.g. "call_0".
    pub id: String,
    /// Always "function".
    #[serde(rename = "type")]
    pub call_type: String,
    /// The called function (name + arguments-as-string).
    pub function: ResponseFunctionCall,
}

impl ChatCompletionChunk {
    /// Create a new chunk with content
    fn new(id: &str, model: &str, content: Option<String>, finish_reason: Option<String>) -> Self {
        Self {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0),
            model: model.to_string(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: if content.is_none() && finish_reason.is_none() {
                        Some("assistant".to_string())
                    } else {
                        None
                    },
                    content,
                    tool_calls: None,
                },
                finish_reason,
            }],
            stream_mode: None,
            usage: None,
            timings: None,
        }
    }

    /// Create initial chunk with role only
    #[cfg(test)]
    fn initial(id: &str, model: &str) -> Self {
        Self::new(id, model, None, None)
    }

    /// PP-27: the first chunk, declaring which mechanism produces this stream.
    ///
    /// There is no undeclared first chunk on the streaming path any more: both
    /// SSE builders go through this, so a stream that says nothing is a stream
    /// from a server older than PP-27, which is exactly what
    /// `stream_mode: null` records.
    fn initial_with_mode(id: &str, model: &str, mode: StreamMode) -> Self {
        let mut chunk = Self::new(id, model, None, None);
        chunk.stream_mode = Some(mode);
        chunk
    }

    /// Create content chunk
    fn content(id: &str, model: &str, text: &str) -> Self {
        Self::new(id, model, Some(text.to_string()), None)
    }

    /// #4918: the chunk that carries a streamed turn's tool calls, each with
    /// its `index`. Arguments arrive whole, in this one chunk.
    fn tool_calls(id: &str, model: &str, calls: Vec<ResponseToolCall>) -> Self {
        let mut chunk = Self::new(id, model, None, None);
        let delta = &mut chunk.choices[0].delta;
        // `new` reads (no content, no finish) as the opening chunk and adds a role.
        delta.role = None;
        delta.tool_calls = Some(
            calls
                .into_iter()
                .enumerate()
                .map(|(index, call)| ChatDeltaToolCall {
                    index,
                    id: call.id,
                    call_type: call.call_type,
                    function: call.function,
                })
                .collect(),
        );
        chunk
    }

    /// Create the terminal chunk, carrying the reason generation ACTUALLY ended.
    ///
    /// Dogfood 0.63.0 (#2375 finding 6): this used to take no reason and write
    /// the literal `"stop"`, so a stream truncated at `max_tokens` reported
    /// `"stop"` while the non-streaming response for the same request reported
    /// `"length"`. The parameter is a [`FinishReason`], not a `&str`, so the
    /// literal cannot be reintroduced at a call site.
    fn done(id: &str, model: &str, finish: FinishReason) -> Self {
        Self::new(id, model, None, Some(finish.as_str().to_string()))
    }

    /// PP-27 / §3: the terminal chunk, carrying the token counts and — when the
    /// backend measured them — the server-reported phase timings.
    ///
    /// `timings` is `Option` and stays `None` on a backend that cannot separate
    /// prefill from decode. Reporting `0.0` there would put a fabricated
    /// numerator into `prefill_ratio`.
    fn done_with_usage(
        id: &str,
        model: &str,
        finish: FinishReason,
        usage: Usage,
        timings: Option<Timings>,
    ) -> Self {
        let mut chunk = Self::done(id, model, finish);
        chunk.usage = Some(usage);
        chunk.timings = timings;
        chunk
    }
}

// ============================================================================
// APR-Specific API Types (spec §15.1)
// ============================================================================

/// APR prediction request (classification/regression)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictRequest {
    /// Model ID (optional, uses default if not specified)
    #[serde(default)]
    pub model: Option<String>,
    /// Input features as flat array
    pub features: Vec<f32>,
    /// Feature names (optional, for explainability)
    #[serde(default)]
    pub feature_names: Option<Vec<String>>,
    /// Return top-k predictions for classification
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Include confidence scores
    #[serde(default = "default_true")]
    pub include_confidence: bool,
}

pub(crate) fn default_true() -> bool {
    true
}

/// APR prediction response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictResponse {
    /// Request ID for audit trail
    pub request_id: String,
    /// Model ID used
    pub model: String,
    /// Prediction result (class label or regression value)
    pub prediction: serde_json::Value,
    /// Confidence score (0.0-1.0) for classification
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// Top-k predictions with probabilities
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k_predictions: Option<Vec<PredictionWithScore>>,
    /// Latency in milliseconds
    pub latency_ms: f64,
}

/// Prediction with confidence score
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionWithScore {
    /// Class label or value
    pub label: String,
    /// Probability/confidence
    pub score: f32,
}

/// APR explanation request
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplainRequest {
    /// Model ID (optional)
    #[serde(default)]
    pub model: Option<String>,
    /// Input features
    pub features: Vec<f32>,
    /// Feature names (required for meaningful explanations)
    pub feature_names: Vec<String>,
    /// Number of top features to include
    #[serde(default = "default_top_k_features")]
    pub top_k_features: usize,
    /// Explanation method (shap, lime, attention)
    #[serde(default = "default_explain_method")]
    pub method: String,
}

pub(crate) fn default_top_k_features() -> usize {
    5
}

pub(crate) fn default_explain_method() -> String {
    "shap".to_string()
}

#[cfg(test)]
#[path = "tests/chat_message_content_pmat801.rs"]
mod chat_message_content_tests;
