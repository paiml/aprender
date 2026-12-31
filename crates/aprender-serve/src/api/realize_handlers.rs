//! Native Realize API handlers
//!
//! Extracted from api/mod.rs (PMAT-802) to reduce module size.
//! Contains context window management and native Realize API endpoints.
#![allow(unreachable_pub)] // Items re-exported as pub from api/mod.rs

use axum::{extract::State, http::StatusCode, Extension, Json};
use serde::{Deserialize, Serialize};

#[cfg(feature = "gpu")]
use super::ContinuousBatchRequest;
use super::{AppState, ChatMessage, ChoiceCount, ErrorResponse, FinishReason, Usage};
use crate::generate::{CancelToken, GenerationConfig, SamplingStrategy};
use crate::registry::ModelInfo;

// ============================================================================
// Shared helpers
// ============================================================================

/// Shorthand error type for realize handlers.
type RErr = (StatusCode, Json<ErrorResponse>);

/// Build an error response, recording a failure metric.
fn rerr(state: &AppState, status: StatusCode, msg: impl std::fmt::Display) -> RErr {
    state.metrics.record_failure();
    (
        status,
        Json(ErrorResponse {
            error: msg.to_string(),
        }),
    )
}

/// Current unix epoch seconds.
fn epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Current unix epoch millis (for response IDs).
fn epoch_millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

// ============================================================================
// Context Window Management (per spec §5.2)
// ============================================================================

/// Configuration for context window management
#[derive(Debug, Clone)]
pub struct ContextWindowConfig {
    /// Maximum context window size in tokens
    pub max_tokens: usize,
    /// Reserved tokens for generation output
    pub reserved_output_tokens: usize,
    /// Whether to preserve system messages during truncation
    pub preserve_system: bool,
}

impl Default for ContextWindowConfig {
    fn default() -> Self {
        Self {
            max_tokens: 4096,
            reserved_output_tokens: 256,
            preserve_system: true,
        }
    }
}

impl ContextWindowConfig {
    /// Create new context window config
    #[must_use]
    pub fn new(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            ..Default::default()
        }
    }

    /// Set reserved output tokens
    #[must_use]
    pub fn with_reserved_output(mut self, tokens: usize) -> Self {
        self.reserved_output_tokens = tokens;
        self
    }

    /// Calculate available tokens for prompt
    pub fn available_tokens(&self) -> usize {
        self.max_tokens.saturating_sub(self.reserved_output_tokens)
    }
}

/// Context window manager for truncating chat messages
pub struct ContextWindowManager {
    config: ContextWindowConfig,
}

impl ContextWindowManager {
    /// Create new context window manager
    #[must_use]
    pub fn new(config: ContextWindowConfig) -> Self {
        Self { config }
    }

    /// Create with default config
    #[must_use]
    pub fn default_manager() -> Self {
        Self::new(ContextWindowConfig::default())
    }

    /// Estimate token count for a message (rough approximation: ~4 chars per token)
    fn estimate_tokens(text: &str) -> usize {
        // Add overhead for role prefix and formatting
        const ROLE_OVERHEAD: usize = 10;
        text.len().div_ceil(4) + ROLE_OVERHEAD
    }

    /// Truncate messages to fit within context window
    ///
    /// Returns truncated messages and whether truncation occurred
    pub fn truncate_messages(&self, messages: &[ChatMessage]) -> (Vec<ChatMessage>, bool) {
        let available = self.config.available_tokens();

        // Calculate total tokens
        let total_tokens: usize = messages
            .iter()
            .map(|m| Self::estimate_tokens(&m.content))
            .sum();

        if total_tokens <= available {
            return (messages.to_vec(), false);
        }

        // Need to truncate - preserve system message if configured
        let mut result = Vec::new();
        let mut used_tokens = 0;

        // First pass: collect system messages if preserving
        let (system_msgs, other_msgs): (Vec<_>, Vec<_>) = messages
            .iter()
            .partition(|m| m.role == "system" && self.config.preserve_system);

        // Add system messages first
        for msg in &system_msgs {
            let tokens = Self::estimate_tokens(&msg.content);
            if used_tokens + tokens <= available {
                result.push((*msg).clone());
                used_tokens += tokens;
            }
        }

        // Add other messages from most recent, then reverse
        let mut temp_msgs: Vec<ChatMessage> = Vec::new();
        for msg in other_msgs.iter().rev() {
            let tokens = Self::estimate_tokens(&msg.content);
            if used_tokens + tokens <= available {
                temp_msgs.push((*msg).clone());
                used_tokens += tokens;
            } else {
                // No more room
                break;
            }
        }

        // Reverse to maintain chronological order
        temp_msgs.reverse();
        result.extend(temp_msgs);

        (result, true)
    }

    /// Check if messages need truncation
    pub fn needs_truncation(&self, messages: &[ChatMessage]) -> bool {
        let available = self.config.available_tokens();
        let total_tokens: usize = messages
            .iter()
            .map(|m| Self::estimate_tokens(&m.content))
            .sum();
        total_tokens > available
    }

    /// Get token estimate for messages
    pub fn estimate_total_tokens(&self, messages: &[ChatMessage]) -> usize {
        messages
            .iter()
            .map(|m| Self::estimate_tokens(&m.content))
            .sum()
    }
}

/// Format chat messages into a single prompt string using model-specific templates
///
/// Uses the chat_template module to format messages according to the model's
/// expected format (ChatML, LLaMA2, Mistral, Phi, Alpaca, or Raw fallback).
pub fn format_chat_messages(messages: &[ChatMessage], model_name: Option<&str>) -> String {
    use crate::chat_template::{self, ChatMessage as TemplateMessage};

    // Convert API ChatMessage to template ChatMessage
    let template_messages: Vec<TemplateMessage> = messages
        .iter()
        .map(|m| TemplateMessage::new(&m.role, &m.content))
        .collect();

    // Use model-aware template formatting
    chat_template::format_messages(&template_messages, model_name).unwrap_or_else(|_| {
        // Fallback to simple concatenation if template fails
        let mut prompt = String::new();
        for msg in messages {
            prompt.push_str(&msg.content);
            prompt.push('\n');
        }
        prompt
    })
}

/// #3990: format chat messages the way the MODEL was trained -- with the GGUF's own
/// `tokenizer.chat_template` -- and fall back to [`format_chat_messages`]' hand-coded
/// family templates only when there is no GGUF, or the GGUF carries no template.
///
/// Thinking OFF: production's default for every verb since #3801. For a per-request mode
/// see [`format_chat_messages_official_thinking`].
pub fn format_chat_messages_official(
    gguf: Option<&crate::gguf::GGUFModel>,
    messages: &[ChatMessage],
    model_hint: Option<&str>,
) -> String {
    // `None` is never refused (only an explicit ON can be), so the fallback is unreachable.
    format_chat_messages_official_thinking(gguf, messages, model_hint, None)
        .unwrap_or_else(|_| format_chat_messages(messages, model_hint))
}

/// #3723: [`format_chat_messages_official`] with the request's thinking mode, through the
/// ONE rule `apr run` and `apr chat` share (`official_or_legacy`): the model's own template
/// rendered with `enable_thinking` (absent = OFF); a template that fails to render is warned
/// about, then the family template answers; and `Some(true)` on a template whose ON and OFF
/// renders are identical is REFUSED by name -- it has no thinking mode to turn on.
///
/// # Errors
/// That refusal, for the caller to answer as a client error.
pub fn format_chat_messages_official_thinking(
    gguf: Option<&crate::gguf::GGUFModel>,
    messages: &[ChatMessage],
    model_hint: Option<&str>,
    thinking: Option<bool>,
) -> Result<String, crate::error::RealizarError> {
    format_chat_messages_official_thinking_tools(gguf, messages, model_hint, thinking, None)
}

/// #4650: [`format_chat_messages_official_thinking`] with the request's `tools`, rendered
/// by the model's own template (its `# Tools` block). An empty array is no tools, as in
/// OpenAI. The hand-coded family templates have no tools block, so a request with tools
/// that falls back to one says so on stderr instead of dropping them in silence.
///
/// # Errors
/// See [`format_chat_messages_official_thinking`].
pub fn format_chat_messages_official_thinking_tools(
    gguf: Option<&crate::gguf::GGUFModel>,
    messages: &[ChatMessage],
    model_hint: Option<&str>,
    thinking: Option<bool>,
    tools: Option<&[super::OpenAiTool]>,
) -> Result<String, crate::error::RealizarError> {
    use crate::chat_template::{self, ChatMessage as TemplateMessage};

    let template_messages: Vec<TemplateMessage> = messages
        .iter()
        .map(|m| TemplateMessage::new(&m.role, &m.content))
        .collect();
    let tools_json = tools
        .filter(|t| !t.is_empty())
        .and_then(|t| serde_json::to_value(t).ok());
    let own = gguf
        .filter(|g| g.metadata.contains_key("tokenizer.chat_template"))
        .map(|g| {
            let (msgs, tools) = (&template_messages, tools_json.as_ref());
            move |t: Option<bool>| {
                chat_template::render_official_for_model_with_tools(g, msgs, t, tools)
            }
        });
    let legacy = || {
        if tools_json.is_some() {
            eprintln!(
                "warning: this request carries tools, and the model's own chat template is not \
                 being used; apr's built-in template has no tools block, so the model is not \
                 told about them (#4650)"
            );
        }
        format_chat_messages(messages, model_hint)
    };
    chat_template::official_or_legacy(own, legacy, thinking)
}

/// [`format_chat_messages_official`] against whatever GGUF the server retained.
///
/// #4007: `model_hint` is often the HTTP client's `"model"` string (`"m"`, `"gpt-4"`), which
/// says nothing about the loaded model. The template comes from the GGUF; failing that, the
/// fallback is keyed on the LOADED model's architecture, and the caller's hint is used only
/// when the server knows no architecture.
pub fn format_chat_messages_for_state(
    state: &AppState,
    messages: &[ChatMessage],
    model_hint: Option<&str>,
) -> String {
    format_chat_messages_for_state_thinking(state, messages, model_hint, None)
        .unwrap_or_else(|_| format_chat_messages(messages, model_hint))
}

/// #3723: [`format_chat_messages_for_state`] with the request's thinking mode.
///
/// # Errors
/// See [`format_chat_messages_official_thinking`].
pub fn format_chat_messages_for_state_thinking(
    state: &AppState,
    messages: &[ChatMessage],
    model_hint: Option<&str>,
    thinking: Option<bool>,
) -> Result<String, crate::error::RealizarError> {
    format_chat_messages_for_state_thinking_tools(state, messages, model_hint, thinking, None)
}

/// #4650: [`format_chat_messages_for_state_thinking`] with the request's `tools`.
///
/// # Errors
/// See [`format_chat_messages_official_thinking`].
pub fn format_chat_messages_for_state_thinking_tools(
    state: &AppState,
    messages: &[ChatMessage],
    model_hint: Option<&str>,
    thinking: Option<bool>,
    tools: Option<&[super::OpenAiTool]>,
) -> Result<String, crate::error::RealizarError> {
    let mapped = state.mapped_gguf_model();
    let architecture = state.model_architecture();
    let hint = architecture.as_deref().or(model_hint);
    format_chat_messages_official_thinking_tools(
        mapped.as_ref().map(|m| &m.model),
        messages,
        hint,
        thinking,
        tools,
    )
}

/// The stop sequences that end an assistant response.
///
/// Shared by [`clean_chat_output`] (non-streaming) and the streaming
/// `ChatStopFilter` (aprender#4340), so a marker the non-streaming body never
/// shows can never reach a stream delta either.
pub(crate) const CHAT_STOP_SEQUENCES: &[&str] = &[
    "<|im_end|>",    // ChatML (Qwen, OpenHermes, Yi)
    "<|endoftext|>", // GPT-style
    "<|end|>",       // Alternative
    "</s>",          // LLaMA style
    "\nHuman:",      // Anthropic/Claude style
    "\nUser:",       // Alternative user turn
    "\n\nHuman:",    // With extra newline
    "\n\nUser:",     // With extra newline
    "<|im_start|>",  // Start of new turn in ChatML
];

/// Clean chat output to prevent prompt injection (PMAT-088)
///
/// Stops output at the first stop sequence to prevent the model from
/// generating additional conversation turns or injected content.
pub fn clean_chat_output(text: &str) -> String {
    const STOP_SEQUENCES: &[&str] = CHAT_STOP_SEQUENCES;

    // V1_004 follow-up (paiml/claude-code-parity-apr M291): "\nHuman:" /
    // "\n\nHuman:" require a preceding newline to match. When a response
    // starts with "Human:" / "User:" / "Assistant:" with no newline before
    // it, the truncate-at-earliest loop below misses the marker and the
    // prefix bleeds into the captured chat reply. Strip leading turn-markers
    // explicitly first.
    let trimmed = text.trim_start();
    const LEADING_PREFIXES: &[&str] = &["Human:", "User:", "Assistant:"];
    let stripped: &str = LEADING_PREFIXES
        .iter()
        .find_map(|p| trimmed.strip_prefix(p))
        .unwrap_or(trimmed);

    let mut result = stripped.to_string();

    // Find the earliest stop sequence and truncate there
    let mut earliest_pos = result.len();
    for stop in STOP_SEQUENCES {
        if let Some(pos) = result.find(stop) {
            if pos < earliest_pos {
                earliest_pos = pos;
            }
        }
    }

    result.truncate(earliest_pos);
    result.trim().to_string()
}

// ============================================================================
// Native Realizar API Handlers (spec §5.2)
// ============================================================================

/// OpenAI `/v1/embeddings` `input` field: a single string OR an array of strings.
///
/// PMAT-802: the OpenAI Embeddings API contract accepts `input` as either a JSON
/// string (`"hello"`) or a JSON array of strings (`["a", "b"]`), returning one
/// embedding per input. Previously `input` was typed `String`, so any batch request
/// (`["a","b"]`) was rejected at deserialization with a 4xx — every OpenAI SDK that
/// batches embeddings failed against this server. This untagged form accepts both.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum EmbeddingInput {
    /// Single input string.
    Single(String),
    /// Batch of input strings (one embedding returned per element, in order).
    Batch(Vec<String>),
    /// APR-EMBED-001 I-7 (#4902): anything else — an image, audio or video part, a token
    /// array. It is kept, not failed at parse time, so the route can answer a 4xx that
    /// names what it refuses (the missing encoder) instead of a bare 422; no route
    /// embeds it.
    Unsupported(serde_json::Value),
}

impl EmbeddingInput {
    /// Number of inputs (1 for a single string, N for a batch).
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            EmbeddingInput::Single(_) | EmbeddingInput::Unsupported(_) => 1,
            EmbeddingInput::Batch(v) => v.len(),
        }
    }

    /// True when this is a `Batch` with no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            EmbeddingInput::Single(_) | EmbeddingInput::Unsupported(_) => false,
            EmbeddingInput::Batch(v) => v.is_empty(),
        }
    }

    /// Iterate the input strings in request order (preserves index ordering).
    ///
    /// An `Unsupported` input yields no strings: the embedding routes refuse it before
    /// they iterate.
    pub fn iter(&self) -> impl Iterator<Item = &str> {
        // Box to unify the two iterator types.
        let it: Box<dyn Iterator<Item = &str>> = match self {
            EmbeddingInput::Single(s) => Box::new(std::iter::once(s.as_str())),
            EmbeddingInput::Batch(v) => Box::new(v.iter().map(String::as_str)),
            EmbeddingInput::Unsupported(_) => Box::new(std::iter::empty()),
        };
        it
    }
}

impl From<String> for EmbeddingInput {
    fn from(s: String) -> Self {
        EmbeddingInput::Single(s)
    }
}

impl From<&str> for EmbeddingInput {
    fn from(s: &str) -> Self {
        EmbeddingInput::Single(s.to_string())
    }
}

impl From<Vec<String>> for EmbeddingInput {
    fn from(v: Vec<String>) -> Self {
        EmbeddingInput::Batch(v)
    }
}

/// Request for embeddings
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingRequest {
    /// Text to embed (single string or batch array — OpenAI contract).
    pub input: EmbeddingInput,
    /// Model ID (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// OpenAI `dimensions` (APR-EMBED-001 EG-3): the width of the returned vectors. An
    /// EmbeddingGemma 2 model truncates to one of its Matryoshka widths; a generative
    /// model accepts only its hidden size. Absent, the model's own width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<usize>,
}

/// Response for embeddings
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    /// Embedding object
    pub object: String,
    /// Embedding data
    pub data: Vec<EmbeddingData>,
    /// Model used
    pub model: String,
    /// Usage statistics
    pub usage: EmbeddingUsage,
}

/// Embedding data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingData {
    /// Object type
    pub object: String,
    /// Index
    pub index: usize,
    /// Embedding vector
    pub embedding: Vec<f32>,
}

/// Embedding usage
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    /// Prompt tokens
    pub prompt_tokens: usize,
    /// Total tokens
    pub total_tokens: usize,
}

/// Model metadata response (for /realize/model)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadataResponse {
    /// Model ID
    pub id: String,
    /// Model name
    pub name: String,
    /// Container format (`gguf`, `apr`, `safetensors`), detected from the
    /// file's magic bytes. Absent when this server did not measure it — never
    /// defaulted to `"gguf"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Model size in bytes, measured from the file. Absent when unknown;
    /// `0` is not used as a stand-in for "we did not look".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Quantization type
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    /// Context window this server will actually serve (the KV-cache bound,
    /// i.e. what `--context-length` set). Absent when unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<usize>,
    /// The model's own advertised maximum context, when the loader read one.
    /// A separate fact from `context_length`; conflating them is how the
    /// shipped handler reported 4096 for a 32768-context model served at 128.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_max_context_length: Option<usize>,
    /// Model architecture the loader identified (e.g. `qwen2`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    /// Model lineage. Present ONLY when a real content hash was computed —
    /// provenance is either measured or absent, never synthesised.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lineage: Option<ModelLineage>,
    /// Whether model is loaded
    pub loaded: bool,
}

/// Model lineage information from Pacha registry
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelLineage {
    /// Pacha URI
    pub uri: String,
    /// Version
    pub version: String,
    /// Training recipe (if known)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// Parent model (if derived)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// BLAKE3 content hash
    pub content_hash: String,
}

/// Reload request
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReloadRequest {
    /// Model ID to reload (optional, reloads current if not specified)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Path to model file to reload from
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// Reload response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReloadResponse {
    /// Success status
    pub success: bool,
    /// Message
    pub message: String,
    /// Reload time in ms
    pub reload_time_ms: u64,
}

/// OpenAI-compatible completions request (non-chat); rejects non-null unknown keys and duplicates.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self")]
#[serde(deny_unknown_fields)]
pub struct CompletionRequest {
    /// Model ID
    pub model: String,
    /// Prompt text
    pub prompt: String,
    /// Maximum tokens to generate
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    /// Temperature.
    ///
    /// A temperature outside `[0, ∞)` finite is rejected at deserialization
    /// (aprender#2375) — see `types::deserialize_temperature_f64`.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::api::types::deserialize_temperature_f64"
    )]
    pub temperature: Option<f64>,
    /// Top-p sampling
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Stop sequences
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    /// Stream the completion as `text/event-stream` chunks.
    ///
    /// Dogfood 0.63.0 (#2375 findings 3/5): this field did not exist, so
    /// `{"stream":true}` was dropped by serde as an unknown key and every
    /// streaming client (`openai.completions.create(..., stream=True)`) got one
    /// buffered JSON body where it expected an SSE iterator.
    #[serde(default)]
    pub stream: bool,
    /// Number of completions to return; only `1` is supported and any other
    /// value is rejected at deserialization (see [`ChoiceCount`]).
    #[serde(default)]
    pub n: ChoiceCount,
    /// Echo back the prompt in addition to the completion (#8542).
    #[serde(default)]
    pub echo: bool,
    /// Include log probabilities for the top N tokens (0..=5) at each position (#8542).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<i64>,
    /// OpenAI `user` identifier (accepted, unused).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// OpenAI `stream_options` (accepted, unused; see [`CompletionChunk`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<serde_json::Value>,
    /// Optional deterministic sampling seed (#9983).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

impl CompletionRequest {
    pub(crate) fn validated_logprobs(&self) -> Result<Option<usize>, String> {
        match self.logprobs {
            None => Ok(None),
            Some(n) if (0..=5).contains(&n) => Ok(Some(n as usize)),
            Some(n) => Err(format!(
                "logprobs must be an integer between 0 and 5, got {n}"
            )),
        }
    }
}

/// Forward `#[serde(remote = "Self")]` while enforcing unique keys, `null`-as-unset,
/// and sanitized client-visible errors for unknown/unhonoured keys.
impl Serialize for CompletionRequest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        CompletionRequest::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for CompletionRequest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct CompletionVisitor;
        impl<'de> serde::de::Visitor<'de> for CompletionVisitor {
            type Value = CompletionRequest;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a completions request object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                use serde::de::Error;
                const KNOWN: &str = "model prompt max_tokens temperature top_p stop stream n echo logprobs user stream_options seed";
                let vis =
                    |msg| A::Error::custom(format!("{}{msg}", crate::api::CLIENT_VISIBLE_MARKER));
                let mut seen = std::collections::HashSet::new();
                let mut filtered = serde_json::Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    let clean = key.replace(['[', ']'], "");
                    if !seen.insert(key.clone()) {
                        return Err(vis(format!("duplicate field {clean:?}")));
                    }
                    let value: serde_json::Value = map.next_value()?;
                    if value.is_null() {
                        continue;
                    }
                    if !KNOWN.split(' ').any(|f| f == key) {
                        return Err(vis(format!(
                            "unknown or unsupported field {clean:?} is not supported"
                        )));
                    }
                    filtered.insert(key, value);
                }
                CompletionRequest::deserialize(serde_json::Value::Object(filtered))
                    .map_err(serde::de::Error::custom)
            }
        }
        deserializer.deserialize_map(CompletionVisitor)
    }
}

/// OpenAI-compatible completions response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionResponse {
    /// Response ID
    pub id: String,
    /// Object type
    pub object: String,
    /// Creation timestamp
    pub created: u64,
    /// Model used
    pub model: String,
    /// Completion choices
    pub choices: Vec<CompletionChoice>,
    /// Usage statistics
    pub usage: Usage,
    /// Whether THIS generation ran on the accelerator (#3894).
    ///
    /// `Some(true)`/`Some(false)` only when the arm that answered MEASURED it;
    /// `None` when the arm cannot say. The three states are deliberate and the
    /// absent one is the point: a ladder cell recording `200` proved only that
    /// serve answered, never that it answered on CUDA — and #3889 is the measured
    /// case where those differ (six 200s on a model whose accelerator attempt had
    /// failed and whose generation ran on CPU, recorded in a `cuda` cell).
    ///
    /// `run` has had this since R-0b: it reconciles announced-vs-actual through
    /// `registry::after_generation` and REFUSES a forced accelerator that fell
    /// back. Serve has no equivalent, so it reports 200. This field is the
    /// reporting half; the refusing half is a separate change with HTTP semantics.
    ///
    /// Additive: `skip_serializing_if` keeps the JSON byte-identical for any arm
    /// that does not report, so no existing client sees a change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_gpu: Option<bool>,
}

/// Completion choice
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChoice {
    /// Generated text
    pub text: String,
    /// Choice index
    pub index: usize,
    /// Log probabilities (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<serde_json::Value>,
    /// Finish reason
    pub finish_reason: String,
}

/// One `data:` frame of a streamed `/v1/completions` response.
///
/// Same envelope as [`CompletionResponse`]. `finish_reason` is `null` until the
/// terminal chunk. On normal completion that chunk carries `usage` (#4272); not
/// guaranteed on abnormal termination (see [`Self::usage`], [`CompletionRequest::stream_options`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChunk {
    /// Response ID (identical across every chunk of one completion)
    pub id: String,
    /// Object type: always `text_completion`
    pub object: String,
    /// Creation timestamp
    pub created: u64,
    /// Model used
    pub model: String,
    /// Chunk choices
    pub choices: Vec<CompletionChunkChoice>,
    /// Token counts on normal completion's terminal chunk; not guaranteed on
    /// generation error, poisoned lock, task panic, serialization failure, or
    /// disconnect (`try_qwen35_completions_stream`; [`CompletionRequest::stream_options`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// One choice inside a [`CompletionChunk`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChunkChoice {
    /// Text delta for this chunk
    pub text: String,
    /// Choice index
    pub index: usize,
    /// Log probabilities (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<serde_json::Value>,
    /// `null` until the terminal chunk, then the reason generation ended.
    pub finish_reason: Option<String>,
}

include!("realize_handlers_embed_completion.rs");
include!("realize_handlers_embed_kind.rs");
include!("gpu_completions_handler.rs");
include!("realize_handlers_model_lineage.rs");

include!("realize_handlers_official_3990_tests.rs");

#[cfg(test)]
mod completion_unknown_field_tests {
    use super::CompletionRequest;
    use crate::api::{create_router, AppState};
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use tower::util::ServiceExt;

    #[test]
    fn completions_refuses_unknown_and_unhonoured_fields_naming_them() {
        let keys = "bogus presence_penalty frequency_penalty best_of suffix logit_bias";
        for key in keys.split(' ') {
            let body = format!(r#"{{"model":"m","prompt":"p","{key}":1}}"#);
            let msg = serde_json::from_str::<CompletionRequest>(&body)
                .expect_err("err")
                .to_string();
            assert!(msg.contains(key));
            assert!(!msg.contains("expected one of"));
        }
        let full = r#"{"model":"m","prompt":"p","max_tokens":4,"temperature":0.0,"top_p":1.0,"stop":["\n"],"stream":false,"n":1,"echo":true,"logprobs":1,"user":"u-1","stream_options":{"include_usage":true},"seed":42}"#;
        let req: CompletionRequest = serde_json::from_str(full).expect("parse");
        assert!(
            req.model == "m"
                && req.user.as_deref() == Some("u-1")
                && req.echo
                && req.seed == Some(42)
        );
        let nulls = r#"{"model":"m","prompt":"p","seed":null,"presence_penalty":null}"#;
        let null_req = serde_json::from_str::<CompletionRequest>(nulls).expect("null");
        assert!(null_req.max_tokens.is_none() && null_req.seed.is_none());
        let bad_cases = concat!(
            r#"{"model":null,"prompt":"p"}|"#,
            r#"{"model":"a","model":"b","prompt":"p"}|"#,
            r#"{"model":"m","prompt":"p","seed":1,"seed":null}|"#,
            r#"{"model":"m","prompt":"p","seed":null,"seed":1}"#
        );
        for bad in bad_cases.split('|') {
            assert!(serde_json::from_str::<CompletionRequest>(bad).is_err());
        }
    }

    async fn post_err(app: &axum::Router, body: &str) -> (StatusCode, String) {
        let req = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_owned()))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        let st = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let v: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        (st, v["error"].as_str().expect("error").to_owned())
    }

    #[tokio::test]
    async fn http_completions_unknown_duplicate_and_missing_model() {
        let app = create_router(AppState::demo().expect("demo"));
        for (body, key) in [
            (
                r#"{"model":"m","prompt":"p","presence_penalty":1}"#,
                "presence_penalty",
            ),
            (r#"{"model":"m","prompt":"p","[request] evil":1}"#, "evil"),
            (r#"{"model":"m","prompt":"p","seed":1,"seed":null}"#, "seed"),
            (r#"{"model":"a","model":"b","prompt":"p"}"#, "duplicate"),
        ] {
            let (st, e) = post_err(&app, body).await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "{body}: {e}");
            assert!(
                e.contains(key) && !e.contains("[request]") && !e.contains("expected one of"),
                "{body}: {e}"
            );
        }
        let (st, e) = post_err(&app, r#"{"prompt":"p"}"#).await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(e.contains("model"));
        for bad in ["{bad", "[]"] {
            let (st, e) = post_err(&app, bad).await;
            assert!(
                matches!(
                    st,
                    StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
                ) && !e.is_empty()
            );
        }
    }

    #[test]
    fn seed_defaults_and_dense_config_propagate_seed() {
        assert_eq!(
            crate::apr_transformer::GenerateConfig::default().seed,
            crate::sampling::DEFAULT_SEED
        );
        assert_eq!(
            crate::gguf::QuantizedGenerateConfig::default().seed,
            crate::sampling::DEFAULT_SEED
        );
        let unseeded = super::resolve_dense_generation_config(0.8, Some(0.95), 8);
        assert_eq!(unseeded.seed, None);
        let seeded = unseeded.with_seed(12345);
        assert_eq!(seeded.seed, Some(12345));
    }

    async fn post_completion_text(app: &axum::Router, body: &str) -> String {
        let req = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_owned()))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("bytes");
        let v: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        v["choices"][0]["text"].as_str().expect("text").to_owned()
    }

    #[tokio::test]
    async fn http_completions_accepts_seed_and_honors_seed_when_sampling() {
        let app = create_router(AppState::demo().expect("demo"));
        let greedy =
            r#"{"model":"default","prompt":"hello","max_tokens":6,"temperature":0.0,"seed":42}"#;
        assert_eq!(
            post_completion_text(&app, greedy).await,
            post_completion_text(&app, greedy).await
        );
        // With temperature > 0.0 and top_p, the dense registry sampler uses `config.seed`.
        // Same seed must repeat identically across calls.
        let sampled_a = r#"{"model":"default","prompt":"hello","max_tokens":8,"temperature":0.9,"top_p":0.95,"seed":12345}"#;
        let run1 = post_completion_text(&app, sampled_a).await;
        let run2 = post_completion_text(&app, sampled_a).await;
        assert_eq!(
            run1, run2,
            "same seed at temperature > 0 must repeat identically"
        );
        // Verify different seed is also accepted and repeatable.
        let sampled_b = r#"{"model":"default","prompt":"hello","max_tokens":8,"temperature":0.9,"top_p":0.95,"seed":999999}"#;
        let run_b1 = post_completion_text(&app, sampled_b).await;
        let run_b2 = post_completion_text(&app, sampled_b).await;
        assert_eq!(
            run_b1, run_b2,
            "alternate seed at temperature > 0 must repeat identically"
        );
    }
}
