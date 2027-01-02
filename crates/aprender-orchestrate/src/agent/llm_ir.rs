//! Provider-agnostic conversation IR (`ConversationIr`), tool-name alias table,
//! split retry budgets, and quiescent mid-session model switching.
//!
//! Strictly separates provider conversation items (`ConversationItem`) from
//! persistence/journal frames so wire compilers never emit bookkeeping records.

use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

/// Maximum Anthropic tool-name length (`^[A-Za-z0-9_-]{1,64}$`).
pub const MAX_WIRE_TOOL_NAME_LEN: usize = 64;

/// Supported LLM wire protocols.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireProtocol {
    /// OpenAI-compatible `/v1/chat/completions`.
    ChatCompletions,
    /// OpenAI `/v1/responses`.
    OpenAiResponses,
    /// Anthropic `/v1/messages`.
    AnthropicMessages,
}

impl WireProtocol {
    /// Canonical snake_case protocol identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ChatCompletions => "chat_completions",
            Self::OpenAiResponses => "openai_responses",
            Self::AnthropicMessages => "anthropic_messages",
        }
    }

    /// Parse a protocol prefix (supports canonical and short aliases).
    pub fn parse_prefix(raw: &str) -> Result<Self, IrError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "chat_completions" | "openai" | "chat" => Ok(Self::ChatCompletions),
            "openai_responses" | "responses" => Ok(Self::OpenAiResponses),
            "anthropic_messages" | "anthropic" => Ok(Self::AnthropicMessages),
            other => Err(IrError::UnknownProtocol(other.to_string())),
        }
    }
}

/// Target model selected for compiling and executing a turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetModel {
    /// Wire protocol to compile for.
    pub provider: WireProtocol,
    /// Exact model identifier (e.g. `qwen2.5-coder-7b`, `claude-sonnet-4-20250514`).
    pub model_id: String,
}

impl TargetModel {
    /// Construct and validate a target model.
    pub fn new(provider: WireProtocol, model_id: impl Into<String>) -> Result<Self, IrError> {
        let model_id = model_id.into();
        if model_id.is_empty() || model_id.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return Err(IrError::InvalidModelId(model_id));
        }
        Ok(Self { provider, model_id })
    }
}

/// Multimodal content part in a user message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// UTF-8 text content.
    Text(String),
    /// Base64-encoded image attachment.
    Image {
        /// MIME type (e.g. `image/png`).
        media_type: String,
        /// Base64 payload bytes.
        base64_data: String,
    },
}

/// Tool call stored inside an ordered [`AssistantBlock`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrToolCall {
    /// Provider-assigned or synthetic tool call ID.
    pub id: String,
    /// Canonical (unaliased) tool name.
    pub name: String,
    /// Structured JSON arguments object.
    pub arguments: serde_json::Value,
}

/// Ordered content block within an [`AssistantTurn`].
///
/// Preserves exact block ordering and multiplicity required by Anthropic
/// (`thinking` / `redacted_thinking` before `text` / `tool_use`) and OpenAI
/// Responses (`reasoning` items before `message` / `function_call`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AssistantBlock {
    /// Provider-tagged reasoning or encrypted thinking block.
    Reasoning {
        /// Visible reasoning text, if any.
        text: Option<String>,
        /// Opaque provider verification signature (replayed only on exact model match).
        opaque_signature: Option<String>,
        /// True when the provider returned a `redacted_thinking` block.
        redacted: bool,
    },
    /// Assistant text block.
    Text(String),
    /// Assistant tool invocation block.
    ToolCall(IrToolCall),
}

/// Single assistant turn recording exact resolved-model provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssistantTurn {
    /// Protocol that produced this turn.
    pub provider: WireProtocol,
    /// Exact resolved snapshot model ID returned by the provider.
    pub resolved_model_id: String,
    /// Ordered blocks emitted by the assistant.
    pub blocks: Vec<AssistantBlock>,
}

impl AssistantTurn {
    /// True iff opaque reasoning signatures from this turn may be replayed to `target`.
    #[must_use]
    pub fn matches_target(&self, target: &TargetModel) -> bool {
        self.provider == target.provider && self.resolved_model_id == target.model_id
    }
}

/// Pure provider-agnostic conversation item (contains zero journal/snapshot records).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum ConversationItem {
    /// System prompt instruction.
    System(String),
    /// User message containing one or more content parts.
    User {
        /// Ordered user content parts.
        parts: Vec<ContentPart>,
    },
    /// Assistant response turn with ordered blocks and model provenance.
    Assistant(AssistantTurn),
    /// Tool execution output bound to `tool_call_id`.
    ToolOutput {
        /// Matching tool call ID.
        tool_call_id: String,
        /// Canonical tool name.
        tool_name: String,
        /// Tool output payload.
        content: String,
        /// True iff tool execution failed.
        is_error: bool,
    },
    /// Tool call rejected by policy, schema validation, or interrupted recovery.
    ToolRejected {
        /// Matching tool call ID.
        tool_call_id: String,
        /// Canonical tool name.
        tool_name: String,
        /// Human-readable rejection reason.
        reason: String,
    },
}

/// Unified fail-closed wire stop reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireStopReason {
    /// Normal assistant completion.
    EndTurn,
    /// Model requested one or more tool calls.
    ToolUse,
    /// Output token limit reached.
    MaxTokens,
    /// Explicit stop sequence matched.
    StopSequence,
    /// Provider safety/content filter triggered.
    ContentFilter,
    /// Model explicitly refused the request.
    Refusal,
}

/// Parse a wire-level finish/stop reason fail-closed (unknown values return `Err`).
pub fn parse_wire_stop_reason(
    protocol: WireProtocol,
    raw: &str,
) -> Result<WireStopReason, IrError> {
    match (protocol, raw) {
        (WireProtocol::ChatCompletions, "stop")
        | (WireProtocol::OpenAiResponses, "completed")
        | (WireProtocol::AnthropicMessages, "end_turn") => Ok(WireStopReason::EndTurn),

        (WireProtocol::ChatCompletions, "tool_calls" | "function_call")
        | (WireProtocol::OpenAiResponses, "requires_action")
        | (WireProtocol::AnthropicMessages, "tool_use") => Ok(WireStopReason::ToolUse),

        (WireProtocol::ChatCompletions, "length")
        | (WireProtocol::OpenAiResponses, "incomplete")
        | (WireProtocol::AnthropicMessages, "max_tokens") => Ok(WireStopReason::MaxTokens),

        (WireProtocol::AnthropicMessages, "stop_sequence") => Ok(WireStopReason::StopSequence),

        (WireProtocol::ChatCompletions | WireProtocol::OpenAiResponses, "content_filter") => {
            Ok(WireStopReason::ContentFilter)
        }

        (WireProtocol::AnthropicMessages | WireProtocol::OpenAiResponses, "refusal") => {
            Ok(WireStopReason::Refusal)
        }

        _ => Err(IrError::UnknownStopReason { protocol, raw: raw.to_string() }),
    }
}

/// Errors produced by `ConversationIr` validation, aliasing, budgets, or switching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrError {
    /// Unrecognized wire protocol identifier.
    UnknownProtocol(String),
    /// Empty or control-character model identifier.
    InvalidModelId(String),
    /// Empty or invalid tool name.
    InvalidToolName(String),
    /// Unrecognized provider stop/finish reason (fail-closed).
    UnknownStopReason {
        /// Wire protocol that emitted the reason.
        protocol: WireProtocol,
        /// Raw provider string.
        raw: String,
    },
    /// Attempted to switch model while a turn is in flight.
    ModelSwitchWhileInFlight,
    /// Per-turn semantic validation retry budget reached zero.
    ValidationBudgetExhausted,
    /// Per-request transient transport retry budget reached zero.
    TransportRetryExhausted,
    /// Wire compilation or response parsing failure.
    WireError(String),
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownProtocol(p) => write!(f, "unknown wire protocol '{p}'"),
            Self::InvalidModelId(m) => write!(f, "invalid model identifier '{m}'"),
            Self::InvalidToolName(t) => write!(f, "invalid tool name '{t}'"),
            Self::UnknownStopReason { protocol, raw } => {
                write!(f, "unknown {} stop reason '{raw}'", protocol.as_str())
            }
            Self::ModelSwitchWhileInFlight => {
                write!(f, "cannot switch model while a turn is in flight")
            }
            Self::ValidationBudgetExhausted => {
                write!(f, "per-turn validation retry budget exhausted")
            }
            Self::TransportRetryExhausted => {
                write!(f, "per-request transport retry budget exhausted")
            }
            Self::WireError(msg) => write!(f, "wire compiler error: {msg}"),
        }
    }
}

impl std::error::Error for IrError {}

fn is_valid_wire_tool_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn is_valid_wire_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= MAX_WIRE_TOOL_NAME_LEN && s.bytes().all(is_valid_wire_tool_char)
}

fn sanitize_wire_name(canonical: &str) -> String {
    let mut cleaned: String = canonical
        .bytes()
        .map(|b| if is_valid_wire_tool_char(b) { b as char } else { '_' })
        .collect();
    if cleaned.len() > MAX_WIRE_TOOL_NAME_LEN {
        cleaned.truncate(MAX_WIRE_TOOL_NAME_LEN);
    }
    cleaned
}

fn disambiguate_wire_name(canonical: &str, base: &str, attempt: u64) -> String {
    let hash = if attempt == 0 {
        blake3::hash(canonical.as_bytes()).to_hex()
    } else {
        let mut hasher = blake3::Hasher::new();
        hasher.update(canonical.as_bytes());
        hasher.update(&[0u8]);
        hasher.update(&attempt.to_le_bytes());
        hasher.finalize().to_hex()
    };
    let suffix = &hash.as_str()[..8];
    let prefix_max = MAX_WIRE_TOOL_NAME_LEN - 9;
    let prefix_len = base.len().min(prefix_max);
    format!("{}_{suffix}", &base[..prefix_len])
}

/// Validate and deterministically sanitize a tool call ID for Anthropic's
/// `^[a-zA-Z0-9_-]+$` constraint, failing closed on empty/whitespace-only IDs.
pub fn sanitize_anthropic_tool_call_id(id: &str) -> Result<String, IrError> {
    if id.trim().is_empty() {
        return Err(IrError::WireError("tool_call_id must not be empty".to_string()));
    }
    if id.bytes().all(is_valid_wire_tool_char) {
        return Ok(id.to_string());
    }
    let cleaned: String =
        id.bytes().map(|b| if is_valid_wire_tool_char(b) { b as char } else { '_' }).collect();
    let hash = blake3::hash(id.as_bytes()).to_hex();
    let suffix = &hash.as_str()[..12];
    let prefix_len = cleaned.len().min(51);
    Ok(format!("{}_{suffix}", &cleaned[..prefix_len]))
}

/// Deterministic bidirectional alias table mapping canonical tool names (e.g.
/// `mcp.server/search`) to provider-safe `[A-Za-z0-9_-]{1,64}` wire names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolNameAliasTable {
    canonical_to_wire: BTreeMap<String, String>,
    wire_to_canonical: BTreeMap<String, String>,
}

impl ToolNameAliasTable {
    fn allocate_wire_name(&self, canonical: &str) -> String {
        let base =
            if canonical.is_empty() { "tool".to_string() } else { sanitize_wire_name(canonical) };
        if is_valid_wire_name(&base) && !self.wire_to_canonical.contains_key(&base) {
            return base;
        }
        let mut attempt = 0u64;
        loop {
            let probed = disambiguate_wire_name(canonical, &base, attempt);
            if !self.wire_to_canonical.contains_key(&probed) {
                return probed;
            }
            attempt = attempt.saturating_add(1);
        }
    }

    /// Build a deterministic alias table from canonical tool names.
    ///
    /// Already-valid wire names are reserved in a first pass so adding an MCP tool
    /// whose sanitized name matches an existing tool never renames the valid tool.
    /// Collisions probe deterministically until an unoccupied wire slot is found,
    /// guaranteeing a strict bijection.
    pub fn build<I, S>(names: I) -> Result<Self, IrError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut sorted: Vec<String> = names.into_iter().map(|s| s.as_ref().to_string()).collect();
        sorted.sort();
        sorted.dedup();

        let mut already_valid = Vec::new();
        let mut needs_alias = Vec::new();
        for canonical in sorted {
            if canonical.trim().is_empty() || canonical.chars().any(char::is_control) {
                return Err(IrError::InvalidToolName(canonical));
            }
            if is_valid_wire_name(&canonical) {
                already_valid.push(canonical);
            } else {
                needs_alias.push(canonical);
            }
        }

        let mut table = Self::default();
        for canonical in already_valid {
            table.canonical_to_wire.insert(canonical.clone(), canonical.clone());
            table.wire_to_canonical.insert(canonical.clone(), canonical);
        }

        for canonical in needs_alias {
            let wire = table.allocate_wire_name(&canonical);
            table.canonical_to_wire.insert(canonical.clone(), wire.clone());
            table.wire_to_canonical.insert(wire, canonical);
        }
        Ok(table)
    }

    /// Map a canonical tool name to its wire-safe `[A-Za-z0-9_-]{1,64}` name.
    ///
    /// Historical tool names no longer registered in the table are deterministically
    /// sanitized and disambiguated away from occupied entries rather than emitted raw.
    #[must_use]
    pub fn to_wire<'a>(&'a self, canonical: &'a str) -> Cow<'a, str> {
        if let Some(wire) = self.canonical_to_wire.get(canonical) {
            return Cow::Borrowed(wire.as_str());
        }
        if is_valid_wire_name(canonical) && !self.wire_to_canonical.contains_key(canonical) {
            return Cow::Borrowed(canonical);
        }
        Cow::Owned(self.allocate_wire_name(canonical))
    }

    /// Map a wire tool name back to its canonical name.
    #[must_use]
    pub fn to_canonical<'a>(&'a self, wire: &'a str) -> &'a str {
        self.wire_to_canonical.get(wire).map(String::as_str).unwrap_or(wire)
    }
}

/// Per-request transient transport retry policy (NOT persisted in conversation history).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportRetryPolicy {
    /// Maximum attempts for one HTTP request (including initial try).
    pub max_attempts: u32,
    /// Initial exponential backoff delay in milliseconds.
    pub base_backoff_ms: u64,
    /// Maximum exponential backoff cap in milliseconds.
    pub max_backoff_ms: u64,
    /// Maximum honored `Retry-After` header delay in milliseconds.
    pub max_retry_after_ms: u64,
    /// Total per-request wall-clock deadline in milliseconds.
    pub deadline_ms: u64,
}

impl Default for TransportRetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 4,
            base_backoff_ms: 250,
            max_backoff_ms: 8_000,
            max_retry_after_ms: 30_000,
            deadline_ms: 60_000,
        }
    }
}

impl TransportRetryPolicy {
    /// Compute the bounded delay before retry `attempt` (1-indexed), honoring capped `Retry-After`.
    pub fn next_delay_ms(
        self,
        attempt: u32,
        elapsed_ms: u64,
        retry_after_ms: Option<u64>,
    ) -> Result<u64, IrError> {
        if attempt == 0 || attempt >= self.max_attempts || elapsed_ms >= self.deadline_ms {
            return Err(IrError::TransportRetryExhausted);
        }
        let exp = self
            .base_backoff_ms
            .saturating_mul(1u64 << attempt.saturating_sub(1).min(20))
            .min(self.max_backoff_ms);
        let desired = match retry_after_ms {
            Some(ra) => ra.min(self.max_retry_after_ms).max(exp),
            None => exp,
        };
        let remaining_deadline = self.deadline_ms.saturating_sub(elapsed_ms);
        if desired >= remaining_deadline {
            return Err(IrError::TransportRetryExhausted);
        }
        Ok(desired)
    }
}

/// Persisted per-turn semantic validation retry budget (never refunded by resume or `/model`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationRetryBudget {
    /// Remaining semantic validation retries for the current turn.
    remaining: u32,
}

impl ValidationRetryBudget {
    /// Create a new validation retry budget.
    #[must_use]
    pub const fn new(remaining: u32) -> Self {
        Self { remaining }
    }

    /// Return the remaining semantic validation retry count.
    #[must_use]
    pub const fn remaining(&self) -> u32 {
        self.remaining
    }

    /// Consume one validation retry unit, failing closed when exhausted.
    pub fn consume_one(&mut self) -> Result<u32, IrError> {
        if self.remaining == 0 {
            return Err(IrError::ValidationBudgetExhausted);
        }
        self.remaining -= 1;
        Ok(self.remaining)
    }
}

/// Result of a quiescent mid-session `/model` switch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSwitchOutcome {
    /// Newly active target model.
    pub target: TargetModel,
    /// True iff switching provider or model resets provider prefix-cache expectations.
    pub cache_reset: bool,
}

/// Perform a mid-session model switch only at a quiescent turn boundary.
pub fn switch_model_quiescent(
    in_flight: bool,
    current: &TargetModel,
    next: TargetModel,
) -> Result<ModelSwitchOutcome, IrError> {
    if in_flight {
        return Err(IrError::ModelSwitchWhileInFlight);
    }
    let cache_reset = current != &next;
    Ok(ModelSwitchOutcome { target: next, cache_reset })
}

#[cfg(test)]
#[path = "llm_ir_tests.rs"]
mod tests;
