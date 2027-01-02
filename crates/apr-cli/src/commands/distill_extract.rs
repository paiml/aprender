//! Resumable teacher extraction (`apr distill extract`).
//!
//! Compiles teacher requests through the shared `ConversationIr` wire compilers
//! (`chat_completions`, `openai_responses`, `anthropic_messages`), enforces a
//! hardened no-redirect/no-proxy loopback guard, coordinates single-writer
//! access via an exclusive file lock, supports manifest-bound
//! `(ordinal, prompt_sha256)` resume, atomically publishes an ordinal-sorted
//! canonical JSONL corpus, and emits an SPDX 2.3 provenance receipt.

use crate::error::{CliError, Result};
use batuta::agent::driver::wire_compilers::{
    compile_anthropic_messages, compile_chat_completions, compile_openai_responses,
    parse_anthropic_messages_response, parse_chat_completions_response,
    parse_openai_responses_response,
};
use batuta::agent::llm_ir::{
    AssistantBlock, ContentPart, ConversationItem, TargetModel, ToolNameAliasTable, WireProtocol,
    WireStopReason,
};
use batuta_common::cli_roles::{FreeText, InputFile, OutputPath};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

const MANIFEST_SCHEMA_VERSION: u32 = 1;
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// CLI arguments for `apr distill extract`.
#[derive(clap::Args, Debug, Clone)]
pub struct DistillExtractArgs {
    /// Input prompts JSONL file (supports {"prompt"}, {"instruction"}, or {"messages"})
    #[arg(long, value_name = "FILE")]
    pub prompts: InputFile,

    /// Canonical ordinal-sorted output JSONL file
    #[arg(short, long, value_name = "FILE")]
    pub output: OutputPath,

    /// Teacher HTTP endpoint URL
    #[arg(long, value_name = "URL")]
    pub endpoint: FreeText,

    /// Teacher model identifier
    #[arg(long, value_name = "ID")]
    pub model: FreeText,

    /// Wire protocol: chat_completions, openai_responses, or anthropic_messages
    #[arg(long, value_name = "PROTO", default_value = "chat_completions")]
    pub protocol: FreeText,

    /// Optional system prompt prepended to each teacher request
    #[arg(long, value_name = "TEXT")]
    pub system: Option<FreeText>,

    /// Environment variable name holding the teacher API key (never logged or persisted)
    #[arg(long, value_name = "VAR")]
    pub api_key_env: Option<FreeText>,

    /// SPDX 2.3 license expression for the generated corpus provenance receipt
    #[arg(long, value_name = "ID", default_value = "Apache-2.0")]
    pub spdx_license: FreeText,

    /// Allow non-loopback HTTPS teacher endpoints (plaintext HTTP to remote hosts is refused)
    #[arg(long)]
    pub allow_remote: bool,

    /// Resume an interrupted extraction after verifying manifest and partial journal integrity
    #[arg(long)]
    pub resume: bool,

    /// Per-request HTTP timeout in seconds
    #[arg(long, value_name = "N", default_value_t = 120)]
    pub timeout_secs: u64,

    /// Maximum retries per prompt on transient transport errors
    #[arg(long, value_name = "N", default_value_t = 3)]
    pub max_retries: u32,

    /// Validate prompts, endpoint guard, and resume manifest without calling the teacher
    #[arg(long)]
    pub plan: bool,
}

/// One validated input prompt bound to its 0-based ordinal and SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptRecord {
    pub ordinal: usize,
    pub prompt: String,
    pub prompt_sha256: String,
}

/// Parsed prompt dataset with its whole-file SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptDataset {
    pub prompts: Vec<PromptRecord>,
    pub prompts_sha256: String,
}

/// Normalized teacher completion parsed via `ConversationIr` wire parsers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeacherCompletion {
    pub text: String,
    pub resolved_model_id: String,
    pub stop_reason: WireStopReason,
}

/// Manifest entry binding an input ordinal to its exact prompt SHA-256.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestPromptEntry {
    pub ordinal: usize,
    pub prompt_sha256: String,
}

/// Persisted extraction manifest (`<output>.manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtractManifest {
    pub schema_version: u32,
    pub prompt_count: usize,
    pub prompts_sha256: String,
    pub protocol: String,
    pub model_id: String,
    pub system_sha256: Option<String>,
    pub entries: Vec<ManifestPromptEntry>,
}

/// Append-only partial journal record (`<output>.partial.jsonl`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartialRecord {
    pub ordinal: usize,
    pub prompt_sha256: String,
    pub response_text: String,
    pub response_sha256: String,
    pub model: String,
    pub resolved_model_id: String,
    pub protocol: String,
}

/// One message in the canonical output JSONL record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalMessage {
    pub role: String,
    pub content: String,
}

/// Canonical ordinal-sorted output JSONL record (`<output>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalExtractRecord {
    pub ordinal: usize,
    pub prompt_sha256: String,
    pub messages: Vec<CanonicalMessage>,
    pub model: String,
    pub resolved_model_id: String,
    pub protocol: String,
    pub response_sha256: String,
}

/// Summary returned by an extraction or plan run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractSummary {
    pub plan_only: bool,
    pub output_path: String,
    pub manifest_path: String,
    pub spdx_path: String,
    pub protocol: String,
    pub model: String,
    pub total_prompts: usize,
    pub resumed_records: usize,
    pub extracted_records: usize,
    pub output_sha256: Option<String>,
}

/// Abstract HTTP JSON transport for teacher calls (production `ureq` or test double).
pub trait TeacherTransport {
    /// POST a compiled JSON request body to `endpoint` and return the decoded JSON response.
    fn post_json(
        &self,
        endpoint: &url::Url,
        protocol: WireProtocol,
        api_key: Option<&str>,
        body: &Value,
    ) -> Result<Value>;
}

/// Connect-time DNS resolver wrapper that enforces loopback / anti-SSRF IP policy
/// on every resolved socket address (defeating DNS rebinding and off-host `localhost`).
#[derive(Debug, Clone, Copy)]
struct GuardedResolver {
    allow_remote: bool,
}

impl ureq::unversioned::resolver::Resolver for GuardedResolver {
    fn resolve(
        &self,
        uri: &ureq::http::Uri,
        config: &ureq::config::Config,
        timeout: ureq::unversioned::transport::NextTimeout,
    ) -> std::result::Result<ureq::unversioned::resolver::ResolvedSocketAddrs, ureq::Error> {
        let host_is_loopback = uri.host().is_some_and(is_loopback_host_str);
        let addrs = ureq::unversioned::resolver::DefaultResolver::default()
            .resolve(uri, config, timeout)?;
        for addr in &addrs {
            if addr.port() == 0 {
                return Err(ureq::Error::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "refusing resolved socket address with port 0",
                )));
            }
            if let Err(msg) = validate_resolved_ip(addr.ip(), self.allow_remote, host_is_loopback) {
                return Err(ureq::Error::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    msg,
                )));
            }
        }
        Ok(addrs)
    }
}

/// Production HTTP transport built with zero redirects, zero proxy pickup, and connect-time IP guard.
#[derive(Debug, Clone)]
pub struct UreqTeacherTransport {
    agent: ureq::Agent,
}

impl UreqTeacherTransport {
    /// Construct a hardened loopback-only transport with `max_redirects(0)`, `proxy(None)`, and explicit timeout.
    pub fn new(timeout_secs: u64) -> Result<Self> {
        Self::new_with_policy(timeout_secs, false)
    }

    /// Construct a hardened transport enforcing connect-time IP policy for `allow_remote`.
    pub fn new_with_policy(timeout_secs: u64, allow_remote: bool) -> Result<Self> {
        if timeout_secs == 0 {
            return Err(CliError::ValidationFailed(
                "--timeout-secs must be at least 1".to_string(),
            ));
        }
        let config = ureq::Agent::config_builder()
            .max_redirects(0)
            .proxy(None)
            .timeout_global(Some(Duration::from_secs(timeout_secs)))
            .build();
        let agent = ureq::Agent::with_parts(
            config,
            ureq::unversioned::transport::DefaultConnector::default(),
            GuardedResolver { allow_remote },
        );
        Ok(Self { agent })
    }
}

fn is_transient_http_status(code: u16) -> bool {
    code == 408 || code == 429 || (500..=599).contains(&code)
}

fn map_http_status_error(code: u16) -> CliError {
    if (300..400).contains(&code) {
        return CliError::ValidationFailed(format!(
            "teacher endpoint returned HTTP redirect {code}; redirects are forbidden"
        ));
    }
    if is_transient_http_status(code) {
        return CliError::NetworkError(format!("teacher endpoint returned HTTP status {code}"));
    }
    CliError::ValidationFailed(format!(
        "teacher endpoint rejected request with non-retryable HTTP status {code}"
    ))
}

fn map_ureq_error(err: ureq::Error) -> CliError {
    match err {
        ureq::Error::StatusCode(code) => map_http_status_error(code),
        ureq::Error::RedirectFailed => CliError::ValidationFailed(
            "teacher endpoint attempted HTTP redirect; redirects are forbidden".to_string(),
        ),
        ureq::Error::Io(ref io_err) if io_err.kind() == std::io::ErrorKind::PermissionDenied => {
            CliError::ValidationFailed(format!(
                "teacher endpoint blocked by connect-time IP policy: {io_err}"
            ))
        }
        other => CliError::NetworkError(format!("teacher HTTP request failed: {other}")),
    }
}

impl TeacherTransport for UreqTeacherTransport {
    fn post_json(
        &self,
        endpoint: &url::Url,
        protocol: WireProtocol,
        api_key: Option<&str>,
        body: &Value,
    ) -> Result<Value> {
        let mut req = self.agent.post(endpoint.as_str());
        match protocol {
            WireProtocol::AnthropicMessages => {
                req = req.header("anthropic-version", "2023-06-01");
                if let Some(key) = api_key {
                    req = req.header("x-api-key", key);
                }
            }
            WireProtocol::ChatCompletions | WireProtocol::OpenAiResponses => {
                if let Some(key) = api_key {
                    req = req.header("authorization", &format!("Bearer {key}"));
                }
            }
        }

        let mut resp = req.send_json(body).map_err(map_ureq_error)?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(map_http_status_error(status));
        }

        resp.body_mut()
            .read_json::<Value>()
            .map_err(|e| CliError::InvalidInput(format!("teacher response is not valid JSON: {e}")))
    }
}

/// Exclusive single-writer lock held over `<output>.lock`.
#[derive(Debug)]
pub struct ExtractLock {
    _file: File,
    path: PathBuf,
}

impl ExtractLock {
    /// Acquire a non-blocking exclusive lock on `<output>.lock` using `O_NOFOLLOW` + `0o600`.
    pub fn acquire(output: &Path) -> Result<Self> {
        ensure_parent_dir(output)?;
        let lock_path = sidecar_path(output, ".lock");
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            opts.custom_flags(libc::O_NOFOLLOW).mode(0o600);
        }
        let file = opts.open(&lock_path).map_err(|e| {
            CliError::Io(std::io::Error::new(
                e.kind(),
                format!("failed to open lock file '{}': {e}", lock_path.display()),
            ))
        })?;
        match file.try_lock() {
            Ok(()) => Ok(Self {
                _file: file,
                path: lock_path,
            }),
            Err(TryLockError::WouldBlock) => Err(CliError::ValidationFailed(format!(
                "extraction lock '{}' is already held by another writer",
                lock_path.display()
            ))),
            Err(TryLockError::Error(e)) => Err(CliError::Io(e)),
        }
    }

    /// Path to the lock file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Compute lowercase hex SHA-256 of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Build a sidecar path by appending `suffix` (e.g. `.lock`, `.manifest.json`) to `output`.
#[must_use]
pub fn sidecar_path(output: &Path, suffix: &str) -> PathBuf {
    let mut os: OsString = output.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Validate an ASCII SPDX license expression (`[A-Za-z0-9.+- ()]+`, non-empty).
pub fn validate_spdx_license(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || !trimmed.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'+' | b'-' | b' ' | b'(' | b')')
        })
        || !trimmed.bytes().any(|b| b.is_ascii_alphanumeric())
    {
        return Err(CliError::ValidationFailed(format!(
            "invalid --spdx-license '{raw}': must be a non-empty ASCII SPDX expression matching [A-Za-z0-9.+- ()]+"
        )));
    }
    Ok(trimmed.to_string())
}

fn canonicalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(IpAddr::V6(v6), IpAddr::V4),
        IpAddr::V4(v4) => IpAddr::V4(v4),
    }
}

fn is_disallowed_ip(ip: IpAddr) -> bool {
    match canonicalize_ip(ip) {
        IpAddr::V4(v4) => {
            v4.is_unspecified()
                || v4.octets()[0] == 0
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_multicast()
                || v4.is_documentation()
                || v4 == std::net::Ipv4Addr::new(100, 100, 100, 200)
        }
        IpAddr::V6(v6) => {
            let segs = v6.segments();
            let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
            let is_aws_imds_v6 = v6 == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254);
            let is_nat64 = segs[..6] == [0x0064, 0xff9b, 0, 0, 0, 0];
            v6.is_unspecified() || v6.is_multicast() || is_link_local || is_aws_imds_v6 || is_nat64
        }
    }
}

fn is_canonical_loopback(ip: IpAddr) -> bool {
    match canonicalize_ip(ip) {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => v6.is_loopback(),
    }
}

fn is_loopback_host_str(host: &str) -> bool {
    let trimmed = host.trim_start_matches('[').trim_end_matches(']');
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed.parse::<IpAddr>().is_ok_and(is_canonical_loopback)
}

/// Validate a resolved IP address against the loopback / anti-SSRF connect-time policy.
pub(crate) fn validate_resolved_ip(
    ip: IpAddr,
    allow_remote: bool,
    host_is_loopback: bool,
) -> std::result::Result<(), String> {
    let canon = canonicalize_ip(ip);
    if is_disallowed_ip(canon) {
        return Err(format!(
            "resolved address {canon} is in a disallowed range (unspecified/link-local/metadata/multicast)"
        ));
    }
    let loopback = is_canonical_loopback(canon);
    if host_is_loopback && !loopback {
        return Err(format!(
            "loopback hostname resolved to non-loopback address {canon} (off-host localhost)"
        ));
    }
    if !allow_remote && !loopback {
        return Err(format!(
            "resolved non-loopback address {canon} refused without --allow-remote"
        ));
    }
    if allow_remote && !host_is_loopback && loopback {
        return Err(format!(
            "remote teacher hostname resolved to loopback address {canon} (possible DNS rebinding)"
        ));
    }
    Ok(())
}

fn is_loopback_host(host: &url::Host<&str>) -> bool {
    match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(ip) => ip.is_loopback(),
        url::Host::Ipv6(ip) => is_canonical_loopback(IpAddr::V6(*ip)),
    }
}

fn validate_endpoint_host(parsed: &url::Url, allow_remote: bool) -> Result<()> {
    let host = parsed.host().ok_or_else(|| {
        CliError::ValidationFailed("teacher endpoint URL has no host".to_string())
    })?;
    let literal_ip = match host {
        url::Host::Ipv4(ip) => Some(IpAddr::V4(ip)),
        url::Host::Ipv6(ip) => Some(IpAddr::V6(ip)),
        url::Host::Domain(_) => None,
    };
    if literal_ip.is_some_and(is_disallowed_ip) {
        return Err(CliError::ValidationFailed(
            "teacher endpoint IP is in a disallowed range (unspecified/link-local/metadata/multicast)"
                .to_string(),
        ));
    }
    let loopback = is_loopback_host(&host);
    if !allow_remote && !loopback {
        return Err(CliError::ValidationFailed(format!(
            "non-loopback teacher endpoint host '{}' refused without --allow-remote",
            parsed.host_str().unwrap_or("<unknown>")
        )));
    }
    if allow_remote && !loopback && parsed.scheme() != "https" {
        return Err(CliError::ValidationFailed(format!(
            "remote teacher endpoint host '{}' must use https:// (plaintext http:// is forbidden)",
            parsed.host_str().unwrap_or("<unknown>")
        )));
    }
    Ok(())
}

/// Validate a teacher HTTP endpoint against the hardened loopback/HTTPS guard.
pub fn validate_teacher_endpoint(raw_url: &str, allow_remote: bool) -> Result<url::Url> {
    if raw_url.is_empty() || raw_url.chars().any(char::is_control) {
        return Err(CliError::ValidationFailed(
            "teacher endpoint URL must be non-empty and free of control characters".to_string(),
        ));
    }
    let parsed = url::Url::parse(raw_url)
        .map_err(|e| CliError::ValidationFailed(format!("invalid teacher endpoint URL: {e}")))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(CliError::ValidationFailed(
            "teacher endpoint URL must not contain embedded credentials".to_string(),
        ));
    }
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(CliError::ValidationFailed(format!(
            "unsupported teacher endpoint scheme '{}': only http and https are allowed",
            parsed.scheme()
        )));
    }
    if parsed.port() == Some(0) {
        return Err(CliError::ValidationFailed(
            "teacher endpoint URL must not use port 0".to_string(),
        ));
    }
    validate_endpoint_host(&parsed, allow_remote)?;
    Ok(parsed)
}

fn extract_user_message_text(msg: &Value) -> Option<String> {
    if msg.get("role").and_then(Value::as_str) != Some("user") {
        return None;
    }
    match msg.get("content") {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
        Some(Value::Array(parts)) => {
            let combined: String = parts
                .iter()
                .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect();
            (!combined.trim().is_empty()).then_some(combined)
        }
        _ => None,
    }
}

fn extract_prompt_from_messages(messages: &[Value], line_no: usize) -> Result<String> {
    let user_chunks: Vec<String> = messages
        .iter()
        .filter_map(extract_user_message_text)
        .collect();
    if user_chunks.is_empty() {
        return Err(CliError::InvalidInput(format!(
            "prompts line {line_no}: 'messages' array contains no non-empty user content"
        )));
    }
    Ok(user_chunks.join("\n\n"))
}

fn extract_prompt_from_value(val: &Value, line_no: usize) -> Result<String> {
    let Some(obj) = val.as_object() else {
        return Err(CliError::InvalidInput(format!(
            "prompts line {line_no}: expected JSON object"
        )));
    };
    if let Some(prompt) = obj.get("prompt").and_then(Value::as_str) {
        if prompt.trim().is_empty() {
            return Err(CliError::InvalidInput(format!(
                "prompts line {line_no}: 'prompt' must not be empty"
            )));
        }
        return Ok(prompt.to_string());
    }
    if let Some(instruction) = obj.get("instruction").and_then(Value::as_str) {
        if instruction.trim().is_empty() {
            return Err(CliError::InvalidInput(format!(
                "prompts line {line_no}: 'instruction' must not be empty"
            )));
        }
        return Ok(instruction.to_string());
    }
    if let Some(messages) = obj.get("messages").and_then(Value::as_array) {
        return extract_prompt_from_messages(messages, line_no);
    }
    Err(CliError::InvalidInput(format!(
        "prompts line {line_no}: expected 'prompt', 'instruction', or 'messages' field"
    )))
}

/// Load and validate a JSONL prompt file, computing per-ordinal and whole-file SHA-256 digests.
pub fn load_prompts(path: &Path) -> Result<PromptDataset> {
    if !path.exists() {
        return Err(CliError::FileNotFound(path.to_path_buf()));
    }
    let bytes = std::fs::read(path)?;
    let prompts_sha256 = sha256_hex(&bytes);
    let text = String::from_utf8(bytes).map_err(|e| {
        CliError::InvalidInput(format!(
            "prompts file '{}' is not valid UTF-8: {e}",
            path.display()
        ))
    })?;

    let mut prompts = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed).map_err(|e| {
            CliError::InvalidInput(format!("prompts line {line_no}: malformed JSON: {e}"))
        })?;
        let prompt = extract_prompt_from_value(&val, line_no)?;
        let prompt_sha256 = sha256_hex(prompt.as_bytes());
        prompts.push(PromptRecord {
            ordinal: prompts.len(),
            prompt,
            prompt_sha256,
        });
    }

    if prompts.is_empty() {
        return Err(CliError::InvalidInput(format!(
            "prompts file '{}' contains zero prompts",
            path.display()
        )));
    }

    Ok(PromptDataset {
        prompts,
        prompts_sha256,
    })
}

/// Compile a single teacher prompt through the shared `ConversationIr` wire compiler.
pub fn compile_teacher_request(
    protocol: WireProtocol,
    target: &TargetModel,
    system: Option<&str>,
    prompt: &str,
) -> Result<Value> {
    let mut items = Vec::with_capacity(2);
    if let Some(sys) = system {
        if !sys.is_empty() {
            items.push(ConversationItem::System(sys.to_string()));
        }
    }
    items.push(ConversationItem::User {
        parts: vec![ContentPart::Text(prompt.to_string())],
    });
    let aliases = ToolNameAliasTable::default();
    let compiled = match protocol {
        WireProtocol::ChatCompletions => compile_chat_completions(&items, target, &[], &aliases),
        WireProtocol::OpenAiResponses => compile_openai_responses(&items, target, &[], &aliases),
        WireProtocol::AnthropicMessages => {
            compile_anthropic_messages(&items, target, &[], &aliases)
        }
    };
    compiled.map_err(|e| CliError::ValidationFailed(format!("wire compile failed: {e}")))
}

/// Parse a teacher wire response through the shared `ConversationIr` response parser.
///
/// Fails closed on non-completion stop reasons (`Refusal`, `ContentFilter`,
/// `MaxTokens`, `ToolUse`) or empty assistant text.
pub fn parse_teacher_response(protocol: WireProtocol, raw: &Value) -> Result<TeacherCompletion> {
    let aliases = ToolNameAliasTable::default();
    let parsed = match protocol {
        WireProtocol::ChatCompletions => parse_chat_completions_response(raw, &aliases),
        WireProtocol::OpenAiResponses => parse_openai_responses_response(raw, &aliases),
        WireProtocol::AnthropicMessages => parse_anthropic_messages_response(raw, &aliases),
    }
    .map_err(|e| CliError::InvalidInput(format!("wire response parse failed: {e}")))?;

    match parsed.stop_reason {
        WireStopReason::EndTurn | WireStopReason::StopSequence => {}
        WireStopReason::Refusal
        | WireStopReason::ContentFilter
        | WireStopReason::MaxTokens
        | WireStopReason::ToolUse => {
            return Err(CliError::ValidationFailed(format!(
                "teacher response rejected due to non-completion stop reason: {:?}",
                parsed.stop_reason
            )));
        }
    }

    let mut text = String::new();
    for block in &parsed.turn.blocks {
        match block {
            AssistantBlock::Text(chunk) => text.push_str(chunk),
            AssistantBlock::ToolCall(_) => {
                return Err(CliError::ValidationFailed(
                    "teacher response rejected: unexpected tool_call block in distillation completion"
                        .to_string(),
                ));
            }
            AssistantBlock::Reasoning { .. } => {}
        }
    }
    if text.trim().is_empty() {
        return Err(CliError::ValidationFailed(
            "teacher response contained empty assistant text".to_string(),
        ));
    }

    Ok(TeacherCompletion {
        text,
        resolved_model_id: parsed.turn.resolved_model_id,
        stop_reason: parsed.stop_reason,
    })
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

fn refuse_symlink(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(CliError::ValidationFailed(format!(
            "refusing symlink path '{}'",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(CliError::Io(e)),
    }
}

fn refuse_symlink_or_dir(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(CliError::ValidationFailed(format!(
            "refusing symlink path '{}'",
            path.display()
        ))),
        Ok(meta) if meta.file_type().is_dir() => Err(CliError::ValidationFailed(format!(
            "refusing directory target path '{}'",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(CliError::Io(e)),
    }
}

fn path_exists_nofollow(path: &Path) -> Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(CliError::ValidationFailed(format!(
            "refusing symlink path '{}'",
            path.display()
        ))),
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(CliError::Io(e)),
    }
}

fn open_read_nofollow(path: &Path) -> Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    opts.open(path).map_err(|e| {
        CliError::Io(std::io::Error::new(
            e.kind(),
            format!("failed to read '{}': {e}", path.display()),
        ))
    })
}

fn write_atomic_nofollow(target: &Path, bytes: &[u8]) -> Result<()> {
    ensure_parent_dir(target)?;
    refuse_symlink(target)?;
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = sidecar_path(target, &format!(".tmp.{}.{seq}", std::process::id()));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        opts.custom_flags(libc::O_NOFOLLOW).mode(0o600);
    }
    let mut file = opts.open(&tmp_path).map_err(|e| {
        CliError::Io(std::io::Error::new(
            e.kind(),
            format!("failed to create temp file '{}': {e}", tmp_path.display()),
        ))
    })?;
    if let Err(e) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(CliError::Io(e));
    }
    drop(file);
    if let Err(e) = std::fs::rename(&tmp_path, target) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(CliError::Io(e));
    }
    Ok(())
}

fn append_partial_record(partial_path: &Path, record: &PartialRecord) -> Result<()> {
    let mut line = serde_json::to_vec(record)
        .map_err(|e| CliError::ValidationFailed(format!("serialize partial record: {e}")))?;
    line.push(b'\n');
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        opts.custom_flags(libc::O_NOFOLLOW).mode(0o600);
    }
    let mut file = opts.open(partial_path).map_err(|e| {
        CliError::Io(std::io::Error::new(
            e.kind(),
            format!(
                "failed to append partial journal '{}': {e}",
                partial_path.display()
            ),
        ))
    })?;
    file.write_all(&line)?;
    file.sync_data()?;
    Ok(())
}

fn build_expected_manifest(
    dataset: &PromptDataset,
    protocol: WireProtocol,
    target: &TargetModel,
    system: Option<&str>,
) -> ExtractManifest {
    let entries = dataset
        .prompts
        .iter()
        .map(|p| ManifestPromptEntry {
            ordinal: p.ordinal,
            prompt_sha256: p.prompt_sha256.clone(),
        })
        .collect();
    ExtractManifest {
        schema_version: MANIFEST_SCHEMA_VERSION,
        prompt_count: dataset.prompts.len(),
        prompts_sha256: dataset.prompts_sha256.clone(),
        protocol: protocol.as_str().to_string(),
        model_id: target.model_id.clone(),
        system_sha256: system
            .filter(|s| !s.is_empty())
            .map(|s| sha256_hex(s.as_bytes())),
        entries,
    }
}

fn verify_partial_record(
    line_no: usize,
    rec: &PartialRecord,
    expected: &ExtractManifest,
) -> Result<()> {
    let Some(entry) = expected.entries.get(rec.ordinal) else {
        return Err(CliError::ValidationFailed(format!(
            "partial journal line {line_no}: ordinal {} out of bounds (prompt_count={})",
            rec.ordinal, expected.prompt_count
        )));
    };
    if rec.prompt_sha256 != entry.prompt_sha256 {
        return Err(CliError::ValidationFailed(format!(
            "partial journal line {line_no}: prompt_sha256 mismatch at ordinal {}",
            rec.ordinal
        )));
    }
    if rec.response_text.trim().is_empty() {
        return Err(CliError::ValidationFailed(format!(
            "partial journal line {line_no}: empty response_text at ordinal {}",
            rec.ordinal
        )));
    }
    if rec.response_sha256 != sha256_hex(rec.response_text.as_bytes()) {
        return Err(CliError::ValidationFailed(format!(
            "partial journal line {line_no}: response_sha256 integrity mismatch at ordinal {}",
            rec.ordinal
        )));
    }
    if rec.protocol != expected.protocol || rec.model != expected.model_id {
        return Err(CliError::ValidationFailed(format!(
            "partial journal line {line_no}: model/protocol mismatch at ordinal {}",
            rec.ordinal
        )));
    }
    Ok(())
}

fn insert_verified_partial(
    completed: &mut BTreeMap<usize, PartialRecord>,
    line_no: usize,
    rec: PartialRecord,
) -> Result<()> {
    if let Some(existing) = completed.get(&rec.ordinal) {
        if existing.response_sha256 != rec.response_sha256
            || existing.response_text != rec.response_text
            || existing.resolved_model_id != rec.resolved_model_id
        {
            return Err(CliError::ValidationFailed(format!(
                "partial journal line {line_no}: conflicting duplicate ordinal {}",
                rec.ordinal
            )));
        }
        return Ok(());
    }
    completed.insert(rec.ordinal, rec);
    Ok(())
}

fn load_partial_journal(
    partial_path: &Path,
    expected: &ExtractManifest,
) -> Result<BTreeMap<usize, PartialRecord>> {
    let mut completed = BTreeMap::new();
    if !path_exists_nofollow(partial_path)? {
        return Ok(completed);
    }
    let reader = BufReader::new(open_read_nofollow(partial_path)?);
    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: PartialRecord = serde_json::from_str(trimmed).map_err(|e| {
            CliError::InvalidInput(format!(
                "partial journal '{}' line {line_no}: malformed JSON: {e}",
                partial_path.display()
            ))
        })?;
        verify_partial_record(line_no, &rec, expected)?;
        insert_verified_partial(&mut completed, line_no, rec)?;
    }
    Ok(completed)
}

fn load_and_verify_resume(
    manifest_path: &Path,
    partial_path: &Path,
    expected: &ExtractManifest,
) -> Result<(BTreeMap<usize, PartialRecord>, String)> {
    if !path_exists_nofollow(manifest_path)? {
        return Err(CliError::ValidationFailed(format!(
            "cannot --resume: manifest '{}' does not exist",
            manifest_path.display()
        )));
    }
    let mut manifest_bytes = Vec::new();
    open_read_nofollow(manifest_path)?.read_to_end(&mut manifest_bytes)?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    let stored: ExtractManifest = serde_json::from_slice(&manifest_bytes).map_err(|e| {
        CliError::InvalidInput(format!(
            "corrupt manifest '{}': {e}",
            manifest_path.display()
        ))
    })?;
    if stored != *expected {
        return Err(CliError::ValidationFailed(
            "resume manifest mismatch: prompts, protocol, model, or system prompt changed since initial run"
                .to_string(),
        ));
    }
    let completed = load_partial_journal(partial_path, expected)?;
    Ok((completed, manifest_sha256))
}

fn call_teacher_with_retries(
    transport: &dyn TeacherTransport,
    endpoint: &url::Url,
    protocol: WireProtocol,
    api_key: Option<&str>,
    body: &Value,
    max_retries: u32,
) -> Result<TeacherCompletion> {
    let mut attempt: u32 = 0;
    loop {
        match transport.post_json(endpoint, protocol, api_key, body) {
            Ok(raw_json) => return parse_teacher_response(protocol, &raw_json),
            Err(CliError::NetworkError(msg)) if attempt < max_retries => {
                attempt += 1;
                let backoff_ms = 50u64.saturating_mul(1u64 << attempt.saturating_sub(1).min(5));
                std::thread::sleep(Duration::from_millis(backoff_ms.min(2_000)));
                let _ = msg;
            }
            Err(e) => return Err(e),
        }
    }
}

fn build_canonical_output(
    dataset: &PromptDataset,
    completed: &BTreeMap<usize, PartialRecord>,
    system: Option<&str>,
) -> Result<(Vec<u8>, Vec<String>)> {
    if completed.len() != dataset.prompts.len() {
        return Err(CliError::ValidationFailed(format!(
            "cannot publish incomplete corpus: have {} of {} records",
            completed.len(),
            dataset.prompts.len()
        )));
    }
    let mut buf = Vec::new();
    let mut resolved_models = BTreeSet::new();
    let sys_opt = system.filter(|s| !s.is_empty());

    for (expected_ord, (ord, rec)) in completed.iter().enumerate() {
        if *ord != expected_ord {
            return Err(CliError::ValidationFailed(format!(
                "non-contiguous ordinal sequence: expected {expected_ord}, found {ord}"
            )));
        }
        let prompt_rec = &dataset.prompts[expected_ord];
        if rec.prompt_sha256 != prompt_rec.prompt_sha256 {
            return Err(CliError::ValidationFailed(format!(
                "prompt_sha256 mismatch while publishing ordinal {expected_ord}"
            )));
        }
        let mut messages = Vec::with_capacity(3);
        if let Some(sys) = sys_opt {
            messages.push(CanonicalMessage {
                role: "system".to_string(),
                content: sys.to_string(),
            });
        }
        messages.push(CanonicalMessage {
            role: "user".to_string(),
            content: prompt_rec.prompt.clone(),
        });
        messages.push(CanonicalMessage {
            role: "assistant".to_string(),
            content: rec.response_text.clone(),
        });
        resolved_models.insert(rec.resolved_model_id.clone());

        let out_rec = CanonicalExtractRecord {
            ordinal: rec.ordinal,
            prompt_sha256: rec.prompt_sha256.clone(),
            messages,
            model: rec.model.clone(),
            resolved_model_id: rec.resolved_model_id.clone(),
            protocol: rec.protocol.clone(),
            response_sha256: rec.response_sha256.clone(),
        };
        serde_json::to_writer(&mut buf, &out_rec)
            .map_err(|e| CliError::ValidationFailed(format!("serialize output record: {e}")))?;
        buf.push(b'\n');
    }

    Ok((buf, resolved_models.into_iter().collect()))
}

#[allow(clippy::too_many_arguments)]
fn build_spdx_receipt(
    output_path: &Path,
    prompts_path: &Path,
    spdx_license: &str,
    protocol: WireProtocol,
    model_id: &str,
    resolved_models: &[String],
    record_count: usize,
    output_sha256: &str,
    prompts_sha256: &str,
    manifest_sha256: &str,
) -> Value {
    let output_name = output_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("distill-corpus.jsonl");
    let prompts_name = prompts_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("prompts.jsonl");
    let created = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let resolved_joined = resolved_models.join(",");

    json!({
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": output_name,
        "documentNamespace": format!("https://aprender.dev/spdx/distill-extract/{output_sha256}"),
        "creationInfo": {
            "created": created,
            "creators": ["Tool: apr-distill-extract"]
        },
        "packages": [
            {
                "SPDXID": "SPDXRef-Package-Corpus",
                "name": output_name,
                "downloadLocation": "NOASSERTION",
                "filesAnalyzed": false,
                "licenseConcluded": spdx_license,
                "licenseDeclared": spdx_license,
                "copyrightText": "NOASSERTION",
                "checksums": [
                    {
                        "algorithm": "SHA256",
                        "checksumValue": output_sha256
                    }
                ],
                "comment": format!(
                    "protocol={}; requested_model={}; resolved_models={}; record_count={}; prompts_sha256={}; manifest_sha256={}",
                    protocol.as_str(),
                    model_id,
                    resolved_joined,
                    record_count,
                    prompts_sha256,
                    manifest_sha256
                )
            },
            {
                "SPDXID": "SPDXRef-Package-Prompts",
                "name": prompts_name,
                "downloadLocation": "NOASSERTION",
                "filesAnalyzed": false,
                "licenseConcluded": "NOASSERTION",
                "licenseDeclared": "NOASSERTION",
                "copyrightText": "NOASSERTION",
                "checksums": [
                    {
                        "algorithm": "SHA256",
                        "checksumValue": prompts_sha256
                    }
                ]
            }
        ],
        "relationships": [
            {
                "spdxElementId": "SPDXRef-DOCUMENT",
                "relationshipType": "DESCRIBES",
                "relatedSpdxElement": "SPDXRef-Package-Corpus"
            },
            {
                "spdxElementId": "SPDXRef-Package-Corpus",
                "relationshipType": "GENERATED_FROM",
                "relatedSpdxElement": "SPDXRef-Package-Prompts"
            }
        ]
    })
}

fn resolve_api_key(api_key_env: Option<&str>) -> Result<Option<String>> {
    let Some(var_name) = api_key_env else {
        return Ok(None);
    };
    let trimmed = var_name.trim();
    if trimmed.is_empty()
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(CliError::ValidationFailed(
            "invalid --api-key-env variable name: must match [A-Za-z0-9_]+".to_string(),
        ));
    }
    let val = std::env::var(trimmed).map_err(|_| {
        CliError::ValidationFailed(format!(
            "environment variable '{trimmed}' named by --api-key-env is not set"
        ))
    })?;
    if val.trim().is_empty() || !val.is_ascii() || val.chars().any(char::is_control) {
        return Err(CliError::ValidationFailed(format!(
            "environment variable '{trimmed}' named by --api-key-env is empty, non-ASCII, or contains control characters"
        )));
    }
    Ok(Some(val))
}

fn ensure_no_stale_sidecars(manifest_path: &Path, partial_path: &Path) -> Result<()> {
    if path_exists_nofollow(manifest_path)? || path_exists_nofollow(partial_path)? {
        return Err(CliError::ValidationFailed(
            "existing manifest or partial journal found; pass --resume to continue or remove stale sidecar files"
                .to_string(),
        ));
    }
    Ok(())
}

fn validate_output_and_sidecars(
    output_path: &Path,
    manifest_path: &Path,
    partial_path: &Path,
    spdx_path: &Path,
) -> Result<()> {
    refuse_symlink_or_dir(output_path)?;
    refuse_symlink_or_dir(manifest_path)?;
    refuse_symlink_or_dir(partial_path)?;
    refuse_symlink_or_dir(spdx_path)?;
    Ok(())
}

fn evaluate_plan_mode(
    resume: bool,
    output_path: &Path,
    manifest_path: &Path,
    partial_path: &Path,
    spdx_path: &Path,
    expected_manifest: &ExtractManifest,
) -> Result<ExtractSummary> {
    validate_output_and_sidecars(output_path, manifest_path, partial_path, spdx_path)?;
    let resumed_records = if resume {
        let (completed, _) =
            load_and_verify_resume(manifest_path, partial_path, expected_manifest)?;
        completed.len()
    } else {
        ensure_no_stale_sidecars(manifest_path, partial_path)?;
        0
    };
    Ok(ExtractSummary {
        plan_only: true,
        output_path: output_path.display().to_string(),
        manifest_path: manifest_path.display().to_string(),
        spdx_path: spdx_path.display().to_string(),
        protocol: expected_manifest.protocol.clone(),
        model: expected_manifest.model_id.clone(),
        total_prompts: expected_manifest.prompt_count,
        resumed_records,
        extracted_records: 0,
        output_sha256: None,
    })
}

fn init_or_resume_state(
    resume: bool,
    manifest_path: &Path,
    partial_path: &Path,
    expected_manifest: &ExtractManifest,
) -> Result<(BTreeMap<usize, PartialRecord>, String)> {
    if resume {
        return load_and_verify_resume(manifest_path, partial_path, expected_manifest);
    }
    ensure_no_stale_sidecars(manifest_path, partial_path)?;
    let manifest_bytes = serde_json::to_vec_pretty(expected_manifest)
        .map_err(|e| CliError::ValidationFailed(format!("serialize manifest: {e}")))?;
    let hash = sha256_hex(&manifest_bytes);
    write_atomic_nofollow(manifest_path, &manifest_bytes)?;
    Ok((BTreeMap::new(), hash))
}

#[allow(clippy::too_many_arguments)]
fn extract_remaining_prompts(
    dataset: &PromptDataset,
    completed: &mut BTreeMap<usize, PartialRecord>,
    partial_path: &Path,
    transport: &dyn TeacherTransport,
    endpoint: &url::Url,
    protocol: WireProtocol,
    target: &TargetModel,
    system: Option<&str>,
    api_key: Option<&str>,
    max_retries: u32,
) -> Result<usize> {
    let mut extracted = 0usize;
    for prompt_rec in &dataset.prompts {
        if completed.contains_key(&prompt_rec.ordinal) {
            continue;
        }
        let request_body = compile_teacher_request(protocol, target, system, &prompt_rec.prompt)?;
        let completion = call_teacher_with_retries(
            transport,
            endpoint,
            protocol,
            api_key,
            &request_body,
            max_retries,
        )?;
        let response_sha256 = sha256_hex(completion.text.as_bytes());
        let partial_rec = PartialRecord {
            ordinal: prompt_rec.ordinal,
            prompt_sha256: prompt_rec.prompt_sha256.clone(),
            response_text: completion.text,
            response_sha256,
            model: target.model_id.clone(),
            resolved_model_id: completion.resolved_model_id,
            protocol: protocol.as_str().to_string(),
        };
        append_partial_record(partial_path, &partial_rec)?;
        completed.insert(prompt_rec.ordinal, partial_rec);
        extracted += 1;
    }
    Ok(extracted)
}

/// Core resumable extraction engine parameterized by [`TeacherTransport`].
pub fn extract_with_transport(
    args: &DistillExtractArgs,
    transport: &dyn TeacherTransport,
) -> Result<ExtractSummary> {
    if args.timeout_secs == 0 {
        return Err(CliError::ValidationFailed(
            "--timeout-secs must be at least 1".to_string(),
        ));
    }
    let spdx_license = validate_spdx_license(args.spdx_license.as_str())?;
    let protocol = WireProtocol::parse_prefix(args.protocol.as_str())
        .map_err(|e| CliError::ValidationFailed(e.to_string()))?;
    let target = TargetModel::new(protocol, args.model.as_str())
        .map_err(|e| CliError::ValidationFailed(e.to_string()))?;
    let endpoint = validate_teacher_endpoint(args.endpoint.as_str(), args.allow_remote)?;
    let api_key = if args.plan {
        None
    } else {
        resolve_api_key(args.api_key_env.as_deref())?
    };

    let dataset = load_prompts(args.prompts.as_path())?;
    let output_path = args.output.as_path();
    let manifest_path = sidecar_path(output_path, ".manifest.json");
    let partial_path = sidecar_path(output_path, ".partial.jsonl");
    let spdx_path = sidecar_path(output_path, ".spdx.json");
    let expected_manifest =
        build_expected_manifest(&dataset, protocol, &target, args.system.as_deref());

    if args.plan {
        return evaluate_plan_mode(
            args.resume,
            output_path,
            &manifest_path,
            &partial_path,
            &spdx_path,
            &expected_manifest,
        );
    }

    validate_output_and_sidecars(output_path, &manifest_path, &partial_path, &spdx_path)?;
    let _lock = ExtractLock::acquire(output_path)?;
    let (mut completed, manifest_sha256) = init_or_resume_state(
        args.resume,
        &manifest_path,
        &partial_path,
        &expected_manifest,
    )?;
    let resumed_records = completed.len();
    let extracted_records = extract_remaining_prompts(
        &dataset,
        &mut completed,
        &partial_path,
        transport,
        &endpoint,
        protocol,
        &target,
        args.system.as_deref(),
        api_key.as_deref(),
        args.max_retries,
    )?;

    let (output_bytes, resolved_models) =
        build_canonical_output(&dataset, &completed, args.system.as_deref())?;
    let output_sha256 = sha256_hex(&output_bytes);
    write_atomic_nofollow(output_path, &output_bytes)?;

    let receipt = build_spdx_receipt(
        output_path,
        args.prompts.as_path(),
        &spdx_license,
        protocol,
        &target.model_id,
        &resolved_models,
        dataset.prompts.len(),
        &output_sha256,
        &dataset.prompts_sha256,
        &manifest_sha256,
    );
    let receipt_bytes = serde_json::to_vec_pretty(&receipt)
        .map_err(|e| CliError::ValidationFailed(format!("serialize SPDX receipt: {e}")))?;
    write_atomic_nofollow(&spdx_path, &receipt_bytes)?;

    Ok(ExtractSummary {
        plan_only: false,
        output_path: output_path.display().to_string(),
        manifest_path: manifest_path.display().to_string(),
        spdx_path: spdx_path.display().to_string(),
        protocol: protocol.as_str().to_string(),
        model: target.model_id,
        total_prompts: dataset.prompts.len(),
        resumed_records,
        extracted_records,
        output_sha256: Some(output_sha256),
    })
}

/// CLI entry point for `apr distill extract`.
pub fn run(args: &DistillExtractArgs, json_output: bool) -> Result<()> {
    let transport = UreqTeacherTransport::new_with_policy(args.timeout_secs, args.allow_remote)?;
    let summary = extract_with_transport(args, &transport)?;
    if json_output {
        let rendered = serde_json::to_string_pretty(&summary)
            .map_err(|e| CliError::ValidationFailed(format!("serialize extract summary: {e}")))?;
        println!("{rendered}");
    } else if summary.plan_only {
        println!(
            "Distill extract plan valid: prompts={} resumed={} remaining={} protocol={} model={} output={}",
            summary.total_prompts,
            summary.resumed_records,
            summary.total_prompts.saturating_sub(summary.resumed_records),
            summary.protocol,
            summary.model,
            summary.output_path
        );
    } else {
        println!(
            "Distill extract complete: total={} resumed={} extracted={} output={} spdx={}",
            summary.total_prompts,
            summary.resumed_records,
            summary.extracted_records,
            summary.output_path,
            summary.spdx_path
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "distill_extract_tests.rs"]
mod tests;
