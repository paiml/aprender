//! Hardened Docker container [`Transport`] implementation.
//!
//! Executes workspace file I/O and commands inside an isolated, non-root,
//! read-only Docker container via fixed-argv `docker` CLI invocations (zero
//! shell interpolation) and pure-Rust POSIX ustar tar streaming for `docker cp`.
//!
//! Security properties:
//! - Container hardening: `--init`, `--read-only`, bounded `--tmpfs /tmp:rw,noexec,nosuid,nodev`,
//!   `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--pids-limit`, `--memory`,
//!   `--memory-swap` (disables swap amplification), explicit non-root `--user <uid>:<gid>`,
//!   and `--network=none` by default.
//! - Zero shell interpolation: all `docker` subcommands use fixed argument vectors,
//!   `env_clear()` + explicit safe `PATH`, and `kill_on_drop(true)`.
//! - Hardened ustar tar I/O: verifies header checksums, enforces [`WorkspacePath`]
//!   invariants, rejects symlinks (`'2'`), hardlinks (`'1'`), devices/FIFOs
//!   (`'3'`, `'4'`, `'6'`), directories (`'5'`), multi-entry smuggling, and
//!   oversized entries (`> MAX_READ_BYTES`).
//! - Leak reaping: labels every container with `aprender.agent.owner=aprender-orchestrate`
//!   and `aprender.agent.session=<id>` so [`reap_orphaned_containers`] can clean up
//!   containers left behind by crashed processes.

use crate::agent::transport::{
    ExecRequest, ExecResult, FileStat, Transport, TransportError, WorkspacePath,
    DEFAULT_EXEC_TIMEOUT, DEFAULT_MAX_FILE_BYTES, DEFAULT_MAX_STDERR_BYTES,
    HARD_MAX_EXEC_OUTPUT_BYTES, MAX_EXEC_TIMEOUT,
};
use async_trait::async_trait;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

/// Mount point inside the container where the host workspace is bound.
pub const CONTAINER_WORKSPACE_ROOT: &str = "/workspace";

/// Hard upper bound on file bytes read or written through [`DockerTransport`] (4 MiB).
pub const MAX_READ_BYTES: usize = DEFAULT_MAX_FILE_BYTES;

/// Ownership label key attached to every container started by [`DockerTransport`].
pub const LABEL_OWNER_KEY: &str = "aprender.agent.owner";

/// Ownership label value attached to every container started by [`DockerTransport`].
pub const LABEL_OWNER_VALUE: &str = "aprender-orchestrate";

/// Session label key attached to every container started by [`DockerTransport`].
pub const LABEL_SESSION_KEY: &str = "aprender.agent.session";

/// Default non-root container UID.
pub const DEFAULT_CONTAINER_UID: u32 = 1000;

/// Default non-root container GID.
pub const DEFAULT_CONTAINER_GID: u32 = 1000;

/// Default bounded `/tmp` tmpfs size in MiB.
pub const DEFAULT_TMPFS_SIZE_MB: u32 = 64;

/// Maximum allowed `/tmp` tmpfs size in MiB.
pub const MAX_TMPFS_SIZE_MB: u32 = 1024;

/// Default container PID limit.
pub const DEFAULT_PIDS_LIMIT: u32 = 256;

/// Maximum allowed container PID limit.
pub const MAX_PIDS_LIMIT: u32 = 4096;

/// Default container memory limit in MiB.
pub const DEFAULT_MEMORY_MB: u32 = 1024;

/// Minimum allowed container memory limit in MiB.
pub const MIN_MEMORY_MB: u32 = 64;

/// Maximum allowed container memory limit in MiB.
pub const MAX_MEMORY_MB: u32 = 65536;

/// Safe fixed `PATH` supplied to the `docker` CLI subprocess after `env_clear()`.
pub const SAFE_DOCKER_PATH: &str = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";

const TAR_BLOCK_SIZE: usize = 512;
const TAR_NAME_MAX: usize = 100;
const TAR_PREFIX_MAX: usize = 155;
const PIPE_CHUNK_BYTES: usize = 8 * 1024;
const POST_KILL_DRAIN_MS: u64 = 200;
const MAX_IMAGE_REF_LEN: usize = 512;
const MAX_IDENTIFIER_LEN: usize = 128;
const MAX_ALLOWED_PORTS: usize = 64;

/// Validated non-root numeric `uid:gid` pair for `--user`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DockerUser {
    /// Numeric container user ID (must be non-zero).
    pub uid: u32,
    /// Numeric container group ID (must be non-zero).
    pub gid: u32,
}

impl Default for DockerUser {
    fn default() -> Self {
        Self { uid: DEFAULT_CONTAINER_UID, gid: DEFAULT_CONTAINER_GID }
    }
}

impl DockerUser {
    /// Construct a validated non-root [`DockerUser`].
    pub fn new(uid: u32, gid: u32) -> Result<Self, TransportError> {
        if uid == 0 || gid == 0 {
            return Err(TransportError::PolicyDenied(format!(
                "root uid/gid rejected ({uid}:{gid}); non-root user is required"
            )));
        }
        Ok(Self { uid, gid })
    }

    /// Parse a numeric `"uid:gid"` specification, rejecting root (`0`).
    pub fn parse(raw: &str) -> Result<Self, TransportError> {
        let Some((uid_s, gid_s)) = raw.split_once(':') else {
            return Err(TransportError::InvalidRequest(format!(
                "invalid --user specification '{raw}': expected numeric 'uid:gid'"
            )));
        };
        if uid_s.is_empty()
            || gid_s.is_empty()
            || !uid_s.bytes().all(|b| b.is_ascii_digit())
            || !gid_s.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(TransportError::InvalidRequest(format!(
                "invalid --user specification '{raw}': expected numeric 'uid:gid'"
            )));
        }
        let uid: u32 = uid_s.parse().map_err(|_| {
            TransportError::InvalidRequest(format!("invalid uid in --user specification '{raw}'"))
        })?;
        let gid: u32 = gid_s.parse().map_err(|_| {
            TransportError::InvalidRequest(format!("invalid gid in --user specification '{raw}'"))
        })?;
        Self::new(uid, gid)
    }

    /// Format as `"uid:gid"` for `docker run --user`.
    #[must_use]
    pub fn as_flag_value(&self) -> String {
        format!("{}:{}", self.uid, self.gid)
    }
}

/// Container networking policy for [`DockerTransportConfig`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DockerNetworkPolicy {
    /// Fully isolated container (`--network=none`). This is the default.
    #[default]
    None,
    /// Explicit opt-in bridge allowing host MCP endpoints on validated ports.
    ///
    /// Note: `allowed_ports` is recorded in the `aprender.agent.mcp_ports` label
    /// as metadata for external firewall/proxy enforcement; Docker labels alone
    /// do not filter egress traffic.
    HostMcpBridge {
        /// Validated Docker network name (e.g. `"bridge"` or a dedicated bridge).
        network_name: String,
        /// Non-empty list of allowed host TCP ports (all non-zero).
        allowed_ports: Vec<u16>,
    },
    /// Explicit opt-in named Docker network (validated identifier).
    Named(String),
}

fn validate_non_privileged_network_name(name: &str) -> Result<(), TransportError> {
    validate_identifier("network name", name)?;
    let lower = name.to_ascii_lowercase();
    if matches!(lower.as_str(), "host" | "default" | "none") || lower.starts_with("container:") {
        return Err(TransportError::PolicyDenied(format!(
            "privileged or reserved Docker network mode rejected: '{name}'"
        )));
    }
    Ok(())
}

impl DockerNetworkPolicy {
    /// Validate network policy fields.
    pub fn validate(&self) -> Result<(), TransportError> {
        match self {
            Self::None => Ok(()),
            Self::Named(name) => validate_non_privileged_network_name(name),
            Self::HostMcpBridge { network_name, allowed_ports } => {
                validate_non_privileged_network_name(network_name)?;
                if allowed_ports.is_empty() {
                    return Err(TransportError::InvalidRequest(
                        "HostMcpBridge requires at least one allowed port".to_string(),
                    ));
                }
                if allowed_ports.len() > MAX_ALLOWED_PORTS {
                    return Err(TransportError::InvalidRequest(format!(
                        "HostMcpBridge allowed_ports count {} exceeds maximum {MAX_ALLOWED_PORTS}",
                        allowed_ports.len()
                    )));
                }
                if allowed_ports.contains(&0) {
                    return Err(TransportError::InvalidRequest(
                        "HostMcpBridge port 0 is invalid".to_string(),
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Configuration for [`DockerTransport`] (`--docker-run`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockerTransportConfig {
    /// Container image reference (e.g. `"debian:bookworm-slim"` or digest ref).
    pub image: String,
    /// Host workspace directory to bind-mount at `/workspace`.
    pub host_workspace: PathBuf,
    /// Unique session identifier recorded in container ownership labels.
    pub session_id: String,
    /// Non-root numeric `uid:gid` for container execution.
    pub user: DockerUser,
    /// Container network policy (defaults to [`DockerNetworkPolicy::None`]).
    pub network: DockerNetworkPolicy,
    /// Bounded `/tmp` tmpfs size in MiB.
    pub tmpfs_size_mb: u32,
    /// Container PID limit (`--pids-limit`).
    pub pids_limit: u32,
    /// Container memory limit in MiB (`--memory`).
    pub memory_mb: u32,
    /// Maximum single-file read/write size in bytes (capped at [`MAX_READ_BYTES`]).
    pub max_file_bytes: usize,
    /// Docker CLI executable name or path (defaults to `"docker"`).
    pub docker_binary: String,
    /// Timeout for container lifecycle and file I/O `docker` CLI calls.
    pub io_timeout: Duration,
}

impl DockerTransportConfig {
    /// Create a hardened [`DockerTransportConfig`] with secure defaults.
    #[must_use]
    pub fn new(
        image: impl Into<String>,
        host_workspace: impl Into<PathBuf>,
        session_id: impl Into<String>,
    ) -> Self {
        Self {
            image: image.into(),
            host_workspace: host_workspace.into(),
            session_id: session_id.into(),
            user: DockerUser::default(),
            network: DockerNetworkPolicy::None,
            tmpfs_size_mb: DEFAULT_TMPFS_SIZE_MB,
            pids_limit: DEFAULT_PIDS_LIMIT,
            memory_mb: DEFAULT_MEMORY_MB,
            max_file_bytes: MAX_READ_BYTES,
            docker_binary: "docker".to_string(),
            io_timeout: DEFAULT_EXEC_TIMEOUT,
        }
    }

    /// Validate all configuration invariants prior to launching a container.
    pub fn validate(&self) -> Result<(), TransportError> {
        validate_image_ref(&self.image)?;
        validate_identifier("session_id", &self.session_id)?;
        DockerUser::new(self.user.uid, self.user.gid)?;
        self.network.validate()?;
        validate_resource_limits(self)?;
        validate_docker_binary(&self.docker_binary)?;
        if self.io_timeout.is_zero() || self.io_timeout > MAX_EXEC_TIMEOUT {
            return Err(TransportError::InvalidRequest(format!(
                "io_timeout {:?} must be > 0 and <= {MAX_EXEC_TIMEOUT:?}",
                self.io_timeout
            )));
        }
        Ok(())
    }
}

fn validate_resource_limits(cfg: &DockerTransportConfig) -> Result<(), TransportError> {
    if cfg.tmpfs_size_mb == 0 || cfg.tmpfs_size_mb > MAX_TMPFS_SIZE_MB {
        return Err(TransportError::InvalidRequest(format!(
            "tmpfs_size_mb {} must be in 1..={MAX_TMPFS_SIZE_MB}",
            cfg.tmpfs_size_mb
        )));
    }
    if cfg.pids_limit == 0 || cfg.pids_limit > MAX_PIDS_LIMIT {
        return Err(TransportError::InvalidRequest(format!(
            "pids_limit {} must be in 1..={MAX_PIDS_LIMIT}",
            cfg.pids_limit
        )));
    }
    if cfg.memory_mb < MIN_MEMORY_MB || cfg.memory_mb > MAX_MEMORY_MB {
        return Err(TransportError::InvalidRequest(format!(
            "memory_mb {} must be in {MIN_MEMORY_MB}..={MAX_MEMORY_MB}",
            cfg.memory_mb
        )));
    }
    if cfg.max_file_bytes == 0 || cfg.max_file_bytes > MAX_READ_BYTES {
        return Err(TransportError::InvalidRequest(format!(
            "max_file_bytes {} must be in 1..={MAX_READ_BYTES}",
            cfg.max_file_bytes
        )));
    }
    Ok(())
}

/// Validate a Docker image reference against flag injection and control chars.
pub fn validate_image_ref(image: &str) -> Result<(), TransportError> {
    if image.is_empty() || image.len() > MAX_IMAGE_REF_LEN {
        return Err(TransportError::InvalidRequest(format!(
            "image reference length must be 1..={MAX_IMAGE_REF_LEN}"
        )));
    }
    if image.starts_with('-') {
        return Err(TransportError::InvalidRequest(format!(
            "image reference must not start with '-': '{image}'"
        )));
    }
    if image.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(TransportError::InvalidRequest(format!(
            "image reference must not contain whitespace or control characters: '{image}'"
        )));
    }
    Ok(())
}

fn validate_identifier(label: &str, value: &str) -> Result<(), TransportError> {
    if value.is_empty() || value.len() > MAX_IDENTIFIER_LEN {
        return Err(TransportError::InvalidRequest(format!(
            "{label} length must be 1..={MAX_IDENTIFIER_LEN}"
        )));
    }
    if value.starts_with('-') {
        return Err(TransportError::InvalidRequest(format!(
            "{label} must not start with '-': '{value}'"
        )));
    }
    if !value.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')) {
        return Err(TransportError::InvalidRequest(format!(
            "{label} contains invalid characters: '{value}'"
        )));
    }
    Ok(())
}

fn validate_docker_binary(binary: &str) -> Result<(), TransportError> {
    if binary.is_empty() || binary.starts_with('-') {
        return Err(TransportError::InvalidRequest(format!(
            "invalid docker binary path: '{binary}'"
        )));
    }
    if binary.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(TransportError::InvalidRequest(format!(
            "docker binary must not contain whitespace or control characters: '{binary}'"
        )));
    }
    Ok(())
}

/// Validate and canonicalize the host workspace directory for `--mount`.
///
/// Rejects paths containing commas, newlines, or NUL bytes because Docker's
/// `--mount` CSV parser splits on commas.
pub fn canonicalize_host_workspace(path: &Path) -> Result<(PathBuf, String), TransportError> {
    let canonical = fs::canonicalize(path).map_err(|e| match e.kind() {
        io::ErrorKind::NotFound => TransportError::NotFound(path.display().to_string()),
        io::ErrorKind::PermissionDenied => {
            TransportError::PermissionDenied(path.display().to_string())
        }
        _ => TransportError::Io(format!("{}: {e}", path.display())),
    })?;
    let meta = fs::metadata(&canonical)
        .map_err(|e| TransportError::Io(format!("{}: {e}", canonical.display())))?;
    if !meta.is_dir() {
        return Err(TransportError::InvalidPath(format!(
            "host workspace is not a directory: {}",
            canonical.display()
        )));
    }
    let owned = canonical
        .to_str()
        .ok_or_else(|| {
            TransportError::InvalidPath(format!(
                "host workspace path is not valid UTF-8: {}",
                canonical.display()
            ))
        })?
        .to_string();
    validate_host_mount_path_str(&owned)?;
    Ok((canonical, owned))
}

/// Reject host mount paths that would break `--mount type=bind,src=...,dst=...`.
///
/// Rejects commas, double quotes (CSV quoting metacharacter in Docker's mount
/// parser), and all ASCII control characters (`0x00..=0x1f`, `0x7f`).
pub fn validate_host_mount_path_str(path: &str) -> Result<(), TransportError> {
    if path.is_empty() {
        return Err(TransportError::InvalidPath("host workspace path must not be empty".into()));
    }
    if path.bytes().any(|b| b == b',' || b == b'"' || b < 0x20 || b == 0x7f) {
        return Err(TransportError::InvalidPath(format!(
            "host workspace path contains forbidden mount delimiter or control byte: '{path}'"
        )));
    }
    Ok(())
}

/// Walk each prefix component of `rel` under `host_root` and reject any symlink.
///
/// Prevents intermediate directory symlink escapes (e.g. `/workspace/sub -> /etc`)
/// which `docker cp` would otherwise traverse even without `-L`. Missing host
/// components stop the walk without error so non-existent files report `NotFound`
/// (and in-memory runner tests without host files continue to work).
fn verify_no_host_symlink_components(
    host_root: &Path,
    rel: &WorkspacePath,
) -> Result<(), TransportError> {
    let mut cur = host_root.to_path_buf();
    for segment in rel.as_str().split('/') {
        cur.push(segment);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(TransportError::SymlinkBlocked(format!(
                        "symlink component rejected in workspace path '{rel}'"
                    )));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => break,
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
                return Err(TransportError::PermissionDenied(rel.to_string()));
            }
            Err(e) => {
                return Err(TransportError::Io(format!("{}: {e}", cur.display())));
            }
        }
    }
    Ok(())
}

/// Build fixed-argv arguments for `docker run -d ...` (zero shell interpolation).
pub fn build_run_args(
    config: &DockerTransportConfig,
    canonical_host_workspace: &str,
) -> Result<Vec<String>, TransportError> {
    config.validate()?;
    validate_host_mount_path_str(canonical_host_workspace)?;

    let mut args = vec![
        "run".to_string(),
        "-d".to_string(),
        "--init".to_string(),
        "--read-only".to_string(),
        "--tmpfs".to_string(),
        format!("/tmp:rw,noexec,nosuid,nodev,size={}m", config.tmpfs_size_mb),
        "--cap-drop=ALL".to_string(),
        "--security-opt=no-new-privileges:true".to_string(),
        format!("--pids-limit={}", config.pids_limit),
        format!("--memory={}m", config.memory_mb),
        format!("--memory-swap={}m", config.memory_mb),
        "--user".to_string(),
        config.user.as_flag_value(),
    ];

    match &config.network {
        DockerNetworkPolicy::None => {
            args.push("--network=none".to_string());
        }
        DockerNetworkPolicy::Named(name) => {
            args.push(format!("--network={name}"));
        }
        DockerNetworkPolicy::HostMcpBridge { network_name, allowed_ports } => {
            args.push(format!("--network={network_name}"));
            args.push("--add-host=host.docker.internal:host-gateway".to_string());
            let ports_csv: Vec<String> = allowed_ports.iter().map(u16::to_string).collect();
            args.push("--label".to_string());
            args.push(format!("aprender.agent.mcp_ports={}", ports_csv.join(",")));
        }
    }

    args.extend([
        "--mount".to_string(),
        format!("type=bind,src={canonical_host_workspace},dst={CONTAINER_WORKSPACE_ROOT}"),
        "--workdir".to_string(),
        CONTAINER_WORKSPACE_ROOT.to_string(),
        "--label".to_string(),
        format!("{LABEL_OWNER_KEY}={LABEL_OWNER_VALUE}"),
        "--label".to_string(),
        format!("{LABEL_SESSION_KEY}={}", config.session_id),
        "--entrypoint".to_string(),
        "sleep".to_string(),
        config.image.clone(),
        "infinity".to_string(),
    ]);

    Ok(args)
}

/// Build fixed-argv arguments for `docker exec ...` (zero shell interpolation).
pub fn build_exec_args(
    container_id: &str,
    req: &ExecRequest,
) -> Result<Vec<String>, TransportError> {
    validate_identifier("container_id", container_id)?;
    req.validate()?;

    let workdir = match &req.cwd {
        Some(rel) => format!("{CONTAINER_WORKSPACE_ROOT}/{}", rel.as_str()),
        None => CONTAINER_WORKSPACE_ROOT.to_string(),
    };

    let mut args = vec!["exec".to_string(), "-w".to_string(), workdir];
    for (k, v) in &req.env {
        args.push("-e".to_string());
        args.push(format!("{k}={v}"));
    }
    args.push(container_id.to_string());
    args.push(req.program.clone());
    args.extend(req.args.iter().cloned());
    Ok(args)
}

/// Build fixed-argv arguments for `docker cp <container>:/workspace/<path> -`.
///
/// Intentionally omits `-L` so symlinks are serialized as tar symlink entries
/// (`typeflag == b'2'`) and rejected by the ustar decoder.
pub fn build_cp_from_args(
    container_id: &str,
    path: &WorkspacePath,
) -> Result<Vec<String>, TransportError> {
    validate_identifier("container_id", container_id)?;
    Ok(vec![
        "cp".to_string(),
        format!("{container_id}:{CONTAINER_WORKSPACE_ROOT}/{}", path.as_str()),
        "-".to_string(),
    ])
}

/// Build fixed-argv arguments for `docker cp - <container>:/workspace[/<dir>]`.
pub fn build_cp_to_args(
    container_id: &str,
    target_dir: Option<&WorkspacePath>,
) -> Result<Vec<String>, TransportError> {
    validate_identifier("container_id", container_id)?;
    let dst = match target_dir {
        Some(dir) => format!("{container_id}:{CONTAINER_WORKSPACE_ROOT}/{}", dir.as_str()),
        None => format!("{container_id}:{CONTAINER_WORKSPACE_ROOT}"),
    };
    Ok(vec!["cp".to_string(), "-".to_string(), dst])
}

/// Build fixed-argv arguments for `docker rm -f <container_id>`.
pub fn build_rm_args(container_id: &str) -> Result<Vec<String>, TransportError> {
    validate_identifier("container_id", container_id)?;
    Ok(vec!["rm".to_string(), "-f".to_string(), container_id.to_string()])
}

/// Build fixed-argv arguments for listing owned containers for leak reaping.
pub fn build_reap_list_args(session_filter: Option<&str>) -> Result<Vec<String>, TransportError> {
    let mut args = vec![
        "ps".to_string(),
        "-a".to_string(),
        "-q".to_string(),
        "--filter".to_string(),
        format!("label={LABEL_OWNER_KEY}={LABEL_OWNER_VALUE}"),
    ];
    if let Some(sid) = session_filter {
        validate_identifier("session_filter", sid)?;
        args.push("--filter".to_string());
        args.push(format!("label={LABEL_SESSION_KEY}={sid}"));
    }
    Ok(args)
}

/// Decoded single regular file extracted from a POSIX ustar archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedTarFile {
    /// Validated workspace-relative entry path from the tar header.
    pub path: WorkspacePath,
    /// Raw file bytes.
    pub content: Vec<u8>,
    /// POSIX permission bits from the tar header.
    pub mode: u32,
    /// True iff no write permission bit (`0o222`) is set.
    pub readonly: bool,
}

/// Encode a single regular file into a POSIX ustar tar archive (pure Rust).
pub fn encode_ustar_file(
    entry_path: &WorkspacePath,
    content: &[u8],
    mode: u32,
) -> Result<Vec<u8>, TransportError> {
    encode_ustar_file_with_meta(entry_path, content, mode, 0, 0, 0)
}

/// Encode a single regular file into a POSIX ustar tar archive with explicit
/// ownership (`uid`/`gid`) and modification timestamp (`mtime_secs`).
pub fn encode_ustar_file_with_meta(
    entry_path: &WorkspacePath,
    content: &[u8],
    mode: u32,
    uid: u32,
    gid: u32,
    mtime_secs: u64,
) -> Result<Vec<u8>, TransportError> {
    if content.len() > MAX_READ_BYTES {
        return Err(TransportError::SizeLimitExceeded {
            path: entry_path.to_string(),
            limit: MAX_READ_BYTES,
        });
    }

    let (prefix, name) = split_ustar_path(entry_path.as_str())?;
    let mut header = [0u8; TAR_BLOCK_SIZE];

    header[..name.len()].copy_from_slice(name.as_bytes());
    write_octal_field(&mut header[100..108], u64::from(mode & 0o7777))?;
    write_octal_field(&mut header[108..116], u64::from(uid))?;
    write_octal_field(&mut header[116..124], u64::from(gid))?;
    write_octal_field(&mut header[124..136], content.len() as u64)?;
    write_octal_field(&mut header[136..148], mtime_secs)?;
    header[148..156].fill(b' ');
    header[156] = b'0';
    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");
    write_octal_field(&mut header[329..337], 0)?;
    write_octal_field(&mut header[337..345], 0)?;
    if !prefix.is_empty() {
        header[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
    }

    let checksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
    let cksum_str = format!("{checksum:06o}\0 ");
    header[148..156].copy_from_slice(cksum_str.as_bytes());

    let padded_len = round_up_tar_block(content.len());
    let mut out = Vec::with_capacity(TAR_BLOCK_SIZE + padded_len + 2 * TAR_BLOCK_SIZE);
    out.extend_from_slice(&header);
    out.extend_from_slice(content);
    out.resize(TAR_BLOCK_SIZE + padded_len + 2 * TAR_BLOCK_SIZE, 0);
    Ok(out)
}

/// Decode and validate a single regular file from a POSIX ustar tar stream.
///
/// Enforces:
/// - Block alignment and valid unsigned ustar header checksum.
/// - Rejects symlinks (`'2'`), hardlinks (`'1'`), devices (`'3'`, `'4'`),
///   FIFOs (`'6'`), directories (`'5'`), and any non-regular typeflag.
/// - Enforces [`WorkspacePath`] invariants on the tar entry name (rejecting
///   `..`, leading `/`, backslashes, NUL bytes, drive prefixes).
/// - Verifies the entry matches `expected_path` or its basename (as emitted by
///   `docker cp <cid>:/workspace/dir/file -`).
/// - Rejects oversized entries (`> max_bytes` or `> MAX_READ_BYTES`) and
///   multi-entry smuggling.
pub fn decode_ustar_single_file(
    tar_bytes: &[u8],
    expected_path: &WorkspacePath,
    max_bytes: usize,
) -> Result<DecodedTarFile, TransportError> {
    let effective_limit = max_bytes.min(MAX_READ_BYTES);
    if tar_bytes.len() < TAR_BLOCK_SIZE || !tar_bytes.len().is_multiple_of(TAR_BLOCK_SIZE) {
        return Err(TransportError::Io(format!(
            "invalid tar stream length {} for '{}'",
            tar_bytes.len(),
            expected_path
        )));
    }

    let header = &tar_bytes[..TAR_BLOCK_SIZE];
    if is_zero_block(header) {
        return Err(TransportError::NotFound(expected_path.to_string()));
    }

    verify_tar_checksum(header, expected_path)?;
    classify_tar_typeflag(header[156], expected_path)?;

    let raw_name = extract_ustar_full_name(header)?;
    let parsed_path = WorkspacePath::parse(&raw_name)?;
    verify_expected_tar_entry_name(&parsed_path, expected_path)?;

    let mode = u32::try_from(parse_octal_field(&header[100..108], "mode")?).unwrap_or(0o644);
    let size_u64 = parse_octal_field(&header[124..136], "size")?;
    if size_u64 > effective_limit as u64 {
        return Err(TransportError::SizeLimitExceeded {
            path: expected_path.to_string(),
            limit: effective_limit,
        });
    }
    let size = usize::try_from(size_u64).map_err(|_| TransportError::SizeLimitExceeded {
        path: expected_path.to_string(),
        limit: effective_limit,
    })?;

    let data_end = TAR_BLOCK_SIZE
        .checked_add(size)
        .ok_or_else(|| TransportError::Io("tar size overflow".to_string()))?;
    let next_header_offset = TAR_BLOCK_SIZE
        .checked_add(round_up_tar_block(size))
        .ok_or_else(|| TransportError::Io("tar block offset overflow".to_string()))?;

    if next_header_offset > tar_bytes.len() {
        return Err(TransportError::Io(format!(
            "truncated tar entry for '{}': expected {next_header_offset} bytes, got {}",
            expected_path,
            tar_bytes.len()
        )));
    }

    if tar_bytes[next_header_offset..]
        .as_chunks::<TAR_BLOCK_SIZE>()
        .0
        .iter()
        .any(|blk| !is_zero_block(blk))
    {
        return Err(TransportError::PolicyDenied(format!(
            "unexpected multi-entry tar archive for '{expected_path}'"
        )));
    }

    let content = tar_bytes[TAR_BLOCK_SIZE..data_end].to_vec();
    let readonly = (mode & 0o222) == 0;
    Ok(DecodedTarFile { path: parsed_path, content, mode, readonly })
}

fn split_ustar_path(path: &str) -> Result<(&str, &str), TransportError> {
    if path.len() <= TAR_NAME_MAX {
        return Ok(("", path));
    }
    for (idx, ch) in path.char_indices() {
        if ch == '/' {
            let prefix = &path[..idx];
            let name = &path[idx + 1..];
            if prefix.len() <= TAR_PREFIX_MAX && !name.is_empty() && name.len() <= TAR_NAME_MAX {
                return Ok((prefix, name));
            }
        }
    }
    Err(TransportError::InvalidPath(format!("path exceeds POSIX ustar name/prefix limits: {path}")))
}

fn write_octal_field(slot: &mut [u8], value: u64) -> Result<(), TransportError> {
    if slot.len() < 2 {
        return Err(TransportError::InvalidRequest("tar octal field too small".to_string()));
    }
    let digits = slot.len() - 1;
    let formatted = format!("{value:0width$o}", width = digits);
    if formatted.len() > digits {
        return Err(TransportError::InvalidRequest(format!(
            "octal value {value} overflows {digits}-digit tar field"
        )));
    }
    slot[..digits].copy_from_slice(formatted.as_bytes());
    slot[digits] = 0;
    Ok(())
}

fn parse_octal_field(field: &[u8], label: &str) -> Result<u64, TransportError> {
    let trimmed = field.split(|&b| b == 0).next().unwrap_or(&[]);
    let s = std::str::from_utf8(trimmed)
        .map_err(|_| TransportError::Io(format!("non-UTF8 tar {label} field")))?
        .trim_matches(' ');
    if s.is_empty() {
        return Ok(0);
    }
    if !s.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
        return Err(TransportError::Io(format!("invalid octal tar {label} field: '{s}'")));
    }
    u64::from_str_radix(s, 8)
        .map_err(|_| TransportError::Io(format!("invalid octal tar {label} field: '{s}'")))
}

fn verify_tar_checksum(header: &[u8], expected_path: &WorkspacePath) -> Result<(), TransportError> {
    let recorded = parse_octal_field(&header[148..156], "checksum")?;
    let mut computed: u64 = 0;
    for (idx, &b) in header.iter().enumerate() {
        if (148..156).contains(&idx) {
            computed += u64::from(b' ');
        } else {
            computed += u64::from(b);
        }
    }
    if computed != recorded {
        return Err(TransportError::Io(format!(
            "tar header checksum mismatch for '{expected_path}': expected {recorded:o}, got {computed:o}"
        )));
    }
    Ok(())
}

fn classify_tar_typeflag(
    typeflag: u8,
    expected_path: &WorkspacePath,
) -> Result<(), TransportError> {
    match typeflag {
        b'0' | 0 => Ok(()),
        b'2' => Err(TransportError::SymlinkBlocked(format!(
            "tar symlink entry rejected for '{expected_path}'"
        ))),
        b'1' => Err(TransportError::SymlinkBlocked(format!(
            "tar hardlink entry rejected for '{expected_path}'"
        ))),
        b'3' | b'4' | b'6' => Err(TransportError::NotRegularFile(format!(
            "tar device/FIFO entry (type '{}') rejected for '{expected_path}'",
            typeflag as char
        ))),
        b'5' => Err(TransportError::NotRegularFile(format!(
            "tar directory entry rejected for '{expected_path}'"
        ))),
        other => Err(TransportError::PolicyDenied(format!(
            "unsupported tar entry type 0x{other:02x} rejected for '{expected_path}'"
        ))),
    }
}

fn extract_ustar_full_name(header: &[u8]) -> Result<String, TransportError> {
    let name_bytes = header[..TAR_NAME_MAX].split(|&b| b == 0).next().unwrap_or(&[]);
    let name = std::str::from_utf8(name_bytes)
        .map_err(|_| TransportError::InvalidPath("non-UTF8 tar entry name".to_string()))?;

    let is_ustar = &header[257..263] == b"ustar\0";
    if is_ustar {
        let prefix_bytes = header[345..500].split(|&b| b == 0).next().unwrap_or(&[]);
        let prefix = std::str::from_utf8(prefix_bytes)
            .map_err(|_| TransportError::InvalidPath("non-UTF8 tar entry prefix".to_string()))?;
        if !prefix.is_empty() {
            return Ok(format!("{prefix}/{name}"));
        }
    }
    Ok(name.to_string())
}

fn verify_expected_tar_entry_name(
    parsed_path: &WorkspacePath,
    expected_path: &WorkspacePath,
) -> Result<(), TransportError> {
    let expected_basename =
        expected_path.as_str().rsplit('/').next().unwrap_or(expected_path.as_str());
    if parsed_path == expected_path || parsed_path.as_str() == expected_basename {
        return Ok(());
    }
    Err(TransportError::PolicyDenied(format!(
        "tar entry name '{}' does not match requested path '{}'",
        parsed_path, expected_path
    )))
}

fn is_zero_block(block: &[u8]) -> bool {
    block.iter().all(|&b| b == 0)
}

const fn round_up_tar_block(len: usize) -> usize {
    let rem = len % TAR_BLOCK_SIZE;
    if rem == 0 {
        len
    } else {
        len + (TAR_BLOCK_SIZE - rem)
    }
}

const fn tar_stream_cap(max_file_bytes: usize) -> usize {
    // 512-byte header + padded payload + 10 KiB (20-block) standard tar record padding slack.
    TAR_BLOCK_SIZE + round_up_tar_block(max_file_bytes) + 20 * TAR_BLOCK_SIZE
}

/// Request passed to [`DockerCliRunner::run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockerCliInvocation {
    /// Docker CLI executable name or path.
    pub binary: String,
    /// Fixed argument vector (never invoked via a shell).
    pub args: Vec<String>,
    /// Optional raw bytes to stream to stdin (used for `docker cp - ...`).
    pub stdin: Option<Vec<u8>>,
    /// Execution timeout.
    pub timeout: Duration,
    /// Maximum stdout bytes to capture.
    pub max_stdout_bytes: usize,
    /// Maximum stderr bytes to capture.
    pub max_stderr_bytes: usize,
}

/// Captured result returned by [`DockerCliRunner::run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockerCliOutput {
    /// Exit status code, or `None` if terminated by signal/timeout.
    pub exit_code: Option<i32>,
    /// True iff the subprocess exceeded `timeout` and was killed.
    pub timed_out: bool,
    /// Captured stdout bytes (bounded by `max_stdout_bytes`).
    pub stdout: Vec<u8>,
    /// Captured stderr bytes (bounded by `max_stderr_bytes`).
    pub stderr: Vec<u8>,
    /// True iff stdout exceeded `max_stdout_bytes`.
    pub stdout_truncated: bool,
    /// True iff stderr exceeded `max_stderr_bytes`.
    pub stderr_truncated: bool,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
}

/// Internal seam abstracting `docker` CLI subprocess execution for deterministic testing.
#[async_trait]
pub trait DockerCliRunner: Send + Sync {
    /// Invoke the `docker` CLI with fixed argv, bounded pipes, and timeout enforcement.
    async fn run(&self, invocation: DockerCliInvocation)
        -> Result<DockerCliOutput, TransportError>;
}

/// Production [`DockerCliRunner`] backed by `tokio::process::Command`.
///
/// Clears the process environment (`env_clear()`), injects [`SAFE_DOCKER_PATH`],
/// sets `kill_on_drop(true)`, and bounds both stdout and stderr pipes.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemDockerCliRunner;

async fn drain_bounded<R>(mut reader: R, max_bytes: usize) -> io::Result<(Vec<u8>, bool)>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut captured = Vec::new();
    let mut truncated = false;
    let mut chunk = [0u8; PIPE_CHUNK_BYTES];

    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        let remaining = max_bytes.saturating_sub(captured.len());
        if remaining > 0 {
            let take = n.min(remaining);
            captured.extend_from_slice(&chunk[..take]);
            if take < n {
                truncated = true;
            }
        } else {
            truncated = true;
        }
    }

    Ok((captured, truncated))
}

async fn collect_pipe_task(
    mut handle: tokio::task::JoinHandle<io::Result<(Vec<u8>, bool)>>,
    grace: Option<Duration>,
) -> (Vec<u8>, bool) {
    let join_res = match grace {
        Some(dur) => match tokio::time::timeout(dur, &mut handle).await {
            Ok(res) => res,
            Err(_) => {
                handle.abort();
                return (Vec::new(), false);
            }
        },
        None => handle.await,
    };

    match join_res {
        Ok(Ok(pair)) => pair,
        _ => (Vec::new(), false),
    }
}

#[async_trait]
impl DockerCliRunner for SystemDockerCliRunner {
    async fn run(
        &self,
        invocation: DockerCliInvocation,
    ) -> Result<DockerCliOutput, TransportError> {
        let mut cmd = Command::new(&invocation.binary);
        cmd.args(&invocation.args)
            .env_clear()
            .env("PATH", SAFE_DOCKER_PATH)
            .stdin(if invocation.stdin.is_some() { Stdio::piped() } else { Stdio::null() })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for key in ["DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "HOME", "XDG_RUNTIME_DIR"] {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }

        let started = Instant::now();
        let mut child = cmd.spawn().map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => TransportError::NotFound(invocation.binary.clone()),
            io::ErrorKind::PermissionDenied => {
                TransportError::PermissionDenied(invocation.binary.clone())
            }
            _ => TransportError::Io(format!("{}: {e}", invocation.binary)),
        })?;

        let stdin_task = if let Some(payload) = invocation.stdin {
            let mut stdin_pipe = child
                .stdin
                .take()
                .ok_or_else(|| TransportError::Io("failed to capture docker stdin".to_string()))?;
            Some(tokio::spawn(async move {
                let res = stdin_pipe.write_all(&payload).await;
                let _ = stdin_pipe.shutdown().await;
                res
            }))
        } else {
            None
        };

        let stdout_pipe = child
            .stdout
            .take()
            .ok_or_else(|| TransportError::Io("failed to capture docker stdout".to_string()))?;
        let stderr_pipe = child
            .stderr
            .take()
            .ok_or_else(|| TransportError::Io("failed to capture docker stderr".to_string()))?;

        let stdout_task = tokio::spawn(drain_bounded(stdout_pipe, invocation.max_stdout_bytes));
        let stderr_task = tokio::spawn(drain_bounded(stderr_pipe, invocation.max_stderr_bytes));

        match tokio::time::timeout(invocation.timeout, child.wait()).await {
            Ok(wait_res) => {
                let status = wait_res
                    .map_err(|e| TransportError::Io(format!("wait on docker failed: {e}")))?;
                let grace = Some(Duration::from_millis(POST_KILL_DRAIN_MS));
                if let Some(mut task) = stdin_task {
                    if tokio::time::timeout(Duration::from_millis(POST_KILL_DRAIN_MS), &mut task)
                        .await
                        .is_err()
                    {
                        task.abort();
                    }
                }
                let (stdout, stdout_truncated) = collect_pipe_task(stdout_task, grace).await;
                let (stderr, stderr_truncated) = collect_pipe_task(stderr_task, grace).await;
                let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                Ok(DockerCliOutput {
                    exit_code: status.code(),
                    timed_out: false,
                    stdout,
                    stderr,
                    stdout_truncated,
                    stderr_truncated,
                    duration_ms,
                })
            }
            Err(_) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                if let Some(task) = stdin_task {
                    task.abort();
                }
                let grace = Some(Duration::from_millis(POST_KILL_DRAIN_MS));
                let (stdout, stdout_truncated) = collect_pipe_task(stdout_task, grace).await;
                let (stderr, stderr_truncated) = collect_pipe_task(stderr_task, grace).await;
                let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                Ok(DockerCliOutput {
                    exit_code: None,
                    timed_out: true,
                    stdout,
                    stderr,
                    stdout_truncated,
                    stderr_truncated,
                    duration_ms,
                })
            }
        }
    }
}

/// Hardened Docker container implementation of [`Transport`].
pub struct DockerTransport {
    config: DockerTransportConfig,
    workspace_root: PathBuf,
    container_id: String,
    runner: Arc<dyn DockerCliRunner>,
    closed: AtomicBool,
}

impl std::fmt::Debug for DockerTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DockerTransport")
            .field("image", &self.config.image)
            .field("workspace_root", &self.workspace_root)
            .field("container_id", &self.container_id)
            .field("closed", &self.closed.load(Ordering::Acquire))
            .finish()
    }
}

impl DockerTransport {
    /// Start a hardened container using the system `docker` CLI.
    pub async fn start(config: DockerTransportConfig) -> Result<Self, TransportError> {
        Self::start_with_runner(config, Arc::new(SystemDockerCliRunner)).await
    }

    /// Start a hardened container using a custom [`DockerCliRunner`].
    pub async fn start_with_runner(
        config: DockerTransportConfig,
        runner: Arc<dyn DockerCliRunner>,
    ) -> Result<Self, TransportError> {
        config.validate()?;
        let (canonical_root, host_workspace_str) =
            canonicalize_host_workspace(&config.host_workspace)?;
        let args = build_run_args(&config, &host_workspace_str)?;

        let out = runner
            .run(DockerCliInvocation {
                binary: config.docker_binary.clone(),
                args,
                stdin: None,
                timeout: config.io_timeout,
                max_stdout_bytes: 4096,
                max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
            })
            .await?;

        if out.timed_out {
            return Err(TransportError::Timeout { duration_ms: out.duration_ms });
        }
        if out.exit_code != Some(0) {
            return Err(map_docker_failure("docker run", &out.stderr));
        }

        let container_id = String::from_utf8(out.stdout)
            .map_err(|_| TransportError::Io("docker run returned non-UTF8 container ID".into()))?
            .trim()
            .to_string();
        validate_identifier("container_id", &container_id)?;

        Ok(Self {
            config,
            workspace_root: canonical_root,
            container_id,
            runner,
            closed: AtomicBool::new(false),
        })
    }

    /// Running container identifier returned by `docker run -d`.
    #[must_use]
    pub fn container_id(&self) -> &str {
        &self.container_id
    }

    /// Active [`DockerTransportConfig`].
    #[must_use]
    pub const fn config(&self) -> &DockerTransportConfig {
        &self.config
    }

    fn ensure_open(&self) -> Result<(), TransportError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(TransportError::Cancelled);
        }
        Ok(())
    }

    async fn cp_from_tar(
        &self,
        path: &WorkspacePath,
        effective_limit: usize,
    ) -> Result<DecodedTarFile, TransportError> {
        verify_no_host_symlink_components(&self.workspace_root, path)?;
        let args = build_cp_from_args(&self.container_id, path)?;
        let out = self
            .runner
            .run(DockerCliInvocation {
                binary: self.config.docker_binary.clone(),
                args,
                stdin: None,
                timeout: self.config.io_timeout,
                max_stdout_bytes: tar_stream_cap(effective_limit),
                max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
            })
            .await?;

        if out.timed_out {
            return Err(TransportError::Timeout { duration_ms: out.duration_ms });
        }
        if out.exit_code != Some(0) {
            return Err(map_docker_cp_failure(path, &out.stderr));
        }
        if out.stdout_truncated {
            return Err(TransportError::SizeLimitExceeded {
                path: path.to_string(),
                limit: effective_limit,
            });
        }
        decode_ustar_single_file(&out.stdout, path, effective_limit)
    }
}

#[async_trait]
impl Transport for DockerTransport {
    fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    async fn read_file(
        &self,
        path: &WorkspacePath,
        max_bytes: usize,
    ) -> Result<Vec<u8>, TransportError> {
        self.ensure_open()?;
        let effective_limit = max_bytes.min(self.config.max_file_bytes);
        let decoded = self.cp_from_tar(path, effective_limit).await?;
        Ok(decoded.content)
    }

    async fn write_file(
        &self,
        path: &WorkspacePath,
        content: &[u8],
        create_if_missing: bool,
    ) -> Result<FileStat, TransportError> {
        self.ensure_open()?;
        if content.len() > self.config.max_file_bytes {
            return Err(TransportError::SizeLimitExceeded {
                path: path.to_string(),
                limit: self.config.max_file_bytes,
            });
        }

        // Verify target state: rejects host/container symlinks, non-regular files,
        // readonly overwrites, and enforces create_if_missing while preserving mode.
        verify_no_host_symlink_components(&self.workspace_root, path)?;
        let existing_mode = match self.cp_from_tar(path, self.config.max_file_bytes).await {
            Ok(decoded) => {
                if decoded.readonly {
                    return Err(TransportError::PermissionDenied(path.to_string()));
                }
                Some(decoded.mode)
            }
            Err(TransportError::NotFound(_)) => {
                if !create_if_missing {
                    return Err(TransportError::NotFound(path.to_string()));
                }
                None
            }
            Err(err) => return Err(err),
        };

        let mode = existing_mode.unwrap_or(0o644);
        let mtime = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let tar_bytes = encode_ustar_file_with_meta(
            path,
            content,
            mode,
            self.config.user.uid,
            self.config.user.gid,
            mtime,
        )?;
        let args = build_cp_to_args(&self.container_id, None)?;
        let out = self
            .runner
            .run(DockerCliInvocation {
                binary: self.config.docker_binary.clone(),
                args,
                stdin: Some(tar_bytes),
                timeout: self.config.io_timeout,
                max_stdout_bytes: 4096,
                max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
            })
            .await?;

        if out.timed_out {
            return Err(TransportError::Timeout { duration_ms: out.duration_ms });
        }
        if out.exit_code != Some(0) {
            return Err(map_docker_cp_failure(path, &out.stderr));
        }

        Ok(FileStat {
            len: content.len() as u64,
            content_blake3: *blake3::hash(content).as_bytes(),
            readonly: false,
        })
    }

    async fn stat_file(&self, path: &WorkspacePath) -> Result<Option<FileStat>, TransportError> {
        self.ensure_open()?;
        match self.cp_from_tar(path, self.config.max_file_bytes).await {
            Ok(decoded) => Ok(Some(FileStat {
                len: decoded.content.len() as u64,
                content_blake3: *blake3::hash(&decoded.content).as_bytes(),
                readonly: decoded.readonly,
            })),
            Err(TransportError::NotFound(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    async fn exec(&self, req: ExecRequest) -> Result<ExecResult, TransportError> {
        self.ensure_open()?;
        let args = build_exec_args(&self.container_id, &req)?;
        let out = self
            .runner
            .run(DockerCliInvocation {
                binary: self.config.docker_binary.clone(),
                args,
                stdin: None,
                timeout: req.timeout,
                max_stdout_bytes: req.max_stdout_bytes,
                max_stderr_bytes: req.max_stderr_bytes,
            })
            .await?;

        Ok(ExecResult {
            exit_code: out.exit_code,
            timed_out: out.timed_out,
            cancelled: false,
            stdout: out.stdout,
            stderr: out.stderr,
            stdout_truncated: out.stdout_truncated,
            stderr_truncated: out.stderr_truncated,
            duration_ms: out.duration_ms,
        })
    }

    async fn close(&self) -> Result<(), TransportError> {
        if self.closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let args = build_rm_args(&self.container_id)?;
        let out = match self
            .runner
            .run(DockerCliInvocation {
                binary: self.config.docker_binary.clone(),
                args,
                stdin: None,
                timeout: self.config.io_timeout,
                max_stdout_bytes: 4096,
                max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
            })
            .await
        {
            Ok(out) => out,
            Err(err) => {
                self.closed.store(false, Ordering::Release);
                return Err(err);
            }
        };

        if out.timed_out {
            self.closed.store(false, Ordering::Release);
            return Err(TransportError::Timeout { duration_ms: out.duration_ms });
        }
        if out.exit_code != Some(0) && !is_missing_container_stderr(&out.stderr) {
            self.closed.store(false, Ordering::Release);
            return Err(map_docker_failure("docker rm -f", &out.stderr));
        }
        Ok(())
    }
}

/// Reap orphaned containers labeled with `aprender.agent.owner=aprender-orchestrate`
/// (and optionally filtered to a single `session_filter`) using a [`DockerCliRunner`].
///
/// Returns the list of reaped container IDs.
pub async fn reap_orphaned_containers(
    runner: &dyn DockerCliRunner,
    docker_binary: &str,
    session_filter: Option<&str>,
    timeout: Duration,
) -> Result<Vec<String>, TransportError> {
    validate_docker_binary(docker_binary)?;
    if timeout.is_zero() || timeout > MAX_EXEC_TIMEOUT {
        return Err(TransportError::InvalidRequest(format!(
            "reap timeout {timeout:?} must be > 0 and <= {MAX_EXEC_TIMEOUT:?}"
        )));
    }

    let list_args = build_reap_list_args(session_filter)?;
    let list_out = runner
        .run(DockerCliInvocation {
            binary: docker_binary.to_string(),
            args: list_args,
            stdin: None,
            timeout,
            max_stdout_bytes: HARD_MAX_EXEC_OUTPUT_BYTES,
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
        })
        .await?;

    if list_out.timed_out {
        return Err(TransportError::Timeout { duration_ms: list_out.duration_ms });
    }
    if list_out.exit_code != Some(0) {
        return Err(map_docker_failure("docker ps", &list_out.stderr));
    }
    if list_out.stdout_truncated {
        return Err(TransportError::Io(
            "docker ps output truncated; refusing to reap partial container IDs".to_string(),
        ));
    }

    let stdout_str = String::from_utf8(list_out.stdout)
        .map_err(|_| TransportError::Io("docker ps returned non-UTF8 output".to_string()))?;

    reap_container_ids(runner, docker_binary, &stdout_str, timeout).await
}

async fn reap_container_ids(
    runner: &dyn DockerCliRunner,
    docker_binary: &str,
    stdout_str: &str,
    timeout: Duration,
) -> Result<Vec<String>, TransportError> {
    let mut reaped = Vec::new();
    let mut first_err: Option<TransportError> = None;
    for cid in stdout_str.lines().map(str::trim).filter(|s| !s.is_empty()) {
        match reap_single_container(runner, docker_binary, cid, timeout).await {
            Ok(()) => reaped.push(cid.to_string()),
            Err(err) => {
                first_err.get_or_insert(err);
            }
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(reaped)
}

async fn reap_single_container(
    runner: &dyn DockerCliRunner,
    docker_binary: &str,
    cid: &str,
    timeout: Duration,
) -> Result<(), TransportError> {
    validate_identifier("container_id", cid)?;
    let rm_args = build_rm_args(cid)?;
    let rm_out = runner
        .run(DockerCliInvocation {
            binary: docker_binary.to_string(),
            args: rm_args,
            stdin: None,
            timeout,
            max_stdout_bytes: 4096,
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
        })
        .await?;

    if rm_out.timed_out {
        return Err(TransportError::Timeout { duration_ms: rm_out.duration_ms });
    }
    if rm_out.exit_code == Some(0) || is_missing_container_stderr(&rm_out.stderr) {
        return Ok(());
    }
    Err(map_docker_failure("docker rm -f", &rm_out.stderr))
}

/// Convenience wrapper around [`reap_orphaned_containers`] using [`SystemDockerCliRunner`].
pub async fn reap_orphaned_containers_system(
    session_filter: Option<&str>,
) -> Result<Vec<String>, TransportError> {
    let runner = SystemDockerCliRunner;
    reap_orphaned_containers(&runner, "docker", session_filter, DEFAULT_EXEC_TIMEOUT).await
}

fn is_missing_container_stderr(stderr: &[u8]) -> bool {
    let s = String::from_utf8_lossy(stderr).to_ascii_lowercase();
    s.contains("no such container") || s.contains("no such object")
}

fn map_docker_failure(op: &str, stderr: &[u8]) -> TransportError {
    let msg = String::from_utf8_lossy(stderr).trim().to_string();
    let lower = msg.to_ascii_lowercase();
    if lower.contains("permission denied") {
        TransportError::PermissionDenied(format!("{op}: {msg}"))
    } else if lower.contains("no such container") || lower.contains("no such image") {
        TransportError::NotFound(format!("{op}: {msg}"))
    } else {
        TransportError::Io(format!("{op} failed: {msg}"))
    }
}

fn map_docker_cp_failure(path: &WorkspacePath, stderr: &[u8]) -> TransportError {
    let msg = String::from_utf8_lossy(stderr).trim().to_string();
    let lower = msg.to_ascii_lowercase();
    if lower.contains("could not find the file")
        || lower.contains("no such file or directory")
        || lower.contains("cannot stat")
    {
        TransportError::NotFound(path.to_string())
    } else if lower.contains("permission denied") {
        TransportError::PermissionDenied(path.to_string())
    } else {
        TransportError::Io(format!("docker cp '{path}' failed: {msg}"))
    }
}

#[cfg(test)]
#[path = "docker_transport_tests.rs"]
mod tests;
