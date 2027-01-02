//! Hardened workspace [`Transport`] abstraction and [`LocalTransport`] implementation.
//!
//! Provides a frozen, async transport boundary for workspace file I/O and
//! subprocess execution with defense-in-depth against path traversal, symlink
//! escapes, special-file blocking (FIFOs/sockets/devices), unbounded memory
//! reads, shell injection, and leaked child processes.

use async_trait::async_trait;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;
use tokio::process::Command;

/// Maximum allowed byte length of a [`WorkspacePath`].
pub const MAX_WORKSPACE_PATH_BYTES: usize = 4096;

/// Default maximum file size for [`LocalTransport`] (4 MiB).
pub const DEFAULT_MAX_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Default subprocess execution timeout (30 seconds).
pub const DEFAULT_EXEC_TIMEOUT: Duration = Duration::from_secs(30);

/// Hard maximum subprocess execution timeout (600 seconds).
pub const MAX_EXEC_TIMEOUT: Duration = Duration::from_secs(600);

/// Default maximum captured stdout bytes per execution (64 KiB).
pub const DEFAULT_MAX_STDOUT_BYTES: usize = 64 * 1024;

/// Default maximum captured stderr bytes per execution (64 KiB).
pub const DEFAULT_MAX_STDERR_BYTES: usize = 64 * 1024;

/// Hard maximum captured stdout or stderr bytes per execution (1 MiB).
pub const HARD_MAX_EXEC_OUTPUT_BYTES: usize = 1024 * 1024;

const STREAM_CHUNK_BYTES: usize = 16 * 1024;
const PIPE_CHUNK_BYTES: usize = 8 * 1024;
const POST_KILL_DRAIN_MS: u64 = 200;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
mod unix_open_flags {
    // (O_NOFOLLOW, O_NONBLOCK, O_DIRECTORY)
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "riscv32",
            target_arch = "s390x",
            target_arch = "loongarch64",
        )
    ))]
    const FLAGS: (i32, i32, i32) = (0x20000, 0x0800, 0x10000);

    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    const FLAGS: (i32, i32, i32) = (0x8000, 0x0800, 0x4000);

    #[cfg(all(target_os = "linux", any(target_arch = "powerpc", target_arch = "powerpc64")))]
    const FLAGS: (i32, i32, i32) = (0x10000, 0x0800, 0x4000);

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const FLAGS: (i32, i32, i32) = (0x0100, 0x0004, 0x0010_0000);

    #[cfg(any(
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
    ))]
    const FLAGS: (i32, i32, i32) = (0x0100, 0x0004, 0x0002_0000);

    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "riscv32",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
            )
        ),
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
    )))]
    compile_error!("unsupported unix target for O_NOFOLLOW/O_NONBLOCK/O_DIRECTORY");

    pub(super) const O_NOFOLLOW: i32 = FLAGS.0;
    pub(super) const O_NONBLOCK: i32 = FLAGS.1;
    pub(super) const O_DIRECTORY: i32 = FLAGS.2;
}

/// Errors returned by [`Transport`] implementations and [`WorkspacePath`] validation.
#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    /// Path syntax is invalid (empty, NUL byte, `.` component, trailing slash, or too long).
    #[error("invalid workspace path: {0}")]
    InvalidPath(String),
    /// Path attempts to escape the workspace root (leading `/`, `..`, backslash, or drive prefix).
    #[error("workspace escape attempt: {0}")]
    EscapeAttempt(String),
    /// A symlink was encountered at an intermediate or leaf path component.
    #[error("symlink blocked: {0}")]
    SymlinkBlocked(String),
    /// Target path or executable was not found.
    #[error("not found: {0}")]
    NotFound(String),
    /// Target exists but is not a regular file (e.g. FIFO, socket, device, or directory).
    #[error("not a regular file: {0}")]
    NotRegularFile(String),
    /// Read, stat, or write exceeded the configured byte limit.
    #[error("size limit exceeded for '{path}': limit is {limit} bytes")]
    SizeLimitExceeded {
        /// Path that exceeded the size limit.
        path: String,
        /// Maximum permitted byte count.
        limit: usize,
    },
    /// OS permission denied.
    #[error("permission denied: {0}")]
    PermissionDenied(String),
    /// Operation denied by transport policy.
    #[error("policy denied: {0}")]
    PolicyDenied(String),
    /// Target already exists when exclusive creation was required.
    #[error("already exists: {0}")]
    AlreadyExists(String),
    /// Execution or transport request parameters failed validation.
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    /// Operation timed out after the given duration.
    #[error("operation timed out after {duration_ms} ms")]
    Timeout {
        /// Elapsed milliseconds before timeout.
        duration_ms: u64,
    },
    /// Operation was cancelled or the transport has been closed.
    #[error("transport operation cancelled")]
    Cancelled,
    /// Underlying I/O error.
    #[error("I/O error: {0}")]
    Io(String),
}

/// Validated, workspace-relative POSIX path.
///
/// Guarantees:
/// - Non-empty and at most [`MAX_WORKSPACE_PATH_BYTES`] (4096) bytes.
/// - No NUL bytes.
/// - Not absolute (no leading `/`), no backslashes (`\`), no Windows drive prefix (`C:`).
/// - No empty segments, no `.` segments, and no `..` traversal segments.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkspacePath(String);

impl WorkspacePath {
    /// Parse and validate a workspace-relative path.
    pub fn parse(raw: &str) -> Result<Self, TransportError> {
        validate_path_chars_and_prefix(raw)?;
        validate_path_segments(raw)?;
        Ok(Self(raw.to_string()))
    }

    /// Borrow the validated path as a `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Borrow the validated path as a relative `&Path`.
    #[must_use]
    pub fn as_rel_path(&self) -> &Path {
        Path::new(&self.0)
    }

    /// Returns `true` if `self` equals `prefix` or lies beneath `prefix/` on a
    /// segment boundary (so `"src_other/a.rs"` does NOT match prefix `"src"`).
    #[must_use]
    pub fn starts_with_prefix(&self, prefix: &WorkspacePath) -> bool {
        self.0
            .strip_prefix(prefix.as_str())
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    }
}

impl fmt::Display for WorkspacePath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<Path> for WorkspacePath {
    fn as_ref(&self) -> &Path {
        self.as_rel_path()
    }
}

impl AsRef<str> for WorkspacePath {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

fn validate_path_chars_and_prefix(raw: &str) -> Result<(), TransportError> {
    if raw.is_empty() {
        return Err(TransportError::InvalidPath("path must not be empty".to_string()));
    }
    if raw.len() > MAX_WORKSPACE_PATH_BYTES {
        return Err(TransportError::InvalidPath(format!(
            "path length {} exceeds maximum {MAX_WORKSPACE_PATH_BYTES} bytes",
            raw.len()
        )));
    }
    if raw.bytes().any(|b| b == 0) {
        return Err(TransportError::InvalidPath("path must not contain NUL bytes".to_string()));
    }
    if raw.starts_with('/') {
        return Err(TransportError::EscapeAttempt(format!("absolute path rejected: '{raw}'")));
    }
    if raw.contains('\\') {
        return Err(TransportError::EscapeAttempt(format!("backslash path rejected: '{raw}'")));
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(TransportError::EscapeAttempt(format!(
            "Windows drive prefix rejected: '{raw}'"
        )));
    }
    Ok(())
}

fn validate_path_segments(raw: &str) -> Result<(), TransportError> {
    for segment in raw.split('/') {
        match segment {
            "" => {
                return Err(TransportError::InvalidPath(format!(
                    "empty segment or trailing slash rejected: '{raw}'"
                )));
            }
            "." => {
                return Err(TransportError::InvalidPath(format!(
                    "current-directory segment '.' rejected: '{raw}'"
                )));
            }
            ".." => {
                return Err(TransportError::EscapeAttempt(format!(
                    "parent-directory traversal '..' rejected: '{raw}'"
                )));
            }
            _ => {}
        }
    }
    if Path::new(raw).components().any(|comp| !matches!(comp, Component::Normal(_))) {
        return Err(TransportError::EscapeAttempt(format!(
            "non-normal path component rejected: '{raw}'"
        )));
    }
    Ok(())
}

/// Hardened subprocess execution request (fixed argv, never invokes a shell).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecRequest {
    /// Executable name or path (non-empty, no NUL bytes).
    pub program: String,
    /// Fixed argument vector passed directly to `execve` (never via a shell).
    pub args: Vec<String>,
    /// Optional workspace-relative working directory (defaults to workspace root).
    pub cwd: Option<WorkspacePath>,
    /// Explicit environment variables to set for the child process.
    pub env: BTreeMap<String, String>,
    /// Whether to inherit the parent process environment before applying `env`.
    pub inherit_env: bool,
    /// Execution timeout (`> 0` and `<= 600s`, default 30s).
    pub timeout: Duration,
    /// Maximum stdout bytes captured (default 64 KiB, hard cap 1 MiB).
    pub max_stdout_bytes: usize,
    /// Maximum stderr bytes captured (default 64 KiB, hard cap 1 MiB).
    pub max_stderr_bytes: usize,
}

impl ExecRequest {
    /// Create a new [`ExecRequest`] with hardened defaults.
    #[must_use]
    pub fn new(program: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            args,
            cwd: None,
            env: BTreeMap::new(),
            inherit_env: false,
            timeout: DEFAULT_EXEC_TIMEOUT,
            max_stdout_bytes: DEFAULT_MAX_STDOUT_BYTES,
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
        }
    }

    /// Set a workspace-relative working directory.
    #[must_use]
    pub fn with_cwd(mut self, cwd: WorkspacePath) -> Self {
        self.cwd = Some(cwd);
        self
    }

    /// Insert an environment variable for the child process.
    #[must_use]
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Configure whether to inherit the parent environment.
    #[must_use]
    pub const fn with_inherit_env(mut self, inherit: bool) -> Self {
        self.inherit_env = inherit;
        self
    }

    /// Set the execution timeout.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set the maximum captured stdout bytes.
    #[must_use]
    pub const fn with_max_stdout_bytes(mut self, max_bytes: usize) -> Self {
        self.max_stdout_bytes = max_bytes;
        self
    }

    /// Set the maximum captured stderr bytes.
    #[must_use]
    pub const fn with_max_stderr_bytes(mut self, max_bytes: usize) -> Self {
        self.max_stderr_bytes = max_bytes;
        self
    }

    /// Validate all request invariants before spawning a process.
    pub fn validate(&self) -> Result<(), TransportError> {
        validate_exec_program_and_args(&self.program, &self.args)?;
        validate_exec_env(&self.env)?;
        validate_exec_limits(self.timeout, self.max_stdout_bytes, self.max_stderr_bytes)
    }
}

fn validate_exec_program_and_args(program: &str, args: &[String]) -> Result<(), TransportError> {
    if program.is_empty() {
        return Err(TransportError::InvalidRequest("program must not be empty".to_string()));
    }
    if program.bytes().any(|b| b == 0) {
        return Err(TransportError::InvalidRequest(
            "program must not contain NUL bytes".to_string(),
        ));
    }
    if let Some((idx, _)) = args.iter().enumerate().find(|(_, a)| a.bytes().any(|b| b == 0)) {
        return Err(TransportError::InvalidRequest(format!(
            "arg[{idx}] must not contain NUL bytes"
        )));
    }
    Ok(())
}

fn validate_exec_env(env: &BTreeMap<String, String>) -> Result<(), TransportError> {
    for (k, v) in env {
        if k.is_empty() || k.contains('=') || k.bytes().any(|b| b == 0) {
            return Err(TransportError::InvalidRequest(format!(
                "invalid environment variable key: '{k}'"
            )));
        }
        if v.bytes().any(|b| b == 0) {
            return Err(TransportError::InvalidRequest(format!(
                "environment variable '{k}' value must not contain NUL bytes"
            )));
        }
    }
    Ok(())
}

fn validate_exec_limits(
    timeout: Duration,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<(), TransportError> {
    if timeout.is_zero() || timeout > MAX_EXEC_TIMEOUT {
        return Err(TransportError::InvalidRequest(format!(
            "timeout {timeout:?} must be > 0 and <= {MAX_EXEC_TIMEOUT:?}"
        )));
    }
    if max_stdout_bytes > HARD_MAX_EXEC_OUTPUT_BYTES {
        return Err(TransportError::InvalidRequest(format!(
            "max_stdout_bytes {max_stdout_bytes} exceeds hard cap {HARD_MAX_EXEC_OUTPUT_BYTES}"
        )));
    }
    if max_stderr_bytes > HARD_MAX_EXEC_OUTPUT_BYTES {
        return Err(TransportError::InvalidRequest(format!(
            "max_stderr_bytes {max_stderr_bytes} exceeds hard cap {HARD_MAX_EXEC_OUTPUT_BYTES}"
        )));
    }
    Ok(())
}

/// Outcome of a subprocess execution via [`Transport::exec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecResult {
    /// Exit status code, or `None` if terminated by signal/timeout/cancellation.
    pub exit_code: Option<i32>,
    /// True iff the process exceeded `req.timeout` and was killed.
    pub timed_out: bool,
    /// True iff execution was cancelled.
    pub cancelled: bool,
    /// Captured stdout bytes (bounded by `req.max_stdout_bytes`).
    pub stdout: Vec<u8>,
    /// Captured stderr bytes (bounded by `req.max_stderr_bytes`).
    pub stderr: Vec<u8>,
    /// True iff stdout exceeded `req.max_stdout_bytes` and excess bytes were drained.
    pub stdout_truncated: bool,
    /// True iff stderr exceeded `req.max_stderr_bytes` and excess bytes were drained.
    pub stderr_truncated: bool,
    /// Wall-clock duration of the execution in milliseconds.
    pub duration_ms: u64,
}

/// Metadata and content digest of a regular workspace file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileStat {
    /// File length in bytes.
    pub len: u64,
    /// BLAKE3 digest of the file contents.
    pub content_blake3: [u8; 32],
    /// Whether the file is marked read-only.
    pub readonly: bool,
}

/// Frozen async transport boundary for workspace file I/O and process execution.
#[async_trait]
pub trait Transport: Send + Sync {
    /// Canonical workspace root path anchored by this transport.
    fn workspace_root(&self) -> &Path;

    /// Read a regular file within the workspace, bounded to `max_bytes`.
    async fn read_file(
        &self,
        path: &WorkspacePath,
        max_bytes: usize,
    ) -> Result<Vec<u8>, TransportError>;

    /// Atomically write a regular file within the workspace.
    ///
    /// When `create_if_missing` is `false`, returns [`TransportError::NotFound`]
    /// if the file does not already exist.
    async fn write_file(
        &self,
        path: &WorkspacePath,
        content: &[u8],
        create_if_missing: bool,
    ) -> Result<FileStat, TransportError>;

    /// Stat and BLAKE3-hash a regular file, returning `Ok(None)` if it does not exist.
    async fn stat_file(&self, path: &WorkspacePath) -> Result<Option<FileStat>, TransportError>;

    /// Execute a subprocess with fixed argv, bounded pipes, and timeout enforcement.
    async fn exec(&self, req: ExecRequest) -> Result<ExecResult, TransportError>;

    /// Close this transport and reject subsequent operations.
    async fn close(&self) -> Result<(), TransportError>;
}

/// Local filesystem and process implementation of [`Transport`].
#[derive(Debug)]
pub struct LocalTransport {
    workspace_root: PathBuf,
    max_file_bytes: usize,
    closed: AtomicBool,
}

impl LocalTransport {
    /// Construct a [`LocalTransport`] anchored at `workspace_root` with the
    /// default maximum file size (4 MiB).
    pub fn new(workspace_root: impl AsRef<Path>) -> Result<Self, TransportError> {
        Self::with_max_file_bytes(workspace_root, DEFAULT_MAX_FILE_BYTES)
    }

    /// Construct a [`LocalTransport`] anchored at `workspace_root` with a custom
    /// maximum file size in bytes.
    pub fn with_max_file_bytes(
        workspace_root: impl AsRef<Path>,
        max_file_bytes: usize,
    ) -> Result<Self, TransportError> {
        let root_ref = workspace_root.as_ref();
        let canonical = fs::canonicalize(root_ref).map_err(|e| map_io_err(root_ref, e))?;
        let meta = fs::metadata(&canonical).map_err(|e| map_io_err(&canonical, e))?;
        if !meta.is_dir() {
            return Err(TransportError::InvalidPath(format!(
                "workspace root is not a directory: {}",
                canonical.display()
            )));
        }
        Ok(Self { workspace_root: canonical, max_file_bytes, closed: AtomicBool::new(false) })
    }

    /// Configured maximum file size in bytes.
    #[must_use]
    pub const fn max_file_bytes(&self) -> usize {
        self.max_file_bytes
    }

    fn ensure_open(&self) -> Result<(), TransportError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(TransportError::Cancelled);
        }
        Ok(())
    }
}

fn is_symlink_loop_error(e: &io::Error) -> bool {
    #[cfg(target_os = "linux")]
    if e.raw_os_error() == Some(40) {
        return true;
    }
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "openbsd"))]
    if e.raw_os_error() == Some(62) {
        return true;
    }
    #[cfg(target_os = "freebsd")]
    if e.raw_os_error() == Some(31) {
        return true;
    }
    #[cfg(target_os = "netbsd")]
    if e.raw_os_error() == Some(79) {
        return true;
    }
    let _ = e;
    false
}

fn map_io_err(path: &Path, e: io::Error) -> TransportError {
    if is_symlink_loop_error(&e) {
        return TransportError::SymlinkBlocked(path.display().to_string());
    }
    match e.kind() {
        ErrorKind::NotFound => TransportError::NotFound(path.display().to_string()),
        ErrorKind::PermissionDenied => TransportError::PermissionDenied(path.display().to_string()),
        ErrorKind::AlreadyExists => TransportError::AlreadyExists(path.display().to_string()),
        _ => TransportError::Io(format!("{}: {e}", path.display())),
    }
}

fn map_open_err(path: &Path, e: io::Error) -> TransportError {
    if is_symlink_loop_error(&e) {
        return TransportError::SymlinkBlocked(path.display().to_string());
    }
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return TransportError::SymlinkBlocked(path.display().to_string());
        }
    }
    map_io_err(path, e)
}

fn verify_dir_no_symlink(path: &Path, meta: &fs::Metadata) -> Result<(), TransportError> {
    if meta.file_type().is_symlink() {
        return Err(TransportError::SymlinkBlocked(path.display().to_string()));
    }
    if !meta.is_dir() {
        return Err(TransportError::NotRegularFile(format!(
            "intermediate component is not a directory: {}",
            path.display()
        )));
    }
    Ok(())
}

fn create_intermediate_dir(current: &Path) -> Result<(), TransportError> {
    match DirBuilder::new().create(current) {
        Ok(()) => {}
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
        Err(err) => return Err(map_io_err(current, err)),
    }
    let meta = fs::symlink_metadata(current).map_err(|err| map_io_err(current, err))?;
    verify_dir_no_symlink(current, &meta)
}

fn step_intermediate_dir(
    current: &Path,
    create_missing_parents: bool,
) -> Result<bool, TransportError> {
    match fs::symlink_metadata(current) {
        Ok(meta) => {
            verify_dir_no_symlink(current, &meta)?;
            Ok(true)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            if !create_missing_parents {
                return Ok(false);
            }
            create_intermediate_dir(current)?;
            Ok(true)
        }
        Err(e) => Err(map_io_err(current, e)),
    }
}

fn check_leaf_no_symlink(current: &Path) -> Result<(), TransportError> {
    match fs::symlink_metadata(current) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(TransportError::SymlinkBlocked(current.display().to_string()))
        }
        Ok(_) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(map_io_err(current, e)),
    }
}

/// Walk `rel` component by component under `root`, rejecting any symlink on any
/// intermediate or leaf component.
///
/// When `create_missing_parents` is `true`, missing intermediate directories are
/// created and re-verified not to be symlinks.
/// When `create_missing_parents` is `false`, returns `Ok(None)` if any
/// intermediate directory does not exist.
fn resolve_workspace_path(
    root: &Path,
    rel: &WorkspacePath,
    create_missing_parents: bool,
) -> Result<Option<PathBuf>, TransportError> {
    let segments: Vec<&str> = rel.as_str().split('/').collect();
    let mut current = root.to_path_buf();

    for seg in &segments[..segments.len() - 1] {
        current.push(seg);
        if !step_intermediate_dir(&current, create_missing_parents)? {
            return Ok(None);
        }
    }

    if let Some(leaf) = segments.last() {
        current.push(leaf);
        check_leaf_no_symlink(&current)?;
    }

    if !current.starts_with(root) {
        return Err(TransportError::EscapeAttempt(current.display().to_string()));
    }

    Ok(Some(current))
}

/// Resolve a workspace-relative directory path, rejecting any symlink component.
fn resolve_workspace_dir(root: &Path, rel: &WorkspacePath) -> Result<PathBuf, TransportError> {
    let mut current = root.to_path_buf();
    for seg in rel.as_str().split('/') {
        current.push(seg);
        let meta = fs::symlink_metadata(&current).map_err(|e| map_io_err(&current, e))?;
        if meta.file_type().is_symlink() {
            return Err(TransportError::SymlinkBlocked(current.display().to_string()));
        }
        if !meta.is_dir() {
            return Err(TransportError::InvalidPath(format!(
                "working directory is not a directory: {}",
                current.display()
            )));
        }
    }
    if !current.starts_with(root) {
        return Err(TransportError::EscapeAttempt(current.display().to_string()));
    }
    Ok(current)
}

fn open_regular_readonly(path: &Path) -> Result<(File, fs::Metadata), TransportError> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(unix_open_flags::O_NOFOLLOW | unix_open_flags::O_NONBLOCK);
    }
    let file = opts.open(path).map_err(|e| map_open_err(path, e))?;
    let meta = file.metadata().map_err(|e| map_io_err(path, e))?;
    if !meta.is_file() {
        return Err(TransportError::NotRegularFile(path.display().to_string()));
    }
    Ok((file, meta))
}

fn sync_parent_dir(dir: &Path) -> Result<(), TransportError> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(
            unix_open_flags::O_NOFOLLOW
                | unix_open_flags::O_NONBLOCK
                | unix_open_flags::O_DIRECTORY,
        );
    }
    let d = opts.open(dir).map_err(|e| map_open_err(dir, e))?;
    d.sync_all().map_err(|e| TransportError::Io(format!("sync dir {}: {e}", dir.display())))
}

fn read_file_sync(
    root: &Path,
    path: &WorkspacePath,
    effective_limit: usize,
) -> Result<Vec<u8>, TransportError> {
    let Some(resolved) = resolve_workspace_path(root, path, false)? else {
        return Err(TransportError::NotFound(path.to_string()));
    };
    let (file, meta) = open_regular_readonly(&resolved)?;
    if meta.len() > effective_limit as u64 {
        return Err(TransportError::SizeLimitExceeded {
            path: path.to_string(),
            limit: effective_limit,
        });
    }

    let read_cap = effective_limit.saturating_add(1) as u64;
    let initial_cap = usize::try_from(meta.len()).unwrap_or(0).min(effective_limit);
    let mut buf = Vec::with_capacity(initial_cap);
    file.take(read_cap).read_to_end(&mut buf).map_err(|e| map_io_err(&resolved, e))?;
    if buf.len() > effective_limit {
        return Err(TransportError::SizeLimitExceeded {
            path: path.to_string(),
            limit: effective_limit,
        });
    }
    Ok(buf)
}

fn stat_file_sync(
    root: &Path,
    path: &WorkspacePath,
    max_file_bytes: usize,
) -> Result<Option<FileStat>, TransportError> {
    let Some(resolved) = resolve_workspace_path(root, path, false)? else {
        return Ok(None);
    };
    let (file, meta) = match open_regular_readonly(&resolved) {
        Ok(pair) => pair,
        Err(TransportError::NotFound(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if meta.len() > max_file_bytes as u64 {
        return Err(TransportError::SizeLimitExceeded {
            path: path.to_string(),
            limit: max_file_bytes,
        });
    }

    let mut hasher = blake3::Hasher::new();
    let mut reader = file.take(max_file_bytes.saturating_add(1) as u64);
    let mut chunk = [0u8; STREAM_CHUNK_BYTES];
    let mut total: usize = 0;
    loop {
        let n = reader.read(&mut chunk).map_err(|e| map_io_err(&resolved, e))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n);
        if total > max_file_bytes {
            return Err(TransportError::SizeLimitExceeded {
                path: path.to_string(),
                limit: max_file_bytes,
            });
        }
        hasher.update(&chunk[..n]);
    }

    Ok(Some(FileStat {
        len: total as u64,
        content_blake3: *hasher.finalize().as_bytes(),
        readonly: meta.permissions().readonly(),
    }))
}

fn verify_write_target(
    resolved: &Path,
    rel: &WorkspacePath,
    create_if_missing: bool,
) -> Result<(), TransportError> {
    match fs::symlink_metadata(resolved) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(TransportError::SymlinkBlocked(resolved.display().to_string()))
        }
        Ok(meta) if !meta.is_file() => {
            Err(TransportError::NotRegularFile(resolved.display().to_string()))
        }
        Ok(_) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound && create_if_missing => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Err(TransportError::NotFound(rel.to_string())),
        Err(e) => Err(map_io_err(resolved, e)),
    }
}

fn write_temp_sibling(parent: &Path, content: &[u8]) -> Result<(PathBuf, bool), TransportError> {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".aprender-transport-tmp-{}-{seq}", std::process::id());
    let tmp_path = parent.join(tmp_name);

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(unix_open_flags::O_NOFOLLOW | unix_open_flags::O_NONBLOCK);
    }

    let mut tmp_file = opts.open(&tmp_path).map_err(|e| map_open_err(&tmp_path, e))?;
    let res = (|| -> Result<bool, TransportError> {
        tmp_file.write_all(content).map_err(|e| map_io_err(&tmp_path, e))?;
        tmp_file.sync_all().map_err(|e| map_io_err(&tmp_path, e))?;
        Ok(tmp_file.metadata().map_err(|e| map_io_err(&tmp_path, e))?.permissions().readonly())
    })();
    drop(tmp_file);

    match res {
        Ok(readonly) => Ok((tmp_path, readonly)),
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            Err(e)
        }
    }
}

fn write_file_sync(
    root: &Path,
    path: &WorkspacePath,
    content: &[u8],
    create_if_missing: bool,
    max_file_bytes: usize,
) -> Result<FileStat, TransportError> {
    if content.len() > max_file_bytes {
        return Err(TransportError::SizeLimitExceeded {
            path: path.to_string(),
            limit: max_file_bytes,
        });
    }

    let Some(resolved) = resolve_workspace_path(root, path, create_if_missing)? else {
        return Err(TransportError::NotFound(path.to_string()));
    };
    verify_write_target(&resolved, path, create_if_missing)?;

    let parent = resolved
        .parent()
        .ok_or_else(|| TransportError::InvalidPath(format!("no parent for {path}")))?;
    let (tmp_path, readonly) = write_temp_sibling(parent, content)?;

    if let Err(e) = fs::rename(&tmp_path, &resolved) {
        let _ = fs::remove_file(&tmp_path);
        return Err(map_io_err(&resolved, e));
    }
    sync_parent_dir(parent)?;

    Ok(FileStat {
        len: content.len() as u64,
        content_blake3: *blake3::hash(content).as_bytes(),
        readonly,
    })
}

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
impl Transport for LocalTransport {
    fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    async fn read_file(
        &self,
        path: &WorkspacePath,
        max_bytes: usize,
    ) -> Result<Vec<u8>, TransportError> {
        self.ensure_open()?;
        let root = self.workspace_root.clone();
        let rel = path.clone();
        let effective_limit = max_bytes.min(self.max_file_bytes);
        tokio::task::spawn_blocking(move || read_file_sync(&root, &rel, effective_limit))
            .await
            .map_err(|e| TransportError::Io(format!("blocking read task failed: {e}")))?
    }

    async fn write_file(
        &self,
        path: &WorkspacePath,
        content: &[u8],
        create_if_missing: bool,
    ) -> Result<FileStat, TransportError> {
        self.ensure_open()?;
        let root = self.workspace_root.clone();
        let rel = path.clone();
        let data = content.to_vec();
        let max_bytes = self.max_file_bytes;
        tokio::task::spawn_blocking(move || {
            write_file_sync(&root, &rel, &data, create_if_missing, max_bytes)
        })
        .await
        .map_err(|e| TransportError::Io(format!("blocking write task failed: {e}")))?
    }

    async fn stat_file(&self, path: &WorkspacePath) -> Result<Option<FileStat>, TransportError> {
        self.ensure_open()?;
        let root = self.workspace_root.clone();
        let rel = path.clone();
        let max_bytes = self.max_file_bytes;
        tokio::task::spawn_blocking(move || stat_file_sync(&root, &rel, max_bytes))
            .await
            .map_err(|e| TransportError::Io(format!("blocking stat task failed: {e}")))?
    }

    async fn exec(&self, req: ExecRequest) -> Result<ExecResult, TransportError> {
        self.ensure_open()?;
        req.validate()?;

        let effective_cwd = match &req.cwd {
            Some(rel_cwd) => {
                let root = self.workspace_root.clone();
                let rel = rel_cwd.clone();
                tokio::task::spawn_blocking(move || resolve_workspace_dir(&root, &rel))
                    .await
                    .map_err(|e| TransportError::Io(format!("blocking cwd task failed: {e}")))??
            }
            None => self.workspace_root.clone(),
        };

        let mut cmd = Command::new(&req.program);
        cmd.args(&req.args)
            .current_dir(&effective_cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if !req.inherit_env {
            cmd.env_clear();
        }
        cmd.envs(&req.env);

        let started = Instant::now();
        let mut child = cmd.spawn().map_err(|e| map_io_err(Path::new(&req.program), e))?;

        let stdout_pipe = child
            .stdout
            .take()
            .ok_or_else(|| TransportError::Io("failed to capture child stdout".to_string()))?;
        let stderr_pipe = child
            .stderr
            .take()
            .ok_or_else(|| TransportError::Io("failed to capture child stderr".to_string()))?;

        let stdout_task = tokio::spawn(drain_bounded(stdout_pipe, req.max_stdout_bytes));
        let stderr_task = tokio::spawn(drain_bounded(stderr_pipe, req.max_stderr_bytes));

        match tokio::time::timeout(req.timeout, child.wait()).await {
            Ok(wait_res) => {
                let status = wait_res
                    .map_err(|e| TransportError::Io(format!("wait on child failed: {e}")))?;
                let (stdout, stdout_truncated) = collect_pipe_task(stdout_task, None).await;
                let (stderr, stderr_truncated) = collect_pipe_task(stderr_task, None).await;
                let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                Ok(ExecResult {
                    exit_code: status.code(),
                    timed_out: false,
                    cancelled: false,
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
                let grace = Some(Duration::from_millis(POST_KILL_DRAIN_MS));
                let (stdout, stdout_truncated) = collect_pipe_task(stdout_task, grace).await;
                let (stderr, stderr_truncated) = collect_pipe_task(stderr_task, grace).await;
                let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                Ok(ExecResult {
                    exit_code: None,
                    timed_out: true,
                    cancelled: false,
                    stdout,
                    stderr,
                    stdout_truncated,
                    stderr_truncated,
                    duration_ms,
                })
            }
        }
    }

    async fn close(&self) -> Result<(), TransportError> {
        self.closed.store(true, Ordering::Release);
        Ok(())
    }
}

#[cfg(test)]
#[path = "transport_tests.rs"]
mod tests;
