//! Strict allowlist Chrome launch argument builder.
//!
//! Enforces `--remote-debugging-pipe` as primary transport, validates `user_data_dir`,
//! and forbids unsafe flags (`--disable-web-security`, raw `--profile`, etc.).

use crate::transport::TcpFallbackConfig;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Errors returned when constructing Chrome launch arguments.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ChromeSwitchError {
    /// Profile directory path is empty, relative, or contains forbidden characters.
    #[error("invalid user_data_dir: {0}")]
    InvalidUserDataDir(String),
    /// Caller supplied a forbidden or non-allowlisted switch.
    #[error("forbidden chrome switch: {0}")]
    ForbiddenSwitch(String),
    /// TCP fallback configuration failed validation.
    #[error("invalid tcp_fallback: {0}")]
    InvalidTcpFallback(String),
}

/// Validated Chrome launch configuration (strict switch allowlist).
#[derive(Clone, PartialEq, Eq)]
pub struct ChromeLaunchConfig {
    /// Dedicated per-profile `--user-data-dir` (absolute path, never shared).
    pub user_data_dir: PathBuf,
    /// Run Chrome in headless mode (`--headless=new`).
    pub headless: bool,
    /// Optional explicit TCP loopback fallback (default `None` = `--remote-debugging-pipe`).
    pub tcp_fallback: Option<TcpFallbackConfig>,
}

impl std::fmt::Debug for ChromeLaunchConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChromeLaunchConfig")
            .field("user_data_dir", &self.user_data_dir)
            .field("headless", &self.headless)
            .field("tcp_fallback", &self.tcp_fallback)
            .finish()
    }
}

impl ChromeLaunchConfig {
    /// Build a pipe-primary Chrome launch config for a single profile directory.
    pub fn pipe_primary(user_data_dir: PathBuf, headless: bool) -> Result<Self, ChromeSwitchError> {
        validate_user_data_dir(&user_data_dir)?;
        Ok(Self {
            user_data_dir,
            headless,
            tcp_fallback: None,
        })
    }

    /// Render the strict allowlisted Chrome argv (never passes raw `--profile`).
    pub fn build_args(&self) -> Result<Vec<String>, ChromeSwitchError> {
        validate_user_data_dir(&self.user_data_dir)?;
        let mut args = Vec::with_capacity(8);

        if let Some(ref tcp) = self.tcp_fallback {
            tcp.validate()
                .map_err(|e| ChromeSwitchError::InvalidTcpFallback(e.to_string()))?;
            args.push(format!(
                "--remote-debugging-address={}",
                tcp.bind_addr().ip()
            ));
            args.push(format!(
                "--remote-debugging-port={}",
                tcp.bind_addr().port()
            ));
            args.push(format!(
                "--remote-allow-origins={}",
                tcp.allow_origin_token()
            ));
        } else {
            args.push("--remote-debugging-pipe".to_string());
        }

        let dir_str = self.user_data_dir.to_str().ok_or_else(|| {
            ChromeSwitchError::InvalidUserDataDir("user_data_dir must be valid UTF-8".to_string())
        })?;
        args.push(format!("--user-data-dir={dir_str}"));
        args.push("--no-first-run".to_string());
        args.push("--no-default-browser-check".to_string());
        if self.headless {
            args.push("--headless=new".to_string());
        }
        Self::reject_forbidden_switches(&args)?;
        Ok(args)
    }

    /// Validate that an external switch list contains zero forbidden flags
    /// (covering both `--flag=value` and two-argument `["--flag", "value"]` forms).
    pub fn reject_forbidden_switches(args: &[String]) -> Result<(), ChromeSwitchError> {
        let mut i = 0;
        while i < args.len() {
            i += validate_switch_at(args, i)?;
        }
        Ok(())
    }
}

fn is_forbidden_prefix(arg: &str) -> bool {
    const FORBIDDEN_PREFIXES: &[&str] = &[
        "--disable-web-security",
        "--profile",
        "--profile-directory",
        "--allow-file-access-from-files",
    ];
    FORBIDDEN_PREFIXES
        .iter()
        .any(|p| arg == *p || arg.starts_with(&format!("{p}=")))
}

fn validate_allow_origins_value(val: &str, raw_switch: String) -> Result<(), ChromeSwitchError> {
    if val.is_empty() || val.contains('*') {
        return Err(ChromeSwitchError::ForbiddenSwitch(raw_switch));
    }
    Ok(())
}

fn validate_switch_at(args: &[String], i: usize) -> Result<usize, ChromeSwitchError> {
    let arg = &args[i];
    if is_forbidden_prefix(arg) {
        return Err(ChromeSwitchError::ForbiddenSwitch(arg.clone()));
    }
    if let Some(val) = arg.strip_prefix("--remote-allow-origins=") {
        validate_allow_origins_value(val, arg.clone())?;
        return Ok(1);
    }
    if arg == "--remote-allow-origins" {
        let next = args
            .get(i + 1)
            .ok_or_else(|| ChromeSwitchError::ForbiddenSwitch(arg.clone()))?;
        validate_allow_origins_value(next, format!("{arg} {next}"))?;
        return Ok(2);
    }
    if let Some(val) = arg.strip_prefix("--user-data-dir=") {
        validate_user_data_dir(Path::new(val))
            .map_err(|_| ChromeSwitchError::ForbiddenSwitch(arg.clone()))?;
        return Ok(1);
    }
    if arg == "--user-data-dir" {
        let next = args
            .get(i + 1)
            .ok_or_else(|| ChromeSwitchError::ForbiddenSwitch(arg.clone()))?;
        validate_user_data_dir(Path::new(next))
            .map_err(|_| ChromeSwitchError::ForbiddenSwitch(format!("{arg} {next}")))?;
        return Ok(2);
    }
    Ok(1)
}

fn normalize_slashes(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    let mut prev_slash = false;
    for ch in path.chars() {
        if ch == '/' {
            if !prev_slash {
                out.push(ch);
                prev_slash = true;
            }
        } else {
            out.push(ch);
            prev_slash = false;
        }
    }
    if out.len() > 1 && out.ends_with('/') {
        out.pop();
    }
    out
}

fn validate_user_data_dir(dir: &Path) -> Result<(), ChromeSwitchError> {
    if !dir.is_absolute() {
        return Err(ChromeSwitchError::InvalidUserDataDir(
            "user_data_dir must be an absolute path".to_string(),
        ));
    }
    let Some(s) = dir.to_str() else {
        return Err(ChromeSwitchError::InvalidUserDataDir(
            "user_data_dir must be valid UTF-8".to_string(),
        ));
    };
    if s.contains('\0') || s.contains('\n') || s.contains('\r') || s.contains("..") {
        return Err(ChromeSwitchError::InvalidUserDataDir(
            "user_data_dir contains forbidden control characters or '..'".to_string(),
        ));
    }
    let normalized = normalize_slashes(s);
    const FORBIDDEN_ROOTS: &[&str] = &["/tmp", "/var/tmp", "/dev/shm"];
    for root in FORBIDDEN_ROOTS {
        if normalized == *root || normalized.starts_with(&format!("{root}/")) {
            return Err(ChromeSwitchError::InvalidUserDataDir(format!(
                "user_data_dir under {root} is forbidden"
            )));
        }
    }
    Ok(())
}
