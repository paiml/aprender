//! Strict allowlist Chrome launch argument builder.
//!
//! Enforces `--remote-debugging-pipe` as primary transport, validates `user_data_dir`,
//! and forbids unsafe flags (`--disable-web-security`, raw `--profile`, etc.).

use crate::transport::TcpFallbackConfig;
use std::path::PathBuf;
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
            args.push(format!("--remote-debugging-address={}", tcp.bind_addr.ip()));
            args.push(format!("--remote-debugging-port={}", tcp.bind_addr.port()));
            args.push(format!("--remote-allow-origins={}", tcp.allow_origin_token));
        } else {
            args.push("--remote-debugging-pipe".to_string());
        }

        args.push(format!("--user-data-dir={}", self.user_data_dir.display()));
        args.push("--no-first-run".to_string());
        args.push("--no-default-browser-check".to_string());
        if self.headless {
            args.push("--headless=new".to_string());
        }
        Self::reject_forbidden_switches(&args)?;
        Ok(args)
    }

    /// Validate that an external switch list contains zero forbidden flags.
    pub fn reject_forbidden_switches(args: &[String]) -> Result<(), ChromeSwitchError> {
        const FORBIDDEN_PREFIXES: &[&str] = &[
            "--disable-web-security",
            "--profile",
            "--profile-directory",
            "--allow-file-access-from-files",
            "--remote-allow-origins=*",
        ];
        for arg in args {
            if arg == "--user-data-dir=/tmp" || arg.starts_with("--user-data-dir=/tmp/") {
                return Err(ChromeSwitchError::ForbiddenSwitch(arg.clone()));
            }
            for prefix in FORBIDDEN_PREFIXES {
                if arg == prefix || arg.starts_with(&format!("{prefix}=")) {
                    return Err(ChromeSwitchError::ForbiddenSwitch(arg.clone()));
                }
            }
        }
        Ok(())
    }
}

fn validate_user_data_dir(dir: &PathBuf) -> Result<(), ChromeSwitchError> {
    if !dir.is_absolute() {
        return Err(ChromeSwitchError::InvalidUserDataDir(
            "user_data_dir must be an absolute path".to_string(),
        ));
    }
    let s = dir.to_string_lossy();
    if s == "/tmp" || s.starts_with("/tmp/") {
        return Err(ChromeSwitchError::InvalidUserDataDir(
            "user_data_dir under /tmp is forbidden".to_string(),
        ));
    }
    if s.contains('\0') || s.contains('\n') || s.contains('\r') || s.contains("..") {
        return Err(ChromeSwitchError::InvalidUserDataDir(
            "user_data_dir contains forbidden control characters or '..'".to_string(),
        ));
    }
    Ok(())
}
