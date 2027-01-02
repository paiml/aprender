//! Strict 1-profile = 1-process = 1-cgroup registry and stale `SingletonLock` recovery.

use crate::DaemonError;
use aprender_browser::ProfileKind;
use aprender_cdp::{ChromeLaunchConfig, TargetId};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Strict allowlisted profile identifiers (never passed raw as `--profile` to Chrome).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProfileId {
    /// Ephemeral local development profile (the ONLY profile permitting `EvalJs`).
    Dev,
    /// Authenticated Google Trends profile.
    Trends,
    /// Authenticated Coursera Studio profile.
    Coursera,
    /// Authenticated LinkedIn profile.
    Linkedin,
    /// Authenticated Bluesky profile.
    Bluesky,
}

impl ProfileId {
    /// Parse a profile name strictly from the allowlist.
    pub fn parse(raw: &str) -> Result<Self, DaemonError> {
        match raw {
            "dev" => Ok(Self::Dev),
            "trends" => Ok(Self::Trends),
            "coursera" => Ok(Self::Coursera),
            "linkedin" => Ok(Self::Linkedin),
            "bluesky" => Ok(Self::Bluesky),
            other => Err(DaemonError::InvalidProfile(format!(
                "unknown profile '{other}' (allowed: dev, trends, coursera, linkedin, bluesky)"
            ))),
        }
    }

    /// Canonical lowercase slug.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dev => "dev",
            Self::Trends => "trends",
            Self::Coursera => "coursera",
            Self::Linkedin => "linkedin",
            Self::Bluesky => "bluesky",
        }
    }

    /// Security classification (`DevEphemeral` vs `Authenticated`).
    #[must_use]
    pub const fn security_kind(self) -> ProfileKind {
        match self {
            Self::Dev => ProfileKind::DevEphemeral,
            Self::Trends | Self::Coursera | Self::Linkedin | Self::Bluesky => {
                ProfileKind::Authenticated
            }
        }
    }

    /// Dedicated per-profile systemd child slice (`apr-browser-<profile>.slice`).
    #[must_use]
    pub fn cgroup_slice(self) -> String {
        format!("apr-browser-{}.slice", self.as_str())
    }
}

/// Active per-profile Chrome process metadata tracked by the daemon.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrowserProcState {
    /// Profile owned by this Chrome process.
    pub profile: ProfileId,
    /// OS process ID of the Chrome browser process.
    pub pid: u32,
    /// Dedicated `--user-data-dir` path.
    pub user_data_dir: PathBuf,
    /// Dedicated systemd cgroup slice.
    pub cgroup_slice: String,
    /// Active targets belonging strictly to this profile.
    pub owned_targets: HashSet<TargetId>,
}

/// Outcome of inspecting a Chrome `SingletonLock` symlink/file before spawn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SingletonLockStatus {
    /// No lock present; safe to launch.
    Absent,
    /// Lock references a live PID; refuse spawn to avoid profile corruption.
    LiveProcess {
        /// Running PID from lock payload.
        pid: u32,
    },
    /// Lock references a dead PID; recovered (unlinked) cleanly.
    StaleRecovered {
        /// Dead PID that was cleaned up.
        stale_pid: u32,
    },
}

/// Enforces the strict `1-profile = 1-process = 1-cgroup` invariant.
#[derive(Debug, Default)]
pub struct ProfileRegistry {
    base_dir: PathBuf,
    procs: HashMap<ProfileId, BrowserProcState>,
}

impl ProfileRegistry {
    /// Create a registry rooted at `base_dir` (e.g., `~/.local/share/apr-browser/profiles`).
    #[must_use]
    pub fn new(base_dir: PathBuf) -> Self {
        Self {
            base_dir,
            procs: HashMap::new(),
        }
    }

    /// Resolve the dedicated per-profile `--user-data-dir`.
    #[must_use]
    pub fn profile_dir(&self, profile: ProfileId) -> PathBuf {
        self.base_dir.join(profile.as_str())
    }

    /// Build a pipe-primary `ChromeLaunchConfig` + systemd cgroup slice for `profile`.
    pub fn launch_spec(
        &self,
        profile: ProfileId,
        headless: bool,
    ) -> Result<(ChromeLaunchConfig, String), DaemonError> {
        let dir = self.profile_dir(profile);
        let cfg = ChromeLaunchConfig::pipe_primary(dir, headless)
            .map_err(|e| DaemonError::InvalidProfile(e.to_string()))?;
        Ok((cfg, profile.cgroup_slice()))
    }

    /// Register a newly spawned Chrome process for `profile` (refuses duplicates).
    pub fn register_proc(
        &mut self,
        profile: ProfileId,
        pid: u32,
    ) -> Result<&BrowserProcState, DaemonError> {
        if let Some(existing) = self.procs.get(&profile) {
            return Err(DaemonError::ProfileBusy(format!(
                "profile '{}' already has active Chrome pid {}",
                profile.as_str(),
                existing.pid
            )));
        }
        let state = BrowserProcState {
            profile,
            pid,
            user_data_dir: self.profile_dir(profile),
            cgroup_slice: profile.cgroup_slice(),
            owned_targets: HashSet::new(),
        };
        self.procs.insert(profile, state);
        self.procs
            .get(&profile)
            .ok_or_else(|| DaemonError::ProfileBusy("insert failed".to_string()))
    }

    /// Attach a `TargetId` to `profile`'s owned target set.
    pub fn bind_target(&mut self, profile: ProfileId, target: TargetId) -> Result<(), DaemonError> {
        let proc_state = self.procs.get_mut(&profile).ok_or_else(|| {
            DaemonError::InvalidProfile(format!("profile '{}' is not running", profile.as_str()))
        })?;
        proc_state.owned_targets.insert(target);
        Ok(())
    }

    /// Returns `true` iff `target` belongs strictly to `profile`.
    #[must_use]
    pub fn owns_target(&self, profile: ProfileId, target: &TargetId) -> bool {
        self.procs
            .get(&profile)
            .is_some_and(|p| p.owned_targets.contains(target))
    }

    /// Unregister a stopped Chrome process.
    pub fn unregister_proc(&mut self, profile: ProfileId) -> Option<BrowserProcState> {
        self.procs.remove(&profile)
    }

    /// Inspect and safely recover a stale `SingletonLock` file (`<hostname>-<pid>`).
    ///
    /// `is_pid_alive` is injected so tests can deterministically exercise live vs stale PIDs.
    pub fn recover_singleton_lock<F>(
        profile_dir: &Path,
        is_pid_alive: F,
    ) -> Result<SingletonLockStatus, DaemonError>
    where
        F: Fn(u32) -> bool,
    {
        let lock_path = profile_dir.join("SingletonLock");
        if lock_path.symlink_metadata().is_err() {
            return Ok(SingletonLockStatus::Absent);
        }
        let target = std::fs::read_link(&lock_path)
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|_| std::fs::read_to_string(&lock_path))
            .map_err(|e| DaemonError::Io(format!("read SingletonLock: {e}")))?;

        let pid_opt = target
            .trim()
            .rsplit('-')
            .next()
            .and_then(|s| s.parse::<u32>().ok());

        match pid_opt {
            Some(pid) if is_pid_alive(pid) => Ok(SingletonLockStatus::LiveProcess { pid }),
            Some(stale_pid) => {
                std::fs::remove_file(&lock_path)
                    .map_err(|e| DaemonError::Io(format!("unlink stale SingletonLock: {e}")))?;
                Ok(SingletonLockStatus::StaleRecovered { stale_pid })
            }
            None => Err(DaemonError::ProfileBusy(format!(
                "unparseable SingletonLock payload: '{target}'"
            ))),
        }
    }
}
